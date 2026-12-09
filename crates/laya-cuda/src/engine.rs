//! Native CUDA Graph + cuBLAS + Zero-Copy WMMA FlashAttention + Split-K W8A16 engine for Laya.

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod imp {
    use std::collections::{HashMap, VecDeque};
    use std::ffi::{c_char, c_int, c_void};
    use std::path::Path;
    use std::sync::{Arc, Mutex, OnceLock};

    use half::f16;
    use laya_core::backend::{ForwardBatch, ForwardOutput, LayaBackend};
    use laya_core::config::{AttentionLayerType, CheckpointConfig, EncoderConfig, RopeTables};
    use laya_core::error::{LayaError, Result};
    use laya_core::lora::{LoraAdapter, LoraLinearDelta};
    use laya_core::weights::{LayaModelWeights, LinearWeight, QuantFormat, TensorDtype};

    use crate::ffi::*;

    static KERNEL_BLOB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/laya_kernels.bin"));

    const MAX_ROPE_LEN: usize = 8192;
    const GRAPH_MAX_M: usize = 16384;
    const MAX_CACHED_GRAPHS: usize = 128;
    const MAX_CACHED_LORAS: usize = 16;
    const DEFAULT_ARENA_BYTES: usize = 600 * 1024 * 1024; // 600 MiB shared across all models on one GPU
    const ROW_BUCKETS: [usize; 11] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48];

    const WARMUP_SHAPES: [(usize, usize, usize); 8] = [
        (1, 72, 4),
        (3, 72, 4),
        (4, 128, 4),
        (12, 72, 4),
        (24, 72, 4),
        (48, 72, 4),
        (4, 256, 4),
        (4, 512, 4),
    ];

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CudaQuantMode {
        Fp16,
        W8A16,
    }

    #[derive(Debug, Clone)]
    pub struct CudaBackendOptions {
        pub device_index: usize,
        pub quant: QuantFormat,
        pub fp16_accum: Option<bool>,
        pub use_graphs: bool,
    }

    impl Default for CudaBackendOptions {
        fn default() -> Self {
            Self {
                device_index: 0,
                quant: QuantFormat::Auto,
                fp16_accum: None,
                use_graphs: true,
            }
        }
    }

    fn bucket_rows(n: usize) -> usize {
        let n = n.max(1);
        for &b in &ROW_BUCKETS {
            if n <= b {
                return b;
            }
        }
        n.div_ceil(32) * 32
    }

    fn bucket_tokens(n_tokens: usize, max_len: usize) -> usize {
        let n = n_tokens.max(1);
        let g = if n <= 128 {
            8
        } else if n <= 256 {
            32
        } else if n <= 1024 {
            64
        } else {
            128
        };
        (n.div_ceil(g) * g).min(max_len.max(8))
    }

    fn bucket_markers(k: usize) -> usize {
        let k = k.max(1);
        if k <= 7 {
            7
        } else if k <= 15 {
            15
        } else {
            let bits = usize::BITS - k.leading_zeros();
            (1usize << bits) - 1
        }
    }

    struct DeviceBuffer {
        ctx: CUcontext,
        ptr: CUdeviceptr,
        bytes: usize,
    }

    unsafe impl Send for DeviceBuffer {}
    unsafe impl Sync for DeviceBuffer {}

    impl DeviceBuffer {
        fn alloc(api: &CudaDriverApi, ctx: CUcontext, bytes: usize) -> Result<Self> {
            let alloc_sz = bytes.max(16);
            unsafe {
                let rc_ctx = (api.cu_ctx_set_current)(ctx);
                if rc_ctx != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuCtxSetCurrent failed: {}",
                        api.error_string(rc_ctx)
                    )));
                }
                let mut ptr: CUdeviceptr = 0;
                let rc = (api.cu_mem_alloc)(&mut ptr, alloc_sz);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuMemAlloc({alloc_sz} B) failed: {}",
                        api.error_string(rc)
                    )));
                }
                Ok(Self {
                    ctx,
                    ptr,
                    bytes: alloc_sz,
                })
            }
        }

        fn upload<T: Copy>(api: &CudaDriverApi, ctx: CUcontext, slice: &[T]) -> Result<Self> {
            let raw_bytes = std::mem::size_of_val(slice);
            let buf = Self::alloc(api, ctx, raw_bytes)?;
            if raw_bytes > 0 {
                unsafe {
                    let rc = (api.cu_memcpy_htod)(
                        buf.ptr,
                        slice.as_ptr() as *const c_void,
                        raw_bytes,
                    );
                    if rc != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuMemcpyHtoD({raw_bytes} B) failed: {}",
                            api.error_string(rc)
                        )));
                    }
                }
            }
            Ok(buf)
        }
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            if self.ptr != 0
                && let Ok(api) = driver_api()
            {
                unsafe {
                    let _ = (api.cu_ctx_set_current)(self.ctx);
                    let _ = (api.cu_mem_free)(self.ptr);
                }
                self.ptr = 0;
            }
        }
    }

    struct PinnedHostBuffer {
        ctx: CUcontext,
        ptr: *mut u8,
        bytes: usize,
    }

    unsafe impl Send for PinnedHostBuffer {}
    unsafe impl Sync for PinnedHostBuffer {}

    impl PinnedHostBuffer {
        fn alloc(api: &CudaDriverApi, ctx: CUcontext, bytes: usize) -> Result<Self> {
            let alloc_sz = bytes.max(64);
            unsafe {
                let _ = (api.cu_ctx_set_current)(ctx);
                let mut raw: *mut c_void = std::ptr::null_mut();
                let rc = (api.cu_mem_host_alloc)(&mut raw, alloc_sz, CU_MEMHOSTALLOC_PORTABLE);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuMemHostAlloc({alloc_sz} B) failed: {}",
                        api.error_string(rc)
                    )));
                }
                std::ptr::write_bytes(raw as *mut u8, 0, alloc_sz);
                Ok(Self {
                    ctx,
                    ptr: raw as *mut u8,
                    bytes: alloc_sz,
                })
            }
        }

        unsafe fn as_mut_slice(&mut self, len_bytes: usize) -> &mut [u8] {
            debug_assert!(len_bytes <= self.bytes);
            unsafe { std::slice::from_raw_parts_mut(self.ptr, len_bytes) }
        }
    }

    impl Drop for PinnedHostBuffer {
        fn drop(&mut self) {
            if !self.ptr.is_null()
                && let Ok(api) = driver_api()
            {
                unsafe {
                    let _ = (api.cu_ctx_set_current)(self.ctx);
                    let _ = (api.cu_mem_free_host)(self.ptr as *mut c_void);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct CudaKernels {
        emb_ln: CUfunction,
        add_ln: CUfunction,
        type_emb_ln: CUfunction,
        type_emb_add_f32: CUfunction,
        residual_add_fp32: CUfunction,
        bias_act_inplace: CUfunction,
        geglu: CUfunction,
        rope_qkv: CUfunction,
        gather_xy: CUfunction,
        flash_attn_qkv_d64: CUfunction,
        flash_attn_sel_d64: CUfunction,
        simt_attn_qkv: CUfunction,
        simt_attn_sel: CUfunction,
        scorer_ln: CUfunction,
        scorer_gelu_l2: CUfunction,
        logits_to_act_in: CUfunction,
        act_head_out: CUfunction,
        dequant_w8: CUfunction,
        w8_sk_16_4: CUfunction,
        w8_sk_16_2: CUfunction,
        w8_sk_16_1: CUfunction,
        w8_sk_48_4: CUfunction,
        w8_sk_48_2: CUfunction,
        w8_sk_48_1: CUfunction,
        w8_sk_80_4: CUfunction,
        w8_sk_80_2: CUfunction,
        w8_sk_80_1: CUfunction,
        w8_red_4: CUfunction,
        w8_red_2: CUfunction,
    }

    unsafe impl Send for CudaKernels {}
    unsafe impl Sync for CudaKernels {}

    impl CudaKernels {
        fn load(api: &CudaDriverApi, module: CUmodule) -> Result<Self> {
            let get = |name: &[u8]| -> Result<CUfunction> {
                let mut f: CUfunction = std::ptr::null_mut();
                let rc = unsafe {
                    (api.cu_module_get_function)(&mut f, module, name.as_ptr() as *const c_char)
                };
                if rc != CUDA_SUCCESS {
                    let s = String::from_utf8_lossy(name);
                    return Err(LayaError::Backend(format!(
                        "cuModuleGetFunction({s}) failed: {}",
                        api.error_string(rc)
                    )));
                }
                Ok(f)
            };
            Ok(Self {
                emb_ln: get(b"laya_emb_ln_f16\0")?,
                add_ln: get(b"laya_add_ln_f16\0")?,
                type_emb_ln: get(b"laya_type_emb_ln_f16\0")?,
                type_emb_add_f32: get(b"laya_type_emb_add_f32\0")?,
                residual_add_fp32: get(b"laya_residual_add_fp32\0")?,
                bias_act_inplace: get(b"laya_bias_act_inplace_f16\0")?,
                geglu: get(b"laya_geglu_f16\0")?,
                rope_qkv: get(b"laya_rope_qkv_f16\0")?,
                gather_xy: get(b"laya_gather_xy\0")?,
                flash_attn_qkv_d64: get(b"laya_flash_attn_qkv_d64_f16\0")?,
                flash_attn_sel_d64: get(b"laya_flash_attn_sel_d64_f16\0")?,
                simt_attn_qkv: get(b"laya_simt_attn_qkv_f16\0")?,
                simt_attn_sel: get(b"laya_simt_attn_sel_f16\0")?,
                scorer_ln: get(b"laya_scorer_ln_f16\0")?,
                scorer_gelu_l2: get(b"laya_scorer_gelu_linear2\0")?,
                logits_to_act_in: get(b"laya_logits_to_act_in\0")?,
                act_head_out: get(b"laya_act_head_out\0")?,
                dequant_w8: get(b"laya_dequant_w8_f16\0")?,
                w8_sk_16_4: get(b"laya_w8a16_sk_16_4\0")?,
                w8_sk_16_2: get(b"laya_w8a16_sk_16_2\0")?,
                w8_sk_16_1: get(b"laya_w8a16_sk_16_1\0")?,
                w8_sk_48_4: get(b"laya_w8a16_sk_48_4\0")?,
                w8_sk_48_2: get(b"laya_w8a16_sk_48_2\0")?,
                w8_sk_48_1: get(b"laya_w8a16_sk_48_1\0")?,
                w8_sk_80_4: get(b"laya_w8a16_sk_80_4\0")?,
                w8_sk_80_2: get(b"laya_w8a16_sk_80_2\0")?,
                w8_sk_80_1: get(b"laya_w8a16_sk_80_1\0")?,
                w8_red_4: get(b"laya_w8a16_reduce_4\0")?,
                w8_red_2: get(b"laya_w8a16_reduce_2\0")?,
            })
        }
    }

    #[inline]
    unsafe fn launch(
        api: &CudaDriverApi,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: CUstream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let rc = unsafe {
            (api.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(LayaError::Backend(format!(
                "cuLaunchKernel failed: {}",
                api.error_string(rc)
            )));
        }
        Ok(())
    }

    struct BumpArena {
        base: CUdeviceptr,
        cap: usize,
        off: usize,
    }

    impl BumpArena {
        fn new(base: CUdeviceptr, cap: usize) -> Self {
            Self { base, cap, off: 0 }
        }

        fn alloc(&mut self, bytes: usize) -> Result<CUdeviceptr> {
            let aligned = (bytes.max(16) + 255) & !255;
            if self.off + aligned > self.cap {
                return Err(LayaError::Backend(format!(
                    "CUDA scratch arena exhausted: needed {} > {} bytes",
                    self.off + aligned,
                    self.cap
                )));
            }
            let p = self.base + (self.off as u64);
            self.off += aligned;
            Ok(p)
        }
    }

    struct SharedDeviceState {
        info: CudaDeviceInfo,
        ctx: CUcontext,
        _module: CUmodule,
        kernels: CudaKernels,
        stream: CUstream,
        cublas: CublasHandle,
        arena: Option<DeviceBuffer>,
        arena_generation: u64,
        pin_in: Option<PinnedHostBuffer>,
        pin_out: Option<PinnedHostBuffer>,
        active_models: usize,
    }

    unsafe impl Send for SharedDeviceState {}
    unsafe impl Sync for SharedDeviceState {}

    impl SharedDeviceState {
        fn new(device_index: usize) -> Result<Self> {
            let api = driver_api().map_err(|e| LayaError::Backend(e.to_string()))?;
            let devices = probe_cuda_devices();
            let info = devices
                .into_iter()
                .find(|d| d.index == device_index)
                .ok_or_else(|| {
                    LayaError::Backend(format!("CUDA device cuda:{device_index} not found"))
                })?;

            unsafe {
                let mut dev: CUdevice = 0;
                let rc = (api.cu_device_get)(&mut dev, device_index as c_int);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuDeviceGet({device_index}) failed: {}",
                        api.error_string(rc)
                    )));
                }
                let mut ctx: CUcontext = std::ptr::null_mut();
                let rc = (api.cu_device_primary_ctx_retain)(&mut ctx, dev);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuDevicePrimaryCtxRetain({device_index}) failed: {}",
                        api.error_string(rc)
                    )));
                }
                let rc = (api.cu_ctx_set_current)(ctx);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuCtxSetCurrent failed: {}",
                        api.error_string(rc)
                    )));
                }

                let mut module: CUmodule = std::ptr::null_mut();
                let rc =
                    (api.cu_module_load_data)(&mut module, KERNEL_BLOB.as_ptr() as *const c_void);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuModuleLoadData failed on {} (sm_{}{}): {}",
                        info.name,
                        info.compute_major,
                        info.compute_minor,
                        api.error_string(rc)
                    )));
                }
                let kernels = CudaKernels::load(api, module)?;

                let mut stream: CUstream = std::ptr::null_mut();
                let rc = (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuStreamCreate failed: {}",
                        api.error_string(rc)
                    )));
                }

                let mut cublas: CublasHandle = std::ptr::null_mut();
                let cb_rc = (api.cublas_create)(&mut cublas);
                if cb_rc != CUBLAS_STATUS_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cublasCreate_v2 failed with status {cb_rc}"
                    )));
                }
                let cb_rc = (api.cublas_set_stream)(cublas, stream);
                if cb_rc != CUBLAS_STATUS_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cublasSetStream_v2 failed with status {cb_rc}"
                    )));
                }

                Ok(Self {
                    info,
                    ctx,
                    _module: module,
                    kernels,
                    stream,
                    cublas,
                    arena: None,
                    arena_generation: 0,
                    pin_in: None,
                    pin_out: None,
                    active_models: 0,
                })
            }
        }

        fn ensure_current(&self, api: &CudaDriverApi) -> Result<()> {
            let rc = unsafe { (api.cu_ctx_set_current)(self.ctx) };
            if rc != CUDA_SUCCESS {
                return Err(LayaError::Backend(format!(
                    "cuCtxSetCurrent failed: {}",
                    api.error_string(rc)
                )));
            }
            Ok(())
        }

        fn ensure_arena(&mut self, api: &CudaDriverApi, min_bytes: usize) -> Result<(CUdeviceptr, usize, u64)> {
            let need = min_bytes.max(DEFAULT_ARENA_BYTES);
            let realloc = match &self.arena {
                Some(buf) => buf.bytes < need,
                None => true,
            };
            if realloc {
                self.arena = None;
                let buf = DeviceBuffer::alloc(api, self.ctx, need)?;
                self.arena = Some(buf);
                self.arena_generation = self.arena_generation.wrapping_add(1);
            }
            let buf = self.arena.as_ref().unwrap();
            Ok((buf.ptr, buf.bytes, self.arena_generation))
        }

        fn ensure_pin_in(&mut self, api: &CudaDriverApi, min_bytes: usize) -> Result<&mut PinnedHostBuffer> {
            let need = min_bytes.max(16 * 1024);
            let realloc = match &self.pin_in {
                Some(b) => b.bytes < need,
                None => true,
            };
            if realloc {
                self.pin_in = Some(PinnedHostBuffer::alloc(api, self.ctx, need)?);
            }
            Ok(self.pin_in.as_mut().unwrap())
        }

        fn ensure_pin_out(&mut self, api: &CudaDriverApi, min_bytes: usize) -> Result<&mut PinnedHostBuffer> {
            let need = min_bytes.max(8 * 1024);
            let realloc = match &self.pin_out {
                Some(b) => b.bytes < need,
                None => true,
            };
            if realloc {
                self.pin_out = Some(PinnedHostBuffer::alloc(api, self.ctx, need)?);
            }
            Ok(self.pin_out.as_mut().unwrap())
        }
    }

    static SHARED_DEVICES: OnceLock<Mutex<HashMap<usize, Arc<Mutex<SharedDeviceState>>>>> =
        OnceLock::new();

    fn get_shared_device(device_index: usize) -> Result<Arc<Mutex<SharedDeviceState>>> {
        let map_mutex = SHARED_DEVICES.get_or_init(|| Mutex::new(HashMap::new()));
        let mut map = map_mutex
            .lock()
            .map_err(|_| LayaError::Backend("CUDA device registry mutex poisoned".into()))?;
        if let Some(existing) = map.get(&device_index) {
            return Ok(Arc::clone(existing));
        }
        let state = Arc::new(Mutex::new(SharedDeviceState::new(device_index)?));
        map.insert(device_index, Arc::clone(&state));
        Ok(state)
    }

    enum GpuLinearWeight {
        Fp16 {
            w_nk: DeviceBuffer, // [N, K] row-major FP16
            cols: usize,
        },
        W8A16 {
            w_i8: DeviceBuffer,   // [N, K] row-major INT8
            scales: DeviceBuffer, // [N] FP32
            cols: usize,
        },
    }

    impl GpuLinearWeight {
        fn upload(
            api: &CudaDriverApi,
            ctx: CUcontext,
            lw: &LinearWeight,
            mode: CudaQuantMode,
        ) -> Result<Self> {
            let (_, cols) = lw.shape();
            match mode {
                CudaQuantMode::Fp16 => {
                    let f16_bits = lw.to_f16_bits()?;
                    let w_nk = DeviceBuffer::upload(api, ctx, &f16_bits)?;
                    Ok(Self::Fp16 { w_nk, cols })
                }
                CudaQuantMode::W8A16 => {
                    let q = lw.to_w8a16()?;
                    let w_i8 = DeviceBuffer::upload(api, ctx, &q.data_i8)?;
                    let scales = DeviceBuffer::upload(api, ctx, &q.scales_f32)?;
                    Ok(Self::W8A16 {
                        w_i8,
                        scales,
                        cols,
                    })
                }
            }
        }

        fn memory_bytes(&self) -> u64 {
            match self {
                Self::Fp16 { w_nk, .. } => w_nk.bytes as u64,
                Self::W8A16 { w_i8, scales, .. } => (w_i8.bytes + scales.bytes) as u64,
            }
        }
    }

    struct GpuEncoderLayer {
        attn_ln: Option<DeviceBuffer>,
        wqkv: GpuLinearWeight,
        wo: GpuLinearWeight,
        mlp_ln: DeviceBuffer,
        wi: GpuLinearWeight,
        wo2: GpuLinearWeight,
        window: i32,
        attention_type: AttentionLayerType,
    }

    struct GpuHeadLayer {
        n1w: DeviceBuffer,
        n1b: DeviceBuffer,
        n2w: DeviceBuffer,
        n2b: DeviceBuffer,
        in_w: GpuLinearWeight, // [3*D, D] -> slices [0..D] for Q and [D..3*D] for KV!
        in_b: DeviceBuffer,
        q_b: DeviceBuffer,
        kv_b: DeviceBuffer,
        out_w: GpuLinearWeight,
        out_b: DeviceBuffer,
        l1_w: GpuLinearWeight,
        l1_b: DeviceBuffer,
        l2_w: GpuLinearWeight,
        l2_b: DeviceBuffer,
    }

    struct GpuLoraLinear {
        rank_pad: usize,
        in_features: usize,
        out_features: usize,
        scale: f32,
        a_f16: DeviceBuffer, // [rank_pad, in_features]
        b_f16: DeviceBuffer, // [out_features, rank_pad]
    }

    impl GpuLoraLinear {
        fn upload(api: &CudaDriverApi, ctx: CUcontext, d: &LoraLinearDelta) -> Result<Self> {
            let r = d.rank;
            let r_pad = r.max(1).div_ceil(8) * 8;
            let k = d.in_features;
            let n = d.out_features;
            let mut a_pad = vec![0u16; r_pad * k];
            for r_i in 0..r {
                for c_i in 0..k {
                    a_pad[r_i * k + c_i] = f16::from_f32(d.lora_a[r_i * k + c_i]).to_bits();
                }
            }
            let mut b_pad = vec![0u16; n * r_pad];
            for o_i in 0..n {
                for r_i in 0..r {
                    b_pad[o_i * r_pad + r_i] = f16::from_f32(d.lora_b[o_i * r + r_i]).to_bits();
                }
            }
            Ok(Self {
                rank_pad: r_pad,
                in_features: k,
                out_features: n,
                scale: d.scale,
                a_f16: DeviceBuffer::upload(api, ctx, &a_pad)?,
                b_f16: DeviceBuffer::upload(api, ctx, &b_pad)?,
            })
        }
    }

    struct GpuLoraLayer {
        wqkv: Option<GpuLoraLinear>,
        wo: Option<GpuLoraLinear>,
        wi: Option<GpuLoraLinear>,
        wo2: Option<GpuLoraLinear>,
    }

    struct GpuLoraAdapter {
        max_rank_pad: usize,
        layers: Vec<GpuLoraLayer>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct GraphKey {
        b: usize,
        l: usize,
        k_b: usize,
        use_sel: bool,
    }

    struct CapturedGraph {
        ctx: CUcontext,
        arena_gen: u64,
        exec: CUgraphExec,
        flat_in: DeviceBuffer,
        _logits: DeviceBuffer,
        _act_logits: DeviceBuffer,
        comb: DeviceBuffer,
    }

    unsafe impl Send for CapturedGraph {}
    unsafe impl Sync for CapturedGraph {}

    impl Drop for CapturedGraph {
        fn drop(&mut self) {
            if !self.exec.is_null()
                && let Ok(api) = driver_api()
            {
                unsafe {
                    let _ = (api.cu_ctx_set_current)(self.ctx);
                    let _ = (api.cu_graph_exec_destroy)(self.exec);
                }
                self.exec = std::ptr::null_mut();
            }
        }
    }

    struct RuntimeCaches {
        graphs: HashMap<GraphKey, CapturedGraph>,
        graph_lru: VecDeque<GraphKey>,
        loras: HashMap<(String, u64), Arc<GpuLoraAdapter>>,
        lora_lru: VecDeque<(String, u64)>,
    }

    pub struct CudaBackend {
        shared_dev: Arc<Mutex<SharedDeviceState>>,
        device_label: String,
        quant_mode: CudaQuantMode,
        fp16_accum: bool,
        use_graphs: bool,
        vocab_size: usize,
        max_len: usize,
        hidden_size: usize,
        num_heads: usize,
        head_dim: usize,
        head_num_heads: usize,
        head_head_dim: usize,
        intermediate_size: usize,
        norm_eps: f32,
        max_w8_ws_bytes: usize,
        resident_bytes: u64,

        emb_w: DeviceBuffer,
        emb_ln: DeviceBuffer,
        layers: Vec<GpuEncoderLayer>,
        final_ln: DeviceBuffer,
        full_cos: DeviceBuffer,
        full_sin: DeviceBuffer,
        sliding_cos: DeviceBuffer,
        sliding_sin: DeviceBuffer,
        type_emb: DeviceBuffer,
        head: Vec<GpuHeadLayer>,

        scorer_ln_w: DeviceBuffer,
        scorer_ln_b: DeviceBuffer,
        scorer_ln_eps: f32,
        scorer_w1_f16: DeviceBuffer,
        scorer_b1: DeviceBuffer,
        scorer_w2: DeviceBuffer,
        scorer_b2: DeviceBuffer,

        act_h_dim: usize,
        n_act: usize,
        act_in_pad: usize,
        act_w1_pad_f16: DeviceBuffer,
        act_b1: DeviceBuffer,
        act_w2: DeviceBuffer,
        act_b2: DeviceBuffer,

        caches: Mutex<RuntimeCaches>,
    }

    impl CudaBackend {
        pub fn quant_mode(&self) -> CudaQuantMode {
            self.quant_mode
        }

        /// Primary constructor matching `laya-server`'s unified backend factory contract.
        pub fn load(
            cfg: &CheckpointConfig,
            weights: &LayaModelWeights,
            device_idx: usize,
            quant: QuantFormat,
        ) -> Result<Self> {
            Self::new(
                &cfg.encoder,
                cfg.agent.max_len,
                weights,
                CudaBackendOptions {
                    device_index: device_idx,
                    quant,
                    fp16_accum: None,
                    use_graphs: true,
                },
            )
        }

        pub fn from_checkpoint_dir(
            dir: impl AsRef<Path>,
            device_idx: usize,
            quant: QuantFormat,
        ) -> Result<Self> {
            let dir = dir.as_ref();
            let cfg = CheckpointConfig::from_checkpoint_dir(dir)?;
            let weights =
                LayaModelWeights::open_checkpoint_dir(dir, &cfg.encoder, cfg.agent.head_layers)?;
            Self::load(&cfg, &weights, device_idx, quant)
        }

        pub fn new(
            enc_cfg: &EncoderConfig,
            agent_max_len: usize,
            weights: &LayaModelWeights,
            options: CudaBackendOptions,
        ) -> Result<Self> {
            let api = driver_api().map_err(|e| LayaError::Backend(e.to_string()))?;
            let shared_dev = get_shared_device(options.device_index)?;
            let mut dev_guard = shared_dev
                .lock()
                .map_err(|_| LayaError::Backend("CUDA device mutex poisoned".into()))?;
            dev_guard.ensure_current(api)?;
            let ctx = dev_guard.ctx;

            let quant_mode = match options.quant {
                QuantFormat::Auto => {
                    let env_q = std::env::var("LAYA_QUANT")
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase();
                    if matches!(env_q.as_str(), "w8a16" | "int8" | "w8" | "q8_0" | "q8") {
                        CudaQuantMode::W8A16
                    } else {
                        CudaQuantMode::Fp16
                    }
                }
                QuantFormat::Fp16 | QuantFormat::Fp32 => CudaQuantMode::Fp16,
                QuantFormat::W8A16 | QuantFormat::Q8_0 | QuantFormat::Q4_0 => CudaQuantMode::W8A16,
            };

            let fp16_accum = match options.fp16_accum {
                Some(v) => v,
                None => {
                    let env_acc = std::env::var("LAYA_FP16_ACCUM")
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase();
                    if matches!(env_acc.as_str(), "0" | "false" | "no" | "off") {
                        false
                    } else if matches!(env_acc.as_str(), "1" | "true" | "yes" | "on") {
                        true
                    } else {
                        dev_guard.info.compute_major < 8
                    }
                }
            };

            let d = enc_cfg.hidden_size;
            let h = enc_cfg.num_attention_heads;
            let dh = enc_cfg.head_dim;
            if dh % 2 != 0 || dh > 128 {
                return Err(LayaError::Unsupported(format!(
                    "laya-cuda requires even head_dim <= 128, got {dh}"
                )));
            }
            let h_head = enc_cfg.decision_head_num_heads();
            let dh_head = enc_cfg.decision_head_dim();
            let f_dim = enc_cfg.intermediate_size;
            let pos_limit = enc_cfg.max_position_embeddings.min(MAX_ROPE_LEN).max(64);
            let max_len = agent_max_len.max(pos_limit).min(MAX_ROPE_LEN);

            let mut resident: u64 = 0;
            let mut max_w8_nk: usize = 0;
            let mut max_w8_n: usize = 0;

            // Upload embeddings directly from raw F16 mmap slice when possible (0 host copy!)
            let emb_w = if weights.embeddings.dtype == TensorDtype::F16
                && let Ok(raw) = weights.embeddings.raw_bytes()
            {
                DeviceBuffer::upload(api, ctx, raw)?
            } else {
                let bits = weights.embeddings.to_f16_bits()?;
                DeviceBuffer::upload(api, ctx, &bits)?
            };
            resident += emb_w.bytes as u64;

            let emb_ln = DeviceBuffer::upload(api, ctx, &weights.emb_norm_w)?;
            resident += emb_ln.bytes as u64;

            let mut track_w8 = |lw: &LinearWeight| {
                if quant_mode == CudaQuantMode::W8A16 {
                    let (r, c) = lw.shape();
                    max_w8_nk = max_w8_nk.max(r * c);
                    max_w8_n = max_w8_n.max(r);
                }
            };

            let mut layers = Vec::with_capacity(weights.encoder_layers.len());
            for ly in &weights.encoder_layers {
                let attn_ln = match &ly.attn_norm_w {
                    Some(w) => {
                        let b = DeviceBuffer::upload(api, ctx, w)?;
                        resident += b.bytes as u64;
                        Some(b)
                    }
                    None => None,
                };
                track_w8(&ly.wqkv);
                track_w8(&ly.wo);
                track_w8(&ly.wi);
                track_w8(&ly.wo2);
                let wqkv = GpuLinearWeight::upload(api, ctx, &ly.wqkv, quant_mode)?;
                let wo = GpuLinearWeight::upload(api, ctx, &ly.wo, quant_mode)?;
                let mlp_ln = DeviceBuffer::upload(api, ctx, &ly.mlp_norm_w)?;
                let wi = GpuLinearWeight::upload(api, ctx, &ly.wi, quant_mode)?;
                let wo2 = GpuLinearWeight::upload(api, ctx, &ly.wo2, quant_mode)?;
                resident += wqkv.memory_bytes()
                    + wo.memory_bytes()
                    + (mlp_ln.bytes as u64)
                    + wi.memory_bytes()
                    + wo2.memory_bytes();
                layers.push(GpuEncoderLayer {
                    attn_ln,
                    wqkv,
                    wo,
                    mlp_ln,
                    wi,
                    wo2,
                    window: ly.sliding_window as i32,
                    attention_type: ly.attention_type,
                });
            }

            let final_ln = DeviceBuffer::upload(api, ctx, &weights.final_norm_w)?;
            resident += final_ln.bytes as u64;

            let rope: RopeTables = enc_cfg.precompute_rope_tables(max_len, true);
            let full_cos = DeviceBuffer::upload(api, ctx, &rope.full_cos)?;
            let full_sin = DeviceBuffer::upload(api, ctx, &rope.full_sin)?;
            let sliding_cos = DeviceBuffer::upload(api, ctx, &rope.sliding_cos)?;
            let sliding_sin = DeviceBuffer::upload(api, ctx, &rope.sliding_sin)?;
            resident +=
                (full_cos.bytes + full_sin.bytes + sliding_cos.bytes + sliding_sin.bytes) as u64;

            let type_emb_bits: Vec<u16> = weights
                .type_emb_w
                .iter()
                .map(|&v| f16::from_f32(v).to_bits())
                .collect();
            let type_emb = DeviceBuffer::upload(api, ctx, &type_emb_bits)?;
            resident += type_emb.bytes as u64;

            let mut head = Vec::with_capacity(weights.head_layers.len());
            for hly in &weights.head_layers {
                track_w8(&hly.in_proj_w);
                track_w8(&hly.out_proj_w);
                track_w8(&hly.linear1_w);
                track_w8(&hly.linear2_w);
                let n1w = DeviceBuffer::upload(api, ctx, &hly.norm1_w)?;
                let n1b = DeviceBuffer::upload(api, ctx, &hly.norm1_b)?;
                let n2w = DeviceBuffer::upload(api, ctx, &hly.norm2_w)?;
                let n2b = DeviceBuffer::upload(api, ctx, &hly.norm2_b)?;
                let in_w = GpuLinearWeight::upload(api, ctx, &hly.in_proj_w, quant_mode)?;
                let in_b = DeviceBuffer::upload(api, ctx, &hly.in_proj_b)?;
                let q_b = DeviceBuffer::upload(api, ctx, &hly.in_proj_b[0..d])?;
                let kv_b = DeviceBuffer::upload(api, ctx, &hly.in_proj_b[d..])?;
                let out_w = GpuLinearWeight::upload(api, ctx, &hly.out_proj_w, quant_mode)?;
                let out_b = DeviceBuffer::upload(api, ctx, &hly.out_proj_b)?;
                let l1_w = GpuLinearWeight::upload(api, ctx, &hly.linear1_w, quant_mode)?;
                let l1_b = DeviceBuffer::upload(api, ctx, &hly.linear1_b)?;
                let l2_w = GpuLinearWeight::upload(api, ctx, &hly.linear2_w, quant_mode)?;
                let l2_b = DeviceBuffer::upload(api, ctx, &hly.linear2_b)?;
                resident += (n1w.bytes
                    + n1b.bytes
                    + n2w.bytes
                    + n2b.bytes
                    + in_b.bytes
                    + q_b.bytes
                    + kv_b.bytes
                    + out_b.bytes
                    + l1_b.bytes
                    + l2_b.bytes) as u64
                    + in_w.memory_bytes()
                    + out_w.memory_bytes()
                    + l1_w.memory_bytes()
                    + l2_w.memory_bytes();
                head.push(GpuHeadLayer {
                    n1w,
                    n1b,
                    n2w,
                    n2b,
                    in_w,
                    in_b,
                    q_b,
                    kv_b,
                    out_w,
                    out_b,
                    l1_w,
                    l1_b,
                    l2_w,
                    l2_b,
                });
            }

            // Scorer & Action Head (kept in FP16 + FP32 for zero calibration drift)
            let scorer_ln_w = DeviceBuffer::upload(api, ctx, &weights.scorer.ln_w)?;
            let scorer_ln_b = DeviceBuffer::upload(api, ctx, &weights.scorer.ln_b)?;
            let scorer_w1_bits = weights.scorer.w1.to_f16_bits()?;
            let scorer_w1_f16 = DeviceBuffer::upload(api, ctx, &scorer_w1_bits)?;
            let scorer_b1 = DeviceBuffer::upload(api, ctx, &weights.scorer.b1)?;
            let scorer_w2 = DeviceBuffer::upload(api, ctx, &weights.scorer.w2)?;
            let scorer_b2 = DeviceBuffer::upload(api, ctx, &[weights.scorer.b2])?;
            resident += (scorer_ln_w.bytes
                + scorer_ln_b.bytes
                + scorer_w1_f16.bytes
                + scorer_b1.bytes
                + scorer_w2.bytes
                + scorer_b2.bytes) as u64;

            let act_h_dim = weights.act_head.hidden_dim;
            let n_act = weights.act_head.num_actions;
            let act_in_pad = (d + 4).div_ceil(32) * 32;
            let act_w1_raw = weights.act_head.w1.to_f16_bits()?;
            let (_, act_cols) = weights.act_head.w1.shape();
            let mut act_w1_padded = vec![0u16; act_h_dim * act_in_pad];
            let copy_cols = act_cols.min(act_in_pad);
            for r_i in 0..act_h_dim {
                act_w1_padded[r_i * act_in_pad..r_i * act_in_pad + copy_cols]
                    .copy_from_slice(&act_w1_raw[r_i * act_cols..r_i * act_cols + copy_cols]);
            }
            let act_w1_pad_f16 = DeviceBuffer::upload(api, ctx, &act_w1_padded)?;
            let act_b1 = DeviceBuffer::upload(api, ctx, &weights.act_head.b1)?;
            let act_w2 = DeviceBuffer::upload(api, ctx, &weights.act_head.w2)?;
            let act_b2 = DeviceBuffer::upload(api, ctx, &weights.act_head.b2)?;
            resident +=
                (act_w1_pad_f16.bytes + act_b1.bytes + act_w2.bytes + act_b2.bytes) as u64;

            let max_w8_ws_bytes = if quant_mode == CudaQuantMode::W8A16 {
                (max_w8_nk * 2).max(4 * 80 * max_w8_n * 4)
            } else {
                0
            };

            dev_guard.active_models += 1;
            let _ = dev_guard.ensure_arena(api, DEFAULT_ARENA_BYTES)?;
            let device_label = format!(
                "cuda:{} ({}, sm_{}{}, quant={}, fp16_accum={})",
                options.device_index,
                dev_guard.info.name,
                dev_guard.info.compute_major,
                dev_guard.info.compute_minor,
                match quant_mode {
                    CudaQuantMode::Fp16 => "fp16",
                    CudaQuantMode::W8A16 => "w8a16",
                },
                fp16_accum
            );
            drop(dev_guard);

            Ok(Self {
                shared_dev,
                device_label,
                quant_mode,
                fp16_accum,
                use_graphs: options.use_graphs,
                vocab_size: enc_cfg.vocab_size,
                max_len,
                hidden_size: d,
                num_heads: h,
                head_dim: dh,
                head_num_heads: h_head,
                head_head_dim: dh_head,
                intermediate_size: f_dim,
                norm_eps: enc_cfg.norm_eps,
                max_w8_ws_bytes,
                resident_bytes: resident,
                emb_w,
                emb_ln,
                layers,
                final_ln,
                full_cos,
                full_sin,
                sliding_cos,
                sliding_sin,
                type_emb,
                head,
                scorer_ln_w,
                scorer_ln_b,
                scorer_ln_eps: weights.scorer.ln_eps,
                scorer_w1_f16,
                scorer_b1,
                scorer_w2,
                scorer_b2,
                act_h_dim,
                n_act,
                act_in_pad,
                act_w1_pad_f16,
                act_b1,
                act_w2,
                act_b2,
                caches: Mutex::new(RuntimeCaches {
                    graphs: HashMap::new(),
                    graph_lru: VecDeque::new(),
                    loras: HashMap::new(),
                    lora_lru: VecDeque::new(),
                }),
            })
        }

        #[inline]
        fn gemm_row_major_f16(
            &self,
            api: &CudaDriverApi,
            cublas: CublasHandle,
            d_a: CUdeviceptr, // [M, K] row-major
            d_w_nk: CUdeviceptr, // [N, K] row-major
            d_out: CUdeviceptr, // [M, N] row-major
            m_rows: usize,
            n_out: usize,
            k_in: usize,
        ) -> Result<()> {
            unsafe {
                let (compute_type, alpha_u16, beta_u16, alpha_f32, beta_f32);
                alpha_u16 = 0x3C00u16; // 1.0h
                beta_u16 = 0x0000u16; // 0.0h
                alpha_f32 = 1.0f32;
                beta_f32 = 0.0f32;
                let (alpha_ptr, beta_ptr) = if self.fp16_accum {
                    compute_type = CUBLAS_COMPUTE_16F;
                    (
                        &alpha_u16 as *const u16 as *const c_void,
                        &beta_u16 as *const u16 as *const c_void,
                    )
                } else {
                    compute_type = CUBLAS_COMPUTE_32F_FAST_16F;
                    (
                        &alpha_f32 as *const f32 as *const c_void,
                        &beta_f32 as *const f32 as *const c_void,
                    )
                };
                let st = (api.cublas_gemm_ex)(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_out as c_int,
                    m_rows as c_int,
                    k_in as c_int,
                    alpha_ptr,
                    d_w_nk as *const c_void,
                    CUDA_R_16F,
                    k_in as c_int,
                    d_a as *const c_void,
                    CUDA_R_16F,
                    k_in as c_int,
                    beta_ptr,
                    d_out as *mut c_void,
                    CUDA_R_16F,
                    n_out as c_int,
                    compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                );
                if st != CUBLAS_STATUS_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cublasGemmEx(M={m_rows}, N={n_out}, K={k_in}) failed with status {st}"
                    )));
                }
                Ok(())
            }
        }

        fn linear_slice(
            &self,
            api: &CudaDriverApi,
            kernels: &CudaKernels,
            stream: CUstream,
            cublas: CublasHandle,
            d_a: CUdeviceptr,
            w: &GpuLinearWeight,
            row_offset: usize,
            n_out: usize,
            d_out: CUdeviceptr,
            m_rows: usize,
            d_w8_ws: CUdeviceptr,
        ) -> Result<()> {
            match w {
                GpuLinearWeight::Fp16 { w_nk, cols, .. } => {
                    let w_ptr = w_nk.ptr + ((row_offset * (*cols) * 2) as u64);
                    self.gemm_row_major_f16(api, cublas, d_a, w_ptr, d_out, m_rows, n_out, *cols)
                }
                GpuLinearWeight::W8A16 {
                    w_i8, scales, cols, ..
                } => {
                    let k_in = *cols;
                    let w_ptr = w_i8.ptr + ((row_offset * k_in) as u64);
                    let s_ptr = scales.ptr + ((row_offset * 4) as u64);
                    if m_rows <= 80 && n_out.is_multiple_of(64) && k_in.is_multiple_of(32) {
                        let tiles_n = n_out / 64;
                        let k_tiles = k_in / 32;
                        let mut split_k = if m_rows <= 16 {
                            if tiles_n <= 16 { 4 } else { 2 }
                        } else if tiles_n <= 16 {
                            4
                        } else {
                            1
                        };
                        while split_k > 1 && k_tiles < split_k {
                            split_k /= 2;
                        }
                        while split_k > 1 && self.max_w8_ws_bytes < (split_k * m_rows * n_out * 4) {
                            split_k /= 2;
                        }
                        let (sk_fn, gy) = if m_rows <= 16 {
                            let f = match split_k {
                                4 => kernels.w8_sk_16_4,
                                2 => kernels.w8_sk_16_2,
                                _ => kernels.w8_sk_16_1,
                            };
                            (f, 1u32)
                        } else if m_rows <= 48 {
                            let f = match split_k {
                                4 => kernels.w8_sk_48_4,
                                2 => kernels.w8_sk_48_2,
                                _ => kernels.w8_sk_48_1,
                            };
                            (f, 1u32)
                        } else {
                            let f = match split_k {
                                4 => kernels.w8_sk_80_4,
                                2 => kernels.w8_sk_80_2,
                                _ => kernels.w8_sk_80_1,
                            };
                            (f, m_rows.div_ceil(80) as u32)
                        };
                        let mut p_a = d_a;
                        let mut p_b = w_ptr;
                        let mut p_s = s_ptr;
                        let mut p_c = d_out;
                        let mut p_ws = d_w8_ws;
                        let mut c_m = m_rows as i32;
                        let mut c_n = n_out as i32;
                        let mut c_k = k_in as i32;
                        unsafe {
                            let mut args: [*mut c_void; 8] = [
                                &mut p_a as *mut _ as *mut c_void,
                                &mut p_b as *mut _ as *mut c_void,
                                &mut p_s as *mut _ as *mut c_void,
                                &mut p_c as *mut _ as *mut c_void,
                                &mut p_ws as *mut _ as *mut c_void,
                                &mut c_m as *mut _ as *mut c_void,
                                &mut c_n as *mut _ as *mut c_void,
                                &mut c_k as *mut _ as *mut c_void,
                            ];
                            launch(
                                api,
                                sk_fn,
                                (tiles_n as u32, gy, split_k as u32),
                                (128, 1, 1),
                                stream,
                                &mut args,
                            )?;
                            if split_k > 1 {
                                let red_fn = if split_k == 4 {
                                    kernels.w8_red_4
                                } else {
                                    kernels.w8_red_2
                                };
                                let mut c_mn = (m_rows * n_out) as i32;
                                let blocks = ((m_rows * n_out) / 2).div_ceil(256) as u32;
                                let mut r_args: [*mut c_void; 3] = [
                                    &mut p_ws as *mut _ as *mut c_void,
                                    &mut p_c as *mut _ as *mut c_void,
                                    &mut c_mn as *mut _ as *mut c_void,
                                ];
                                launch(api, red_fn, (blocks, 1, 1), (256, 1, 1), stream, &mut r_args)?;
                            }
                        }
                        return Ok(());
                    }

                    // Large M (> 80): fast INT8->FP16 dequant into d_w8_ws + cuBLAS Tensor Cores
                    let mut p_wi8 = w_ptr;
                    let mut p_s = s_ptr;
                    let mut p_wo = d_w8_ws;
                    let mut c_nr = n_out as i32;
                    let mut c_kc = k_in as i32;
                    let elems = if k_in.is_multiple_of(4) {
                        (n_out * k_in) / 4
                    } else {
                        n_out * k_in
                    };
                    let blocks = elems.div_ceil(256) as u32;
                    unsafe {
                        let mut args: [*mut c_void; 5] = [
                            &mut p_wi8 as *mut _ as *mut c_void,
                            &mut p_s as *mut _ as *mut c_void,
                            &mut p_wo as *mut _ as *mut c_void,
                            &mut c_nr as *mut _ as *mut c_void,
                            &mut c_kc as *mut _ as *mut c_void,
                        ];
                        launch(api, kernels.dequant_w8, (blocks, 1, 1), (256, 1, 1), stream, &mut args)?;
                    }
                    self.gemm_row_major_f16(api, cublas, d_a, d_w8_ws, d_out, m_rows, n_out, k_in)
                }
            }
        }

        fn apply_lora(
            &self,
            api: &CudaDriverApi,
            cublas: CublasHandle,
            d_inp: CUdeviceptr,
            d_out: CUdeviceptr,
            m_rows: usize,
            lora: &GpuLoraLinear,
            d_lora_tmp: CUdeviceptr,
        ) -> Result<()> {
            unsafe {
                let r = lora.rank_pad as c_int;
                let k = lora.in_features as c_int;
                let n = lora.out_features as c_int;
                let m = m_rows as c_int;
                let one = 1.0f32;
                let zero = 0.0f32;
                let scale = lora.scale;

                let st1 = (api.cublas_gemm_ex)(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    r,
                    m,
                    k,
                    &one as *const f32 as *const c_void,
                    lora.a_f16.ptr as *const c_void,
                    CUDA_R_16F,
                    k,
                    d_inp as *const c_void,
                    CUDA_R_16F,
                    k,
                    &zero as *const f32 as *const c_void,
                    d_lora_tmp as *mut c_void,
                    CUDA_R_16F,
                    r,
                    CUBLAS_COMPUTE_32F_FAST_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                );
                if st1 != CUBLAS_STATUS_SUCCESS {
                    return Err(LayaError::Backend(format!("LoRA A GEMM failed: {st1}")));
                }

                let st2 = (api.cublas_gemm_ex)(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n,
                    m,
                    r,
                    &scale as *const f32 as *const c_void,
                    lora.b_f16.ptr as *const c_void,
                    CUDA_R_16F,
                    r,
                    d_lora_tmp as *const c_void,
                    CUDA_R_16F,
                    r,
                    &one as *const f32 as *const c_void,
                    d_out as *mut c_void,
                    CUDA_R_16F,
                    n,
                    CUBLAS_COMPUTE_32F_FAST_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                );
                if st2 != CUBLAS_STATUS_SUCCESS {
                    return Err(LayaError::Backend(format!("LoRA B GEMM failed: {st2}")));
                }
                Ok(())
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_on_stream(
            &self,
            api: &CudaDriverApi,
            kernels: &CudaKernels,
            stream: CUstream,
            cublas: CublasHandle,
            arena_base: CUdeviceptr,
            arena_cap: usize,
            b_rows: usize,
            l_tok: usize,
            k_b: usize,
            use_sel: bool,
            d_ids: CUdeviceptr,
            d_lens: CUdeviceptr,
            d_qt: CUdeviceptr,
            d_sel: CUdeviceptr,
            d_mmask: CUdeviceptr,
            d_logits_out: CUdeviceptr,
            d_act_logits_out: CUdeviceptr,
            d_comb_out: CUdeviceptr,
            lora: Option<&GpuLoraAdapter>,
        ) -> Result<()> {
            let m = b_rows * l_tok;
            let d = self.hidden_size;
            let f_dim = self.intermediate_size;
            let s_buf = k_b + 1;
            let ms = b_rows * s_buf;

            let mut bump = BumpArena::new(arena_base, arena_cap);
            let d_x = bump.alloc(m * d * 4)?;
            let d_y = bump.alloc(m * d * 2)?;
            let d_qkv = bump.alloc(m * 3 * d * 2)?;
            let d_o = bump.alloc(m * d * 2)?;
            let d_ffn_big = bump.alloc(m * (2 * f_dim).max(4 * d) * 2)?;
            let d_g = bump.alloc(m * f_dim * 2)?;
            let d_w8_ws = if self.max_w8_ws_bytes > 0 {
                bump.alloc(self.max_w8_ws_bytes)?
            } else {
                0
            };
            let d_lora_tmp = if let Some(la) = lora {
                bump.alloc(m * la.max_rank_pad.max(8) * 2)?
            } else {
                0
            };

            // 1. Embedding + LayerNorm
            unsafe {
                let mut p_ids = d_ids;
                let mut p_emb = self.emb_w.ptr;
                let mut p_ln = self.emb_ln.ptr;
                let mut p_x = d_x;
                let mut p_y = d_y;
                let mut c_m = m as i32;
                let mut c_d = d as i32;
                let mut c_eps = self.norm_eps;
                let mut args: [*mut c_void; 8] = [
                    &mut p_ids as *mut _ as *mut c_void,
                    &mut p_emb as *mut _ as *mut c_void,
                    &mut p_ln as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut c_m as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_eps as *mut _ as *mut c_void,
                ];
                launch(api, kernels.emb_ln, (m as u32, 1, 1), (256, 1, 1), stream, &mut args)?;
            }

            // 2. Encoder Layers
            let nl = self.layers.len();
            for (i, ly) in self.layers.iter().enumerate() {
                let lora_ly = lora.and_then(|la| la.layers.get(i));

                self.linear_slice(
                    api, kernels, stream, cublas, d_y, &ly.wqkv, 0, 3 * d, d_qkv, m, d_w8_ws,
                )?;
                if let Some(dl) = lora_ly.and_then(|l| l.wqkv.as_ref()) {
                    self.apply_lora(api, cublas, d_y, d_qkv, m, dl, d_lora_tmp)?;
                }

                let (cos_buf, sin_buf) = match ly.attention_type {
                    AttentionLayerType::FullAttention => (&self.full_cos, &self.full_sin),
                    AttentionLayerType::SlidingAttention => (&self.sliding_cos, &self.sliding_sin),
                };
                unsafe {
                    let mut p_qkv = d_qkv;
                    let mut p_cs = cos_buf.ptr;
                    let mut p_sn = sin_buf.ptr;
                    let mut c_m = m as i32;
                    let mut c_l = l_tok as i32;
                    let mut c_h = self.num_heads as i32;
                    let mut c_dh = self.head_dim as i32;
                    let mut r_args: [*mut c_void; 7] = [
                        &mut p_qkv as *mut _ as *mut c_void,
                        &mut p_cs as *mut _ as *mut c_void,
                        &mut p_sn as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_l as *mut _ as *mut c_void,
                        &mut c_h as *mut _ as *mut c_void,
                        &mut c_dh as *mut _ as *mut c_void,
                    ];
                    launch(api, kernels.rope_qkv, (m as u32, 1, 1), (256, 1, 1), stream, &mut r_args)?;

                    if self.head_dim == 64 {
                        let mut p_lens = d_lens;
                        let mut p_o = d_o;
                        let mut c_b = b_rows as i32;
                        let mut c_w = ly.window;
                        let mut a_args: [*mut c_void; 7] = [
                            &mut p_qkv as *mut _ as *mut c_void,
                            &mut p_lens as *mut _ as *mut c_void,
                            &mut p_o as *mut _ as *mut c_void,
                            &mut c_b as *mut _ as *mut c_void,
                            &mut c_l as *mut _ as *mut c_void,
                            &mut c_h as *mut _ as *mut c_void,
                            &mut c_w as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            kernels.flash_attn_qkv_d64,
                            (l_tok.div_ceil(32) as u32, (b_rows * self.num_heads) as u32, 1),
                            (64, 1, 1),
                            stream,
                            &mut a_args,
                        )?;
                    } else {
                        let mut p_lens = d_lens;
                        let mut p_o = d_o;
                        let mut c_b = b_rows as i32;
                        let mut c_w = ly.window;
                        let mut a_args: [*mut c_void; 8] = [
                            &mut p_qkv as *mut _ as *mut c_void,
                            &mut p_lens as *mut _ as *mut c_void,
                            &mut p_o as *mut _ as *mut c_void,
                            &mut c_b as *mut _ as *mut c_void,
                            &mut c_l as *mut _ as *mut c_void,
                            &mut c_h as *mut _ as *mut c_void,
                            &mut c_dh as *mut _ as *mut c_void,
                            &mut c_w as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            kernels.simt_attn_qkv,
                            (l_tok as u32, (b_rows * self.num_heads) as u32, 1),
                            (32, 1, 1),
                            stream,
                            &mut a_args,
                        )?;
                    }
                }

                self.linear_slice(
                    api, kernels, stream, cublas, d_o, &ly.wo, 0, d, d_y, m, d_w8_ws,
                )?;
                if let Some(dl) = lora_ly.and_then(|l| l.wo.as_ref()) {
                    self.apply_lora(api, cublas, d_o, d_y, m, dl, d_lora_tmp)?;
                }

                self.launch_add_ln(
                    api,
                    kernels,
                    stream,
                    d_x,
                    d_y,
                    0,
                    ly.mlp_ln.ptr,
                    0,
                    d_y,
                    m,
                    d,
                    self.norm_eps,
                    true,
                    false,
                    false,
                )?;

                self.linear_slice(
                    api,
                    kernels,
                    stream,
                    cublas,
                    d_y,
                    &ly.wi,
                    0,
                    2 * f_dim,
                    d_ffn_big,
                    m,
                    d_w8_ws,
                )?;
                if let Some(dl) = lora_ly.and_then(|l| l.wi.as_ref()) {
                    self.apply_lora(api, cublas, d_y, d_ffn_big, m, dl, d_lora_tmp)?;
                }

                unsafe {
                    let mut p_wi = d_ffn_big;
                    let mut p_g = d_g;
                    let mut c_m = m as i32;
                    let mut c_f = f_dim as i32;
                    let gy = f_dim.div_ceil(256).min(16) as u32;
                    let mut g_args: [*mut c_void; 4] = [
                        &mut p_wi as *mut _ as *mut c_void,
                        &mut p_g as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_f as *mut _ as *mut c_void,
                    ];
                    launch(api, kernels.geglu, (m as u32, gy, 1), (256, 1, 1), stream, &mut g_args)?;
                }

                self.linear_slice(
                    api, kernels, stream, cublas, d_g, &ly.wo2, 0, d, d_y, m, d_w8_ws,
                )?;
                if let Some(dl) = lora_ly.and_then(|l| l.wo2.as_ref()) {
                    self.apply_lora(api, cublas, d_g, d_y, m, dl, d_lora_tmp)?;
                }

                let nxt_ln = if i + 1 < nl {
                    self.layers[i + 1].attn_ln.as_ref().unwrap().ptr
                } else {
                    self.final_ln.ptr
                };
                self.launch_add_ln(
                    api,
                    kernels,
                    stream,
                    d_x,
                    d_y,
                    0,
                    nxt_ln,
                    0,
                    d_y,
                    m,
                    d,
                    self.norm_eps,
                    true,
                    false,
                    false,
                )?;
            }

            // 3. Decision Head Layers
            let n_head = self.head.len();
            let (d_pooled, pooled_stride, d_mk, mk_stride0) = if n_head == 0 {
                let d_mk_buf = bump.alloc(b_rows * k_b * d * 4)?;
                unsafe {
                    let mut p_yin = d_y;
                    let mut p_te = self.type_emb.ptr;
                    let mut p_qt = d_qt;
                    let mut p_hout = d_x;
                    let mut c_m = m as i32;
                    let mut c_l = l_tok as i32;
                    let mut c_d = d as i32;
                    let mut args: [*mut c_void; 7] = [
                        &mut p_yin as *mut _ as *mut c_void,
                        &mut p_te as *mut _ as *mut c_void,
                        &mut p_qt as *mut _ as *mut c_void,
                        &mut p_hout as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_l as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        kernels.type_emb_add_f32,
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
                self.launch_gather(
                    api,
                    kernels,
                    stream,
                    d_x,
                    0,
                    d_sel + 4,
                    s_buf as i32,
                    d_mk_buf,
                    0,
                    b_rows,
                    l_tok,
                    k_b,
                    d,
                    false,
                )?;
                (d_x, (l_tok * d) as i32, d_mk_buf, (k_b * d) as i32)
            } else {
                let h0 = &self.head[0];
                unsafe {
                    let mut p_yin = d_y;
                    let mut p_te = self.type_emb.ptr;
                    let mut p_qt = d_qt;
                    let mut p_w = h0.n1w.ptr;
                    let mut p_b = h0.n1b.ptr;
                    let mut p_x = d_x;
                    let mut p_yo = d_y;
                    let mut c_m = m as i32;
                    let mut c_l = l_tok as i32;
                    let mut c_d = d as i32;
                    let mut c_eps = 1.0e-5f32;
                    let mut args: [*mut c_void; 11] = [
                        &mut p_yin as *mut _ as *mut c_void,
                        &mut p_te as *mut _ as *mut c_void,
                        &mut p_qt as *mut _ as *mut c_void,
                        &mut p_w as *mut _ as *mut c_void,
                        &mut p_b as *mut _ as *mut c_void,
                        &mut p_x as *mut _ as *mut c_void,
                        &mut p_yo as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_l as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                        &mut c_eps as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        kernels.type_emb_ln,
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }

                let full_count = if use_sel { n_head - 1 } else { n_head };
                for j in 0..full_count {
                    let h = &self.head[j];
                    self.linear_slice(
                        api, kernels, stream, cublas, d_y, &h.in_w, 0, 3 * d, d_qkv, m, d_w8_ws,
                    )?;
                    self.launch_bias_act(api, kernels, stream, d_qkv, h.in_b.ptr, m, 3 * d, false)?;

                    unsafe {
                        let mut p_qkv = d_qkv;
                        let mut p_lens = d_lens;
                        let mut p_o = d_o;
                        let mut c_b = b_rows as i32;
                        let mut c_l = l_tok as i32;
                        let mut c_h = self.head_num_heads as i32;
                        let mut c_dh = self.head_head_dim as i32;
                        let mut c_w = 0i32;
                        if self.head_head_dim == 64 {
                            let mut a_args: [*mut c_void; 7] = [
                                &mut p_qkv as *mut _ as *mut c_void,
                                &mut p_lens as *mut _ as *mut c_void,
                                &mut p_o as *mut _ as *mut c_void,
                                &mut c_b as *mut _ as *mut c_void,
                                &mut c_l as *mut _ as *mut c_void,
                                &mut c_h as *mut _ as *mut c_void,
                                &mut c_w as *mut _ as *mut c_void,
                            ];
                            launch(
                                api,
                                kernels.flash_attn_qkv_d64,
                                (l_tok.div_ceil(32) as u32, (b_rows * self.head_num_heads) as u32, 1),
                                (64, 1, 1),
                                stream,
                                &mut a_args,
                            )?;
                        } else {
                            let mut a_args: [*mut c_void; 8] = [
                                &mut p_qkv as *mut _ as *mut c_void,
                                &mut p_lens as *mut _ as *mut c_void,
                                &mut p_o as *mut _ as *mut c_void,
                                &mut c_b as *mut _ as *mut c_void,
                                &mut c_l as *mut _ as *mut c_void,
                                &mut c_h as *mut _ as *mut c_void,
                                &mut c_dh as *mut _ as *mut c_void,
                                &mut c_w as *mut _ as *mut c_void,
                            ];
                            launch(
                                api,
                                kernels.simt_attn_qkv,
                                (l_tok as u32, (b_rows * self.head_num_heads) as u32, 1),
                                (32, 1, 1),
                                stream,
                                &mut a_args,
                            )?;
                        }
                    }

                    self.linear_slice(
                        api, kernels, stream, cublas, d_o, &h.out_w, 0, d, d_y, m, d_w8_ws,
                    )?;
                    self.launch_add_ln(
                        api,
                        kernels,
                        stream,
                        d_x,
                        d_y,
                        h.out_b.ptr,
                        h.n2w.ptr,
                        h.n2b.ptr,
                        d_y,
                        m,
                        d,
                        1.0e-5,
                        true,
                        true,
                        true,
                    )?;

                    self.linear_slice(
                        api,
                        kernels,
                        stream,
                        cublas,
                        d_y,
                        &h.l1_w,
                        0,
                        4 * d,
                        d_ffn_big,
                        m,
                        d_w8_ws,
                    )?;
                    self.launch_bias_act(
                        api,
                        kernels,
                        stream,
                        d_ffn_big,
                        h.l1_b.ptr,
                        m,
                        4 * d,
                        true,
                    )?;
                    self.linear_slice(
                        api,
                        kernels,
                        stream,
                        cublas,
                        d_ffn_big,
                        &h.l2_w,
                        0,
                        d,
                        d_y,
                        m,
                        d_w8_ws,
                    )?;

                    if j + 1 < n_head {
                        let nxt = &self.head[j + 1];
                        self.launch_add_ln(
                            api,
                            kernels,
                            stream,
                            d_x,
                            d_y,
                            h.l2_b.ptr,
                            nxt.n1w.ptr,
                            nxt.n1b.ptr,
                            d_y,
                            m,
                            d,
                            1.0e-5,
                            true,
                            true,
                            true,
                        )?;
                    } else {
                        self.launch_residual_add(api, kernels, stream, d_x, d_y, h.l2_b.ptr, m, d)?;
                    }
                }

                if !use_sel {
                    let d_mk_buf = bump.alloc(b_rows * k_b * d * 4)?;
                    self.launch_gather(
                        api,
                        kernels,
                        stream,
                        d_x,
                        0,
                        d_sel + 4,
                        s_buf as i32,
                        d_mk_buf,
                        0,
                        b_rows,
                        l_tok,
                        k_b,
                        d,
                        false,
                    )?;
                    (d_x, (l_tok * d) as i32, d_mk_buf, (k_b * d) as i32)
                } else {
                    // Selective final Decision Head layer: compute Q/Attn/FFN only on [CLS] + markers!
                    let h_last = self.head.last().unwrap();
                    let d_kv = d_qkv; // reuse first 2*D cols contiguously
                    self.linear_slice(
                        api,
                        kernels,
                        stream,
                        cublas,
                        d_y,
                        &h_last.in_w,
                        d,
                        2 * d,
                        d_kv,
                        m,
                        d_w8_ws,
                    )?;
                    self.launch_bias_act(
                        api,
                        kernels,
                        stream,
                        d_kv,
                        h_last.kv_b.ptr,
                        m,
                        2 * d,
                        false,
                    )?;

                    let d_x_sel = bump.alloc(ms * d * 4)?;
                    let d_y_sel = bump.alloc(ms * d * 2)?;
                    let d_q_sel = bump.alloc(ms * d * 2)?;
                    let d_o_sel = bump.alloc(ms * d * 2)?;
                    let d_f1_sel = bump.alloc(ms * 4 * d * 2)?;

                    self.launch_gather(
                        api,
                        kernels,
                        stream,
                        d_x,
                        d_y,
                        d_sel,
                        s_buf as i32,
                        d_x_sel,
                        d_y_sel,
                        b_rows,
                        l_tok,
                        s_buf,
                        d,
                        true,
                    )?;

                    self.linear_slice(
                        api,
                        kernels,
                        stream,
                        cublas,
                        d_y_sel,
                        &h_last.in_w,
                        0,
                        d,
                        d_q_sel,
                        ms,
                        d_w8_ws,
                    )?;
                    self.launch_bias_act(
                        api,
                        kernels,
                        stream,
                        d_q_sel,
                        h_last.q_b.ptr,
                        ms,
                        d,
                        false,
                    )?;

                    unsafe {
                        let mut p_qs = d_q_sel;
                        let mut p_kv = d_kv;
                        let mut p_lens = d_lens;
                        let mut p_os = d_o_sel;
                        let mut c_b = b_rows as i32;
                        let mut c_s = s_buf as i32;
                        let mut c_l = l_tok as i32;
                        let mut c_h = self.head_num_heads as i32;
                        let mut c_dh = self.head_head_dim as i32;
                        if self.head_head_dim == 64 {
                            let mut s_args: [*mut c_void; 8] = [
                                &mut p_qs as *mut _ as *mut c_void,
                                &mut p_kv as *mut _ as *mut c_void,
                                &mut p_lens as *mut _ as *mut c_void,
                                &mut p_os as *mut _ as *mut c_void,
                                &mut c_b as *mut _ as *mut c_void,
                                &mut c_s as *mut _ as *mut c_void,
                                &mut c_l as *mut _ as *mut c_void,
                                &mut c_h as *mut _ as *mut c_void,
                            ];
                            launch(
                                api,
                                kernels.flash_attn_sel_d64,
                                (
                                    s_buf.div_ceil(16) as u32,
                                    (b_rows * self.head_num_heads) as u32,
                                    1,
                                ),
                                (32, 1, 1),
                                stream,
                                &mut s_args,
                            )?;
                        } else {
                            let mut s_args: [*mut c_void; 9] = [
                                &mut p_qs as *mut _ as *mut c_void,
                                &mut p_kv as *mut _ as *mut c_void,
                                &mut p_lens as *mut _ as *mut c_void,
                                &mut p_os as *mut _ as *mut c_void,
                                &mut c_b as *mut _ as *mut c_void,
                                &mut c_s as *mut _ as *mut c_void,
                                &mut c_l as *mut _ as *mut c_void,
                                &mut c_h as *mut _ as *mut c_void,
                                &mut c_dh as *mut _ as *mut c_void,
                            ];
                            launch(
                                api,
                                kernels.simt_attn_sel,
                                (s_buf as u32, (b_rows * self.head_num_heads) as u32, 1),
                                (32, 1, 1),
                                stream,
                                &mut s_args,
                            )?;
                        }
                    }

                    self.linear_slice(
                        api,
                        kernels,
                        stream,
                        cublas,
                        d_o_sel,
                        &h_last.out_w,
                        0,
                        d,
                        d_y_sel,
                        ms,
                        d_w8_ws,
                    )?;
                    self.launch_add_ln(
                        api,
                        kernels,
                        stream,
                        d_x_sel,
                        d_y_sel,
                        h_last.out_b.ptr,
                        h_last.n2w.ptr,
                        h_last.n2b.ptr,
                        d_y_sel,
                        ms,
                        d,
                        1.0e-5,
                        true,
                        true,
                        true,
                    )?;

                    self.linear_slice(
                        api,
                        kernels,
                        stream,
                        cublas,
                        d_y_sel,
                        &h_last.l1_w,
                        0,
                        4 * d,
                        d_f1_sel,
                        ms,
                        d_w8_ws,
                    )?;
                    self.launch_bias_act(
                        api,
                        kernels,
                        stream,
                        d_f1_sel,
                        h_last.l1_b.ptr,
                        ms,
                        4 * d,
                        true,
                    )?;
                    self.linear_slice(
                        api,
                        kernels,
                        stream,
                        cublas,
                        d_f1_sel,
                        &h_last.l2_w,
                        0,
                        d,
                        d_y_sel,
                        ms,
                        d_w8_ws,
                    )?;
                    self.launch_residual_add(
                        api,
                        kernels,
                        stream,
                        d_x_sel,
                        d_y_sel,
                        h_last.l2_b.ptr,
                        ms,
                        d,
                    )?;

                    (
                        d_x_sel,
                        (s_buf * d) as i32,
                        d_x_sel + ((d * 4) as u64),
                        (s_buf * d) as i32,
                    )
                }
            };

            // 4. Fused In-Graph Post-Head (scorer + mask + softmax/entropy/top2 + act_head + act_probs)
            let d_mk_16 = bump.alloc(b_rows * k_b * d * 2)?;
            let d_sc_h = bump.alloc(b_rows * k_b * d * 2)?;
            let d_act_in = bump.alloc(b_rows * self.act_in_pad * 2)?;
            let d_act_h = bump.alloc(b_rows * self.act_h_dim * 2)?;

            unsafe {
                let mut p_mk = d_mk;
                let mut c_mks = mk_stride0;
                let mut p_lnw = self.scorer_ln_w.ptr;
                let mut p_lnb = self.scorer_ln_b.ptr;
                let mut p_mk16 = d_mk_16;
                let mut c_b = b_rows as i32;
                let mut c_kb = k_b as i32;
                let mut c_d = d as i32;
                let mut c_eps = self.scorer_ln_eps;
                let mut ln_args: [*mut c_void; 9] = [
                    &mut p_mk as *mut _ as *mut c_void,
                    &mut c_mks as *mut _ as *mut c_void,
                    &mut p_lnw as *mut _ as *mut c_void,
                    &mut p_lnb as *mut _ as *mut c_void,
                    &mut p_mk16 as *mut _ as *mut c_void,
                    &mut c_b as *mut _ as *mut c_void,
                    &mut c_kb as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_eps as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    kernels.scorer_ln,
                    ((b_rows * k_b) as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut ln_args,
                )?;
            }

            self.gemm_row_major_f16(
                api,
                cublas,
                d_mk_16,
                self.scorer_w1_f16.ptr,
                d_sc_h,
                b_rows * k_b,
                d,
                d,
            )?;

            unsafe {
                let mut p_sch = d_sc_h;
                let mut p_b1 = self.scorer_b1.ptr;
                let mut p_w2 = self.scorer_w2.ptr;
                let mut p_b2 = self.scorer_b2.ptr;
                let mut p_mm = d_mmask;
                let mut c_mms = k_b as i32;
                let mut p_lg = d_logits_out;
                let mut c_b = b_rows as i32;
                let mut c_kb = k_b as i32;
                let mut c_d = d as i32;
                let mut sc_args: [*mut c_void; 10] = [
                    &mut p_sch as *mut _ as *mut c_void,
                    &mut p_b1 as *mut _ as *mut c_void,
                    &mut p_w2 as *mut _ as *mut c_void,
                    &mut p_b2 as *mut _ as *mut c_void,
                    &mut p_mm as *mut _ as *mut c_void,
                    &mut c_mms as *mut _ as *mut c_void,
                    &mut p_lg as *mut _ as *mut c_void,
                    &mut c_b as *mut _ as *mut c_void,
                    &mut c_kb as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    kernels.scorer_gelu_l2,
                    ((b_rows * k_b) as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut sc_args,
                )?;

                let mut p_pl = d_pooled;
                let mut c_pls = pooled_stride;
                let mut p_ain = d_act_in;
                let mut c_dpad = self.act_in_pad as i32;
                let mut li_args: [*mut c_void; 10] = [
                    &mut p_pl as *mut _ as *mut c_void,
                    &mut c_pls as *mut _ as *mut c_void,
                    &mut p_lg as *mut _ as *mut c_void,
                    &mut p_mm as *mut _ as *mut c_void,
                    &mut c_mms as *mut _ as *mut c_void,
                    &mut p_ain as *mut _ as *mut c_void,
                    &mut c_b as *mut _ as *mut c_void,
                    &mut c_kb as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_dpad as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    kernels.logits_to_act_in,
                    (b_rows as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut li_args,
                )?;
            }

            self.gemm_row_major_f16(
                api,
                cublas,
                d_act_in,
                self.act_w1_pad_f16.ptr,
                d_act_h,
                b_rows,
                self.act_h_dim,
                self.act_in_pad,
            )?;

            unsafe {
                let mut p_ah = d_act_h;
                let mut p_ab1 = self.act_b1.ptr;
                let mut p_aw2 = self.act_w2.ptr;
                let mut p_ab2 = self.act_b2.ptr;
                let mut p_lg = d_logits_out;
                let mut p_alg = d_act_logits_out;
                let mut p_comb = d_comb_out;
                let mut c_b = b_rows as i32;
                let mut c_kb = k_b as i32;
                let mut c_na = self.n_act as i32;
                let mut c_ahd = self.act_h_dim as i32;
                let mut ao_args: [*mut c_void; 11] = [
                    &mut p_ah as *mut _ as *mut c_void,
                    &mut p_ab1 as *mut _ as *mut c_void,
                    &mut p_aw2 as *mut _ as *mut c_void,
                    &mut p_ab2 as *mut _ as *mut c_void,
                    &mut p_lg as *mut _ as *mut c_void,
                    &mut p_alg as *mut _ as *mut c_void,
                    &mut p_comb as *mut _ as *mut c_void,
                    &mut c_b as *mut _ as *mut c_void,
                    &mut c_kb as *mut _ as *mut c_void,
                    &mut c_na as *mut _ as *mut c_void,
                    &mut c_ahd as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    kernels.act_head_out,
                    (b_rows as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut ao_args,
                )?;
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_add_ln(
            &self,
            api: &CudaDriverApi,
            kernels: &CudaKernels,
            stream: CUstream,
            d_x: CUdeviceptr,
            d_r: CUdeviceptr,
            d_res_bias: CUdeviceptr,
            d_ln_w: CUdeviceptr,
            d_ln_b: CUdeviceptr,
            d_y_out: CUdeviceptr,
            m: usize,
            d: usize,
            eps: f32,
            has_res: bool,
            has_rb: bool,
            has_lb: bool,
        ) -> Result<()> {
            unsafe {
                let mut p_x = d_x;
                let mut p_r = d_r;
                let mut p_rb = if has_rb { d_res_bias } else { d_ln_w };
                let mut p_w = d_ln_w;
                let mut p_b = if has_lb { d_ln_b } else { d_ln_w };
                let mut p_y = d_y_out;
                let mut c_m = m as i32;
                let mut c_d = d as i32;
                let mut c_eps = eps;
                let mut c_hr = i32::from(has_res);
                let mut c_hrb = i32::from(has_rb);
                let mut c_hlb = i32::from(has_lb);
                let mut args: [*mut c_void; 12] = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_r as *mut _ as *mut c_void,
                    &mut p_rb as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_b as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut c_m as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_eps as *mut _ as *mut c_void,
                    &mut c_hr as *mut _ as *mut c_void,
                    &mut c_hrb as *mut _ as *mut c_void,
                    &mut c_hlb as *mut _ as *mut c_void,
                ];
                launch(api, kernels.add_ln, (m as u32, 1, 1), (256, 1, 1), stream, &mut args)
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_residual_add(
            &self,
            api: &CudaDriverApi,
            kernels: &CudaKernels,
            stream: CUstream,
            d_x: CUdeviceptr,
            d_r: CUdeviceptr,
            d_bias: CUdeviceptr,
            m: usize,
            d: usize,
        ) -> Result<()> {
            unsafe {
                let mut p_x = d_x;
                let mut p_r = d_r;
                let mut p_b = d_bias;
                let mut c_m = m as i32;
                let mut c_d = d as i32;
                let mut c_hb = i32::from(d_bias != 0);
                let mut args: [*mut c_void; 6] = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_r as *mut _ as *mut c_void,
                    &mut p_b as *mut _ as *mut c_void,
                    &mut c_m as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_hb as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    kernels.residual_add_fp32,
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_bias_act(
            &self,
            api: &CudaDriverApi,
            kernels: &CudaKernels,
            stream: CUstream,
            d_x: CUdeviceptr,
            d_bias: CUdeviceptr,
            m: usize,
            n: usize,
            relu: bool,
        ) -> Result<()> {
            unsafe {
                let mut p_x = d_x;
                let mut p_b = d_bias;
                let mut c_m = m as i32;
                let mut c_n = n as i32;
                let mut c_r = i32::from(relu);
                let gy = n.div_ceil(256).min(16) as u32;
                let mut args: [*mut c_void; 5] = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_b as *mut _ as *mut c_void,
                    &mut c_m as *mut _ as *mut c_void,
                    &mut c_n as *mut _ as *mut c_void,
                    &mut c_r as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    kernels.bias_act_inplace,
                    (m as u32, gy, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_gather(
            &self,
            api: &CudaDriverApi,
            kernels: &CudaKernels,
            stream: CUstream,
            d_x: CUdeviceptr,
            d_y: CUdeviceptr,
            d_pos: CUdeviceptr,
            pos_stride: i32,
            d_xsel: CUdeviceptr,
            d_ysel: CUdeviceptr,
            b: usize,
            l: usize,
            s: usize,
            d: usize,
            has_y: bool,
        ) -> Result<()> {
            unsafe {
                let mut p_x = d_x;
                let mut p_y = if has_y { d_y } else { d_x };
                let mut p_pos = d_pos;
                let mut c_ps = pos_stride;
                let mut p_xs = d_xsel;
                let mut p_ys = if has_y { d_ysel } else { d_xsel };
                let mut c_b = b as i32;
                let mut c_l = l as i32;
                let mut c_s = s as i32;
                let mut c_d = d as i32;
                let mut c_hy = i32::from(has_y);
                let mut args: [*mut c_void; 11] = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut p_pos as *mut _ as *mut c_void,
                    &mut c_ps as *mut _ as *mut c_void,
                    &mut p_xs as *mut _ as *mut c_void,
                    &mut p_ys as *mut _ as *mut c_void,
                    &mut c_b as *mut _ as *mut c_void,
                    &mut c_l as *mut _ as *mut c_void,
                    &mut c_s as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_hy as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    kernels.gather_xy,
                    ((b * s) as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )
            }
        }

        fn io_byte_layout(b: usize, l: usize, k_b: usize) -> (usize, usize, usize, usize, usize, usize) {
            let s_buf = k_b + 1;
            let o_ids = 0usize;
            let o_lens = o_ids + b * l * 4;
            let o_qt = o_lens + b * 4;
            let o_sel = o_qt + b * 4;
            let o_mm = o_sel + b * s_buf * 4;
            let total = (o_mm + b * k_b).div_ceil(4) * 4;
            (o_ids, o_lens, o_qt, o_sel, o_mm, total)
        }

        fn pack_host_inputs(
            &self,
            batch: &ForwardBatch<'_>,
            b: usize,
            l: usize,
            k_b: usize,
            dst: &mut [u8],
        ) {
            let n = batch.batch_size;
            let l0 = batch.seq_len;
            let k = batch.num_markers;
            let s_buf = k_b + 1;
            let (o_ids, o_lens, o_qt, o_sel, o_mm, total) = Self::io_byte_layout(b, l, k_b);
            dst[0..total].fill(0);

            let vocab_max = (self.vocab_size.saturating_sub(1)) as i32;

            // 1. s_ids [B, L] i32
            for row in 0..n {
                let src_row = &batch.input_ids[row * l0..(row + 1) * l0];
                let row_byte_off = o_ids + row * l * 4;
                for (col, &tok) in src_row.iter().enumerate() {
                    let safe = tok.clamp(0, vocab_max);
                    let off = row_byte_off + col * 4;
                    dst[off..off + 4].copy_from_slice(&safe.to_le_bytes());
                }
            }

            // 2. s_lens [B] i32
            for row in 0..n {
                let ln = batch.lens[row].clamp(0, l0 as i32);
                let off = o_lens + row * 4;
                dst[off..off + 4].copy_from_slice(&ln.to_le_bytes());
            }

            // 3. s_qt [B] i32
            for row in 0..n {
                let qt = batch.qtype[row].clamp(0, 2);
                let off = o_qt + row * 4;
                dst[off..off + 4].copy_from_slice(&qt.to_le_bytes());
            }

            // 4. s_sel [B, S_buf] i32 (slot 0 = 0 [CLS], slots 1..1+K = clamped marker_pos)
            let max_pos = (l.saturating_sub(1)) as i32;
            for row in 0..n {
                let row_off = o_sel + row * s_buf * 4;
                for mk_i in 0..k.min(k_b) {
                    let mp = batch.marker_pos[row * k + mk_i].clamp(0, max_pos);
                    let off = row_off + (1 + mk_i) * 4;
                    dst[off..off + 4].copy_from_slice(&mp.to_le_bytes());
                }
            }

            // 5. s_mmask [B, K_b] i8 (1 = valid, 0 = caller masked, -1 = bucket pad)
            for row in 0..b {
                let row_off = o_mm + row * k_b;
                if row < n {
                    for mk_i in 0..k_b {
                        let code: i8 = if mk_i < k {
                            if batch.marker_mask[row * k + mk_i] != 0 {
                                1
                            } else {
                                0
                            }
                        } else {
                            -1
                        };
                        dst[row_off + mk_i] = code as u8;
                    }
                } else {
                    dst[row_off] = 0u8;
                    for mk_i in 1..k_b {
                        dst[row_off + mk_i] = (-1i8) as u8;
                    }
                }
            }
        }

        fn get_or_upload_lora(
            &self,
            api: &CudaDriverApi,
            ctx: CUcontext,
            caches: &mut RuntimeCaches,
            lora: &LoraAdapter,
        ) -> Result<Arc<GpuLoraAdapter>> {
            let key = (lora.name.clone(), lora.version);
            if let Some(found) = caches.loras.get(&key) {
                return Ok(Arc::clone(found));
            }
            while caches.loras.len() >= MAX_CACHED_LORAS {
                if let Some(old) = caches.lora_lru.pop_front() {
                    caches.loras.remove(&old);
                }
            }
            let mut max_rank_pad = 8usize;
            let mut gpu_layers = Vec::with_capacity(lora.layers.len());
            for ly in &lora.layers {
                let mut up = |opt: &Option<LoraLinearDelta>| -> Result<Option<GpuLoraLinear>> {
                    match opt {
                        Some(d) => {
                            let gl = GpuLoraLinear::upload(api, ctx, d)?;
                            max_rank_pad = max_rank_pad.max(gl.rank_pad);
                            Ok(Some(gl))
                        }
                        None => Ok(None),
                    }
                };
                gpu_layers.push(GpuLoraLayer {
                    wqkv: up(&ly.wqkv)?,
                    wo: up(&ly.wo)?,
                    wi: up(&ly.wi)?,
                    wo2: up(&ly.wo2)?,
                });
            }
            let arc = Arc::new(GpuLoraAdapter {
                max_rank_pad,
                layers: gpu_layers,
            });
            caches.loras.insert(key.clone(), Arc::clone(&arc));
            caches.lora_lru.push_back(key);
            Ok(arc)
        }

        fn ensure_captured_graph(
            &self,
            api: &CudaDriverApi,
            dev_state: &mut SharedDeviceState,
            caches: &mut RuntimeCaches,
            key: GraphKey,
        ) -> Result<()> {
            let (arena_base, arena_cap, arena_gen) =
                dev_state.ensure_arena(api, DEFAULT_ARENA_BYTES)?;

            if let Some(existing) = caches.graphs.get(&key)
                && existing.arena_gen == arena_gen
            {
                if let Some(pos) = caches.graph_lru.iter().position(|k| *k == key) {
                    caches.graph_lru.remove(pos);
                }
                caches.graph_lru.push_back(key);
                return Ok(());
            }

            caches.graphs.remove(&key);
            while caches.graphs.len() >= MAX_CACHED_GRAPHS {
                if let Some(evict) = caches.graph_lru.pop_front() {
                    caches.graphs.remove(&evict);
                }
            }

            let ctx = dev_state.ctx;
            let stream = dev_state.stream;
            let cublas = dev_state.cublas;

            let (o_ids, o_lens, o_qt, o_sel, o_mm, total_in_bytes) =
                Self::io_byte_layout(key.b, key.l, key.k_b);
            let mut init_in = vec![0u8; total_in_bytes];
            for r in 0..key.b {
                let lo = o_lens + r * 4;
                init_in[lo..lo + 4].copy_from_slice(&(key.l as i32).to_le_bytes());
                let mo = o_mm + r * key.k_b;
                init_in[mo..mo + key.k_b].fill(1u8);
            }
            let flat_in = DeviceBuffer::upload(api, ctx, &init_in)?;
            let d_ids = flat_in.ptr + (o_ids as u64);
            let d_lens = flat_in.ptr + (o_lens as u64);
            let d_qt = flat_in.ptr + (o_qt as u64);
            let d_sel = flat_in.ptr + (o_sel as u64);
            let d_mmask = flat_in.ptr + (o_mm as u64);

            let logits = DeviceBuffer::alloc(api, ctx, key.b * key.k_b * 4)?;
            let act_logits = DeviceBuffer::alloc(api, ctx, key.b * self.n_act * 4)?;
            let comb = DeviceBuffer::alloc(api, ctx, key.b * (key.k_b + self.n_act) * 4)?;

            // Warmup once on stream so cuBLAS initializes internal workspace before stream capture
            self.encode_on_stream(
                api,
                &dev_state.kernels,
                stream,
                cublas,
                arena_base,
                arena_cap,
                key.b,
                key.l,
                key.k_b,
                key.use_sel,
                d_ids,
                d_lens,
                d_qt,
                d_sel,
                d_mmask,
                logits.ptr,
                act_logits.ptr,
                comb.ptr,
                None,
            )?;
            unsafe {
                let rc = (api.cu_stream_synchronize)(stream);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "warmup sync before capture failed: {}",
                        api.error_string(rc)
                    )));
                }

                let rc =
                    (api.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuStreamBeginCapture failed: {}",
                        api.error_string(rc)
                    )));
                }
            }

            let cap_res = self.encode_on_stream(
                api,
                &dev_state.kernels,
                stream,
                cublas,
                arena_base,
                arena_cap,
                key.b,
                key.l,
                key.k_b,
                key.use_sel,
                d_ids,
                d_lens,
                d_qt,
                d_sel,
                d_mmask,
                logits.ptr,
                act_logits.ptr,
                comb.ptr,
                None,
            );

            let mut graph: CUgraph = std::ptr::null_mut();
            let end_rc = unsafe { (api.cu_stream_end_capture)(stream, &mut graph) };
            cap_res?;
            if end_rc != CUDA_SUCCESS || graph.is_null() {
                return Err(LayaError::Backend(format!(
                    "cuStreamEndCapture failed: {}",
                    api.error_string(end_rc)
                )));
            }

            let exec = unsafe {
                let res = api.instantiate_graph(graph);
                let _ = (api.cu_graph_destroy)(graph);
                res.map_err(LayaError::Backend)?
            };

            caches.graphs.insert(
                key,
                CapturedGraph {
                    ctx,
                    arena_gen,
                    exec,
                    flat_in,
                    _logits: logits,
                    _act_logits: act_logits,
                    comb,
                },
            );
            caches.graph_lru.push_back(key);
            Ok(())
        }
    }

    impl Drop for CudaBackend {
        fn drop(&mut self) {
            if let Ok(mut caches) = self.caches.lock() {
                caches.graphs.clear();
                caches.graph_lru.clear();
                caches.loras.clear();
                caches.lora_lru.clear();
            }
            if let Ok(mut dev_guard) = self.shared_dev.lock() {
                if let Ok(api) = driver_api() {
                    let _ = dev_guard.ensure_current(api);
                }
                dev_guard.active_models = dev_guard.active_models.saturating_sub(1);
                if dev_guard.active_models == 0 {
                    // Release shared 600 MiB transient arena & pinned staging buffers when last model unloads
                    dev_guard.arena = None;
                    dev_guard.pin_in = None;
                    dev_guard.pin_out = None;
                }
            }
        }
    }

    impl LayaBackend for CudaBackend {
        fn name(&self) -> &str {
            "cuda"
        }

        fn device_info(&self) -> String {
            self.device_label.clone()
        }

        fn max_len(&self) -> usize {
            self.max_len
        }

        fn memory_bytes(&self) -> u64 {
            self.resident_bytes
        }

        fn warmup(&self) -> Result<()> {
            if !self.use_graphs {
                return Ok(());
            }
            let api = driver_api().map_err(|e| LayaError::Backend(e.to_string()))?;
            let mut dev_guard = self
                .shared_dev
                .lock()
                .map_err(|_| LayaError::Backend("CUDA device mutex poisoned".into()))?;
            dev_guard.ensure_current(api)?;
            let mut caches = self
                .caches
                .lock()
                .map_err(|_| LayaError::Backend("CUDA cache mutex poisoned".into()))?;

            for &(rows, toks, markers) in &WARMUP_SHAPES {
                if toks > self.max_len {
                    continue;
                }
                let b = bucket_rows(rows);
                let l = bucket_tokens(toks, self.max_len);
                let k_b = bucket_markers(markers);
                if b * l > GRAPH_MAX_M {
                    continue;
                }
                let use_sel = !self.head.is_empty() && (k_b + 1) < l;
                self.ensure_captured_graph(
                    api,
                    &mut dev_guard,
                    &mut caches,
                    GraphKey { b, l, k_b, use_sel },
                )?;
            }
            Ok(())
        }

        fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
            let n = batch.batch_size;
            let l0 = batch.seq_len;
            let k = batch.num_markers;
            if n == 0 {
                return Ok(ForwardOutput {
                    logits: Vec::new(),
                    act_probs: Vec::new(),
                });
            }
            if k == 0 {
                return Err(LayaError::InvalidQuestion(
                    "num_markers must be >= 1".into(),
                ));
            }
            if l0 == 0 || l0 > self.max_len {
                return Err(LayaError::InvalidQuestion(format!(
                    "sequence length {l0} out of range 1..={}",
                    self.max_len
                )));
            }
            if batch.input_ids.len() != n * l0
                || batch.lens.len() != n
                || batch.qtype.len() != n
                || batch.marker_pos.len() != n * k
                || batch.marker_mask.len() != n * k
            {
                return Err(LayaError::Backend(
                    "ForwardBatch slice lengths do not match (batch_size, seq_len, num_markers)"
                        .into(),
                ));
            }

            let b = bucket_rows(n);
            let l = bucket_tokens(l0, self.max_len);
            let k_b = bucket_markers(k);
            let use_sel = !self.head.is_empty() && (k_b + 1) < l;
            let w_out = k_b + self.n_act;
            let out_bytes = n * w_out * 4;
            let (_, _, _, _, _, in_bytes) = Self::io_byte_layout(b, l, k_b);

            let api = driver_api().map_err(|e| LayaError::Backend(e.to_string()))?;
            let mut dev_guard = self
                .shared_dev
                .lock()
                .map_err(|_| LayaError::Backend("CUDA device mutex poisoned".into()))?;
            dev_guard.ensure_current(api)?;
            let mut caches = self
                .caches
                .lock()
                .map_err(|_| LayaError::Backend("CUDA cache mutex poisoned".into()))?;

            let can_graph = self.use_graphs && batch.adapter.is_none() && (b * l <= GRAPH_MAX_M);

            if can_graph {
                let gkey = GraphKey { b, l, k_b, use_sel };
                self.ensure_captured_graph(api, &mut dev_guard, &mut caches, gkey)?;
                let pin_in_ptr = {
                    let pin_in = dev_guard.ensure_pin_in(api, in_bytes)?;
                    self.pack_host_inputs(batch, b, l, k_b, unsafe {
                        pin_in.as_mut_slice(in_bytes)
                    });
                    pin_in.ptr as *const c_void
                };
                let pin_out_ptr = dev_guard.ensure_pin_out(api, out_bytes)?.ptr as *mut c_void;
                let stream = dev_guard.stream;
                let g = caches.graphs.get(&gkey).unwrap();

                unsafe {
                    let rc1 =
                        (api.cu_memcpy_htod_async)(g.flat_in.ptr, pin_in_ptr, in_bytes, stream);
                    if rc1 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuMemcpyHtoDAsync failed: {}",
                            api.error_string(rc1)
                        )));
                    }
                    let rc2 = (api.cu_graph_launch)(g.exec, stream);
                    if rc2 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuGraphLaunch failed: {}",
                            api.error_string(rc2)
                        )));
                    }
                    let rc3 =
                        (api.cu_memcpy_dtoh_async)(pin_out_ptr, g.comb.ptr, out_bytes, stream);
                    if rc3 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuMemcpyDtoHAsync failed: {}",
                            api.error_string(rc3)
                        )));
                    }
                    let rc4 = (api.cu_stream_synchronize)(stream);
                    if rc4 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuStreamSynchronize failed: {}",
                            api.error_string(rc4)
                        )));
                    }
                }
            } else {
                // Direct stream execution (used when Multi-LoRA adapter is active or B * L > 16,384)
                let ctx = dev_guard.ctx;
                let gpu_lora = match batch.adapter {
                    Some(ad) => Some(self.get_or_upload_lora(api, ctx, &mut caches, ad)?),
                    None => None,
                };

                let m = b * l;
                let d = self.hidden_size;
                let f_dim = self.intermediate_size;
                let need_arena = m * d * 4
                    + m * 5 * d * 2
                    + m * (2 * f_dim).max(4 * d) * 2
                    + m * f_dim * 2
                    + self.max_w8_ws_bytes
                    + 64 * 1024 * 1024;

                let temp_arena = if need_arena > DEFAULT_ARENA_BYTES {
                    Some(DeviceBuffer::alloc(api, ctx, need_arena)?)
                } else {
                    None
                };
                let (arena_base, arena_cap) = match &temp_arena {
                    Some(tb) => (tb.ptr, tb.bytes),
                    None => {
                        let (p, c, _) = dev_guard.ensure_arena(api, need_arena)?;
                        (p, c)
                    }
                };

                let (o_ids, o_lens, o_qt, o_sel, o_mm, _) = Self::io_byte_layout(b, l, k_b);
                let d_flat_in = DeviceBuffer::alloc(api, ctx, in_bytes)?;
                let d_logits = DeviceBuffer::alloc(api, ctx, b * k_b * 4)?;
                let d_act_logits = DeviceBuffer::alloc(api, ctx, b * self.n_act * 4)?;
                let d_comb = DeviceBuffer::alloc(api, ctx, b * (k_b + self.n_act) * 4)?;

                let pin_in_ptr = {
                    let pin_in = dev_guard.ensure_pin_in(api, in_bytes)?;
                    self.pack_host_inputs(batch, b, l, k_b, unsafe {
                        pin_in.as_mut_slice(in_bytes)
                    });
                    pin_in.ptr as *const c_void
                };
                let pin_out_ptr = dev_guard.ensure_pin_out(api, out_bytes)?.ptr as *mut c_void;
                let stream = dev_guard.stream;
                let cublas = dev_guard.cublas;

                unsafe {
                    let rc1 =
                        (api.cu_memcpy_htod_async)(d_flat_in.ptr, pin_in_ptr, in_bytes, stream);
                    if rc1 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuMemcpyHtoDAsync failed: {}",
                            api.error_string(rc1)
                        )));
                    }
                }

                self.encode_on_stream(
                    api,
                    &dev_guard.kernels,
                    stream,
                    cublas,
                    arena_base,
                    arena_cap,
                    b,
                    l,
                    k_b,
                    use_sel,
                    d_flat_in.ptr + (o_ids as u64),
                    d_flat_in.ptr + (o_lens as u64),
                    d_flat_in.ptr + (o_qt as u64),
                    d_flat_in.ptr + (o_sel as u64),
                    d_flat_in.ptr + (o_mm as u64),
                    d_logits.ptr,
                    d_act_logits.ptr,
                    d_comb.ptr,
                    gpu_lora.as_deref(),
                )?;

                unsafe {
                    let rc3 =
                        (api.cu_memcpy_dtoh_async)(pin_out_ptr, d_comb.ptr, out_bytes, stream);
                    if rc3 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuMemcpyDtoHAsync failed: {}",
                            api.error_string(rc3)
                        )));
                    }
                    let rc4 = (api.cu_stream_synchronize)(stream);
                    if rc4 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuStreamSynchronize failed: {}",
                            api.error_string(rc4)
                        )));
                    }
                }
            }

            let out_bytes_slice = unsafe {
                dev_guard
                    .pin_out
                    .as_mut()
                    .unwrap()
                    .as_mut_slice(out_bytes)
            };
            let mut logits = Vec::with_capacity(n * k);
            let mut act_probs = Vec::with_capacity(n * 2);
            for row in 0..n {
                let row_base = row * w_out * 4;
                for col in 0..k {
                    let off = row_base + col * 4;
                    logits.push(f32::from_le_bytes(
                        out_bytes_slice[off..off + 4].try_into().unwrap(),
                    ));
                }
                for a in 0..2 {
                    let val = if a < self.n_act {
                        let off = row_base + (k_b + a) * 4;
                        f32::from_le_bytes(out_bytes_slice[off..off + 4].try_into().unwrap())
                    } else {
                        0.0
                    };
                    act_probs.push(val);
                }
            }

            Ok(ForwardOutput { logits, act_probs })
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use laya_core::backend::{ForwardBatch, ForwardOutput, LayaBackend};
    use laya_core::config::{CheckpointConfig, EncoderConfig};
    use laya_core::error::{LayaError, Result};
    use laya_core::weights::{LayaModelWeights, QuantFormat};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CudaQuantMode {
        Fp16,
        W8A16,
    }

    #[derive(Debug, Clone)]
    pub struct CudaBackendOptions {
        pub device_index: usize,
        pub quant: QuantFormat,
        pub fp16_accum: Option<bool>,
        pub use_graphs: bool,
    }

    impl Default for CudaBackendOptions {
        fn default() -> Self {
            Self {
                device_index: 0,
                quant: QuantFormat::Auto,
                fp16_accum: None,
                use_graphs: true,
            }
        }
    }

    pub struct CudaBackend;

    impl CudaBackend {
        pub fn quant_mode(&self) -> CudaQuantMode {
            CudaQuantMode::Fp16
        }

        pub fn load(
            _cfg: &CheckpointConfig,
            _weights: &LayaModelWeights,
            _device_idx: usize,
            _quant: QuantFormat,
        ) -> Result<Self> {
            Err(LayaError::Unsupported(
                "CUDA backend is not available on this target platform".into(),
            ))
        }

        pub fn new(
            _enc_cfg: &EncoderConfig,
            _agent_max_len: usize,
            _weights: &LayaModelWeights,
            _options: CudaBackendOptions,
        ) -> Result<Self> {
            Err(LayaError::Unsupported(
                "CUDA backend is not available on this target platform".into(),
            ))
        }
    }

    impl LayaBackend for CudaBackend {
        fn name(&self) -> &str {
            "cuda"
        }
        fn device_info(&self) -> String {
            "unavailable".into()
        }
        fn max_len(&self) -> usize {
            0
        }
        fn memory_bytes(&self) -> u64 {
            0
        }
        fn forward(&self, _batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
            Err(LayaError::Unsupported(
                "CUDA backend is not available on this target platform".into(),
            ))
        }
    }
}

pub use imp::{CudaBackend, CudaBackendOptions, CudaQuantMode};
