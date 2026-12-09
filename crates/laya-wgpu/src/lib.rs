//! `laya-wgpu`: Portable WebGPU (`wgpu` WGSL) compute engine for Laya.
//!
//! Runs identically across Linux/Android Vulkan (AMD Vega 7/8, Intel HD 500/UHD 770, Qualcomm
//! Adreno 640), Windows DX12/Vulkan, macOS Metal, and `wasm32` Browser WebGPU using strictly
//! portable `f32` compute + `Q8_0` packed `u32` storage buffers within a single command-encoder
//! submission per forward pass.

pub mod pipelines;
pub mod probe;
pub mod quant;

pub use probe::{WgpuAdapterInfo, probe_wgpu_adapters};
pub use quant::{EMB_SHARD_ROWS, GpuBlockQ8};

use bytemuck::{Pod, Zeroable};
use laya_core::{
    AttentionLayerType, CheckpointConfig, ForwardBatch, ForwardOutput, LayaBackend, LayaError,
    LayaModelWeights, LinearWeight, LoraAdapter, LoraLinearDelta, QuantFormat, Result,
};
use pipelines::WgpuPipelines;
#[cfg(not(target_arch = "wasm32"))]
use probe::{device_type_rank, format_backend, format_device_type};
use quant::{linear_to_gpu_q8, pack_q8_blocks, quantize_embedding_shard_q8};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

/// Most storage buffers any laya-wgpu bind group layout uses in one compute stage
/// (`bgl_emb_ln` and `bgl_add_ln` in `pipelines.rs`). Adapters below this cannot run the kernels.
pub const REQUIRED_STORAGE_BUFFERS_PER_STAGE: u32 = 7;

// ---------------------------------------------------------------------------------------------
// 16-byte-aligned WGSL Uniform Parameter Structs
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbLnParams {
    m_rows: u32,
    dim: u32,
    vocab_size: u32,
    shard_rows: u32,
    blocks_per_row: u32,
    has_ln_bias: u32,
    eps: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q8MatmulParams {
    m_rows: u32,
    n_cols: u32,
    k_cols: u32,
    blocks_per_row: u32,
    has_bias: u32,
    act_mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct F32MatmulParams {
    m_rows: u32,
    n_cols: u32,
    k_cols: u32,
    has_bias: u32,
    act_mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LoraParams {
    m_rows: u32,
    n_cols: u32,
    k_cols: u32,
    rank: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    m_rows: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    half_dim: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SdpaParams {
    batch_size: u32,
    q_len: u32,
    kv_len: u32,
    num_heads: u32,
    head_dim: u32,
    window: u32,
    scale: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddLnParams {
    m_rows: u32,
    seq_len: u32,
    dim: u32,
    has_residual: u32,
    has_res_bias: u32,
    do_ln: u32,
    has_ln_bias: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GegluParams {
    m_rows: u32,
    f_dim: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherParams {
    batch_size: u32,
    seq_len: u32,
    sel_len: u32,
    dim: u32,
    has_y: u32,
    pos_offset: u32,
    pos_stride: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostHeadParams {
    batch_size: u32,
    num_markers: u32,
    sel_stride: u32,
    dim: u32,
    act_h_dim: u32,
    n_act: u32,
    eps: f32,
    _pad0: u32,
}

// ---------------------------------------------------------------------------------------------
// GPU Weight Structures
// ---------------------------------------------------------------------------------------------

enum GpuLinearBuf {
    Q8 {
        buf: wgpu::Buffer,
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        bytes: u64,
    },
    F32 {
        buf: wgpu::Buffer,
        rows: usize,
        cols: usize,
        bytes: u64,
    },
}

impl GpuLinearBuf {
    fn buf(&self) -> &wgpu::Buffer {
        match self {
            Self::Q8 { buf, .. } | Self::F32 { buf, .. } => buf,
        }
    }

    fn rows(&self) -> usize {
        match self {
            Self::Q8 { rows, .. } | Self::F32 { rows, .. } => *rows,
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::Q8 { cols, .. } | Self::F32 { cols, .. } => *cols,
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            Self::Q8 { bytes, .. } | Self::F32 { bytes, .. } => *bytes,
        }
    }
}

struct GpuEncoderLayer {
    attention_type: AttentionLayerType,
    sliding_window: u32,
    attn_norm_w: Option<wgpu::Buffer>,
    wqkv: GpuLinearBuf,
    wo: GpuLinearBuf,
    mlp_norm_w: wgpu::Buffer,
    wi: GpuLinearBuf,
    wo2: GpuLinearBuf,
}

struct GpuHeadLayer {
    norm1_w: wgpu::Buffer,
    norm1_b: wgpu::Buffer,
    in_proj_w: GpuLinearBuf,
    in_proj_b: wgpu::Buffer,
    q_w: Option<GpuLinearBuf>,
    q_b: Option<wgpu::Buffer>,
    kv_w: Option<GpuLinearBuf>,
    kv_b: Option<wgpu::Buffer>,
    out_proj_w: GpuLinearBuf,
    out_proj_b: wgpu::Buffer,
    norm2_w: wgpu::Buffer,
    norm2_b: wgpu::Buffer,
    linear1_w: GpuLinearBuf,
    linear1_b: wgpu::Buffer,
    linear2_w: GpuLinearBuf,
    linear2_b: wgpu::Buffer,
}

struct GpuLoraLinear {
    rank: u32,
    in_features: u32,
    out_features: u32,
    scale: f32,
    a_buf: wgpu::Buffer,
    b_buf: wgpu::Buffer,
}

#[derive(Default)]
struct GpuLoraLayer {
    wqkv: Option<GpuLoraLinear>,
    wo: Option<GpuLoraLinear>,
    wi: Option<GpuLoraLinear>,
    wo2: Option<GpuLoraLinear>,
}

struct GpuLoraAdapter {
    max_rank: usize,
    layers: Vec<GpuLoraLayer>,
}

struct UniformPacker {
    align: usize,
    bytes: Vec<u8>,
}

impl UniformPacker {
    fn new(align: usize) -> Self {
        Self {
            align: align.max(256),
            bytes: Vec::with_capacity(65_536),
        }
    }

    fn clear(&mut self) {
        self.bytes.clear();
    }

    fn push<T: Pod>(&mut self, val: &T) -> u32 {
        let offset = self.bytes.len();
        let raw = bytemuck::bytes_of(val);
        self.bytes.extend_from_slice(raw);
        let rem = self.bytes.len() % self.align;
        if rem != 0 {
            self.bytes.resize(self.bytes.len() + (self.align - rem), 0);
        }
        offset as u32
    }
}

struct ScratchBuffers {
    cap_m: usize,
    cap_b: usize,
    cap_s: usize,
    cap_k: usize,
    cap_lora_r: usize,
    cap_uniform_bytes: usize,

    uniform_buf: wgpu::Buffer,
    ids_buf: wgpu::Buffer,
    lens_buf: wgpu::Buffer,
    qtype_buf: wgpu::Buffer,
    sel_pos_buf: wgpu::Buffer,
    mmask_buf: wgpu::Buffer,

    x_buf: wgpu::Buffer,
    y_buf: wgpu::Buffer,
    proj_buf: wgpu::Buffer,
    qkv_buf: wgpu::Buffer,
    attn_out_buf: wgpu::Buffer,
    wi_out_buf: wgpu::Buffer,
    g_buf: wgpu::Buffer,
    head_f1_buf: wgpu::Buffer,

    x_sel_buf: wgpu::Buffer,
    y_sel_buf: wgpu::Buffer,
    q_sel_buf: wgpu::Buffer,
    attn_sel_buf: wgpu::Buffer,
    proj_sel_buf: wgpu::Buffer,
    f1_sel_buf: wgpu::Buffer,

    mk_norm_buf: wgpu::Buffer,
    sc_h_buf: wgpu::Buffer,
    logits_buf: wgpu::Buffer,
    act_in_buf: wgpu::Buffer,
    act_h_buf: wgpu::Buffer,
    comb_out_buf: wgpu::Buffer,
    staging_out_buf: wgpu::Buffer,
    lora_tmp_buf: wgpu::Buffer,
}

struct WgpuRuntimeState {
    packer: UniformPacker,
    scratch: Option<ScratchBuffers>,
    lora_cache: HashMap<(String, u64), Arc<GpuLoraAdapter>>,
}

pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: WgpuPipelines,
    adapter_label: String,
    quant_mode: QuantFormat,
    max_seq_len: usize,
    resident_bytes: u64,

    vocab_size: usize,
    emb_blocks_per_row: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    head_num_heads: usize,
    head_dim_head: usize,
    intermediate_size: usize,
    norm_eps: f32,
    scorer_eps: f32,
    act_h_dim: usize,
    n_act: usize,

    emb_shards: [wgpu::Buffer; 3],
    emb_ln_w: wgpu::Buffer,
    full_cos: wgpu::Buffer,
    full_sin: wgpu::Buffer,
    sliding_cos: wgpu::Buffer,
    sliding_sin: wgpu::Buffer,

    encoder_layers: Vec<GpuEncoderLayer>,
    final_norm_w: wgpu::Buffer,
    type_emb_w: wgpu::Buffer,
    head_layers: Vec<GpuHeadLayer>,

    scorer_ln_w: wgpu::Buffer,
    scorer_ln_b: wgpu::Buffer,
    scorer_w1: GpuLinearBuf,
    scorer_b1: wgpu::Buffer,
    scorer_w2: wgpu::Buffer,
    scorer_b2: wgpu::Buffer,

    act_w1: GpuLinearBuf,
    act_b1: wgpu::Buffer,
    act_w2: wgpu::Buffer,
    act_b2: wgpu::Buffer,

    dummy_ro: wgpu::Buffer,
    dummy_rw_a: wgpu::Buffer,
    dummy_rw_b: wgpu::Buffer,

    state: Mutex<WgpuRuntimeState>,
}

fn create_storage_ro<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> (wgpu::Buffer, u64) {
    let bytes: &[u8] = if data.is_empty() {
        &[0u8; 16]
    } else {
        bytemuck::cast_slice(data)
    };
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    (buf, bytes.len() as u64)
}

fn upload_linear(
    device: &wgpu::Device,
    label: &str,
    lw: &LinearWeight,
    use_q8: bool,
) -> Result<GpuLinearBuf> {
    let (rows, cols) = lw.shape();
    if use_q8 {
        let (blocks, bpr) = linear_to_gpu_q8(lw)?;
        let (buf, bytes) = create_storage_ro(device, label, &blocks);
        Ok(GpuLinearBuf::Q8 {
            buf,
            rows,
            cols,
            blocks_per_row: bpr,
            bytes,
        })
    } else {
        let vals = lw.to_f32()?;
        let (buf, bytes) = create_storage_ro(device, label, &vals);
        Ok(GpuLinearBuf::F32 {
            buf,
            rows,
            cols,
            bytes,
        })
    }
}

fn upload_linear_slice(
    device: &wgpu::Device,
    label: &str,
    lw: &LinearWeight,
    row_start: usize,
    row_count: usize,
    use_q8: bool,
) -> Result<GpuLinearBuf> {
    let (_, cols) = lw.shape();
    if use_q8 {
        let q = lw.to_q8_0()?;
        let bpr = q.blocks_per_row;
        let sub_q = laya_core::QuantQ8_0 {
            rows: row_count,
            cols,
            cols_padded: q.cols_padded,
            blocks_per_row: bpr,
            qs: q.qs[row_start * q.cols_padded..(row_start + row_count) * q.cols_padded].to_vec(),
            scales: q.scales[row_start * bpr..(row_start + row_count) * bpr].to_vec(),
        };
        let blocks = pack_q8_blocks(&sub_q);
        let (buf, bytes) = create_storage_ro(device, label, &blocks);
        Ok(GpuLinearBuf::Q8 {
            buf,
            rows: row_count,
            cols,
            blocks_per_row: bpr,
            bytes,
        })
    } else {
        let full = lw.to_f32()?;
        let slice = &full[row_start * cols..(row_start + row_count) * cols];
        let (buf, bytes) = create_storage_ro(device, label, slice);
        Ok(GpuLinearBuf::F32 {
            buf,
            rows: row_count,
            cols,
            bytes,
        })
    }
}

impl WgpuBackend {
    /// Load checkpoint weights onto the preferred hardware GPU via `wgpu` (Vulkan / Metal / DX12).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(
        cfg: &CheckpointConfig,
        weights: &LayaModelWeights,
        quant: QuantFormat,
    ) -> Result<Self> {
        let filter = std::env::var("LAYA_WGPU_ADAPTER")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let allow_sw = std::env::var("LAYA_WGPU_ALLOW_SOFTWARE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        pollster::block_on(Self::load_internal(
            cfg,
            weights,
            quant,
            filter.as_deref(),
            allow_sw,
        ))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_with_options(
        cfg: &CheckpointConfig,
        weights: &LayaModelWeights,
        quant: QuantFormat,
        adapter_filter: Option<&str>,
        allow_software: bool,
    ) -> Result<Self> {
        pollster::block_on(Self::load_internal(
            cfg,
            weights,
            quant,
            adapter_filter,
            allow_software,
        ))
    }

    /// Async constructor usable on both `wasm32` Browser WebGPU and native async runtimes.
    pub async fn load_async(
        cfg: &CheckpointConfig,
        weights: &LayaModelWeights,
        quant: QuantFormat,
    ) -> Result<Self> {
        Self::load_internal(cfg, weights, quant, None, false).await
    }

    async fn select_adapter(
        adapter_filter: Option<&str>,
        allow_software: bool,
    ) -> Result<(wgpu::Adapter, String)> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let mut adapters = instance.enumerate_adapters(backends);
            adapters.sort_by_key(|a| device_type_rank(a.get_info().device_type));
            if adapters.is_empty() {
                return Err(LayaError::Backend(
                    "no Vulkan/Metal/DX12 wgpu adapters detected on host".into(),
                ));
            }

            let chosen = if let Some(flt) = adapter_filter {
                let flt_trim = flt.trim();
                if let Ok(idx) = flt_trim.parse::<usize>() {
                    adapters.into_iter().nth(idx).ok_or_else(|| {
                        LayaError::Backend(format!("wgpu adapter index {idx} out of range"))
                    })?
                } else {
                    let needle = flt_trim.to_ascii_lowercase();
                    adapters
                        .into_iter()
                        .find(|a| a.get_info().name.to_ascii_lowercase().contains(&needle))
                        .ok_or_else(|| {
                            LayaError::Backend(format!(
                                "no wgpu adapter matching '{flt_trim}' found"
                            ))
                        })?
                }
            } else {
                adapters
                    .into_iter()
                    .find(|a| {
                        let info = a.get_info();
                        let lower = info.name.to_ascii_lowercase();
                        let is_sw = info.device_type == wgpu::DeviceType::Cpu
                            || lower.contains("llvmpipe")
                            || lower.contains("lavapipe")
                            || lower.contains("swiftshader");
                        allow_software || !is_sw
                    })
                    .ok_or_else(|| {
                        LayaError::Backend(
                            "only software Vulkan rasterizer (llvmpipe) found; set LAYA_WGPU_ALLOW_SOFTWARE=1 to allow".into(),
                        )
                    })?
            };

            let info = chosen.get_info();
            let label = format!(
                "{} ({}, {})",
                info.name,
                format_backend(info.backend),
                format_device_type(info.device_type)
            );
            Ok((chosen, label))
        }

        #[cfg(target_arch = "wasm32")]
        {
            let _ = (adapter_filter, allow_software);
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU,
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .ok_or_else(|| {
                    LayaError::Backend("Browser WebGPU adapter not available".into())
                })?;
            let info = adapter.get_info();
            let name = if info.name.is_empty() {
                "Browser WebGPU".to_string()
            } else {
                format!("{} (BrowserWebGpu)", info.name)
            };
            Ok((adapter, name))
        }
    }

    async fn load_internal(
        cfg: &CheckpointConfig,
        weights: &LayaModelWeights,
        quant: QuantFormat,
        adapter_filter: Option<&str>,
        allow_software: bool,
    ) -> Result<Self> {
        let enc = &cfg.encoder;
        if !matches!(enc.head_dim, 32 | 64 | 128) {
            return Err(LayaError::Config(format!(
                "laya-wgpu requires encoder head_dim in (32, 64, 128), got {}",
                enc.head_dim
            )));
        }
        let head_dim_head = enc.decision_head_dim();
        if !matches!(head_dim_head, 32 | 64 | 128) {
            return Err(LayaError::Config(format!(
                "laya-wgpu requires decision head_dim in (32, 64, 128), got {head_dim_head}"
            )));
        }

        let effective_quant = match quant {
            QuantFormat::Fp32 => QuantFormat::Fp32,
            _ => QuantFormat::Q8_0,
        };
        let use_q8 = effective_quant == QuantFormat::Q8_0;

        let (adapter, adapter_label) = Self::select_adapter(adapter_filter, allow_software).await?;
        // Request exactly what the adapter supports. `Limits::default()` asks for values some
        // older or downlevel adapters cannot give (e.g. 4 storage textures per shader stage where
        // a Kepler-class GPU on DX12 reports 2), which fails `request_device` even though these
        // kernels use storage buffers only. Anything the kernels genuinely need beyond the
        // adapter's limits still fails, at pipeline creation instead.
        let req_limits = adapter.limits();
        if req_limits.max_storage_buffers_per_shader_stage < REQUIRED_STORAGE_BUFFERS_PER_STAGE {
            return Err(LayaError::Backend(format!(
                "wgpu adapter '{adapter_label}' is unsupported: it allows {} storage buffers per \
                 shader stage, laya-wgpu kernels bind up to {REQUIRED_STORAGE_BUFFERS_PER_STAGE}",
                req_limits.max_storage_buffers_per_shader_stage
            )));
        }

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("laya-wgpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: req_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| LayaError::Backend(format!("wgpu request_device failed: {e}")))?;

        let uniform_align = device.limits().min_uniform_buffer_offset_alignment as usize;
        let pipelines = WgpuPipelines::new(&device);
        let mut total_bytes: u64 = 0;

        // 1. Streamingly quantize & upload sharded embeddings (<= 3 shards, <= 108 MiB/shard)
        let vocab_size = weights.embeddings.vocab_size;
        if vocab_size > EMB_SHARD_ROWS * 3 {
            return Err(LayaError::Weights(format!(
                "vocab_size {vocab_size} exceeds 3-shard WebGPU cap ({})",
                EMB_SHARD_ROWS * 3
            )));
        }
        let mut emb_blocks_per_row = enc.hidden_size.div_ceil(32);
        let mut shard_bufs = Vec::with_capacity(3);
        for s in 0..3 {
            let start = s * EMB_SHARD_ROWS;
            let end = (start + EMB_SHARD_ROWS).min(vocab_size);
            let (blocks, bpr) = quantize_embedding_shard_q8(&weights.embeddings, start, end)?;
            emb_blocks_per_row = bpr;
            let (buf, b_sz) = create_storage_ro(&device, &format!("emb_shard_{s}"), &blocks);
            if end > start {
                total_bytes += b_sz;
            }
            shard_bufs.push(buf);
        }
        let emb_shards: [wgpu::Buffer; 3] = shard_bufs.try_into().unwrap();

        let (emb_ln_w, sz) = create_storage_ro(&device, "emb_ln_w", &weights.emb_norm_w);
        total_bytes += sz;

        // 2. Precompute RoPE tables up to max_seq_len
        let max_seq_len = cfg
            .agent
            .max_len
            .max(1024)
            .min(enc.max_position_embeddings.min(8192));
        let rope = enc.precompute_rope_tables(max_seq_len, false);
        let (full_cos, sz) = create_storage_ro(&device, "full_cos", &rope.full_cos);
        total_bytes += sz;
        let (full_sin, sz) = create_storage_ro(&device, "full_sin", &rope.full_sin);
        total_bytes += sz;
        let (sliding_cos, sz) = create_storage_ro(&device, "sliding_cos", &rope.sliding_cos);
        total_bytes += sz;
        let (sliding_sin, sz) = create_storage_ro(&device, "sliding_sin", &rope.sliding_sin);
        total_bytes += sz;

        // 3. Upload Encoder layers
        let mut encoder_layers = Vec::with_capacity(weights.encoder_layers.len());
        for (i, ly) in weights.encoder_layers.iter().enumerate() {
            let attn_norm_w = ly.attn_norm_w.as_ref().map(|w| {
                let (b, s) = create_storage_ro(&device, &format!("enc_{i}_attn_ln"), w);
                total_bytes += s;
                b
            });
            let wqkv = upload_linear(&device, &format!("enc_{i}_wqkv"), &ly.wqkv, use_q8)?;
            total_bytes += wqkv.bytes();
            let wo = upload_linear(&device, &format!("enc_{i}_wo"), &ly.wo, use_q8)?;
            total_bytes += wo.bytes();
            let (mlp_norm_w, s) =
                create_storage_ro(&device, &format!("enc_{i}_mlp_ln"), &ly.mlp_norm_w);
            total_bytes += s;
            let wi = upload_linear(&device, &format!("enc_{i}_wi"), &ly.wi, use_q8)?;
            total_bytes += wi.bytes();
            let wo2 = upload_linear(&device, &format!("enc_{i}_wo2"), &ly.wo2, use_q8)?;
            total_bytes += wo2.bytes();

            encoder_layers.push(GpuEncoderLayer {
                attention_type: ly.attention_type,
                sliding_window: ly.sliding_window as u32,
                attn_norm_w,
                wqkv,
                wo,
                mlp_norm_w,
                wi,
                wo2,
            });
        }

        let (final_norm_w, sz) = create_storage_ro(&device, "final_norm_w", &weights.final_norm_w);
        total_bytes += sz;
        let (type_emb_w, sz) = create_storage_ro(&device, "type_emb_w", &weights.type_emb_w);
        total_bytes += sz;

        // 4. Upload Decision Head layers (with pre-sliced Q and KV on the final layer for selective head!)
        let d = enc.hidden_size;
        let n_head = weights.head_layers.len();
        let mut head_layers = Vec::with_capacity(n_head);
        for (j, hl) in weights.head_layers.iter().enumerate() {
            let (norm1_w, s1) = create_storage_ro(&device, &format!("hd_{j}_n1w"), &hl.norm1_w);
            let (norm1_b, s2) = create_storage_ro(&device, &format!("hd_{j}_n1b"), &hl.norm1_b);
            let in_proj_w = upload_linear(&device, &format!("hd_{j}_in_w"), &hl.in_proj_w, use_q8)?;
            let (in_proj_b, s3) = create_storage_ro(&device, &format!("hd_{j}_in_b"), &hl.in_proj_b);
            let out_proj_w =
                upload_linear(&device, &format!("hd_{j}_out_w"), &hl.out_proj_w, use_q8)?;
            let (out_proj_b, s4) =
                create_storage_ro(&device, &format!("hd_{j}_out_b"), &hl.out_proj_b);
            let (norm2_w, s5) = create_storage_ro(&device, &format!("hd_{j}_n2w"), &hl.norm2_w);
            let (norm2_b, s6) = create_storage_ro(&device, &format!("hd_{j}_n2b"), &hl.norm2_b);
            let linear1_w = upload_linear(&device, &format!("hd_{j}_l1w"), &hl.linear1_w, use_q8)?;
            let (linear1_b, s7) = create_storage_ro(&device, &format!("hd_{j}_l1b"), &hl.linear1_b);
            let linear2_w = upload_linear(&device, &format!("hd_{j}_l2w"), &hl.linear2_w, use_q8)?;
            let (linear2_b, s8) = create_storage_ro(&device, &format!("hd_{j}_l2b"), &hl.linear2_b);
            total_bytes += s1
                + s2
                + in_proj_w.bytes()
                + s3
                + out_proj_w.bytes()
                + s4
                + s5
                + s6
                + linear1_w.bytes()
                + s7
                + linear2_w.bytes()
                + s8;

            let (q_w, q_b, kv_w, kv_b) = if j + 1 == n_head {
                let qw = upload_linear_slice(
                    &device,
                    &format!("hd_{j}_q_w"),
                    &hl.in_proj_w,
                    0,
                    d,
                    use_q8,
                )?;
                let (qb, sq) = create_storage_ro(&device, &format!("hd_{j}_q_b"), &hl.in_proj_b[0..d]);
                let kvw = upload_linear_slice(
                    &device,
                    &format!("hd_{j}_kv_w"),
                    &hl.in_proj_w,
                    d,
                    2 * d,
                    use_q8,
                )?;
                let (kvb, skv) =
                    create_storage_ro(&device, &format!("hd_{j}_kv_b"), &hl.in_proj_b[d..3 * d]);
                total_bytes += qw.bytes() + sq + kvw.bytes() + skv;
                (Some(qw), Some(qb), Some(kvw), Some(kvb))
            } else {
                (None, None, None, None)
            };

            head_layers.push(GpuHeadLayer {
                norm1_w,
                norm1_b,
                in_proj_w,
                in_proj_b,
                q_w,
                q_b,
                kv_w,
                kv_b,
                out_proj_w,
                out_proj_b,
                norm2_w,
                norm2_b,
                linear1_w,
                linear1_b,
                linear2_w,
                linear2_b,
            });
        }

        // 5. Upload Scorer & ActHead in exact FP32 (tiny ~5 MB, preserves 100% calibration accuracy!)
        let (scorer_ln_w, s1) = create_storage_ro(&device, "scorer_ln_w", &weights.scorer.ln_w);
        let (scorer_ln_b, s2) = create_storage_ro(&device, "scorer_ln_b", &weights.scorer.ln_b);
        let scorer_w1 = upload_linear(&device, "scorer_w1", &weights.scorer.w1, false)?;
        let (scorer_b1, s3) = create_storage_ro(&device, "scorer_b1", &weights.scorer.b1);
        let (scorer_w2, s4) = create_storage_ro(&device, "scorer_w2", &weights.scorer.w2);
        let (scorer_b2, s5) = create_storage_ro(&device, "scorer_b2", &[weights.scorer.b2]);
        total_bytes += s1 + s2 + scorer_w1.bytes() + s3 + s4 + s5;

        let act_w1 = upload_linear(&device, "act_w1", &weights.act_head.w1, false)?;
        let (act_b1, s6) = create_storage_ro(&device, "act_b1", &weights.act_head.b1);
        let (act_w2, s7) = create_storage_ro(&device, "act_w2", &weights.act_head.w2);
        let (act_b2, s8) = create_storage_ro(&device, "act_b2", &weights.act_head.b2);
        total_bytes += act_w1.bytes() + s6 + s7 + s8;

        let (dummy_ro, _) = create_storage_ro(&device, "dummy_ro", &[0.0f32; 8]);
        let dummy_rw_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dummy_rw_a"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_rw_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dummy_rw_b"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            pipelines,
            adapter_label,
            quant_mode: effective_quant,
            max_seq_len,
            resident_bytes: total_bytes,
            vocab_size,
            emb_blocks_per_row,
            hidden_size: d,
            num_heads: enc.num_attention_heads,
            head_dim: enc.head_dim,
            head_num_heads: enc.decision_head_num_heads(),
            head_dim_head,
            intermediate_size: enc.intermediate_size,
            norm_eps: enc.norm_eps,
            scorer_eps: weights.scorer.ln_eps,
            act_h_dim: weights.act_head.hidden_dim,
            n_act: weights.act_head.num_actions,
            emb_shards,
            emb_ln_w,
            full_cos,
            full_sin,
            sliding_cos,
            sliding_sin,
            encoder_layers,
            final_norm_w,
            type_emb_w,
            head_layers,
            scorer_ln_w,
            scorer_ln_b,
            scorer_w1,
            scorer_b1,
            scorer_w2,
            scorer_b2,
            act_w1,
            act_b1,
            act_w2,
            act_b2,
            dummy_ro,
            dummy_rw_a,
            dummy_rw_b,
            state: Mutex::new(WgpuRuntimeState {
                packer: UniformPacker::new(uniform_align),
                scratch: None,
                lora_cache: HashMap::new(),
            }),
        })
    }

    fn ensure_lora_uploaded(
        &self,
        cache: &mut HashMap<(String, u64), Arc<GpuLoraAdapter>>,
        adapter: &LoraAdapter,
    ) -> Arc<GpuLoraAdapter> {
        let key = (adapter.name.clone(), adapter.version);
        if let Some(existing) = cache.get(&key) {
            return Arc::clone(existing);
        }
        if cache.len() >= 16 {
            cache.clear();
        }
        let upload_delta = |lbl: &str, d: &LoraLinearDelta| -> GpuLoraLinear {
            let (a_buf, _) = create_storage_ro(&self.device, &format!("{lbl}_a"), &d.lora_a);
            let (b_buf, _) = create_storage_ro(&self.device, &format!("{lbl}_b"), &d.lora_b);
            GpuLoraLinear {
                rank: d.rank as u32,
                in_features: d.in_features as u32,
                out_features: d.out_features as u32,
                scale: d.scale,
                a_buf,
                b_buf,
            }
        };
        let mut max_rank = adapter.rank.max(1);
        let mut layers = Vec::with_capacity(adapter.layers.len());
        for (i, ly) in adapter.layers.iter().enumerate() {
            for opt in [&ly.wqkv, &ly.wo, &ly.wi, &ly.wo2].into_iter().flatten() {
                max_rank = max_rank.max(opt.rank);
            }
            layers.push(GpuLoraLayer {
                wqkv: ly
                    .wqkv
                    .as_ref()
                    .map(|d| upload_delta(&format!("lora_{}_{i}_wqkv", adapter.name), d)),
                wo: ly
                    .wo
                    .as_ref()
                    .map(|d| upload_delta(&format!("lora_{}_{i}_wo", adapter.name), d)),
                wi: ly
                    .wi
                    .as_ref()
                    .map(|d| upload_delta(&format!("lora_{}_{i}_wi", adapter.name), d)),
                wo2: ly
                    .wo2
                    .as_ref()
                    .map(|d| upload_delta(&format!("lora_{}_{i}_wo2", adapter.name), d)),
            });
        }
        let gpu_ad = Arc::new(GpuLoraAdapter { max_rank, layers });
        cache.insert(key, Arc::clone(&gpu_ad));
        gpu_ad
    }

    fn ensure_scratch<'s>(
        &self,
        slot: &'s mut Option<ScratchBuffers>,
        m_req: usize,
        b_req: usize,
        s_req: usize,
        k_req: usize,
        lora_r_req: usize,
        uniform_bytes_req: usize,
    ) -> &'s ScratchBuffers {
        let needs_alloc = match slot {
            None => true,
            Some(sc) => {
                m_req > sc.cap_m
                    || b_req > sc.cap_b
                    || s_req > sc.cap_s
                    || k_req > sc.cap_k
                    || lora_r_req > sc.cap_lora_r
                    || uniform_bytes_req > sc.cap_uniform_bytes
            }
        };
        if needs_alloc {
            let prev = slot.as_ref();
            let cap_m = m_req
                .max(prev.map_or(256, |p| p.cap_m))
                .next_power_of_two();
            let cap_b = b_req.max(prev.map_or(8, |p| p.cap_b)).next_power_of_two();
            let cap_s = s_req.max(prev.map_or(16, |p| p.cap_s)).next_power_of_two();
            let cap_k = k_req.max(prev.map_or(16, |p| p.cap_k)).next_power_of_two();
            let cap_lora_r = lora_r_req
                .max(prev.map_or(16, |p| p.cap_lora_r))
                .next_power_of_two();
            let cap_uniform_bytes = uniform_bytes_req
                .max(prev.map_or(131_072, |p| p.cap_uniform_bytes))
                .next_power_of_two();

            let d = self.hidden_size;
            let f = self.intermediate_size;
            let ms = cap_b * cap_s;
            let bk = cap_b * cap_k;
            let comb_elems = cap_b * (cap_k + self.n_act);

            let mk_rw = |lbl: &str, elems_4b: usize| -> wgpu::Buffer {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(lbl),
                    size: (elems_4b.max(4) * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            };

            let mk_in = |lbl: &str, elems_4b: usize| -> wgpu::Buffer {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(lbl),
                    size: (elems_4b.max(4) * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };

            let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("uniform_arena"),
                size: cap_uniform_bytes as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let staging_out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging_out"),
                size: (comb_elems.max(4) * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            *slot = Some(ScratchBuffers {
                cap_m,
                cap_b,
                cap_s,
                cap_k,
                cap_lora_r,
                cap_uniform_bytes,
                uniform_buf,
                ids_buf: mk_in("ids_buf", cap_m),
                lens_buf: mk_in("lens_buf", cap_b),
                qtype_buf: mk_in("qtype_buf", cap_b),
                sel_pos_buf: mk_in("sel_pos_buf", ms),
                mmask_buf: mk_in("mmask_buf", bk),
                x_buf: mk_rw("x_buf", cap_m * d),
                y_buf: mk_rw("y_buf", cap_m * d),
                proj_buf: mk_rw("proj_buf", cap_m * d),
                qkv_buf: mk_rw("qkv_buf", cap_m * 3 * d),
                attn_out_buf: mk_rw("attn_out_buf", cap_m * d),
                wi_out_buf: mk_rw("wi_out_buf", cap_m * 2 * f),
                g_buf: mk_rw("g_buf", cap_m * f),
                head_f1_buf: mk_rw("head_f1_buf", cap_m * 4 * d),
                x_sel_buf: mk_rw("x_sel_buf", ms * d),
                y_sel_buf: mk_rw("y_sel_buf", ms * d),
                q_sel_buf: mk_rw("q_sel_buf", ms * d),
                attn_sel_buf: mk_rw("attn_sel_buf", ms * d),
                proj_sel_buf: mk_rw("proj_sel_buf", ms * d),
                f1_sel_buf: mk_rw("f1_sel_buf", ms * 4 * d),
                mk_norm_buf: mk_rw("mk_norm_buf", bk * d),
                sc_h_buf: mk_rw("sc_h_buf", bk * d),
                logits_buf: mk_rw("logits_buf", bk),
                act_in_buf: mk_rw("act_in_buf", cap_b * (d + 4)),
                act_h_buf: mk_rw("act_h_buf", cap_b * self.act_h_dim),
                comb_out_buf: mk_rw("comb_out_buf", comb_elems),
                staging_out_buf,
                lora_tmp_buf: mk_rw("lora_tmp_buf", cap_m * cap_lora_r),
            });
        }
        slot.as_ref().unwrap()
    }

    fn uniform_binding<'a>(&self, uniform_buf: &'a wgpu::Buffer) -> wgpu::BindingResource<'a> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uniform_buf,
            offset: 0,
            size: std::num::NonZeroU64::new(64),
        })
    }

    /// Encode and submit the entire forward pass in a SINGLE `CommandEncoder` + `queue.submit`,
    /// returning `(staging_bytes, B, K, has_zero_markers)`.
    fn submit_forward_commands(&self, batch: &ForwardBatch<'_>) -> Result<(usize, usize, usize)> {
        let b_sz = batch.batch_size;
        let seq_len = batch.seq_len;
        let k_orig = batch.num_markers;
        if seq_len > self.max_seq_len {
            return Err(LayaError::Backend(format!(
                "laya-wgpu built for max_len={}, got seq_len={seq_len}",
                self.max_seq_len
            )));
        }
        let k_eff = k_orig.max(1);
        let s_len = 1 + k_eff;
        let m_rows = b_sz * seq_len;
        let d = self.hidden_size;
        let f = self.intermediate_size;
        let use_selective = !self.head_layers.is_empty() && s_len < seq_len;

        // Pack sel_pos [B, 1 + K_eff] and mmask [B, K_eff]
        let mut sel_pos = vec![0i32; b_sz * s_len];
        let mut mmask_i32 = vec![0i32; b_sz * k_eff];
        for b in 0..b_sz {
            sel_pos[b * s_len] = 0; // [CLS]
            for k in 0..k_orig {
                let mp = batch.marker_pos[b * k_orig + k].max(0);
                sel_pos[b * s_len + 1 + k] = mp.min((seq_len.saturating_sub(1)) as i32);
                mmask_i32[b * k_eff + k] = i32::from(batch.marker_mask[b * k_orig + k] != 0);
            }
        }

        let mut rt = self
            .state
            .lock()
            .map_err(|_| LayaError::Backend("wgpu state mutex poisoned".into()))?;
        let WgpuRuntimeState {
            packer,
            scratch: scratch_slot,
            lora_cache,
        } = &mut *rt;

        let gpu_lora = batch
            .adapter
            .map(|ad| self.ensure_lora_uploaded(lora_cache, ad));
        let lora_r = gpu_lora.as_ref().map_or(1, |g| g.max_rank);

        // Estimate max uniform slots (~12 per layer + 24 head/post-head)
        let est_slots = self.encoder_layers.len() * 14 + self.head_layers.len() * 12 + 32;
        let est_uniform_bytes = est_slots * packer.align;
        let sc = self.ensure_scratch(
            scratch_slot,
            m_rows,
            b_sz,
            s_len,
            k_eff,
            lora_r,
            est_uniform_bytes,
        );

        // Upload host batch inputs (5 tiny metadata slices)
        self.queue
            .write_buffer(&sc.ids_buf, 0, bytemuck::cast_slice(batch.input_ids));
        self.queue
            .write_buffer(&sc.lens_buf, 0, bytemuck::cast_slice(batch.lens));
        self.queue
            .write_buffer(&sc.qtype_buf, 0, bytemuck::cast_slice(batch.qtype));
        self.queue
            .write_buffer(&sc.sel_pos_buf, 0, bytemuck::cast_slice(&sel_pos));
        self.queue
            .write_buffer(&sc.mmask_buf, 0, bytemuck::cast_slice(&mmask_i32));

        packer.clear();
        let ub = &sc.uniform_buf;
        let u_res = || self.uniform_binding(ub);

        let env_lps = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                std::env::var("LAYA_WGPU_LAYERS_PER_SUBMIT")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&n| n > 0)
            }
            #[cfg(target_arch = "wasm32")]
            {
                None::<usize>
            }
        };

        let (layers_per_submit, split_intra_layer): (usize, bool) = if let Some(n) = env_lps {
            (n, false)
        } else if cfg!(target_os = "android") {
            // Qualcomm Android KGSL enforces a hard 2,000 ms per-vkQueueSubmit watchdog timeout.
            // Keep every submitted IB well below ~350 ms on mobile GPUs (e.g. Adreno 640).
            if m_rows <= 96 {
                (3, false)
            } else if m_rows <= 256 {
                (1, false)
            } else {
                (1, true)
            }
        } else if m_rows <= 96 {
            (usize::MAX, false)
        } else if m_rows < 512 {
            (8, false)
        } else if m_rows < 1536 {
            (4, false)
        } else {
            (2, false)
        };

        let mut flushed_u: usize = 0;
        let flush_encoder = |encoder: &mut wgpu::CommandEncoder,
                             packer: &UniformPacker,
                             flushed_u: &mut usize|
         -> Result<()> {
            let cur_u = packer.bytes.len();
            if cur_u > sc.cap_uniform_bytes {
                return Err(LayaError::Backend(format!(
                    "uniform arena overflow: {} > {}",
                    cur_u, sc.cap_uniform_bytes
                )));
            }
            if cur_u > *flushed_u {
                self.queue.write_buffer(
                    &sc.uniform_buf,
                    *flushed_u as u64,
                    &packer.bytes[*flushed_u..cur_u],
                );
                *flushed_u = cur_u;
            }
            let next_enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("laya-wgpu-forward-chunk"),
                });
            let finished = std::mem::replace(encoder, next_enc).finish();
            self.queue.submit(Some(finished));
            #[cfg(target_os = "android")]
            {
                let _ = self.device.poll(wgpu::Maintain::Wait);
            }
            Ok(())
        };

        // Helper closures recording dispatches into a ComputePass + UniformPacker
        let dispatch_matmul = |cpass: &mut wgpu::ComputePass<'_>,
                               packer: &mut UniformPacker,
                               x_buf: &wgpu::Buffer,
                               w: &GpuLinearBuf,
                               bias: Option<&wgpu::Buffer>,
                               y_buf: &wgpu::Buffer,
                               m: usize,
                               act_mode: u32| {
            let n = w.rows();
            let k = w.cols();
            let b_buf = bias.unwrap_or(&self.dummy_ro);
            let has_bias = u32::from(bias.is_some());
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipelines.bgl_matmul,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_res(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w.buf().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: y_buf.as_entire_binding(),
                    },
                ],
            });
            match w {
                GpuLinearBuf::Q8 { blocks_per_row, .. } => {
                    let off = packer.push(&Q8MatmulParams {
                        m_rows: m as u32,
                        n_cols: n as u32,
                        k_cols: k as u32,
                        blocks_per_row: *blocks_per_row as u32,
                        has_bias,
                        act_mode,
                        _pad0: 0,
                        _pad1: 0,
                    });
                    if m <= 8 {
                        cpass.set_pipeline(&self.pipelines.q8_gemv);
                        cpass.set_bind_group(0, &bg, &[off]);
                        cpass.dispatch_workgroups(n.div_ceil(4) as u32, m as u32, 1);
                    } else {
                        cpass.set_pipeline(&self.pipelines.q8_matmul_tiled);
                        cpass.set_bind_group(0, &bg, &[off]);
                        cpass.dispatch_workgroups(
                            n.div_ceil(64) as u32,
                            m.div_ceil(32) as u32,
                            1,
                        );
                    }
                }
                GpuLinearBuf::F32 { .. } => {
                    let off = packer.push(&F32MatmulParams {
                        m_rows: m as u32,
                        n_cols: n as u32,
                        k_cols: k as u32,
                        has_bias,
                        act_mode,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    });
                    if m <= 8 {
                        cpass.set_pipeline(&self.pipelines.f32_gemv);
                        cpass.set_bind_group(0, &bg, &[off]);
                        cpass.dispatch_workgroups(n.div_ceil(4) as u32, m as u32, 1);
                    } else {
                        cpass.set_pipeline(&self.pipelines.f32_matmul_tiled);
                        cpass.set_bind_group(0, &bg, &[off]);
                        cpass.dispatch_workgroups(
                            n.div_ceil(32) as u32,
                            m.div_ceil(32) as u32,
                            1,
                        );
                    }
                }
            }
        };

        let dispatch_lora = |cpass: &mut wgpu::ComputePass<'_>,
                             packer: &mut UniformPacker,
                             x_buf: &wgpu::Buffer,
                             lora: &GpuLoraLinear,
                             y_inout_buf: &wgpu::Buffer,
                             m: usize| {
            if lora.rank == 0 || m == 0 {
                return;
            }
            let off = packer.push(&LoraParams {
                m_rows: m as u32,
                n_cols: lora.out_features,
                k_cols: lora.in_features,
                rank: lora.rank,
                scale: lora.scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipelines.bgl_lora,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_res(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: lora.a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lora.b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: sc.lora_tmp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: y_inout_buf.as_entire_binding(),
                    },
                ],
            });
            cpass.set_pipeline(&self.pipelines.lora_down);
            cpass.set_bind_group(0, &bg, &[off]);
            cpass.dispatch_workgroups(lora.rank, m as u32, 1);

            cpass.set_pipeline(&self.pipelines.lora_up_add);
            cpass.set_bind_group(0, &bg, &[off]);
            cpass.dispatch_workgroups(lora.out_features.div_ceil(64), m as u32, 1);
        };

        let dispatch_add_ln = |cpass: &mut wgpu::ComputePass<'_>,
                               packer: &mut UniformPacker,
                               x_inout: &wgpu::Buffer,
                               r_in: Option<&wgpu::Buffer>,
                               res_bias: Option<&wgpu::Buffer>,
                               ln_w: Option<&wgpu::Buffer>,
                               ln_b: Option<&wgpu::Buffer>,
                               y_out: Option<&wgpu::Buffer>,
                               m: usize,
                               eps: f32| {
            let off = packer.push(&AddLnParams {
                m_rows: m as u32,
                seq_len: seq_len as u32,
                dim: d as u32,
                has_residual: u32::from(r_in.is_some()),
                has_res_bias: u32::from(res_bias.is_some()),
                do_ln: u32::from(ln_w.is_some()),
                has_ln_bias: u32::from(ln_b.is_some()),
                eps,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipelines.bgl_add_ln,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_res(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_inout.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: r_in.unwrap_or(&self.dummy_ro).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: res_bias.unwrap_or(&self.dummy_ro).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: ln_w.unwrap_or(&self.dummy_ro).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: ln_b.unwrap_or(&self.dummy_ro).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: sc.qtype_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: y_out.unwrap_or(&self.dummy_rw_a).as_entire_binding(),
                    },
                ],
            });
            cpass.set_pipeline(&self.pipelines.add_ln);
            cpass.set_bind_group(0, &bg, &[off]);
            cpass.dispatch_workgroups(m as u32, 1, 1);
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("laya-wgpu-forward"),
            });

        // --- 1. Embedding + LayerNorm -> X, Y
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("laya-wgpu-emb"),
                timestamp_writes: None,
            });
            let off = packer.push(&EmbLnParams {
                m_rows: m_rows as u32,
                dim: d as u32,
                vocab_size: self.vocab_size as u32,
                shard_rows: EMB_SHARD_ROWS as u32,
                blocks_per_row: self.emb_blocks_per_row as u32,
                has_ln_bias: 0,
                eps: self.norm_eps,
                _pad0: 0,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipelines.bgl_emb_ln,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_res(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sc.ids_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.emb_shards[0].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.emb_shards[1].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.emb_shards[2].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.emb_ln_w.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: sc.x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: sc.y_buf.as_entire_binding(),
                    },
                ],
            });
            cpass.set_pipeline(&self.pipelines.emb_ln_q8);
            cpass.set_bind_group(0, &bg, &[off]);
            cpass.dispatch_workgroups(m_rows as u32, 1, 1);

            if let Some(first_ly) = self.encoder_layers.first()
                && let Some(ref w0) = first_ly.attn_norm_w
            {
                dispatch_add_ln(
                    &mut cpass,
                    packer,
                    &sc.x_buf,
                    None,
                    None,
                    Some(w0),
                    None,
                    Some(&sc.y_buf),
                    m_rows,
                    self.norm_eps,
                );
            }
        }

        // --- 2. Encoder Layers (with watchdog-safe chunked submission for mobile/large batches)
        let nl = self.encoder_layers.len();
        let enc_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        for (i, ly) in self.encoder_layers.iter().enumerate() {
            let lora_ly = gpu_lora.as_ref().and_then(|g| g.layers.get(i));

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("laya-wgpu-enc-attn"),
                    timestamp_writes: None,
                });
                dispatch_matmul(&mut cpass, packer, &sc.y_buf, &ly.wqkv, None, &sc.qkv_buf, m_rows, 0);
                if let Some(ll) = lora_ly.and_then(|l| l.wqkv.as_ref()) {
                    dispatch_lora(&mut cpass, packer, &sc.y_buf, ll, &sc.qkv_buf, m_rows);
                }

                // Rotate-half RoPE in place on QKV
                {
                    let half = self.head_dim / 2;
                    let (cos_b, sin_b) = match ly.attention_type {
                        AttentionLayerType::FullAttention => (&self.full_cos, &self.full_sin),
                        AttentionLayerType::SlidingAttention => {
                            (&self.sliding_cos, &self.sliding_sin)
                        }
                    };
                    let off = packer.push(&RopeParams {
                        m_rows: m_rows as u32,
                        seq_len: seq_len as u32,
                        num_heads: self.num_heads as u32,
                        head_dim: self.head_dim as u32,
                        half_dim: half as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    });
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.pipelines.bgl_rope,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_res(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: cos_b.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: sin_b.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: sc.qkv_buf.as_entire_binding(),
                            },
                        ],
                    });
                    cpass.set_pipeline(&self.pipelines.rope_qkv);
                    cpass.set_bind_group(0, &bg, &[off]);
                    let total_qk = 2 * self.num_heads * half;
                    cpass.dispatch_workgroups(total_qk.div_ceil(64) as u32, m_rows as u32, 1);
                }

                // Online-softmax SDPA (global or sliding-window W=64)
                {
                    let off = packer.push(&SdpaParams {
                        batch_size: b_sz as u32,
                        q_len: seq_len as u32,
                        kv_len: seq_len as u32,
                        num_heads: self.num_heads as u32,
                        head_dim: self.head_dim as u32,
                        window: ly.sliding_window,
                        scale: enc_scale,
                        _pad0: 0,
                    });
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.pipelines.bgl_sdpa,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_res(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: sc.qkv_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: self.dummy_ro.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: sc.lens_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: sc.attn_out_buf.as_entire_binding(),
                            },
                        ],
                    });
                    if self.head_dim == 64 {
                        cpass.set_pipeline(&self.pipelines.sdpa_packed_dh64);
                    } else {
                        cpass.set_pipeline(&self.pipelines.sdpa_packed);
                    }
                    cpass.set_bind_group(0, &bg, &[off]);
                    cpass.dispatch_workgroups(
                        seq_len.div_ceil(32) as u32,
                        (b_sz * self.num_heads) as u32,
                        1,
                    );
                }

                // Wo -> proj_buf + optional LoRA -> Residual Add + mlp_norm -> Y
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.attn_out_buf,
                    &ly.wo,
                    None,
                    &sc.proj_buf,
                    m_rows,
                    0,
                );
                if let Some(ll) = lora_ly.and_then(|l| l.wo.as_ref()) {
                    dispatch_lora(&mut cpass, packer, &sc.attn_out_buf, ll, &sc.proj_buf, m_rows);
                }
                dispatch_add_ln(
                    &mut cpass,
                    packer,
                    &sc.x_buf,
                    Some(&sc.proj_buf),
                    None,
                    Some(&ly.mlp_norm_w),
                    None,
                    Some(&sc.y_buf),
                    m_rows,
                    self.norm_eps,
                );
            }

            if split_intra_layer {
                flush_encoder(&mut encoder, packer, &mut flushed_u)?;
            }

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("laya-wgpu-enc-mlp"),
                    timestamp_writes: None,
                });
                // Wi -> wi_out_buf + optional LoRA -> exact erf-GeGLU -> g_buf
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.y_buf,
                    &ly.wi,
                    None,
                    &sc.wi_out_buf,
                    m_rows,
                    0,
                );
                if let Some(ll) = lora_ly.and_then(|l| l.wi.as_ref()) {
                    dispatch_lora(&mut cpass, packer, &sc.y_buf, ll, &sc.wi_out_buf, m_rows);
                }
                {
                    let off = packer.push(&GegluParams {
                        m_rows: m_rows as u32,
                        f_dim: f as u32,
                        _pad0: 0,
                        _pad1: 0,
                    });
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.pipelines.bgl_geglu,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_res(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: sc.wi_out_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: sc.g_buf.as_entire_binding(),
                            },
                        ],
                    });
                    cpass.set_pipeline(&self.pipelines.geglu);
                    cpass.set_bind_group(0, &bg, &[off]);
                    cpass.dispatch_workgroups(f.div_ceil(256) as u32, m_rows as u32, 1);
                }

                // Wo2 -> proj_buf + optional LoRA -> Residual Add + next_attn_norm / final_norm -> Y
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.g_buf,
                    &ly.wo2,
                    None,
                    &sc.proj_buf,
                    m_rows,
                    0,
                );
                if let Some(ll) = lora_ly.and_then(|l| l.wo2.as_ref()) {
                    dispatch_lora(&mut cpass, packer, &sc.g_buf, ll, &sc.proj_buf, m_rows);
                }
                let nxt_ln = if i + 1 < nl {
                    self.encoder_layers[i + 1]
                        .attn_norm_w
                        .as_ref()
                        .unwrap_or(&self.final_norm_w)
                } else {
                    &self.final_norm_w
                };
                dispatch_add_ln(
                    &mut cpass,
                    packer,
                    &sc.x_buf,
                    Some(&sc.proj_buf),
                    None,
                    Some(nxt_ln),
                    None,
                    Some(&sc.y_buf),
                    m_rows,
                    self.norm_eps,
                );
            }

            if layers_per_submit != usize::MAX && ((i + 1) % layers_per_submit == 0 || i + 1 == nl) {
                flush_encoder(&mut encoder, packer, &mut flushed_u)?;
            }
        }

        // --- 3 & 4 & 5. Decision Head + Selective Layer + Post-Head
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("laya-wgpu-head-post"),
                timestamp_writes: None,
            });
            let n_head = self.head_layers.len();
            let head_scale = 1.0f32 / (self.head_dim_head as f32).sqrt();
            if n_head == 0 {
                let off = packer.push(&AddLnParams {
                    m_rows: m_rows as u32,
                    seq_len: seq_len as u32,
                    dim: d as u32,
                    has_residual: 1,
                    has_res_bias: 1,
                    do_ln: 0,
                    has_ln_bias: 0,
                    eps: 1e-5,
                });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_add_ln,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_res(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sc.x_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sc.y_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.type_emb_w.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.dummy_ro.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.dummy_ro.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: sc.qtype_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.dummy_rw_a.as_entire_binding(),
                        },
                    ],
                });
                cpass.set_pipeline(&self.pipelines.type_emb_ln);
                cpass.set_bind_group(0, &bg, &[off]);
                cpass.dispatch_workgroups(m_rows as u32, 1, 1);
            } else {
                // Head entry: X = Y_enc + type_emb[qtype], Y = LN(X, head[0].norm1_w, head[0].norm1_b)
                {
                    let h0 = &self.head_layers[0];
                    // Use proj_buf temporarily as clean copy source? No: `r_in` = `sc.y_buf` (read),
                    // `y_out` = `sc.proj_buf` -> wait: we want result in `sc.y_buf`! Let's write normalized
                    // head input to `sc.proj_buf` first or copy: actually let `type_emb_ln` write `y_out`
                    // to `sc.proj_buf` on layer 0's first matmul OR alternate! Even simpler: copy `y_buf -> proj_buf`
                    // or pass `sc.proj_buf` into head0! Let's check: if `type_emb_ln` reads `r_in = sc.y_buf` and
                    // writes `y_out = sc.proj_buf`, then `cur_y` is `sc.proj_buf`! Wait: let's just read `sc.y_buf`
                    // into `sc.proj_buf` via `type_emb_ln`, then `in_proj` reads `sc.proj_buf`!
                    let off = packer.push(&AddLnParams {
                        m_rows: m_rows as u32,
                        seq_len: seq_len as u32,
                        dim: d as u32,
                        has_residual: 1,
                        has_res_bias: 1,
                        do_ln: 1,
                        has_ln_bias: 1,
                        eps: 1e-5,
                    });
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.pipelines.bgl_add_ln,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_res(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: sc.x_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: sc.y_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: self.type_emb_w.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: h0.norm1_w.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: h0.norm1_b.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: sc.qtype_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: sc.proj_buf.as_entire_binding(),
                            },
                        ],
                    });
                    cpass.set_pipeline(&self.pipelines.type_emb_ln);
                    cpass.set_bind_group(0, &bg, &[off]);
                    cpass.dispatch_workgroups(m_rows as u32, 1, 1);
                }

                // Notice: right after `type_emb_ln`, normed head activation is in `sc.proj_buf`.
                // Each full head layer writes its normed output to `sc.y_buf` (after attn) and `sc.proj_buf` (after FFN)
                // so `cur_normed` is ALWAYS `sc.proj_buf` entering every head layer (both full and selective)!
                let full_count = if use_selective { n_head - 1 } else { n_head };
                for j in 0..full_count {
                    let hl = &self.head_layers[j];
                    // in_proj: proj_buf -> qkv_buf
                    dispatch_matmul(
                        &mut cpass,
                        packer,
                        &sc.proj_buf,
                        &hl.in_proj_w,
                        Some(&hl.in_proj_b),
                        &sc.qkv_buf,
                        m_rows,
                        0,
                    );
                    // full SDPA (no RoPE)
                    {
                        let off = packer.push(&SdpaParams {
                            batch_size: b_sz as u32,
                            q_len: seq_len as u32,
                            kv_len: seq_len as u32,
                            num_heads: self.head_num_heads as u32,
                            head_dim: self.head_dim_head as u32,
                            window: 0,
                            scale: head_scale,
                            _pad0: 0,
                        });
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.pipelines.bgl_sdpa,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: u_res(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: sc.qkv_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: self.dummy_ro.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: sc.lens_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: sc.attn_out_buf.as_entire_binding(),
                                },
                            ],
                        });
                        if self.head_dim_head == 64 {
                            cpass.set_pipeline(&self.pipelines.sdpa_packed_dh64);
                        } else {
                            cpass.set_pipeline(&self.pipelines.sdpa_packed);
                        }
                        cpass.set_bind_group(0, &bg, &[off]);
                        cpass.dispatch_workgroups(
                            seq_len.div_ceil(32) as u32,
                            (b_sz * self.head_num_heads) as u32,
                            1,
                        );
                    }
                    // out_proj: attn_out_buf -> proj_buf
                    dispatch_matmul(
                        &mut cpass,
                        packer,
                        &sc.attn_out_buf,
                        &hl.out_proj_w,
                        None,
                        &sc.proj_buf,
                        m_rows,
                        0,
                    );
                    // X += proj_buf + out_proj_b; y_buf = LN(X, norm2_w, norm2_b)
                    dispatch_add_ln(
                        &mut cpass,
                        packer,
                        &sc.x_buf,
                        Some(&sc.proj_buf),
                        Some(&hl.out_proj_b),
                        Some(&hl.norm2_w),
                        Some(&hl.norm2_b),
                        Some(&sc.y_buf),
                        m_rows,
                        1e-5,
                    );
                    // linear1 + ReLU: y_buf -> head_f1_buf
                    dispatch_matmul(
                        &mut cpass,
                        packer,
                        &sc.y_buf,
                        &hl.linear1_w,
                        Some(&hl.linear1_b),
                        &sc.head_f1_buf,
                        m_rows,
                        1,
                    );
                    // linear2: head_f1_buf -> y_buf
                    dispatch_matmul(
                        &mut cpass,
                        packer,
                        &sc.head_f1_buf,
                        &hl.linear2_w,
                        None,
                        &sc.y_buf,
                        m_rows,
                        0,
                    );
                    if j + 1 < n_head {
                        let nxt = &self.head_layers[j + 1];
                        // X += y_buf + linear2_b; proj_buf = LN(X, nxt.norm1_w, nxt.norm1_b)
                        dispatch_add_ln(
                            &mut cpass,
                            packer,
                            &sc.x_buf,
                            Some(&sc.y_buf),
                            Some(&hl.linear2_b),
                            Some(&nxt.norm1_w),
                            Some(&nxt.norm1_b),
                            Some(&sc.proj_buf),
                            m_rows,
                            1e-5,
                        );
                    } else {
                        dispatch_add_ln(
                            &mut cpass,
                            packer,
                            &sc.x_buf,
                            Some(&sc.y_buf),
                            Some(&hl.linear2_b),
                            None,
                            None,
                            None,
                            m_rows,
                            1e-5,
                        );
                    }
                }
            }
        }

        if split_intra_layer || (cfg!(target_os = "android") && m_rows > 96) {
            flush_encoder(&mut encoder, packer, &mut flushed_u)?;
        }

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("laya-wgpu-sel-post"),
                timestamp_writes: None,
            });
            let head_scale = 1.0f32 / (self.head_dim_head as f32).sqrt();

            // --- 4. Selective Final Decision Head Layer OR Gather [CLS] + Markers -> `x_sel_buf [B * S, D]`
            let ms = b_sz * s_len;
            if use_selective {
                let h_last = self.head_layers.last().unwrap();
                // Current normed full sequence is in `sc.proj_buf`, residual is in `sc.x_buf`!
                // 4a. Compute KV [M, 2 * D] into `sc.qkv_buf`
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.proj_buf,
                    h_last.kv_w.as_ref().unwrap(),
                    h_last.kv_b.as_ref(),
                    &sc.qkv_buf,
                    m_rows,
                    0,
                );
                // 4b. Gather selected X & normed Y (`proj_buf`) into `x_sel_buf` & `y_sel_buf`
                {
                    let off = packer.push(&GatherParams {
                        batch_size: b_sz as u32,
                        seq_len: seq_len as u32,
                        sel_len: s_len as u32,
                        dim: d as u32,
                        has_y: 1,
                        pos_offset: 0,
                        pos_stride: s_len as u32,
                        _pad0: 0,
                    });
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.pipelines.bgl_gather,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_res(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: sc.x_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: sc.proj_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: sc.sel_pos_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: sc.x_sel_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: sc.y_sel_buf.as_entire_binding(),
                            },
                        ],
                    });
                    cpass.set_pipeline(&self.pipelines.gather_xy);
                    cpass.set_bind_group(0, &bg, &[off]);
                    cpass.dispatch_workgroups(d.div_ceil(256) as u32, ms as u32, 1);
                }
                // 4c. Q_sel [B * S, D]
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.y_sel_buf,
                    h_last.q_w.as_ref().unwrap(),
                    h_last.q_b.as_ref(),
                    &sc.q_sel_buf,
                    ms,
                    0,
                );
                // 4d. Selective SDPA: Q_sel [B, S, D] attending to KV [B, L, 2*D]
                {
                    let off = packer.push(&SdpaParams {
                        batch_size: b_sz as u32,
                        q_len: s_len as u32,
                        kv_len: seq_len as u32,
                        num_heads: self.head_num_heads as u32,
                        head_dim: self.head_dim_head as u32,
                        window: 0,
                        scale: head_scale,
                        _pad0: 0,
                    });
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.pipelines.bgl_sdpa,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_res(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: sc.q_sel_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: sc.qkv_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: sc.lens_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: sc.attn_sel_buf.as_entire_binding(),
                            },
                        ],
                    });
                    cpass.set_pipeline(&self.pipelines.sdpa_selective);
                    cpass.set_bind_group(0, &bg, &[off]);
                    cpass.dispatch_workgroups(
                        s_len.div_ceil(4) as u32,
                        (b_sz * self.head_num_heads) as u32,
                        1,
                    );
                }
                // 4e. out_proj_sel + LN2 + FFN_sel + final residual into `x_sel_buf`
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.attn_sel_buf,
                    &h_last.out_proj_w,
                    None,
                    &sc.proj_sel_buf,
                    ms,
                    0,
                );
                dispatch_add_ln(
                    &mut cpass,
                    packer,
                    &sc.x_sel_buf,
                    Some(&sc.proj_sel_buf),
                    Some(&h_last.out_proj_b),
                    Some(&h_last.norm2_w),
                    Some(&h_last.norm2_b),
                    Some(&sc.y_sel_buf),
                    ms,
                    1e-5,
                );
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.y_sel_buf,
                    &h_last.linear1_w,
                    Some(&h_last.linear1_b),
                    &sc.f1_sel_buf,
                    ms,
                    1,
                );
                dispatch_matmul(
                    &mut cpass,
                    packer,
                    &sc.f1_sel_buf,
                    &h_last.linear2_w,
                    None,
                    &sc.proj_sel_buf,
                    ms,
                    0,
                );
                dispatch_add_ln(
                    &mut cpass,
                    packer,
                    &sc.x_sel_buf,
                    Some(&sc.proj_sel_buf),
                    Some(&h_last.linear2_b),
                    None,
                    None,
                    None,
                    ms,
                    1e-5,
                );
            } else {
                // Non-selective: gather [CLS] + markers from `sc.x_buf` into `sc.x_sel_buf`
                let off = packer.push(&GatherParams {
                    batch_size: b_sz as u32,
                    seq_len: seq_len as u32,
                    sel_len: s_len as u32,
                    dim: d as u32,
                    has_y: 0,
                    pos_offset: 0,
                    pos_stride: s_len as u32,
                    _pad0: 0,
                });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_gather,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_res(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sc.x_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.dummy_ro.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: sc.sel_pos_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: sc.x_sel_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.dummy_rw_b.as_entire_binding(),
                        },
                    ],
                });
                cpass.set_pipeline(&self.pipelines.gather_xy);
                cpass.set_bind_group(0, &bg, &[off]);
                cpass.dispatch_workgroups(d.div_ceil(256) as u32, ms as u32, 1);
            }

            // --- 5. Post-Head (`scorer` + `-10000.0` mask + softmax/entropy/top2 + `act_head` + softmax)
            let ph_off = packer.push(&PostHeadParams {
                batch_size: b_sz as u32,
                num_markers: k_eff as u32,
                sel_stride: s_len as u32,
                dim: d as u32,
                act_h_dim: self.act_h_dim as u32,
                n_act: self.n_act as u32,
                eps: self.scorer_eps,
                _pad0: 0,
            });
            let bk = b_sz * k_eff;

            // 5a. scorer_ln: x_sel_buf -> mk_norm_buf
            {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_post_head,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_res(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sc.x_sel_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.scorer_ln_w.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.scorer_ln_b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: sc.mmask_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: sc.mk_norm_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.dummy_rw_b.as_entire_binding(),
                        },
                    ],
                });
                cpass.set_pipeline(&self.pipelines.scorer_ln);
                cpass.set_bind_group(0, &bg, &[ph_off]);
                cpass.dispatch_workgroups(bk as u32, 1, 1);
            }

            // 5b. scorer Linear1 (FP32): mk_norm_buf -> sc_h_buf (+ scorer_b1)
            dispatch_matmul(
                &mut cpass,
                packer,
                &sc.mk_norm_buf,
                &self.scorer_w1,
                Some(&self.scorer_b1),
                &sc.sc_h_buf,
                bk,
                0,
            );

            // 5c. scorer GELU + Linear2 + mask -> logits_buf
            {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_post_head,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_res(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sc.sc_h_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.scorer_w2.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.scorer_b2.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: sc.mmask_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: sc.logits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.dummy_rw_b.as_entire_binding(),
                        },
                    ],
                });
                cpass.set_pipeline(&self.pipelines.scorer_gelu_linear2_mask);
                cpass.set_bind_group(0, &bg, &[ph_off]);
                cpass.dispatch_workgroups(bk as u32, 1, 1);
            }

            // 5d. logits_to_act_in -> act_in_buf [B, D + 4]
            {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_post_head,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_res(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sc.x_sel_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sc.logits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.dummy_ro.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: sc.mmask_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: sc.act_in_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.dummy_rw_b.as_entire_binding(),
                        },
                    ],
                });
                cpass.set_pipeline(&self.pipelines.logits_to_act_in);
                cpass.set_bind_group(0, &bg, &[ph_off]);
                cpass.dispatch_workgroups(b_sz as u32, 1, 1);
            }

            // 5e. act_head Linear1 (FP32): act_in_buf -> act_h_buf (+ act_b1)
            dispatch_matmul(
                &mut cpass,
                packer,
                &sc.act_in_buf,
                &self.act_w1,
                Some(&self.act_b1),
                &sc.act_h_buf,
                b_sz,
                0,
            );

            // 5f. act_head GELU + Linear2 + softmax -> comb_out_buf [B, K_eff + n_act]
            {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_post_head,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_res(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sc.act_h_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.act_w2.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.act_b2.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: sc.mmask_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: sc.logits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: sc.comb_out_buf.as_entire_binding(),
                        },
                    ],
                });
                cpass.set_pipeline(&self.pipelines.act_head_out_softmax);
                cpass.set_bind_group(0, &bg, &[ph_off]);
                cpass.dispatch_workgroups(b_sz as u32, 1, 1);
            }
        }

        // Write remaining uniform arena slice BEFORE submitting final command buffer!
        let cur_u = packer.bytes.len();
        if cur_u > sc.cap_uniform_bytes {
            return Err(LayaError::Backend(format!(
                "uniform arena overflow: {} > {}",
                cur_u, sc.cap_uniform_bytes
            )));
        }
        if cur_u > flushed_u {
            self.queue.write_buffer(
                &sc.uniform_buf,
                flushed_u as u64,
                &packer.bytes[flushed_u..cur_u],
            );
        }

        let comb_bytes = b_sz * (k_eff + self.n_act) * 4;
        encoder.copy_buffer_to_buffer(
            &sc.comb_out_buf,
            0,
            &sc.staging_out_buf,
            0,
            comb_bytes as u64,
        );
        self.queue.submit(Some(encoder.finish()));

        Ok((comb_bytes, b_sz, k_eff))
    }

    fn unpack_comb_output(
        &self,
        raw_f32: &[f32],
        b_sz: usize,
        k_orig: usize,
        k_eff: usize,
    ) -> ForwardOutput {
        let comb_stride = k_eff + self.n_act;
        let mut logits = Vec::with_capacity(b_sz * k_orig);
        let mut act_probs = Vec::with_capacity(b_sz * 2);
        for b in 0..b_sz {
            let row = &raw_f32[b * comb_stride..(b + 1) * comb_stride];
            if k_orig > 0 {
                logits.extend_from_slice(&row[0..k_orig]);
            }
            let p0 = row.get(k_eff).copied().unwrap_or(1.0);
            let p1 = row.get(k_eff + 1).copied().unwrap_or(0.0);
            act_probs.push(p0);
            act_probs.push(p1);
        }
        ForwardOutput { logits, act_probs }
    }

    async fn forward_slice_async(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
        let k_orig = batch.num_markers;
        let (comb_bytes, b_sz, k_eff) = self.submit_forward_commands(batch)?;

        let (tx, rx) = futures_channel::oneshot::channel();
        {
            let rt = self
                .state
                .lock()
                .map_err(|_| LayaError::Backend("wgpu state mutex poisoned".into()))?;
            let staging = &rt.scratch.as_ref().unwrap().staging_out_buf;
            staging
                .slice(0..comb_bytes as u64)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::Maintain::Wait);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self.device.poll(wgpu::Maintain::Poll);
        }

        let map_res = rx
            .await
            .map_err(|e| LayaError::Backend(format!("wgpu map_async channel dropped: {e}")))?;
        map_res.map_err(|e| LayaError::Backend(format!("wgpu map_async failed: {e}")))?;

        let raw_f32: Vec<f32> = {
            let rt = self
                .state
                .lock()
                .map_err(|_| LayaError::Backend("wgpu state mutex poisoned".into()))?;
            let staging = &rt.scratch.as_ref().unwrap().staging_out_buf;
            let view = staging.slice(0..comb_bytes as u64).get_mapped_range();
            let copied: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
            drop(view);
            staging.unmap();
            copied
        };

        Ok(self.unpack_comb_output(&raw_f32, b_sz, k_orig, k_eff))
    }

    /// Async forward pass (used directly on `wasm32` Browser WebGPU so `GPUBuffer.mapAsync` yields
    /// cleanly to the JS event loop without blocking, and automatically sub-batches large row
    /// counts on mobile/Android GPUs to stay well within Qualcomm KGSL 2s watchdog budgets).
    pub async fn forward_async(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
        if batch.batch_size == 0 || batch.seq_len == 0 {
            return Ok(ForwardOutput {
                logits: Vec::new(),
                act_probs: Vec::new(),
            });
        }
        let default_max_m: usize = if cfg!(target_os = "android") {
            192
        } else {
            4096
        };
        let max_m_per_pass = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                std::env::var("LAYA_WGPU_MAX_PASS_TOKENS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(default_max_m)
            }
            #[cfg(target_arch = "wasm32")]
            {
                default_max_m
            }
        };

        let max_rows = (max_m_per_pass / batch.seq_len.max(1)).max(1);
        if batch.batch_size <= max_rows {
            return self.forward_slice_async(batch).await;
        }

        let l = batch.seq_len;
        let k = batch.num_markers;
        let mut all_logits = Vec::with_capacity(batch.batch_size * k);
        let mut all_act_probs = Vec::with_capacity(batch.batch_size * 2);

        let mut row_start = 0usize;
        while row_start < batch.batch_size {
            let row_end = (row_start + max_rows).min(batch.batch_size);
            let sub_b = row_end - row_start;
            let sub_batch = ForwardBatch {
                input_ids: &batch.input_ids[row_start * l..row_end * l],
                lens: &batch.lens[row_start..row_end],
                marker_pos: &batch.marker_pos[row_start * k..row_end * k],
                marker_mask: &batch.marker_mask[row_start * k..row_end * k],
                qtype: &batch.qtype[row_start..row_end],
                batch_size: sub_b,
                seq_len: l,
                num_markers: k,
                adapter: batch.adapter,
            };
            let sub_out = self.forward_slice_async(&sub_batch).await?;
            all_logits.extend_from_slice(&sub_out.logits);
            all_act_probs.extend_from_slice(&sub_out.act_probs);
            row_start = row_end;
        }

        Ok(ForwardOutput {
            logits: all_logits,
            act_probs: all_act_probs,
        })
    }
}

impl LayaBackend for WgpuBackend {
    fn name(&self) -> &str {
        match self.quant_mode {
            QuantFormat::Fp32 => "wgpu-fp32",
            _ => "wgpu-q8_0",
        }
    }

    fn device_info(&self) -> String {
        self.adapter_label.clone()
    }

    fn max_len(&self) -> usize {
        self.max_seq_len
    }

    fn memory_bytes(&self) -> u64 {
        self.resident_bytes
    }

    fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            pollster::block_on(self.forward_async(batch))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = batch;
            Err(LayaError::Backend(
                "on wasm32 Browser WebGPU, call WgpuBackend::forward_async() instead of synchronous forward()".into(),
            ))
        }
    }

    fn warmup(&self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let dummy_batch = ForwardBatch {
                input_ids: &[1, 2, 4, 1, 10, 11, 12, 1],
                lens: &[8],
                marker_pos: &[2],
                marker_mask: &[1],
                qtype: &[0],
                batch_size: 1,
                seq_len: 8,
                num_markers: 1,
                adapter: None,
            };
            let _ = self.forward(&dummy_batch)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use laya_core::{RawTensorWrite, SafeTensorsArchive, TensorDtype, write_safetensors_bytes};
    use serde_json::json;

    fn build_synthetic_checkpoint(
        vocab: usize,
        d: usize,
        layers: usize,
        heads: usize,
        inter: usize,
        head_layers: usize,
    ) -> (CheckpointConfig, LayaModelWeights) {
        let enc_json = json!({
            "vocab_size": vocab,
            "hidden_size": d,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "intermediate_size": inter,
            "local_attention": 16,
            "global_attn_every_n_layers": 2,
            "norm_eps": 1e-5,
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0}
            }
        });
        let agent_json = json!({
            "head_layers": head_layers,
            "max_len": 128,
            "head_max_len": 64,
            "temperature": [1.0, 1.0, 1.0]
        });
        let cfg = CheckpointConfig::from_json_bytes(
            &serde_json::to_vec(&enc_json).unwrap(),
            &serde_json::to_vec(&agent_json).unwrap(),
        )
        .unwrap();

        let mut named: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 1234567u64;
        let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
                    u * scale
                })
                .collect()
        };

        named.push((
            "encoder.embeddings.tok_embeddings.weight".into(),
            vec![vocab, d],
            gen_vec(vocab * d, 0.2),
        ));
        named.push((
            "encoder.embeddings.norm.weight".into(),
            vec![d],
            vec![1.0; d],
        ));
        for i in 0..layers {
            if i > 0 {
                named.push((
                    format!("encoder.layers.{i}.attn_norm.weight"),
                    vec![d],
                    vec![1.0; d],
                ));
            }
            named.push((
                format!("encoder.layers.{i}.attn.Wqkv.weight"),
                vec![3 * d, d],
                gen_vec(3 * d * d, 0.12),
            ));
            named.push((
                format!("encoder.layers.{i}.attn.Wo.weight"),
                vec![d, d],
                gen_vec(d * d, 0.12),
            ));
            named.push((
                format!("encoder.layers.{i}.mlp_norm.weight"),
                vec![d],
                vec![1.0; d],
            ));
            named.push((
                format!("encoder.layers.{i}.mlp.Wi.weight"),
                vec![2 * inter, d],
                gen_vec(2 * inter * d, 0.12),
            ));
            named.push((
                format!("encoder.layers.{i}.mlp.Wo.weight"),
                vec![d, inter],
                gen_vec(d * inter, 0.12),
            ));
        }
        named.push(("encoder.final_norm.weight".into(), vec![d], vec![1.0; d]));
        named.push(("type_emb.weight".into(), vec![3, d], gen_vec(3 * d, 0.1)));

        for j in 0..head_layers {
            let p = format!("head.layers.{j}");
            named.push((format!("{p}.norm1.weight"), vec![d], vec![1.0; d]));
            named.push((format!("{p}.norm1.bias"), vec![d], gen_vec(d, 0.02)));
            named.push((
                format!("{p}.self_attn.in_proj_weight"),
                vec![3 * d, d],
                gen_vec(3 * d * d, 0.12),
            ));
            named.push((
                format!("{p}.self_attn.in_proj_bias"),
                vec![3 * d],
                gen_vec(3 * d, 0.02),
            ));
            named.push((
                format!("{p}.self_attn.out_proj.weight"),
                vec![d, d],
                gen_vec(d * d, 0.12),
            ));
            named.push((
                format!("{p}.self_attn.out_proj.bias"),
                vec![d],
                gen_vec(d, 0.02),
            ));
            named.push((format!("{p}.norm2.weight"), vec![d], vec![1.0; d]));
            named.push((format!("{p}.norm2.bias"), vec![d], gen_vec(d, 0.02)));
            named.push((
                format!("{p}.linear1.weight"),
                vec![4 * d, d],
                gen_vec(4 * d * d, 0.12),
            ));
            named.push((
                format!("{p}.linear1.bias"),
                vec![4 * d],
                gen_vec(4 * d, 0.02),
            ));
            named.push((
                format!("{p}.linear2.weight"),
                vec![d, 4 * d],
                gen_vec(d * 4 * d, 0.12),
            ));
            named.push((format!("{p}.linear2.bias"), vec![d], gen_vec(d, 0.02)));
        }

        named.push(("scorer.0.weight".into(), vec![d], vec![1.0; d]));
        named.push(("scorer.0.bias".into(), vec![d], gen_vec(d, 0.02)));
        named.push(("scorer.1.weight".into(), vec![d, d], gen_vec(d * d, 0.15)));
        named.push(("scorer.1.bias".into(), vec![d], gen_vec(d, 0.02)));
        named.push(("scorer.3.weight".into(), vec![1, d], gen_vec(d, 0.25)));
        named.push(("scorer.3.bias".into(), vec![1], vec![0.05]));

        named.push((
            "act_head.0.weight".into(),
            vec![64, d + 4],
            gen_vec(64 * (d + 4), 0.15),
        ));
        named.push(("act_head.0.bias".into(), vec![64], gen_vec(64, 0.02)));
        named.push(("act_head.2.weight".into(), vec![2, 64], gen_vec(128, 0.2)));
        named.push(("act_head.2.bias".into(), vec![2], vec![0.1, -0.1]));

        let raw_writes: Vec<RawTensorWrite<'_>> = named
            .iter()
            .map(|(k, sh, vals)| RawTensorWrite {
                name: k.clone(),
                dtype: TensorDtype::F32,
                shape: sh.clone(),
                data: bytemuck::cast_slice(vals),
            })
            .collect();
        let st_bytes = write_safetensors_bytes(&raw_writes, None).unwrap();
        let archive = SafeTensorsArchive::from_bytes(st_bytes).unwrap();
        let weights = LayaModelWeights::from_archive(archive, &cfg.encoder, head_layers).unwrap();
        (cfg, weights)
    }

    #[test]
    fn test_probe_wgpu_adapters_never_panics() {
        let adapters = probe_wgpu_adapters();
        println!("Detected wgpu adapters: {adapters:#?}");
    }

    #[test]
    fn test_wgpu_fp32_vs_q8_selective_and_lora_on_gpu() {
        let adapters = probe_wgpu_adapters();
        if adapters.is_empty() {
            return;
        }
        let allow_sw = adapters.iter().all(|a| a.is_software);
        let (cfg, weights) = build_synthetic_checkpoint(256, 64, 3, 2, 128, 2);

        let wgpu_f32 =
            match WgpuBackend::load_with_options(&cfg, &weights, QuantFormat::Fp32, None, allow_sw) {
                Ok(b) => b,
                Err(LayaError::Backend(msg)) if msg.contains("is unsupported") => {
                    eprintln!("skip: {msg}");
                    return;
                }
                Err(e) => panic!("{e}"),
            };
        let wgpu_q8 =
            WgpuBackend::load_with_options(&cfg, &weights, QuantFormat::Q8_0, None, allow_sw)
                .unwrap();
        println!("Testing on GPU: {}", wgpu_q8.device_info());

        // Test both short (M=24, selective S=4 < L=12) and larger tiled (M=72, B=3, L=24)
        let ids: Vec<i32> = (0..(3 * 24)).map(|i| (i % 200) + 1).collect();
        let lens = [24i32, 20, 16];
        let marker_pos = [3i32, 7, 11, 2, 6, 0, 4, 9, 13];
        let marker_mask = [1u8, 1, 1, 1, 1, 0, 1, 1, 1];
        let qtype = [0i32, 2, 1];

        let batch = ForwardBatch {
            input_ids: &ids,
            lens: &lens,
            marker_pos: &marker_pos,
            marker_mask: &marker_mask,
            qtype: &qtype,
            batch_size: 3,
            seq_len: 24,
            num_markers: 3,
            adapter: None,
        };

        let out_f32 = wgpu_f32.forward(&batch).unwrap();
        let out_q8 = wgpu_q8.forward(&batch).unwrap();

        assert_eq!(out_f32.logits.len(), 9);
        assert_eq!(out_f32.act_probs.len(), 6);
        assert!(out_f32.logits.iter().all(|v| v.is_finite()));
        assert!(out_q8.logits.iter().all(|v| v.is_finite()));
        assert_eq!(out_q8.logits[5], -10_000.0, "masked marker must be -10000.0");

        let max_logit_diff = out_f32
            .logits
            .iter()
            .zip(&out_q8.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Synthetic FP32 vs Q8_0 max |d_logit| = {max_logit_diff:.6}");
        assert!(
            max_logit_diff < 0.05,
            "Q8_0 vs FP32 logit diff too large: {max_logit_diff}"
        );

        // Verify Multi-LoRA delta changes logits deterministically while leaving base untouched!
        let lora_bytes = LoraAdapter::build_synthetic_safetensors(64, 3, 4, 8.0, 2.0).unwrap();
        let lora = LoraAdapter::from_bytes("test-lora", lora_bytes, None, 1).unwrap();
        let batch_lora = ForwardBatch {
            adapter: Some(&lora),
            ..batch
        };
        let out_lora = wgpu_q8.forward(&batch_lora).unwrap();
        assert!(out_lora.logits.iter().all(|v| v.is_finite()));
        let lora_shift = out_q8
            .logits
            .iter()
            .zip(&out_lora.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("LoRA logit shift = {lora_shift:.6}");
        assert!(lora_shift > 1e-4, "LoRA delta did not shift logits: {lora_shift}");

        // Re-run base (`adapter: None`) and verify exact bit-for-bit determinism!
        let out_q8_after = wgpu_q8.forward(&batch).unwrap();
        assert_eq!(out_q8.logits, out_q8_after.logits);

        // Also test non-selective Decision Head path (`1 + K >= L`, e.g. L=4, K=3 -> S=4 >= L)
        let short_batch = ForwardBatch {
            input_ids: &[1, 2, 3, 4],
            lens: &[4],
            marker_pos: &[1, 2, 3],
            marker_mask: &[1, 1, 1],
            qtype: &[0],
            batch_size: 1,
            seq_len: 4,
            num_markers: 3,
            adapter: None,
        };
        let short_out = wgpu_f32.forward(&short_batch).unwrap();
        assert_eq!(short_out.logits.len(), 3);
        assert!(short_out.logits.iter().all(|v| v.is_finite()));

        // Verify chunked CommandEncoder flushes (`M > 96`) AND row sub-batching match single-row execution!
        let b_large = 6usize;
        let l_large = 24usize; // M = 144 > 96 -> triggers chunked CommandEncoder flushes!
        let large_ids: Vec<i32> = (0..(b_large * l_large))
            .map(|i| ((i * 7) % 200 + 1) as i32)
            .collect();
        let large_lens = [24i32, 22, 18, 24, 15, 20];
        let large_mpos = [2i32, 8, 3, 9, 4, 10, 5, 11, 2, 7, 3, 12];
        let large_mmask = [1u8; 12];
        let large_qt = [0i32, 1, 2, 0, 2, 1];

        let full_batch = ForwardBatch {
            input_ids: &large_ids,
            lens: &large_lens,
            marker_pos: &large_mpos,
            marker_mask: &large_mmask,
            qtype: &large_qt,
            batch_size: b_large,
            seq_len: l_large,
            num_markers: 2,
            adapter: None,
        };
        let out_chunked = wgpu_q8.forward(&full_batch).unwrap();

        // Compare row-by-row (where each single row has M = 24 <= 96, running in 1 single submit!)
        for r in 0..b_large {
            let single = ForwardBatch {
                input_ids: &large_ids[r * l_large..(r + 1) * l_large],
                lens: &large_lens[r..r + 1],
                marker_pos: &large_mpos[r * 2..(r + 1) * 2],
                marker_mask: &large_mmask[r * 2..(r + 1) * 2],
                qtype: &large_qt[r..r + 1],
                batch_size: 1,
                seq_len: l_large,
                num_markers: 2,
                adapter: None,
            };
            let out_single = wgpu_q8.forward(&single).unwrap();
            for k in 0..2 {
                let diff = (out_chunked.logits[r * 2 + k] - out_single.logits[k]).abs();
                assert!(
                    diff < 1e-4,
                    "chunked/batched row {r} col {k} diverged from single-submit: {diff}"
                );
            }
        }
    }
}
