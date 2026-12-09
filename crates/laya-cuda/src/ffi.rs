//! Zero-hard-link dynamic FFI loader for NVIDIA CUDA Driver API (`libcuda`) and cuBLAS (`libcublas`).
//!
//! Safely returns `None` / empty device lists on hosts without NVIDIA drivers (AMD, Intel, CPU-only,
//! Android, macOS, WASM) so a single unified `laya-server` binary runs everywhere without missing
//! shared-library errors.

use std::ffi::c_void;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::ffi::{CStr, c_char, c_int, c_uint};
#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::sync::OnceLock;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUstream = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CublasHandle = *mut c_void;
pub type CublasStatus = i32;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

pub const CU_MEMHOSTALLOC_PORTABLE: u32 = 0x01;
pub const CU_STREAM_NON_BLOCKING: u32 = 0x01;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

pub const CUBLAS_OP_N: i32 = 0;
pub const CUBLAS_OP_T: i32 = 1;
pub const CUDA_R_32F: i32 = 0;
pub const CUDA_R_16F: i32 = 2;
pub const CUBLAS_COMPUTE_16F: i32 = 64;
pub const CUBLAS_COMPUTE_32F: i32 = 68;
pub const CUBLAS_COMPUTE_32F_FAST_16F: i32 = 74;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: i32 = 99;

#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub index: usize,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub sm_count: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub struct CudaDriverApi {
    _lib_cuda: libloading::Library,
    _lib_cublas_lt: Option<libloading::Library>,
    _lib_cublas: libloading::Library,

    pub cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_device_total_mem: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_release: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cu_memcpy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cu_memcpy_htod_async: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_memset_d8_async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_begin_capture: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    pub cu_stream_end_capture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cu_graph_instantiate_flags: Option<unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult>,
    pub cu_graph_instantiate_legacy: Option<
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, *mut c_void, *mut c_char, usize) -> CUresult,
    >,
    pub cu_graph_launch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_exec_destroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub cu_graph_destroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cu_module_get_function: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_get_error_string: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,

    pub cublas_create: unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus,
    pub cublas_destroy: unsafe extern "C" fn(CublasHandle) -> CublasStatus,
    pub cublas_set_stream: unsafe extern "C" fn(CublasHandle, CUstream) -> CublasStatus,
    pub cublas_gemm_ex: unsafe extern "C" fn(
        CublasHandle,
        c_int, c_int,
        c_int, c_int, c_int,
        *const c_void,
        *const c_void, c_int, c_int,
        *const c_void, c_int, c_int,
        *const c_void,
        *mut c_void, c_int, c_int,
        c_int,
        c_int,
    ) -> CublasStatus,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
unsafe impl Send for CudaDriverApi {}
#[cfg(any(target_os = "linux", target_os = "windows"))]
unsafe impl Sync for CudaDriverApi {}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl CudaDriverApi {
    pub fn error_string(&self, code: CUresult) -> String {
        if code == CUDA_SUCCESS {
            return "CUDA_SUCCESS".to_string();
        }
        unsafe {
            let mut ptr: *const c_char = std::ptr::null();
            if (self.cu_get_error_string)(code, &mut ptr) == CUDA_SUCCESS && !ptr.is_null() {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            } else {
                format!("CUDA error code {code}")
            }
        }
    }

    pub unsafe fn instantiate_graph(&self, graph: CUgraph) -> Result<CUgraphExec, String> {
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let rc = if let Some(f) = self.cu_graph_instantiate_flags {
            unsafe { f(&mut exec, graph, 0) }
        } else if let Some(f) = self.cu_graph_instantiate_legacy {
            unsafe { f(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0) }
        } else {
            return Err("No cuGraphInstantiate symbol found in libcuda".to_string());
        };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuGraphInstantiate failed: {}", self.error_string(rc)));
        }
        Ok(exec)
    }
}

#[cfg(target_os = "linux")]
fn open_global_lib(candidates: &[String]) -> Option<libloading::Library> {
    use libloading::os::unix::{Library as UnixLib, RTLD_GLOBAL, RTLD_NOW};
    for cand in candidates {
        if cand.contains("stubs") {
            continue;
        }
        if let Ok(ulib) = unsafe { UnixLib::open(Some(cand.as_str()), RTLD_NOW | RTLD_GLOBAL) } {
            return Some(ulib.into());
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn open_global_lib(candidates: &[String]) -> Option<libloading::Library> {
    for cand in candidates {
        if let Ok(lib) = unsafe { libloading::Library::new(cand.as_str()) } {
            return Some(lib);
        }
    }
    None
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
unsafe fn sym<T: Copy>(lib: &libloading::Library, names: &[&[u8]]) -> Result<T, String> {
    for name in names {
        if let Ok(s) = unsafe { lib.get::<T>(name) } {
            return Ok(*s);
        }
    }
    let first = String::from_utf8_lossy(names[0]);
    Err(format!("Missing symbol {first}"))
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn load_driver_api() -> Result<CudaDriverApi, String> {
    #[cfg(target_os = "linux")]
    let cuda_candidates = vec![
        "libcuda.so.1".to_string(),
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1".to_string(),
        "/lib/x86_64-linux-gnu/libcuda.so.1".to_string(),
        "/usr/lib64/libcuda.so.1".to_string(),
    ];
    #[cfg(target_os = "windows")]
    let cuda_candidates = vec!["nvcuda.dll".to_string()];

    let lib_cuda = open_global_lib(&cuda_candidates)
        .ok_or_else(|| "NVIDIA CUDA driver library (libcuda) not present".to_string())?;

    unsafe {
        let cu_init: unsafe extern "C" fn(c_uint) -> CUresult = sym(&lib_cuda, &[b"cuInit\0"])?;
        let rc = cu_init(0);
        if rc != CUDA_SUCCESS {
            return Err(format!("cuInit(0) returned {rc}"));
        }

        let mut count: c_int = 0;
        let cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CUresult =
            sym(&lib_cuda, &[b"cuDeviceGetCount\0"])?;
        if cu_device_get_count(&mut count) != CUDA_SUCCESS || count <= 0 {
            return Err("No CUDA devices detected".to_string());
        }

        #[cfg(target_os = "linux")]
        let (lt_candidates, cublas_candidates) = {
            let cuda_home = std::env::var("CUDA_HOME")
                .or_else(|_| std::env::var("CUDA_PATH"))
                .unwrap_or_else(|_| "/usr/local/cuda".to_string());
            let lt = vec![
                "libcublasLt.so.12".to_string(),
                format!("{cuda_home}/lib64/libcublasLt.so.12"),
                "/usr/local/cuda/lib64/libcublasLt.so.12".to_string(),
                "/usr/lib/x86_64-linux-gnu/libcublasLt.so.12".to_string(),
                "libcublasLt.so.11".to_string(),
            ];
            let cb = vec![
                "libcublas.so.12".to_string(),
                format!("{cuda_home}/lib64/libcublas.so.12"),
                "/usr/local/cuda/lib64/libcublas.so.12".to_string(),
                "/usr/lib/x86_64-linux-gnu/libcublas.so.12".to_string(),
                "libcublas.so.11".to_string(),
                "libcublas.so".to_string(),
                format!("{cuda_home}/lib64/libcublas.so"),
            ];
            (lt, cb)
        };
        #[cfg(target_os = "windows")]
        let (lt_candidates, cublas_candidates) = (
            vec!["cublasLt64_12.dll".to_string(), "cublasLt64_11.dll".to_string()],
            vec!["cublas64_12.dll".to_string(), "cublas64_11.dll".to_string()],
        );

        let lib_cublas_lt = open_global_lib(&lt_candidates);
        let lib_cublas = open_global_lib(&cublas_candidates)
            .ok_or_else(|| "cuBLAS library (libcublas.so.12 / cublas64_12.dll) not found".to_string())?;

        let cu_graph_instantiate_flags = sym(&lib_cuda, &[b"cuGraphInstantiateWithFlags\0"]).ok();
        let cu_graph_instantiate_legacy = sym(&lib_cuda, &[b"cuGraphInstantiate_v2\0", b"cuGraphInstantiate\0"]).ok();

        Ok(CudaDriverApi {
            cu_driver_get_version: sym(&lib_cuda, &[b"cuDriverGetVersion\0"])?,
            cu_device_get_count,
            cu_device_get: sym(&lib_cuda, &[b"cuDeviceGet\0"])?,
            cu_device_get_name: sym(&lib_cuda, &[b"cuDeviceGetName\0"])?,
            cu_device_get_attribute: sym(&lib_cuda, &[b"cuDeviceGetAttribute\0"])?,
            cu_device_total_mem: sym(&lib_cuda, &[b"cuDeviceTotalMem_v2\0", b"cuDeviceTotalMem\0"])?,
            cu_device_primary_ctx_retain: sym(&lib_cuda, &[b"cuDevicePrimaryCtxRetain\0"])?,
            cu_device_primary_ctx_release: sym(
                &lib_cuda,
                &[b"cuDevicePrimaryCtxRelease_v2\0", b"cuDevicePrimaryCtxRelease\0"],
            )?,
            cu_ctx_set_current: sym(&lib_cuda, &[b"cuCtxSetCurrent\0"])?,
            cu_mem_get_info: sym(&lib_cuda, &[b"cuMemGetInfo_v2\0", b"cuMemGetInfo\0"])?,
            cu_mem_alloc: sym(&lib_cuda, &[b"cuMemAlloc_v2\0", b"cuMemAlloc\0"])?,
            cu_mem_free: sym(&lib_cuda, &[b"cuMemFree_v2\0", b"cuMemFree\0"])?,
            cu_mem_host_alloc: sym(&lib_cuda, &[b"cuMemHostAlloc\0"])?,
            cu_mem_free_host: sym(&lib_cuda, &[b"cuMemFreeHost\0"])?,
            cu_memcpy_htod: sym(&lib_cuda, &[b"cuMemcpyHtoD_v2\0", b"cuMemcpyHtoD\0"])?,
            cu_memcpy_dtoh: sym(&lib_cuda, &[b"cuMemcpyDtoH_v2\0", b"cuMemcpyDtoH\0"])?,
            cu_memcpy_htod_async: sym(&lib_cuda, &[b"cuMemcpyHtoDAsync_v2\0", b"cuMemcpyHtoDAsync\0"])?,
            cu_memcpy_dtoh_async: sym(&lib_cuda, &[b"cuMemcpyDtoHAsync_v2\0", b"cuMemcpyDtoHAsync\0"])?,
            cu_memset_d8_async: sym(&lib_cuda, &[b"cuMemsetD8Async\0"])?,
            cu_stream_create: sym(&lib_cuda, &[b"cuStreamCreate\0"])?,
            cu_stream_destroy: sym(&lib_cuda, &[b"cuStreamDestroy_v2\0", b"cuStreamDestroy\0"])?,
            cu_stream_synchronize: sym(&lib_cuda, &[b"cuStreamSynchronize\0"])?,
            cu_stream_begin_capture: sym(&lib_cuda, &[b"cuStreamBeginCapture_v2\0", b"cuStreamBeginCapture\0"])?,
            cu_stream_end_capture: sym(&lib_cuda, &[b"cuStreamEndCapture\0"])?,
            cu_graph_instantiate_flags,
            cu_graph_instantiate_legacy,
            cu_graph_launch: sym(&lib_cuda, &[b"cuGraphLaunch\0"])?,
            cu_graph_exec_destroy: sym(&lib_cuda, &[b"cuGraphExecDestroy\0"])?,
            cu_graph_destroy: sym(&lib_cuda, &[b"cuGraphDestroy\0"])?,
            cu_module_load_data: sym(&lib_cuda, &[b"cuModuleLoadData\0"])?,
            cu_module_unload: sym(&lib_cuda, &[b"cuModuleUnload\0"])?,
            cu_module_get_function: sym(&lib_cuda, &[b"cuModuleGetFunction\0"])?,
            cu_launch_kernel: sym(&lib_cuda, &[b"cuLaunchKernel\0"])?,
            cu_get_error_string: sym(&lib_cuda, &[b"cuGetErrorString\0"])?,

            cublas_create: sym(&lib_cublas, &[b"cublasCreate_v2\0"])?,
            cublas_destroy: sym(&lib_cublas, &[b"cublasDestroy_v2\0"])?,
            cublas_set_stream: sym(&lib_cublas, &[b"cublasSetStream_v2\0"])?,
            cublas_gemm_ex: sym(&lib_cublas, &[b"cublasGemmEx\0"])?,

            _lib_cuda: lib_cuda,
            _lib_cublas_lt: lib_cublas_lt,
            _lib_cublas: lib_cublas,
        })
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
static DRIVER_API: OnceLock<Result<CudaDriverApi, String>> = OnceLock::new();

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn driver_api() -> Result<&'static CudaDriverApi, &'static str> {
    DRIVER_API
        .get_or_init(load_driver_api)
        .as_ref()
        .map_err(|s| s.as_str())
}

/// Runtime probe of available NVIDIA CUDA GPUs. Returns `vec![]` cleanly on machines without CUDA.
pub fn probe_cuda_devices() -> Vec<CudaDeviceInfo> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let Ok(api) = driver_api() else {
            return Vec::new();
        };
        unsafe {
            let mut count: c_int = 0;
            if (api.cu_device_get_count)(&mut count) != CUDA_SUCCESS || count <= 0 {
                return Vec::new();
            }
            let mut out = Vec::with_capacity(count as usize);
            for idx in 0..count {
                let mut dev: CUdevice = 0;
                if (api.cu_device_get)(&mut dev, idx) != CUDA_SUCCESS {
                    continue;
                }
                let mut name_buf = [0i8; 128];
                let _ = (api.cu_device_get_name)(name_buf.as_mut_ptr(), 128, dev);
                let name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();

                let mut major: c_int = 0;
                let mut minor: c_int = 0;
                let mut sms: c_int = 0;
                let _ = (api.cu_device_get_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                );
                let _ = (api.cu_device_get_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                );
                let _ = (api.cu_device_get_attribute)(&mut sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);

                let mut total_mem: usize = 0;
                let _ = (api.cu_device_total_mem)(&mut total_mem, dev);

                let mut free_mem: usize = total_mem;
                let mut ctx: CUcontext = std::ptr::null_mut();
                if (api.cu_device_primary_ctx_retain)(&mut ctx, dev) == CUDA_SUCCESS {
                    if (api.cu_ctx_set_current)(ctx) == CUDA_SUCCESS {
                        let mut tot2: usize = 0;
                        let _ = (api.cu_mem_get_info)(&mut free_mem, &mut tot2);
                    }
                    let _ = (api.cu_device_primary_ctx_release)(dev);
                }

                out.push(CudaDeviceInfo {
                    index: idx as usize,
                    name,
                    compute_major: major,
                    compute_minor: minor,
                    sm_count: sms,
                    total_vram_bytes: total_mem as u64,
                    free_vram_bytes: free_mem as u64,
                });
            }
            out
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}
