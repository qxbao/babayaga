//! Runtime hardware, SIMD ISA tier, x86 physical-core, ARM64 Big.LITTLE performance-core,
//! system RAM, and dynamic NVIDIA `libcuda` GPU discovery.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimdTier {
    AvxVnni,
    Avx2Fma,
    Sse42,
    Arm64DotProd,
    Arm64Neon,
    WasmSimd128,
    Scalar,
}

impl SimdTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AvxVnni => "x86_64 AVX-VNNI + AVX2 + FMA",
            Self::Avx2Fma => "x86_64 AVX2 + FMA + F16C",
            Self::Sse42 => "x86_64 SSE4.2 / SSSE3 (portable baseline)",
            Self::Arm64DotProd => "ARM64 NEON + DotProd (sdot)",
            Self::Arm64Neon => "ARM64 NEON",
            Self::WasmSimd128 => "WASM simd128",
            Self::Scalar => "Portable Scalar",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaDeviceSummary {
    pub index: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareReport {
    pub os: String,
    pub arch: String,
    pub cpu_model: String,
    pub simd_tier: SimdTier,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub performance_core_ids: Vec<usize>,
    pub recommended_threads: usize,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub cuda_devices: Vec<CudaDeviceSummary>,
}

pub fn detect_simd_tier() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    {
        // Note: check AVX2+FMA first; AVX-VNNI is queried via CPUID leaf 7 subleaf 1 EAX bit 4
        // so it compiles cleanly on every Rust 1.85+ toolchain without unstable stdarch flags.
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if x86_has_avx_vnni() {
                return SimdTier::AvxVnni;
            }
            return SimdTier::Avx2Fma;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return SimdTier::Sse42;
        }
        return SimdTier::Scalar;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return SimdTier::Arm64DotProd;
        }
        return SimdTier::Arm64Neon;
    }

    #[cfg(target_arch = "wasm32")]
    {
        #[cfg(target_feature = "simd128")]
        {
            return SimdTier::WasmSimd128;
        }
        #[cfg(not(target_feature = "simd128"))]
        {
            return SimdTier::Scalar;
        }
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    {
        SimdTier::Scalar
    }
}

#[cfg(target_arch = "x86_64")]
fn x86_has_avx_vnni() -> bool {
    let max_leaf = core::arch::x86_64::__cpuid(0).eax;
    if max_leaf < 7 {
        return false;
    }
    let leaf7_0 = core::arch::x86_64::__cpuid_count(7, 0);
    if leaf7_0.eax < 1 {
        return false;
    }
    let leaf7_1 = core::arch::x86_64::__cpuid_count(7, 1);
    (leaf7_1.eax & (1 << 4)) != 0
}

pub fn probe_hardware() -> HardwareReport {
    let simd_tier = detect_simd_tier();

    #[cfg(target_arch = "wasm32")]
    {
        return HardwareReport {
            os: "wasm32".into(),
            arch: "wasm32".into(),
            cpu_model: "WebAssembly Runtime".into(),
            simd_tier,
            logical_cores: 1,
            physical_cores: 1,
            performance_core_ids: vec![0],
            recommended_threads: 1,
            total_ram_bytes: 0,
            available_ram_bytes: 0,
            cuda_devices: Vec::new(),
        };
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cpu_model = detect_cpu_model_native();
        let (physical_cores, perf_ids) = detect_core_topology_native(logical_cores);
        let recommended_threads = if !perf_ids.is_empty() && perf_ids.len() < logical_cores {
            perf_ids.len().min(physical_cores).max(1)
        } else {
            physical_cores.max(1)
        };
        let (total_ram_bytes, available_ram_bytes) = detect_memory_bytes_native();
        let cuda_devices = probe_cuda_driver_devices();

        HardwareReport {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_model,
            simd_tier,
            logical_cores,
            physical_cores,
            performance_core_ids: perf_ids,
            recommended_threads,
            total_ram_bytes,
            available_ram_bytes,
            cuda_devices,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_cpu_model_native() -> String {
    if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
        for key in ["model name", "Hardware", "Processor", "uarch"] {
            for line in cpuinfo.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case(key)
                    && !v.trim().is_empty()
                {
                    return v.trim().to_string();
                }
            }
        }
    }
    format!("{} CPU", std::env::consts::ARCH)
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_core_topology_native(logical_cores: usize) -> (usize, Vec<usize>) {
    use std::collections::HashSet;

    let mut phys_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut first_cpu_per_phys: Vec<(usize, u64)> = Vec::new();
    let mut seen_phys_for_list: HashSet<(usize, usize)> = HashSet::new();
    let mut freq_per_cpu: Vec<(usize, u64)> = Vec::new();

    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        let mut cpu_ids: Vec<usize> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name();
                let s = name.to_str()?;
                s.strip_prefix("cpu")?.parse::<usize>().ok()
            })
            .collect();
        cpu_ids.sort_unstable();

        for cpu_id in cpu_ids {
            let base = format!("/sys/devices/system/cpu/cpu{cpu_id}");
            let online = std::fs::read_to_string(format!("{base}/online"))
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(1);
            if online == 0 {
                continue;
            }
            let max_freq = std::fs::read_to_string(format!("{base}/cpufreq/cpuinfo_max_freq"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            freq_per_cpu.push((cpu_id, max_freq));

            let pkg = std::fs::read_to_string(format!("{base}/topology/physical_package_id"))
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok());
            let core = std::fs::read_to_string(format!("{base}/topology/core_id"))
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok());

            if let (Some(p), Some(c)) = (pkg, core) {
                phys_pairs.insert((p, c));
                if seen_phys_for_list.insert((p, c)) {
                    first_cpu_per_phys.push((cpu_id, max_freq));
                }
            }
        }
    }

    // Detect heterogeneous Big.LITTLE / P+E frequency clusters (e.g. LG V50 SM8150:
    // cpu0..3 = 1.78 GHz A55 efficiency cores, cpu4..6 = 2.42 GHz A76 Gold, cpu7 = 2.84 GHz Prime).
    if freq_per_cpu.len() >= 2 {
        let min_f = freq_per_cpu.iter().map(|&(_, f)| f).min().unwrap_or(0);
        let max_f = freq_per_cpu.iter().map(|&(_, f)| f).max().unwrap_or(0);
        // If max frequency exceeds min frequency by >15%, exclude the lowest efficiency cluster!
        if min_f > 0 && max_f > (min_f * 115) / 100 {
            let cutoff = (min_f * 110) / 100;
            let big_cores: Vec<usize> = freq_per_cpu
                .iter()
                .filter(|&&(_, f)| f >= cutoff)
                .map(|&(id, _)| id)
                .collect();
            if !big_cores.is_empty() {
                return (big_cores.len(), big_cores);
            }
        }
    }

    if !phys_pairs.is_empty() {
        let phys_cpus: Vec<usize> = first_cpu_per_phys.into_iter().map(|(id, _)| id).collect();
        return (phys_pairs.len(), phys_cpus);
    }

    let all: Vec<usize> = (0..logical_cores).collect();
    (logical_cores, all)
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_memory_bytes_native() -> (u64, u64) {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = parse_kb(rest);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = parse_kb(rest);
            }
        }
    }
    (total_kb * 1024, avail_kb * 1024)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_kb(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(0)
}

/// Pin the calling OS worker thread to `cpu_ids` on Linux/Android (`sched_setaffinity`), e.g. to
/// keep ARM64 Big.LITTLE inference strictly on Cortex-A76 performance cores (`cpu4..7`).
pub fn pin_current_thread_to_cpus(cpu_ids: &[usize]) -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if cpu_ids.is_empty() {
            return false;
        }
        unsafe {
            let mut set: libc::cpu_set_t = core::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            let mut count = 0usize;
            for &id in cpu_ids {
                if id < 1024 {
                    libc::CPU_SET(id, &mut set);
                    count += 1;
                }
            }
            if count == 0 {
                return false;
            }
            libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = cpu_ids;
        false
    }
}

/// Zero-link-dependency NVIDIA CUDA driver probe (`libcuda.so.1` / `nvcuda.dll`): gracefully
/// returns an empty `Vec` on AMD/Intel/ARM/CPU-only systems with no NVIDIA driver installed.
#[cfg(not(target_arch = "wasm32"))]
pub fn probe_cuda_driver_devices() -> Vec<CudaDeviceSummary> {
    if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES")
        && (vis.trim().is_empty() || vis.trim() == "-1" || vis.trim().eq_ignore_ascii_case("none"))
    {
        return Vec::new();
    }

    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &["nvcuda.dll"]
    } else {
        &["libcuda.so.1", "libcuda.so"]
    };

    let lib = candidates
        .iter()
        .find_map(|name| unsafe { libloading::Library::new(name).ok() });
    let Some(lib) = lib else {
        return Vec::new();
    };

    unsafe {
        type CuInit = unsafe extern "C" fn(u32) -> i32;
        type CuDeviceGetCount = unsafe extern "C" fn(*mut i32) -> i32;
        type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
        type CuDeviceGetName = unsafe extern "C" fn(*mut u8, i32, i32) -> i32;
        type CuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
        type CuDeviceTotalMem = unsafe extern "C" fn(*mut usize, i32) -> i32;
        type CuCtxCreate = unsafe extern "C" fn(*mut *mut core::ffi::c_void, u32, i32) -> i32;
        type CuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
        type CuCtxDestroy = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;

        let Ok(cu_init) = lib.get::<CuInit>(b"cuInit\0") else {
            return Vec::new();
        };
        if cu_init(0) != 0 {
            return Vec::new();
        }
        let Ok(cu_count) = lib.get::<CuDeviceGetCount>(b"cuDeviceGetCount\0") else {
            return Vec::new();
        };
        let mut count = 0i32;
        if cu_count(&mut count) != 0 || count <= 0 {
            return Vec::new();
        }

        let Ok(cu_dev_get) = lib.get::<CuDeviceGet>(b"cuDeviceGet\0") else {
            return Vec::new();
        };
        let Ok(cu_dev_name) = lib.get::<CuDeviceGetName>(b"cuDeviceGetName\0") else {
            return Vec::new();
        };
        let Ok(cu_dev_attr) = lib.get::<CuDeviceGetAttribute>(b"cuDeviceGetAttribute\0") else {
            return Vec::new();
        };
        let cu_total_mem = lib
            .get::<CuDeviceTotalMem>(b"cuDeviceTotalMem_v2\0")
            .or_else(|_| lib.get::<CuDeviceTotalMem>(b"cuDeviceTotalMem\0"))
            .ok();
        let cu_ctx_create = lib
            .get::<CuCtxCreate>(b"cuCtxCreate_v2\0")
            .or_else(|_| lib.get::<CuCtxCreate>(b"cuCtxCreate\0"))
            .ok();
        let cu_mem_info = lib
            .get::<CuMemGetInfo>(b"cuMemGetInfo_v2\0")
            .or_else(|_| lib.get::<CuMemGetInfo>(b"cuMemGetInfo\0"))
            .ok();
        let cu_ctx_destroy = lib
            .get::<CuCtxDestroy>(b"cuCtxDestroy_v2\0")
            .or_else(|_| lib.get::<CuCtxDestroy>(b"cuCtxDestroy\0"))
            .ok();

        const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
        const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

        let mut out = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let mut dev = 0i32;
            if cu_dev_get(&mut dev, idx) != 0 {
                continue;
            }
            let mut name_buf = [0u8; 128];
            let _ = cu_dev_name(name_buf.as_mut_ptr(), name_buf.len() as i32, dev);
            let nul = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            let name = String::from_utf8_lossy(&name_buf[..nul]).trim().to_string();

            let mut major = 0i32;
            let mut minor = 0i32;
            let _ = cu_dev_attr(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
            let _ = cu_dev_attr(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

            let mut total_bytes = 0usize;
            if let Some(ref f_tot) = cu_total_mem {
                let _ = f_tot(&mut total_bytes, dev);
            }

            let mut free_bytes = total_bytes;
            if let (Some(f_create), Some(f_info), Some(f_destroy)) =
                (&cu_ctx_create, &cu_mem_info, &cu_ctx_destroy)
            {
                let mut ctx: *mut core::ffi::c_void = core::ptr::null_mut();
                if f_create(&mut ctx, 0, dev) == 0 && !ctx.is_null() {
                    let mut f_mem = 0usize;
                    let mut t_mem = 0usize;
                    if f_info(&mut f_mem, &mut t_mem) == 0 {
                        free_bytes = f_mem;
                        if total_bytes == 0 {
                            total_bytes = t_mem;
                        }
                    }
                    let _ = f_destroy(ctx);
                }
            }

            out.push(CudaDeviceSummary {
                index: idx as usize,
                name,
                compute_capability: (major, minor),
                total_vram_bytes: total_bytes as u64,
                free_vram_bytes: free_bytes as u64,
            });
        }
        out
    }
}
