use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(nvcc) = env::var("NVCC") {
        let p = PathBuf::from(nvcc);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(cuda_home) = env::var("CUDA_HOME").or_else(|_| env::var("CUDA_PATH")) {
        let p = Path::new(&cuda_home).join("bin").join(if cfg!(windows) {
            "nvcc.exe"
        } else {
            "nvcc"
        });
        if p.is_file() {
            return Some(p);
        }
    }
    let default_unix = Path::new("/usr/local/cuda/bin/nvcc");
    if default_unix.is_file() {
        return Some(default_unix.to_path_buf());
    }
    if let Ok(out) = Command::new(if cfg!(windows) { "where" } else { "which" })
        .arg("nvcc")
        .output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout);
        if let Some(line) = s.lines().next() {
            let p = PathBuf::from(line.trim());
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=cuda/laya_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/laya_kernels.ptx");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let out_bin = out_dir.join("laya_kernels.bin");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if target_os != "linux" && target_os != "windows" {
        fs::write(&out_bin, [0u8]).expect("write stub kernel blob");
        return;
    }

    let cu_src = Path::new("cuda/laya_kernels.cu");
    let ptx_src = Path::new("cuda/laya_kernels.ptx");

    if let Some(nvcc) = find_nvcc() {
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-gencode",
                "arch=compute_75,code=sm_75",
                "-gencode",
                "arch=compute_75,code=compute_75",
                "--fatbin",
            ])
            .arg(cu_src)
            .arg("-o")
            .arg(&out_bin)
            .status();

        if let Ok(st) = status
            && st.success()
            && out_bin.is_file()
        {
            return;
        }
    }

    // Fallback when building on a host without `nvcc` (e.g. AMD/Intel workstation): embed
    // null-terminated `compute_75` PTX text, which `cuModuleLoadData` JIT-loads on any NVIDIA GPU.
    let mut ptx = fs::read(ptx_src).expect("read cuda/laya_kernels.ptx fallback");
    if ptx.last().copied() != Some(0) {
        ptx.push(0);
    }
    fs::write(&out_bin, ptx).expect("write PTX fallback blob");
}
