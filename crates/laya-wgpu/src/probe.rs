//! Safe, non-panicking WebGPU / Vulkan / Metal / DX12 adapter discovery & hardware ranking.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u32,
    pub is_software: bool,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn device_type_rank(dt: wgpu::DeviceType) -> u8 {
    match dt {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn format_device_type(dt: wgpu::DeviceType) -> &'static str {
    match dt {
        wgpu::DeviceType::DiscreteGpu => "DiscreteGpu",
        wgpu::DeviceType::IntegratedGpu => "IntegratedGpu",
        wgpu::DeviceType::VirtualGpu => "VirtualGpu",
        wgpu::DeviceType::Cpu => "Cpu",
        wgpu::DeviceType::Other => "Other",
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn format_backend(b: wgpu::Backend) -> &'static str {
    match b {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Dx12 => "Dx12",
        wgpu::Backend::Gl => "Gl",
        wgpu::Backend::BrowserWebGpu => "BrowserWebGpu",
        wgpu::Backend::Empty => "Empty",
    }
}

/// Enumerate available `wgpu` adapters without ever panicking on headless servers lacking Vulkan/GPU.
/// Note: By default, software CPU rasterizers (`llvmpipe` / `lavapipe`) are marked `is_software = true`
/// and sorted after physical GPUs (`DiscreteGpu`, `IntegratedGpu`).
#[cfg(not(target_arch = "wasm32"))]
pub fn probe_wgpu_adapters() -> Vec<WgpuAdapterInfo> {
    let res = std::panic::catch_unwind(|| {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            ..Default::default()
        });
        let mut adapters = instance.enumerate_adapters(
            wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        );
        adapters.sort_by_key(|a| device_type_rank(a.get_info().device_type));
        adapters
            .into_iter()
            .enumerate()
            .map(|(idx, adapter)| {
                let info = adapter.get_info();
                let limits = adapter.limits();
                let lower_name = info.name.to_ascii_lowercase();
                let is_software = info.device_type == wgpu::DeviceType::Cpu
                    || lower_name.contains("llvmpipe")
                    || lower_name.contains("lavapipe")
                    || lower_name.contains("swiftshader");
                WgpuAdapterInfo {
                    index: idx,
                    name: info.name,
                    vendor: info.vendor,
                    device: info.device,
                    device_type: format_device_type(info.device_type).to_string(),
                    backend: format_backend(info.backend).to_string(),
                    driver: info.driver,
                    driver_info: info.driver_info,
                    max_buffer_size: limits.max_buffer_size,
                    max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                    is_software,
                }
            })
            .collect::<Vec<_>>()
    });
    res.unwrap_or_default()
}

#[cfg(target_arch = "wasm32")]
pub fn probe_wgpu_adapters() -> Vec<WgpuAdapterInfo> {
    Vec::new()
}
