//! Precompiled WGSL compute pipelines and explicit dynamic-uniform `BindGroupLayout`s.

use std::borrow::Cow;

fn bgl_entry_uniform_dyn() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_entry_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_bgl(device: &wgpu::Device, label: &str, read_flags: &[bool]) -> wgpu::BindGroupLayout {
    let mut entries = Vec::with_capacity(1 + read_flags.len());
    entries.push(bgl_entry_uniform_dyn());
    for (i, &ro) in read_flags.iter().enumerate() {
        entries.push(bgl_entry_storage((i + 1) as u32, ro));
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

pub struct WgpuPipelines {
    pub bgl_emb_ln: wgpu::BindGroupLayout,
    pub bgl_matmul: wgpu::BindGroupLayout,
    pub bgl_lora: wgpu::BindGroupLayout,
    pub bgl_rope: wgpu::BindGroupLayout,
    pub bgl_sdpa: wgpu::BindGroupLayout,
    pub bgl_add_ln: wgpu::BindGroupLayout,
    pub bgl_geglu: wgpu::BindGroupLayout,
    pub bgl_gather: wgpu::BindGroupLayout,
    pub bgl_post_head: wgpu::BindGroupLayout,

    pub emb_ln_q8: wgpu::ComputePipeline,
    pub q8_matmul_tiled: wgpu::ComputePipeline,
    pub q8_gemv: wgpu::ComputePipeline,
    pub f32_matmul_tiled: wgpu::ComputePipeline,
    pub f32_gemv: wgpu::ComputePipeline,
    pub lora_down: wgpu::ComputePipeline,
    pub lora_up_add: wgpu::ComputePipeline,
    pub rope_qkv: wgpu::ComputePipeline,
    pub sdpa_packed_dh64: wgpu::ComputePipeline,
    pub sdpa_packed: wgpu::ComputePipeline,
    pub sdpa_selective: wgpu::ComputePipeline,
    pub add_ln: wgpu::ComputePipeline,
    pub type_emb_ln: wgpu::ComputePipeline,
    pub geglu: wgpu::ComputePipeline,
    pub gelu_unary: wgpu::ComputePipeline,
    pub gather_xy: wgpu::ComputePipeline,
    pub scorer_ln: wgpu::ComputePipeline,
    pub scorer_gelu_linear2_mask: wgpu::ComputePipeline,
    pub logits_to_act_in: wgpu::ComputePipeline,
    pub act_head_out_softmax: wgpu::ComputePipeline,
}

impl WgpuPipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        // Explicit bind group layouts (all <= 7 storage buffers + 1 dynamic uniform buffer <= 8 limit)
        let bgl_emb_ln = make_bgl(device, "bgl_emb_ln", &[true, true, true, true, true, false, false]);
        let bgl_matmul = make_bgl(device, "bgl_matmul", &[true, true, true, false]);
        let bgl_lora = make_bgl(device, "bgl_lora", &[true, true, true, false, false]);
        let bgl_rope = make_bgl(device, "bgl_rope", &[true, true, false]);
        let bgl_sdpa = make_bgl(device, "bgl_sdpa", &[true, true, true, false]);
        let bgl_add_ln = make_bgl(device, "bgl_add_ln", &[false, true, true, true, true, true, false]);
        let bgl_geglu = make_bgl(device, "bgl_geglu", &[true, false]);
        let bgl_gather = make_bgl(device, "bgl_gather", &[true, true, true, false, false]);
        let bgl_post_head = make_bgl(device, "bgl_post_head", &[true, true, true, true, false, false]);

        let pl = |lbl: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(lbl),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            })
        };

        let pl_emb = pl("pl_emb_ln", &bgl_emb_ln);
        let pl_mm = pl("pl_matmul", &bgl_matmul);
        let pl_lora = pl("pl_lora", &bgl_lora);
        let pl_rope = pl("pl_rope", &bgl_rope);
        let pl_sdpa = pl("pl_sdpa", &bgl_sdpa);
        let pl_add_ln = pl("pl_add_ln", &bgl_add_ln);
        let pl_geglu = pl("pl_geglu", &bgl_geglu);
        let pl_gather = pl("pl_gather", &bgl_gather);
        let pl_post = pl("pl_post_head", &bgl_post_head);

        let load_mod = |lbl: &str, src: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(lbl),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(src)),
            })
        };

        let m_emb = load_mod("emb_ln.wgsl", include_str!("shaders/emb_ln.wgsl"));
        let m_q8 = load_mod("q8_matmul.wgsl", include_str!("shaders/q8_matmul.wgsl"));
        let m_f32 = load_mod("f32_matmul.wgsl", include_str!("shaders/f32_matmul.wgsl"));
        let m_lora = load_mod("lora_delta.wgsl", include_str!("shaders/lora_delta.wgsl"));
        let m_rope = load_mod("rope_qkv.wgsl", include_str!("shaders/rope_qkv.wgsl"));
        let m_sdpa = load_mod("sdpa.wgsl", include_str!("shaders/sdpa.wgsl"));
        let m_add_ln = load_mod("add_ln.wgsl", include_str!("shaders/add_ln.wgsl"));
        let m_geglu = load_mod("geglu.wgsl", include_str!("shaders/geglu.wgsl"));
        let m_gather = load_mod("gather_xy.wgsl", include_str!("shaders/gather_xy.wgsl"));
        let m_post = load_mod("post_head.wgsl", include_str!("shaders/post_head.wgsl"));

        Self {
            emb_ln_q8: make_pipeline(device, "emb_ln_q8", &pl_emb, &m_emb, "emb_ln_q8"),
            q8_matmul_tiled: make_pipeline(device, "q8_matmul_tiled", &pl_mm, &m_q8, "q8_matmul_tiled"),
            q8_gemv: make_pipeline(device, "q8_gemv", &pl_mm, &m_q8, "q8_gemv"),
            f32_matmul_tiled: make_pipeline(device, "f32_matmul_tiled", &pl_mm, &m_f32, "f32_matmul_tiled"),
            f32_gemv: make_pipeline(device, "f32_gemv", &pl_mm, &m_f32, "f32_gemv"),
            lora_down: make_pipeline(device, "lora_down", &pl_lora, &m_lora, "lora_down"),
            lora_up_add: make_pipeline(device, "lora_up_add", &pl_lora, &m_lora, "lora_up_add"),
            rope_qkv: make_pipeline(device, "rope_qkv", &pl_rope, &m_rope, "rope_qkv"),
            sdpa_packed_dh64: make_pipeline(
                device,
                "sdpa_packed_dh64",
                &pl_sdpa,
                &m_sdpa,
                "sdpa_packed_dh64",
            ),
            sdpa_packed: make_pipeline(device, "sdpa_packed", &pl_sdpa, &m_sdpa, "sdpa_packed"),
            sdpa_selective: make_pipeline(device, "sdpa_selective", &pl_sdpa, &m_sdpa, "sdpa_selective"),
            add_ln: make_pipeline(device, "add_ln", &pl_add_ln, &m_add_ln, "add_ln"),
            type_emb_ln: make_pipeline(device, "type_emb_ln", &pl_add_ln, &m_add_ln, "type_emb_ln"),
            geglu: make_pipeline(device, "geglu", &pl_geglu, &m_geglu, "geglu"),
            gelu_unary: make_pipeline(device, "gelu_unary", &pl_geglu, &m_geglu, "gelu_unary"),
            gather_xy: make_pipeline(device, "gather_xy", &pl_gather, &m_gather, "gather_xy"),
            scorer_ln: make_pipeline(device, "scorer_ln", &pl_post, &m_post, "scorer_ln"),
            scorer_gelu_linear2_mask: make_pipeline(
                device,
                "scorer_gelu_linear2_mask",
                &pl_post,
                &m_post,
                "scorer_gelu_linear2_mask",
            ),
            logits_to_act_in: make_pipeline(device, "logits_to_act_in", &pl_post, &m_post, "logits_to_act_in"),
            act_head_out_softmax: make_pipeline(
                device,
                "act_head_out_softmax",
                &pl_post,
                &m_post,
                "act_head_out_softmax",
            ),
            bgl_emb_ln,
            bgl_matmul,
            bgl_lora,
            bgl_rope,
            bgl_sdpa,
            bgl_add_ln,
            bgl_geglu,
            bgl_gather,
            bgl_post_head,
        }
    }
}
