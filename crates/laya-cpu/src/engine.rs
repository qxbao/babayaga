//! `CpuBackend`: Full ModernBERT / mmBERT + Decision Head + Selective Final Layer + Multi-LoRA
//! native CPU inference engine implementing `laya_core::LayaBackend`.

use crate::ops::{
    CpuWeight, apply_lora_delta_simd, eval_post_head_simd, fused_add_layernorm, fused_geglu,
    residual_add_inplace, rope_qkv_inplace, sdpa_packed_qkv, sdpa_selective,
};
use crate::pool::CpuThreadPool;
use crate::simd::{Q8ActBuffer, axpy_f32, is_tier_supported_on_host, layernorm_row_f32};
use laya_core::{
    ActHeadWeights, AttentionLayerType, CheckpointConfig, EmbeddingStore, EncoderConfig,
    ForwardBatch, ForwardOutput, LayaBackend, LayaError, LayaModelWeights, LoraAdapter,
    QuantFormat, Result, RopeTables, ScorerWeights, SimdTier, detect_simd_tier,
};
use std::sync::Mutex;

struct CpuEncoderLayer {
    attention_type: AttentionLayerType,
    sliding_window: usize,
    attn_norm_w: Option<Vec<f32>>,
    wqkv: CpuWeight,
    wo: CpuWeight,
    mlp_norm_w: Vec<f32>,
    wi: CpuWeight,
    wo2: CpuWeight,
}

impl CpuEncoderLayer {
    fn memory_bytes(&self) -> u64 {
        let an = self.attn_norm_w.as_ref().map_or(0, |v| v.len() * 4) as u64;
        let mn = (self.mlp_norm_w.len() * 4) as u64;
        an + mn
            + self.wqkv.memory_bytes()
            + self.wo.memory_bytes()
            + self.wi.memory_bytes()
            + self.wo2.memory_bytes()
    }
}

struct CpuDecisionHeadLayer {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    in_proj_w: CpuWeight,
    in_proj_b: Vec<f32>,
    out_proj_w: CpuWeight,
    out_proj_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    linear1_w: CpuWeight,
    linear1_b: Vec<f32>,
    linear2_w: CpuWeight,
    linear2_b: Vec<f32>,
}

impl CpuDecisionHeadLayer {
    fn memory_bytes(&self) -> u64 {
        let vecs = (self.norm1_w.len()
            + self.norm1_b.len()
            + self.in_proj_b.len()
            + self.out_proj_b.len()
            + self.norm2_w.len()
            + self.norm2_b.len()
            + self.linear1_b.len()
            + self.linear2_b.len())
            * 4;
        (vecs as u64)
            + self.in_proj_w.memory_bytes()
            + self.out_proj_w.memory_bytes()
            + self.linear1_w.memory_bytes()
            + self.linear2_w.memory_bytes()
    }
}

#[derive(Default)]
struct ForwardWorkspace {
    x: Vec<f32>,
    y: Vec<f32>,
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    wi_out: Vec<f32>,
    geglu: Vec<f32>,
    head_f1: Vec<f32>,
    x_sel: Vec<f32>,
    y_sel: Vec<f32>,
    q_sel: Vec<f32>,
    o_sel: Vec<f32>,
    f1_sel: Vec<f32>,
    pooled: Vec<f32>,
    markers: Vec<f32>,
    act_buf: Q8ActBuffer,
}

impl ForwardWorkspace {
    fn ensure_main(&mut self, m_rows: usize, d: usize, f_dim: usize, has_full_head: bool) {
        let md = m_rows * d;
        if self.x.len() < md {
            self.x.resize(md, 0.0);
        }
        if self.y.len() < md {
            self.y.resize(md, 0.0);
        }
        if self.qkv.len() < m_rows * 3 * d {
            self.qkv.resize(m_rows * 3 * d, 0.0);
        }
        if self.attn_out.len() < md {
            self.attn_out.resize(md, 0.0);
        }
        if self.wi_out.len() < m_rows * 2 * f_dim {
            self.wi_out.resize(m_rows * 2 * f_dim, 0.0);
        }
        if self.geglu.len() < m_rows * f_dim {
            self.geglu.resize(m_rows * f_dim, 0.0);
        }
        if has_full_head && self.head_f1.len() < m_rows * 4 * d {
            self.head_f1.resize(m_rows * 4 * d, 0.0);
        }
    }

    fn ensure_selective(&mut self, ms_rows: usize, d: usize) {
        let msd = ms_rows * d;
        if self.x_sel.len() < msd {
            self.x_sel.resize(msd, 0.0);
        }
        if self.y_sel.len() < msd {
            self.y_sel.resize(msd, 0.0);
        }
        if self.q_sel.len() < msd {
            self.q_sel.resize(msd, 0.0);
        }
        if self.o_sel.len() < msd {
            self.o_sel.resize(msd, 0.0);
        }
        if self.f1_sel.len() < ms_rows * 4 * d {
            self.f1_sel.resize(ms_rows * 4 * d, 0.0);
        }
    }

    fn ensure_outputs(&mut self, b_sz: usize, k_sz: usize, d: usize) {
        if self.pooled.len() < b_sz * d {
            self.pooled.resize(b_sz * d, 0.0);
        }
        if self.markers.len() < b_sz * k_sz * d {
            self.markers.resize(b_sz * k_sz * d, 0.0);
        }
    }
}

pub struct CpuBackend {
    enc_cfg: EncoderConfig,
    max_seq_len: usize,
    effective_quant: QuantFormat,
    simd_tier: SimdTier,
    force_full_head: bool,
    device_desc: String,
    resident_bytes: u64,
    pool: CpuThreadPool,

    embeddings: EmbeddingStore,
    emb_norm_w: Vec<f32>,
    layers: Vec<CpuEncoderLayer>,
    final_norm_w: Vec<f32>,
    rope: RopeTables,

    type_emb_w: Vec<f32>,
    type_emb_rows: usize,
    head_layers: Vec<CpuDecisionHeadLayer>,

    scorer: ScorerWeights,
    scorer_w1_f32: Vec<f32>,
    act_head: ActHeadWeights,
    act_w1_f32: Vec<f32>,

    workspaces: Mutex<Vec<ForwardWorkspace>>,
}

impl CpuBackend {
    /// Standard constructor for `laya-server` and CLI callers.
    /// Defaults `QuantFormat::Auto` -> `QuantFormat::Q8_0` and auto-detects SIMD tier + physical/big cores.
    pub fn load(
        cfg: &CheckpointConfig,
        weights: &LayaModelWeights,
        quant: QuantFormat,
        num_threads: Option<usize>,
    ) -> Result<Self> {
        Self::load_with_options(cfg, weights, quant, num_threads, None, false)
    }

    /// Extended constructor allowing explicit `SimdTier` selection (e.g. testing `Sse42` vs `Avx2Fma`
    /// vs `Scalar` on the same machine) and toggling selective final Decision Head optimization.
    pub fn load_with_options(
        cfg: &CheckpointConfig,
        weights: &LayaModelWeights,
        quant: QuantFormat,
        num_threads: Option<usize>,
        simd_override: Option<SimdTier>,
        force_full_head: bool,
    ) -> Result<Self> {
        let effective_quant = match quant {
            QuantFormat::Auto => QuantFormat::Q8_0,
            other => other,
        };

        let detected = detect_simd_tier();
        let simd_tier = match simd_override {
            Some(req) => {
                if !is_tier_supported_on_host(req) {
                    return Err(LayaError::Backend(format!(
                        "requested SIMD tier '{}' is not supported on this CPU",
                        req.as_str()
                    )));
                }
                req
            }
            None => detected,
        };

        let (pool, hw) = CpuThreadPool::new(num_threads)?;
        let enc_cfg = cfg.encoder.clone();
        let d = enc_cfg.hidden_size;

        let mut layers = Vec::with_capacity(weights.encoder_layers.len());
        for ly in &weights.encoder_layers {
            layers.push(CpuEncoderLayer {
                attention_type: ly.attention_type,
                sliding_window: ly.sliding_window,
                attn_norm_w: ly.attn_norm_w.clone(),
                wqkv: CpuWeight::from_linear(&ly.wqkv, effective_quant)?,
                wo: CpuWeight::from_linear(&ly.wo, effective_quant)?,
                mlp_norm_w: ly.mlp_norm_w.clone(),
                wi: CpuWeight::from_linear(&ly.wi, effective_quant)?,
                wo2: CpuWeight::from_linear(&ly.wo2, effective_quant)?,
            });
        }

        let mut head_layers = Vec::with_capacity(weights.head_layers.len());
        for hly in &weights.head_layers {
            head_layers.push(CpuDecisionHeadLayer {
                norm1_w: hly.norm1_w.clone(),
                norm1_b: hly.norm1_b.clone(),
                in_proj_w: CpuWeight::from_linear(&hly.in_proj_w, effective_quant)?,
                in_proj_b: hly.in_proj_b.clone(),
                out_proj_w: CpuWeight::from_linear(&hly.out_proj_w, effective_quant)?,
                out_proj_b: hly.out_proj_b.clone(),
                norm2_w: hly.norm2_w.clone(),
                norm2_b: hly.norm2_b.clone(),
                linear1_w: CpuWeight::from_linear(&hly.linear1_w, effective_quant)?,
                linear1_b: hly.linear1_b.clone(),
                linear2_w: CpuWeight::from_linear(&hly.linear2_w, effective_quant)?,
                linear2_b: hly.linear2_b.clone(),
            });
        }

        // Scorer and Action Head stay in exact FP32 (~3-5 MB) for zero calibration drift
        let scorer_w1_f32 = weights.scorer.w1.to_f32()?;
        let act_w1_f32 = weights.act_head.w1.to_f32()?;

        let max_seq_len = cfg
            .agent
            .max_len
            .max(1024)
            .min(enc_cfg.max_position_embeddings.max(512));
        let round_rope_fp16 = effective_quant != QuantFormat::Fp32;
        let rope = enc_cfg.precompute_rope_tables(max_seq_len, round_rope_fp16);

        let type_emb_rows = if d > 0 {
            (weights.type_emb_w.len() / d).max(1)
        } else {
            1
        };

        let mut resident_bytes = 0u64;
        resident_bytes += (weights.emb_norm_w.len() * 4) as u64;
        resident_bytes += (weights.final_norm_w.len() * 4) as u64;
        resident_bytes += (weights.type_emb_w.len() * 4) as u64;
        resident_bytes += ((rope.full_cos.len()
            + rope.full_sin.len()
            + rope.sliding_cos.len()
            + rope.sliding_sin.len())
            * 4) as u64;
        for ly in &layers {
            resident_bytes += ly.memory_bytes();
        }
        for hly in &head_layers {
            resident_bytes += hly.memory_bytes();
        }
        resident_bytes += ((scorer_w1_f32.len()
            + weights.scorer.ln_w.len()
            + weights.scorer.ln_b.len()
            + weights.scorer.b1.len()
            + weights.scorer.w2.len()
            + act_w1_f32.len()
            + weights.act_head.b1.len()
            + weights.act_head.w2.len()
            + weights.act_head.b2.len())
            * 4) as u64;

        let device_desc = format!(
            "{} ({}, {} threads on cores {:?}, quant={}, mmap_emb=true)",
            hw.cpu_model,
            simd_tier.as_str(),
            pool.num_threads(),
            pool.pinned_cores(),
            effective_quant.as_str(),
        );

        Ok(Self {
            enc_cfg,
            max_seq_len: cfg.agent.max_len,
            effective_quant,
            simd_tier,
            force_full_head,
            device_desc,
            resident_bytes,
            pool,
            embeddings: weights.embeddings.clone(),
            emb_norm_w: weights.emb_norm_w.clone(),
            layers,
            final_norm_w: weights.final_norm_w.clone(),
            rope,
            type_emb_w: weights.type_emb_w.clone(),
            type_emb_rows,
            head_layers,
            scorer: weights.scorer.clone(),
            scorer_w1_f32,
            act_head: weights.act_head.clone(),
            act_w1_f32,
            workspaces: Mutex::new(vec![ForwardWorkspace::default()]),
        })
    }

    pub fn simd_tier(&self) -> SimdTier {
        self.simd_tier
    }

    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn pinned_cores(&self) -> &[usize] {
        self.pool.pinned_cores()
    }

    pub fn quant_format(&self) -> QuantFormat {
        self.effective_quant
    }

    fn checkout_workspace(&self) -> ForwardWorkspace {
        self.workspaces
            .lock()
            .ok()
            .and_then(|mut v| v.pop())
            .unwrap_or_default()
    }

    fn checkin_workspace(&self, ws: ForwardWorkspace) {
        if let Ok(mut v) = self.workspaces.lock()
            && v.len() < 4
        {
            v.push(ws);
        }
    }

    fn run_forward_with_ws(
        &self,
        batch: &ForwardBatch<'_>,
        ws: &mut ForwardWorkspace,
    ) -> Result<ForwardOutput> {
        let b_sz = batch.batch_size;
        let l_sz = batch.seq_len;
        let k_sz = batch.num_markers;

        if b_sz == 0 {
            return Ok(ForwardOutput {
                logits: Vec::new(),
                act_probs: Vec::new(),
            });
        }
        if l_sz == 0 {
            return Err(LayaError::Backend("seq_len must be >= 1".into()));
        }
        if batch.input_ids.len() < b_sz * l_sz {
            return Err(LayaError::Backend("input_ids shorter than batch_size * seq_len".into()));
        }
        if batch.lens.len() < b_sz || batch.qtype.len() < b_sz {
            return Err(LayaError::Backend("lens or qtype shorter than batch_size".into()));
        }
        if batch.marker_pos.len() < b_sz * k_sz || batch.marker_mask.len() < b_sz * k_sz {
            return Err(LayaError::Backend(
                "marker_pos or marker_mask shorter than batch_size * num_markers".into(),
            ));
        }

        let d = self.enc_cfg.hidden_size;
        let f_dim = self.enc_cfg.intermediate_size;
        let h_enc = self.enc_cfg.num_attention_heads;
        let dh_enc = self.enc_cfg.head_dim;
        let eps = self.enc_cfg.norm_eps;
        let m_rows = b_sz * l_sz;
        let tier = self.simd_tier;

        let n_head = self.head_layers.len();
        let use_selective = !self.force_full_head && n_head > 0 && (k_sz + 1) < l_sz;
        let full_head_count = if use_selective {
            n_head - 1
        } else {
            n_head
        };

        ws.ensure_main(m_rows, d, f_dim, full_head_count > 0);
        ws.ensure_outputs(b_sz, k_sz, d);

        let dynamic_rope: Option<RopeTables> = if l_sz > self.rope.max_seq_len {
            Some(
                self.enc_cfg
                    .precompute_rope_tables(l_sz, self.effective_quant != QuantFormat::Fp32),
            )
        } else {
            None
        };
        let rope_ref = dynamic_rope.as_ref().unwrap_or(&self.rope);

        // 1. Gather ONLY the M active token rows from the mmap'd vocab table -> FP32 LayerNorm
        self.embeddings
            .gather_batch_f32(&batch.input_ids[..m_rows], &mut ws.x[..m_rows * d])?;

        {
            let x_ref = &ws.x[..m_rows * d];
            self.pool
                .par_row_chunks(&mut ws.y[..m_rows * d], m_rows, d, |m_start, y_chunk| {
                    let rows_here = y_chunk.len() / d;
                    for ml in 0..rows_here {
                        let xr = &x_ref[(m_start + ml) * d..(m_start + ml + 1) * d];
                        let yr = &mut y_chunk[ml * d..(ml + 1) * d];
                        layernorm_row_f32(xr, &self.emb_norm_w, None, eps, yr, tier);
                    }
                });
        }
        // In ModernBERT, initial residual stream X_0 = embeddings.norm(tok_embeddings(ids))
        ws.x[..m_rows * d].copy_from_slice(&ws.y[..m_rows * d]);

        if let Some(first_ly) = self.layers.first()
            && let Some(ref an0) = first_ly.attn_norm_w
        {
            let x_ref = &ws.x[..m_rows * d];
            self.pool
                .par_row_chunks(&mut ws.y[..m_rows * d], m_rows, d, |m_start, y_chunk| {
                    let rows_here = y_chunk.len() / d;
                    for ml in 0..rows_here {
                        let xr = &x_ref[(m_start + ml) * d..(m_start + ml + 1) * d];
                        let yr = &mut y_chunk[ml * d..(ml + 1) * d];
                        layernorm_row_f32(xr, an0, None, eps, yr, tier);
                    }
                });
        }

        // 2. Encoder Layers (Global & Sliding-Window Multi-Head Attention + RoPE + GeGLU + Multi-LoRA)
        let num_enc = self.layers.len();
        for (i, ly) in self.layers.iter().enumerate() {
            let lora_ly = batch.adapter.and_then(|ad: &LoraAdapter| ad.layers.get(i));

            // Wqkv
            ly.wqkv.linear(
                &ws.y[..m_rows * d],
                m_rows,
                None,
                false,
                &mut ws.qkv[..m_rows * 3 * d],
                &mut ws.act_buf,
                &self.pool,
                tier,
            );
            if let Some(ll) = lora_ly
                && let Some(ref delta) = ll.wqkv
            {
                apply_lora_delta_simd(
                    delta,
                    &ws.y[..m_rows * d],
                    &mut ws.qkv[..m_rows * 3 * d],
                    m_rows,
                    &self.pool,
                    tier,
                );
            }

            // Per-type Rotate-Half RoPE
            let (cos, sin) = rope_ref.cos_sin_for(ly.attention_type);
            rope_qkv_inplace(
                &mut ws.qkv[..m_rows * 3 * d],
                cos,
                sin,
                b_sz,
                l_sz,
                h_enc,
                dh_enc,
                &self.pool,
            );

            // Global / Sliding-Window SDPA
            sdpa_packed_qkv(
                &ws.qkv[..m_rows * 3 * d],
                &batch.lens[..b_sz],
                b_sz,
                l_sz,
                h_enc,
                dh_enc,
                ly.sliding_window,
                &mut ws.attn_out[..m_rows * d],
                &self.pool,
                tier,
            );

            // Wo
            ly.wo.linear(
                &ws.attn_out[..m_rows * d],
                m_rows,
                None,
                false,
                &mut ws.y[..m_rows * d],
                &mut ws.act_buf,
                &self.pool,
                tier,
            );
            if let Some(ll) = lora_ly
                && let Some(ref delta) = ll.wo
            {
                apply_lora_delta_simd(
                    delta,
                    &ws.attn_out[..m_rows * d],
                    &mut ws.y[..m_rows * d],
                    m_rows,
                    &self.pool,
                    tier,
                );
            }

            // Residual + mlp_norm
            {
                // Copy Wo output briefly into attn_out so ws.y can receive LN(ws.x + attn_out) without aliasing
                ws.attn_out[..m_rows * d].copy_from_slice(&ws.y[..m_rows * d]);
                fused_add_layernorm(
                    &mut ws.x[..m_rows * d],
                    &ws.attn_out[..m_rows * d],
                    None,
                    &ly.mlp_norm_w,
                    None,
                    eps,
                    &mut ws.y[..m_rows * d],
                    m_rows,
                    d,
                    &self.pool,
                    tier,
                );
            }

            // Wi -> exact erf-GeGLU
            ly.wi.linear(
                &ws.y[..m_rows * d],
                m_rows,
                None,
                false,
                &mut ws.wi_out[..m_rows * 2 * f_dim],
                &mut ws.act_buf,
                &self.pool,
                tier,
            );
            if let Some(ll) = lora_ly
                && let Some(ref delta) = ll.wi
            {
                apply_lora_delta_simd(
                    delta,
                    &ws.y[..m_rows * d],
                    &mut ws.wi_out[..m_rows * 2 * f_dim],
                    m_rows,
                    &self.pool,
                    tier,
                );
            }
            fused_geglu(
                &ws.wi_out[..m_rows * 2 * f_dim],
                &mut ws.geglu[..m_rows * f_dim],
                m_rows,
                f_dim,
                &self.pool,
            );

            // Wo2 -> Residual + next attn_norm (or final_norm)
            ly.wo2.linear(
                &ws.geglu[..m_rows * f_dim],
                m_rows,
                None,
                false,
                &mut ws.attn_out[..m_rows * d],
                &mut ws.act_buf,
                &self.pool,
                tier,
            );
            if let Some(ll) = lora_ly
                && let Some(ref delta) = ll.wo2
            {
                apply_lora_delta_simd(
                    delta,
                    &ws.geglu[..m_rows * f_dim],
                    &mut ws.attn_out[..m_rows * d],
                    m_rows,
                    &self.pool,
                    tier,
                );
            }

            let nxt_ln = if i + 1 < num_enc {
                self.layers[i + 1]
                    .attn_norm_w
                    .as_deref()
                    .unwrap_or(&self.final_norm_w)
            } else {
                &self.final_norm_w
            };
            fused_add_layernorm(
                &mut ws.x[..m_rows * d],
                &ws.attn_out[..m_rows * d],
                None,
                nxt_ln,
                None,
                eps,
                &mut ws.y[..m_rows * d],
                m_rows,
                d,
                &self.pool,
                tier,
            );
        }

        // 3. Decision Head (`type_emb` + Pre-Norm ReLU Transformer Layers + Selective Final Layer)
        let h_head = self.enc_cfg.decision_head_num_heads();
        let dh_head = self.enc_cfg.decision_head_dim();
        let head_eps = 1e-5f32;

        if n_head == 0 {
            for b in 0..b_sz {
                let qt = batch.qtype[b].clamp(0, (self.type_emb_rows as i32) - 1) as usize;
                let te = &self.type_emb_w[qt * d..(qt + 1) * d];
                let cls_src = &ws.y[(b * l_sz) * d..(b * l_sz + 1) * d];
                let cls_dst = &mut ws.pooled[b * d..(b + 1) * d];
                cls_dst.copy_from_slice(cls_src);
                axpy_f32(cls_dst, te, 1.0, tier);

                for k in 0..k_sz {
                    let pos = batch.marker_pos[b * k_sz + k].clamp(0, (l_sz as i32) - 1) as usize;
                    let m_src = &ws.y[(b * l_sz + pos) * d..(b * l_sz + pos + 1) * d];
                    let m_dst = &mut ws.markers[(b * k_sz + k) * d..(b * k_sz + k + 1) * d];
                    m_dst.copy_from_slice(m_src);
                    axpy_f32(m_dst, te, 1.0, tier);
                }
            }
        } else {
            // Head entry: X = encoder_final_norm_out + type_emb[qtype], Y = LN(X, head[0].norm1)
            let h0 = &self.head_layers[0];
            ws.x[..m_rows * d].copy_from_slice(&ws.y[..m_rows * d]);
            {
                let x_slice = &mut ws.x[..m_rows * d];
                let y_slice = &mut ws.y[..m_rows * d];
                for b in 0..b_sz {
                    let qt = batch.qtype[b].clamp(0, (self.type_emb_rows as i32) - 1) as usize;
                    let te = &self.type_emb_w[qt * d..(qt + 1) * d];
                    for l in 0..l_sz {
                        let row = b * l_sz + l;
                        let xr = &mut x_slice[row * d..(row + 1) * d];
                        let yr = &mut y_slice[row * d..(row + 1) * d];
                        axpy_f32(xr, te, 1.0, tier);
                        layernorm_row_f32(xr, &h0.norm1_w, Some(&h0.norm1_b), head_eps, yr, tier);
                    }
                }
            }

            // Full Decision Head layers (layer 0 when selective; all layers when non-selective)
            for j in 0..full_head_count {
                let h = &self.head_layers[j];
                h.in_proj_w.linear(
                    &ws.y[..m_rows * d],
                    m_rows,
                    Some(&h.in_proj_b),
                    false,
                    &mut ws.qkv[..m_rows * 3 * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );
                sdpa_packed_qkv(
                    &ws.qkv[..m_rows * 3 * d],
                    &batch.lens[..b_sz],
                    b_sz,
                    l_sz,
                    h_head,
                    dh_head,
                    0,
                    &mut ws.attn_out[..m_rows * d],
                    &self.pool,
                    tier,
                );
                // Write out_proj into qkv[..M*D] scratch to avoid aliasing ws.y
                h.out_proj_w.linear(
                    &ws.attn_out[..m_rows * d],
                    m_rows,
                    None,
                    false,
                    &mut ws.qkv[..m_rows * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );
                fused_add_layernorm(
                    &mut ws.x[..m_rows * d],
                    &ws.qkv[..m_rows * d],
                    Some(&h.out_proj_b),
                    &h.norm2_w,
                    Some(&h.norm2_b),
                    head_eps,
                    &mut ws.y[..m_rows * d],
                    m_rows,
                    d,
                    &self.pool,
                    tier,
                );

                // FFN: ReLU(Y @ linear1 + b1) @ linear2 + b2
                h.linear1_w.linear(
                    &ws.y[..m_rows * d],
                    m_rows,
                    Some(&h.linear1_b),
                    true,
                    &mut ws.head_f1[..m_rows * 4 * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );
                h.linear2_w.linear(
                    &ws.head_f1[..m_rows * 4 * d],
                    m_rows,
                    None,
                    false,
                    &mut ws.attn_out[..m_rows * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );

                if j + 1 < n_head {
                    let nxt = &self.head_layers[j + 1];
                    fused_add_layernorm(
                        &mut ws.x[..m_rows * d],
                        &ws.attn_out[..m_rows * d],
                        Some(&h.linear2_b),
                        &nxt.norm1_w,
                        Some(&nxt.norm1_b),
                        head_eps,
                        &mut ws.y[..m_rows * d],
                        m_rows,
                        d,
                        &self.pool,
                        tier,
                    );
                } else {
                    residual_add_inplace(
                        &mut ws.x[..m_rows * d],
                        &ws.attn_out[..m_rows * d],
                        Some(&h.linear2_b),
                        m_rows,
                        d,
                        &self.pool,
                        tier,
                    );
                }
            }

            if !use_selective {
                for b in 0..b_sz {
                    ws.pooled[b * d..(b + 1) * d]
                        .copy_from_slice(&ws.x[(b * l_sz) * d..(b * l_sz + 1) * d]);
                    for k in 0..k_sz {
                        let pos = batch.marker_pos[b * k_sz + k].clamp(0, (l_sz as i32) - 1) as usize;
                        ws.markers[(b * k_sz + k) * d..(b * k_sz + k + 1) * d]
                            .copy_from_slice(&ws.x[(b * l_sz + pos) * d..(b * l_sz + pos + 1) * d]);
                    }
                }
            } else {
                // Selective final Decision Head layer: project K,V over all M tokens, but run Q,
                // SDPA, out_proj, norm2, linear1, and linear2 ONLY on S = 1 + K ([CLS] + markers)!
                let h_last = &self.head_layers[n_head - 1];
                let sel_len = 1 + k_sz;
                let ms_rows = b_sz * sel_len;
                ws.ensure_selective(ms_rows, d);

                // Project K, V (`rows D..3*D` of `in_proj_w` + `in_proj_b[D..3*D]`) into `ws.qkv[..M*2*D]`
                h_last.in_proj_w.linear_subrows(
                    &ws.y[..m_rows * d],
                    m_rows,
                    Some(&h_last.in_proj_b),
                    false,
                    d,
                    3 * d,
                    &mut ws.qkv[..m_rows * 2 * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );

                // Gather [CLS] (pos 0) + K option markers from X and Y
                for b in 0..b_sz {
                    let s0 = (b * sel_len) * d;
                    let src0 = (b * l_sz) * d;
                    ws.x_sel[s0..s0 + d].copy_from_slice(&ws.x[src0..src0 + d]);
                    ws.y_sel[s0..s0 + d].copy_from_slice(&ws.y[src0..src0 + d]);
                    for k in 0..k_sz {
                        let pos = batch.marker_pos[b * k_sz + k].clamp(0, (l_sz as i32) - 1) as usize;
                        let sd = (b * sel_len + 1 + k) * d;
                        let sr = (b * l_sz + pos) * d;
                        ws.x_sel[sd..sd + d].copy_from_slice(&ws.x[sr..sr + d]);
                        ws.y_sel[sd..sd + d].copy_from_slice(&ws.y[sr..sr + d]);
                    }
                }

                // Project Q_sel (`rows 0..D` of `in_proj_w` + `in_proj_b[0..D]`) ONLY for MS rows!
                h_last.in_proj_w.linear_subrows(
                    &ws.y_sel[..ms_rows * d],
                    ms_rows,
                    Some(&h_last.in_proj_b),
                    false,
                    0,
                    d,
                    &mut ws.q_sel[..ms_rows * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );

                sdpa_selective(
                    &ws.q_sel[..ms_rows * d],
                    &ws.qkv[..m_rows * 2 * d],
                    &batch.lens[..b_sz],
                    b_sz,
                    sel_len,
                    l_sz,
                    h_head,
                    dh_head,
                    &mut ws.o_sel[..ms_rows * d],
                    &self.pool,
                    tier,
                );

                // out_proj -> X_sel += out + out_b -> Y_sel = norm2(X_sel)
                h_last.out_proj_w.linear(
                    &ws.o_sel[..ms_rows * d],
                    ms_rows,
                    None,
                    false,
                    &mut ws.q_sel[..ms_rows * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );
                fused_add_layernorm(
                    &mut ws.x_sel[..ms_rows * d],
                    &ws.q_sel[..ms_rows * d],
                    Some(&h_last.out_proj_b),
                    &h_last.norm2_w,
                    Some(&h_last.norm2_b),
                    head_eps,
                    &mut ws.y_sel[..ms_rows * d],
                    ms_rows,
                    d,
                    &self.pool,
                    tier,
                );

                // FFN on MS rows ONLY
                h_last.linear1_w.linear(
                    &ws.y_sel[..ms_rows * d],
                    ms_rows,
                    Some(&h_last.linear1_b),
                    true,
                    &mut ws.f1_sel[..ms_rows * 4 * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );
                h_last.linear2_w.linear(
                    &ws.f1_sel[..ms_rows * 4 * d],
                    ms_rows,
                    None,
                    false,
                    &mut ws.o_sel[..ms_rows * d],
                    &mut ws.act_buf,
                    &self.pool,
                    tier,
                );
                residual_add_inplace(
                    &mut ws.x_sel[..ms_rows * d],
                    &ws.o_sel[..ms_rows * d],
                    Some(&h_last.linear2_b),
                    ms_rows,
                    d,
                    &self.pool,
                    tier,
                );

                for b in 0..b_sz {
                    let cls_off = (b * sel_len) * d;
                    ws.pooled[b * d..(b + 1) * d]
                        .copy_from_slice(&ws.x_sel[cls_off..cls_off + d]);
                    for k in 0..k_sz {
                        let mk_off = (b * sel_len + 1 + k) * d;
                        ws.markers[(b * k_sz + k) * d..(b * k_sz + k + 1) * d]
                            .copy_from_slice(&ws.x_sel[mk_off..mk_off + d]);
                    }
                }
            }
        }

        // 4. Post-Head: Scorer + Mask + Softmax/Entropy/Top2 + Action Head + Softmax
        Ok(eval_post_head_simd(
            &ws.pooled[..b_sz * d],
            &ws.markers[..b_sz * k_sz * d],
            &batch.marker_mask[..b_sz * k_sz],
            b_sz,
            k_sz,
            d,
            &self.scorer,
            &self.scorer_w1_f32,
            &self.act_head,
            &self.act_w1_f32,
            tier,
        ))
    }
}

impl LayaBackend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn device_info(&self) -> String {
        self.device_desc.clone()
    }

    fn max_len(&self) -> usize {
        self.max_seq_len
    }

    fn memory_bytes(&self) -> u64 {
        self.resident_bytes
    }

    fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
        let mut ws = self.checkout_workspace();
        let res = self.run_forward_with_ws(batch, &mut ws);
        self.checkin_workspace(ws);
        res
    }

    fn warmup(&self) -> Result<()> {
        let ids = [0i32, 1, 2, 0];
        let lens = [4i32];
        let marker_pos = [1i32, 2];
        let marker_mask = [1u8, 1];
        let qtype = [2i32];
        let dummy = ForwardBatch {
            input_ids: &ids,
            lens: &lens,
            marker_pos: &marker_pos,
            marker_mask: &marker_mask,
            qtype: &qtype,
            batch_size: 1,
            seq_len: 4,
            num_markers: 2,
            adapter: None,
        };
        let _ = self.forward(&dummy)?;
        Ok(())
    }
}
