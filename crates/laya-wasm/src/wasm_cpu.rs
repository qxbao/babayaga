//! Compact single-threaded `Q8_0` WASM SIMD128 + scalar CPU fallback backend for browsers
//! without WebGPU (requires zero `SharedArrayBuffer` / COOP-COEP headers).

use laya_core::{
    AttentionLayerType, CheckpointConfig, EmbeddingStore, ForwardBatch, ForwardOutput, LayaBackend,
    LayaError, LayaModelWeights, LoraLinearDelta, QuantQ8_0, Result, RopeTables, erf_f32,
    eval_post_head_f32, gelu_erf_f32,
};

struct CpuEncLayer {
    attention_type: AttentionLayerType,
    sliding_window: usize,
    attn_norm_w: Option<Vec<f32>>,
    wqkv: QuantQ8_0,
    wo: QuantQ8_0,
    mlp_norm_w: Vec<f32>,
    wi: QuantQ8_0,
    wo2: QuantQ8_0,
}

struct CpuHeadLayer {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    in_proj_w: QuantQ8_0,
    in_proj_b: Vec<f32>,
    out_proj_w: QuantQ8_0,
    out_proj_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    linear1_w: QuantQ8_0,
    linear1_b: Vec<f32>,
    linear2_w: QuantQ8_0,
    linear2_b: Vec<f32>,
}

pub struct WasmCpuFallbackBackend {
    cfg: CheckpointConfig,
    max_seq_len: usize,
    rope: RopeTables,
    embeddings: EmbeddingStore,
    emb_norm_w: Vec<f32>,
    encoder_layers: Vec<CpuEncLayer>,
    final_norm_w: Vec<f32>,
    type_emb_w: Vec<f32>,
    head_layers: Vec<CpuHeadLayer>,
    scorer: laya_core::ScorerWeights,
    scorer_w1_f32: Vec<f32>,
    act_head: laya_core::ActHeadWeights,
    act_w1_f32: Vec<f32>,
    mem_bytes: u64,
}

#[inline]
fn dot_q8_row(q: &QuantQ8_0, row: usize, x_padded: &[f32]) -> f32 {
    let bpr = q.blocks_per_row;
    let mut total = 0.0f32;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        for b in 0..bpr {
            let scale = q.scales[row * bpr + b];
            let q_off = (row * bpr + b) * 32;
            let x_off = b * 32;
            let mut acc_v = f32x4_splat(0.0);
            for chunk in 0..8 {
                let qi = q_off + chunk * 4;
                let xi = x_off + chunk * 4;
                let qv = f32x4(
                    q.qs[qi] as f32,
                    q.qs[qi + 1] as f32,
                    q.qs[qi + 2] as f32,
                    q.qs[qi + 3] as f32,
                );
                // SAFETY: `x_padded` has length `bpr * 32`, so `xi + 4 <= x_padded.len()`.
                let xv = unsafe { v128_load(x_padded.as_ptr().add(xi) as *const v128) };
                acc_v = f32x4_add(acc_v, f32x4_mul(qv, xv));
            }
            let sum4 = f32x4_extract_lane::<0>(acc_v)
                + f32x4_extract_lane::<1>(acc_v)
                + f32x4_extract_lane::<2>(acc_v)
                + f32x4_extract_lane::<3>(acc_v);
            total += sum4 * scale;
        }
        return total;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for b in 0..bpr {
            let scale = q.scales[row * bpr + b];
            let q_off = (row * bpr + b) * 32;
            let x_off = b * 32;
            let mut blk = 0.0f32;
            for j in 0..32 {
                blk += (q.qs[q_off + j] as f32) * x_padded[x_off + j];
            }
            total += blk * scale;
        }
        total
    }
}

fn matmul_q8(
    x: &[f32],
    m: usize,
    w: &QuantQ8_0,
    bias: Option<&[f32]>,
    relu: bool,
    out: &mut [f32],
) {
    let k = w.cols;
    let n = w.rows;
    let mut x_pad = vec![0.0f32; w.cols_padded];
    for r in 0..m {
        x_pad[0..k].copy_from_slice(&x[r * k..(r + 1) * k]);
        for t in k..w.cols_padded {
            x_pad[t] = 0.0;
        }
        let out_row = &mut out[r * n..(r + 1) * n];
        for c in 0..n {
            let mut v = dot_q8_row(w, c, &x_pad);
            if let Some(b) = bias {
                v += b[c];
            }
            if relu && v < 0.0 {
                v = 0.0;
            }
            out_row[c] = v;
        }
    }
}

fn layer_norm_rows(
    x: &[f32],
    m: usize,
    d: usize,
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    for r in 0..m {
        let src = &x[r * d..(r + 1) * d];
        let dst = &mut out[r * d..(r + 1) * d];
        let mean = src.iter().sum::<f32>() / (d as f32);
        let mut var = 0.0f32;
        for &v in src {
            let df = v - mean;
            var += df * df;
        }
        let rstd = 1.0 / (var / (d as f32) + eps).sqrt();
        if let Some(bias) = b {
            for c in 0..d {
                dst[c] = (src[c] - mean) * rstd * w[c] + bias[c];
            }
        } else {
            for c in 0..d {
                dst[c] = (src[c] - mean) * rstd * w[c];
            }
        }
    }
}

fn sdpa_packed_cpu(
    qkv: &[f32],
    lens: &[i32],
    b_sz: usize,
    seq_len: usize,
    num_heads: usize,
    dh: usize,
    window: usize,
    out: &mut [f32],
) {
    let d = num_heads * dh;
    let stride = 3 * d;
    let scale = 1.0f32 / (dh as f32).sqrt();
    out.fill(0.0);

    for b in 0..b_sz {
        let n = lens[b].max(0) as usize;
        let n = n.min(seq_len);
        for q in 0..n {
            let (k_start, k_end) = if window > 0 {
                (q.saturating_sub(window), (q + window + 1).min(n))
            } else {
                (0, n)
            };
            if k_start >= k_end {
                continue;
            }
            for h in 0..num_heads {
                let q_off = (b * seq_len + q) * stride + h * dh;
                let q_sl = &qkv[q_off..q_off + dh];
                let mut m_max = f32::NEG_INFINITY;
                let mut l_sum = 0.0f32;
                let out_off = (b * seq_len + q) * d + h * dh;
                let acc = &mut out[out_off..out_off + dh];

                for k in k_start..k_end {
                    let row_off = (b * seq_len + k) * stride;
                    let k_sl = &qkv[row_off + d + h * dh..row_off + d + (h + 1) * dh];
                    let v_sl = &qkv[row_off + 2 * d + h * dh..row_off + 2 * d + (h + 1) * dh];
                    let mut dot = 0.0f32;
                    for j in 0..dh {
                        dot += q_sl[j] * k_sl[j];
                    }
                    let score = dot * scale;
                    let m_new = m_max.max(score);
                    let alpha = (m_max - m_new).exp();
                    let beta = (score - m_new).exp();
                    l_sum = l_sum * alpha + beta;
                    for j in 0..dh {
                        acc[j] = acc[j] * alpha + beta * v_sl[j];
                    }
                    m_max = m_new;
                }
                if l_sum > 0.0 {
                    let inv = 1.0 / l_sum;
                    for v in acc.iter_mut() {
                        *v *= inv;
                    }
                }
            }
        }
    }
}

impl WasmCpuFallbackBackend {
    pub fn load(cfg: &CheckpointConfig, weights: &LayaModelWeights) -> Result<Self> {
        let mut mem_bytes: u64 = 0;
        let max_seq_len = cfg
            .agent
            .max_len
            .max(1024)
            .min(cfg.encoder.max_position_embeddings.min(8192));
        let rope = cfg.encoder.precompute_rope_tables(max_seq_len, false);

        let mut encoder_layers = Vec::with_capacity(weights.encoder_layers.len());
        for ly in &weights.encoder_layers {
            let wqkv = ly.wqkv.to_q8_0()?;
            let wo = ly.wo.to_q8_0()?;
            let wi = ly.wi.to_q8_0()?;
            let wo2 = ly.wo2.to_q8_0()?;
            mem_bytes += wqkv.memory_bytes()
                + wo.memory_bytes()
                + wi.memory_bytes()
                + wo2.memory_bytes();
            encoder_layers.push(CpuEncLayer {
                attention_type: ly.attention_type,
                sliding_window: ly.sliding_window,
                attn_norm_w: ly.attn_norm_w.clone(),
                wqkv,
                wo,
                mlp_norm_w: ly.mlp_norm_w.clone(),
                wi,
                wo2,
            });
        }

        let mut head_layers = Vec::with_capacity(weights.head_layers.len());
        for hl in &weights.head_layers {
            let in_proj_w = hl.in_proj_w.to_q8_0()?;
            let out_proj_w = hl.out_proj_w.to_q8_0()?;
            let linear1_w = hl.linear1_w.to_q8_0()?;
            let linear2_w = hl.linear2_w.to_q8_0()?;
            mem_bytes += in_proj_w.memory_bytes()
                + out_proj_w.memory_bytes()
                + linear1_w.memory_bytes()
                + linear2_w.memory_bytes();
            head_layers.push(CpuHeadLayer {
                norm1_w: hl.norm1_w.clone(),
                norm1_b: hl.norm1_b.clone(),
                in_proj_w,
                in_proj_b: hl.in_proj_b.clone(),
                out_proj_w,
                out_proj_b: hl.out_proj_b.clone(),
                norm2_w: hl.norm2_w.clone(),
                norm2_b: hl.norm2_b.clone(),
                linear1_w,
                linear1_b: hl.linear1_b.clone(),
                linear2_w,
                linear2_b: hl.linear2_b.clone(),
            });
        }

        let scorer_w1_f32 = weights.scorer.w1.to_f32()?;
        let act_w1_f32 = weights.act_head.w1.to_f32()?;
        mem_bytes += ((scorer_w1_f32.len() + act_w1_f32.len()) * 4) as u64;
        let _ = erf_f32(0.0);

        Ok(Self {
            cfg: cfg.clone(),
            max_seq_len,
            rope,
            embeddings: weights.embeddings.clone(),
            emb_norm_w: weights.emb_norm_w.clone(),
            encoder_layers,
            final_norm_w: weights.final_norm_w.clone(),
            type_emb_w: weights.type_emb_w.clone(),
            head_layers,
            scorer: weights.scorer.clone(),
            scorer_w1_f32,
            act_head: weights.act_head.clone(),
            act_w1_f32,
            mem_bytes,
        })
    }
}

impl LayaBackend for WasmCpuFallbackBackend {
    fn name(&self) -> &str {
        if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
            "wasm-simd128-q8_0"
        } else {
            "cpu-fallback-q8_0"
        }
    }

    fn device_info(&self) -> String {
        "WASM CPU Fallback (Q8_0)".to_string()
    }

    fn max_len(&self) -> usize {
        self.max_seq_len
    }

    fn memory_bytes(&self) -> u64 {
        self.mem_bytes
    }

    fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
        let b_sz = batch.batch_size;
        let l_sz = batch.seq_len;
        let k_sz = batch.num_markers;
        if b_sz == 0 || l_sz == 0 {
            return Ok(ForwardOutput {
                logits: Vec::new(),
                act_probs: Vec::new(),
            });
        }
        if l_sz > self.max_seq_len {
            return Err(LayaError::Backend(format!(
                "seq_len {l_sz} exceeds max_len {}",
                self.max_seq_len
            )));
        }

        let enc = &self.cfg.encoder;
        let d = enc.hidden_size;
        let f = enc.intermediate_size;
        let m = b_sz * l_sz;
        let half = enc.head_dim / 2;

        let mut raw_emb = vec![0.0f32; m * d];
        self.embeddings.gather_batch_f32(batch.input_ids, &mut raw_emb)?;
        let mut x = vec![0.0f32; m * d];
        layer_norm_rows(&raw_emb, m, d, &self.emb_norm_w, None, enc.norm_eps, &mut x);
        let mut y = x.clone();

        if let Some(first) = self.encoder_layers.first()
            && let Some(ref w0) = first.attn_norm_w
        {
            layer_norm_rows(&x, m, d, w0, None, enc.norm_eps, &mut y);
        }

        let mut qkv = vec![0.0f32; m * 3 * d];
        let mut attn_out = vec![0.0f32; m * d];
        let mut proj = vec![0.0f32; m * d];
        let mut wi_out = vec![0.0f32; m * 2 * f];
        let mut g_buf = vec![0.0f32; m * f];

        let apply_opt_lora = |delta: Option<&LoraLinearDelta>, inp: &[f32], dst: &mut [f32], rows: usize| {
            if let Some(dl) = delta {
                dl.apply_f32(inp, dst, rows);
            }
        };

        let nl = self.encoder_layers.len();
        for (i, ly) in self.encoder_layers.iter().enumerate() {
            let lora_ly = batch.adapter.and_then(|ad| ad.layers.get(i));
            matmul_q8(&y, m, &ly.wqkv, None, false, &mut qkv);
            apply_opt_lora(lora_ly.and_then(|l| l.wqkv.as_ref()), &y, &mut qkv, m);

            let (cos_t, sin_t) = self.rope.cos_sin_for(ly.attention_type);
            for row in 0..m {
                let pos = row % l_sz;
                let cs = &cos_t[pos * half..(pos + 1) * half];
                let sn = &sin_t[pos * half..(pos + 1) * half];
                for h in 0..(2 * enc.num_attention_heads) {
                    let base = row * 3 * d + h * enc.head_dim;
                    for j in 0..half {
                        let x0 = qkv[base + j];
                        let x1 = qkv[base + half + j];
                        qkv[base + j] = x0 * cs[j] - x1 * sn[j];
                        qkv[base + half + j] = x1 * cs[j] + x0 * sn[j];
                    }
                }
            }

            sdpa_packed_cpu(
                &qkv,
                batch.lens,
                b_sz,
                l_sz,
                enc.num_attention_heads,
                enc.head_dim,
                ly.sliding_window,
                &mut attn_out,
            );
            matmul_q8(&attn_out, m, &ly.wo, None, false, &mut proj);
            apply_opt_lora(lora_ly.and_then(|l| l.wo.as_ref()), &attn_out, &mut proj, m);
            for idx in 0..m * d {
                x[idx] += proj[idx];
            }
            layer_norm_rows(&x, m, d, &ly.mlp_norm_w, None, enc.norm_eps, &mut y);

            matmul_q8(&y, m, &ly.wi, None, false, &mut wi_out);
            apply_opt_lora(lora_ly.and_then(|l| l.wi.as_ref()), &y, &mut wi_out, m);
            for r in 0..m {
                let src = &wi_out[r * 2 * f..(r + 1) * 2 * f];
                let dst = &mut g_buf[r * f..(r + 1) * f];
                for c in 0..f {
                    dst[c] = gelu_erf_f32(src[c]) * src[f + c];
                }
            }

            matmul_q8(&g_buf, m, &ly.wo2, None, false, &mut proj);
            apply_opt_lora(lora_ly.and_then(|l| l.wo2.as_ref()), &g_buf, &mut proj, m);
            for idx in 0..m * d {
                x[idx] += proj[idx];
            }
            let nxt_ln = if i + 1 < nl {
                self.encoder_layers[i + 1]
                    .attn_norm_w
                    .as_deref()
                    .unwrap_or(&self.final_norm_w)
            } else {
                &self.final_norm_w
            };
            layer_norm_rows(&x, m, d, nxt_ln, None, enc.norm_eps, &mut y);
        }

        // Decision Head
        for row in 0..m {
            let b = row / l_sz;
            let qt = batch.qtype[b].clamp(0, 2) as usize;
            let te = &self.type_emb_w[qt * d..(qt + 1) * d];
            for c in 0..d {
                x[row * d + c] = y[row * d + c] + te[c];
            }
        }

        let h_heads = enc.decision_head_num_heads();
        let h_dh = enc.decision_head_dim();
        let mut f1_buf = vec![0.0f32; m * 4 * d];
        for hl in &self.head_layers {
            layer_norm_rows(&x, m, d, &hl.norm1_w, Some(&hl.norm1_b), 1e-5, &mut y);
            matmul_q8(&y, m, &hl.in_proj_w, Some(&hl.in_proj_b), false, &mut qkv);
            sdpa_packed_cpu(&qkv, batch.lens, b_sz, l_sz, h_heads, h_dh, 0, &mut attn_out);
            matmul_q8(&attn_out, m, &hl.out_proj_w, Some(&hl.out_proj_b), false, &mut proj);
            for idx in 0..m * d {
                x[idx] += proj[idx];
            }
            layer_norm_rows(&x, m, d, &hl.norm2_w, Some(&hl.norm2_b), 1e-5, &mut y);
            matmul_q8(&y, m, &hl.linear1_w, Some(&hl.linear1_b), true, &mut f1_buf);
            matmul_q8(&f1_buf, m, &hl.linear2_w, Some(&hl.linear2_b), false, &mut proj);
            for idx in 0..m * d {
                x[idx] += proj[idx];
            }
        }

        let mut pooled = vec![0.0f32; b_sz * d];
        let mut markers = vec![0.0f32; b_sz * k_sz * d];
        for b in 0..b_sz {
            pooled[b * d..(b + 1) * d].copy_from_slice(&x[(b * l_sz) * d..(b * l_sz + 1) * d]);
            for k in 0..k_sz {
                let mp = (batch.marker_pos[b * k_sz + k].max(0) as usize).min(l_sz - 1);
                let src = &x[(b * l_sz + mp) * d..(b * l_sz + mp + 1) * d];
                markers[(b * k_sz + k) * d..(b * k_sz + k + 1) * d].copy_from_slice(src);
            }
        }

        Ok(eval_post_head_f32(
            &pooled,
            &markers,
            batch.marker_mask,
            b_sz,
            k_sz,
            d,
            &self.scorer,
            &self.scorer_w1_f32,
            &self.act_head,
            &self.act_w1_f32,
        ))
    }
}
