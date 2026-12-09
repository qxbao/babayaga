//! Locked `LayaBackend` trait shared by `laya-cpu`, `laya-cuda`, and `laya-wgpu`, plus exact
//! reference post-head (`scorer` + `act_head`) math helper.

use crate::error::Result;
use crate::lora::LoraAdapter;
use crate::weights::{ActHeadWeights, ScorerWeights};

#[derive(Debug, Clone, Copy)]
pub struct ForwardBatch<'a> {
    /// Flattened `[batch_size * seq_len]` token IDs.
    pub input_ids: &'a [i32],
    /// Valid sequence length per batch item `[batch_size]`.
    pub lens: &'a [i32],
    /// Option `[MASK]` marker positions `[batch_size * num_markers]`.
    pub marker_pos: &'a [i32],
    /// Marker validity mask `[batch_size * num_markers]` (`1` = valid option, `0` = padded).
    pub marker_mask: &'a [u8],
    /// Question type index per batch item `[batch_size]` (`0` = choice, `1` = score, `2` = noul).
    pub qtype: &'a [i32],
    pub batch_size: usize,
    pub seq_len: usize,
    pub num_markers: usize,
    pub adapter: Option<&'a LoraAdapter>,
}

#[derive(Debug, Clone)]
pub struct ForwardOutput {
    /// Flattened `[batch_size * num_markers]` raw option logits (masked slots carry `-10000.0`).
    pub logits: Vec<f32>,
    /// Flattened `[batch_size * 2]` action probabilities (`[act_prob, escalate_prob]`).
    pub act_probs: Vec<f32>,
}

pub trait LayaBackend: Send + Sync {
    fn name(&self) -> &str;
    fn device_info(&self) -> String;
    fn max_len(&self) -> usize;
    fn memory_bytes(&self) -> u64;
    fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput>;
    fn warmup(&self) -> Result<()> {
        Ok(())
    }
}

/// Exact `erf` approximation (`< 1.5e-7` max error across all `f32`, Abramowitz & Stegun 7.1.26)
/// usable on every target including `wasm32` and shader reference validation.
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-a * a).exp())
}

#[inline]
pub fn gelu_erf_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// Exact FP32 reference implementation of Laya's post-head (`scorer` + `-10000.0` mask +
/// softmax/entropy/top2 summary + `act_head` + action softmax), given:
/// - `pooled`: `[B, D]` (`[CLS]` representations from the Decision Head)
/// - `markers`: `[B, K, D]` (gathered `[MASK]` representations from the Decision Head)
/// - `marker_mask`: `[B, K]` (`1` = valid option, `0` = padding)
pub fn eval_post_head_f32(
    pooled: &[f32],
    markers: &[f32],
    marker_mask: &[u8],
    batch_size: usize,
    num_markers: usize,
    hidden_size: usize,
    scorer: &ScorerWeights,
    scorer_w1_f32: &[f32],
    act_head: &ActHeadWeights,
    act_w1_f32: &[f32],
) -> ForwardOutput {
    let b_sz = batch_size;
    let k_sz = num_markers;
    let d = hidden_size;
    let mut logits = vec![-10_000.0f32; b_sz * k_sz];
    let mut act_probs = vec![0.0f32; b_sz * 2];

    let mut normed = vec![0.0f32; d];
    let mut act_in = vec![0.0f32; d + 4];
    let act_h_dim = act_head.hidden_dim;
    let n_act = act_head.num_actions;
    let mut act_logits = vec![0.0f32; n_act];

    for b in 0..b_sz {
        for k in 0..k_sz {
            let idx = b * k_sz + k;
            if marker_mask[idx] == 0 {
                logits[idx] = -10_000.0;
                continue;
            }
            let mk = &markers[idx * d..(idx + 1) * d];
            let mean = mk.iter().sum::<f32>() / (d as f32);
            let mut var = 0.0f32;
            for &v in mk {
                let diff = v - mean;
                var += diff * diff;
            }
            var /= d as f32;
            let rstd = 1.0 / (var + scorer.ln_eps).sqrt();
            for j in 0..d {
                normed[j] = (mk[j] - mean) * rstd * scorer.ln_w[j] + scorer.ln_b[j];
            }

            let mut raw = scorer.b2;
            for o in 0..d {
                let w_row = &scorer_w1_f32[o * d..(o + 1) * d];
                let mut h = scorer.b1[o];
                for j in 0..d {
                    h += normed[j] * w_row[j];
                }
                raw += gelu_erf_f32(h) * scorer.w2[o];
            }
            logits[idx] = raw;
        }

        // Softmax over [0..K] + entropy + top1/top2 for `act_head` input `[pooled, top1, top1-top2, ent, k_clamped/255]`
        let row_lg = &logits[b * k_sz..(b + 1) * k_sz];
        let row_mm = &marker_mask[b * k_sz..(b + 1) * k_sz];
        let m_max = row_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; k_sz];
        let mut sum_ex = 0.0f32;
        for k in 0..k_sz {
            let ex = (row_lg[k] - m_max).exp();
            probs[k] = ex;
            sum_ex += ex;
        }
        if sum_ex > 0.0 {
            for p in &mut probs {
                *p /= sum_ex;
            }
        }
        let k_valid = row_mm.iter().filter(|&&m| m > 0).count();
        let k_clamped = k_valid.max(2) as f32;
        let mut ent = 0.0f32;
        for &p in &probs {
            ent -= p * p.max(1e-9).ln();
        }
        ent /= k_clamped.ln();

        let mut top1 = -1.0f32;
        let mut top1_idx = 0usize;
        for (idx_p, &p) in probs.iter().enumerate() {
            if p > top1 {
                top1 = p;
                top1_idx = idx_p;
            }
        }
        let mut top2 = 0.0f32;
        for (idx_p, &p) in probs.iter().enumerate() {
            if idx_p != top1_idx && p > top2 {
                top2 = p;
            }
        }

        act_in[0..d].copy_from_slice(&pooled[b * d..(b + 1) * d]);
        act_in[d] = top1;
        act_in[d + 1] = top1 - top2;
        act_in[d + 2] = ent;
        act_in[d + 3] = k_clamped / 255.0;

        let in_cols = act_head.w1.cols;
        for a in 0..n_act {
            act_logits[a] = act_head.b2[a];
        }
        for h_idx in 0..act_h_dim {
            let w_row = &act_w1_f32[h_idx * in_cols..(h_idx + 1) * in_cols];
            let mut h = act_head.b1[h_idx];
            let lim = in_cols.min(d + 4);
            for j in 0..lim {
                h += act_in[j] * w_row[j];
            }
            let g = gelu_erf_f32(h);
            for a in 0..n_act {
                act_logits[a] += g * act_head.w2[a * act_h_dim + h_idx];
            }
        }

        let amax = act_logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut asum = 0.0f32;
        for a in 0..n_act.min(2) {
            let e = (act_logits[a] - amax).exp();
            act_probs[b * 2 + a] = e;
            asum += e;
        }
        if asum > 0.0 {
            for a in 0..n_act.min(2) {
                act_probs[b * 2 + a] /= asum;
            }
        }
    }

    ForwardOutput { logits, act_probs }
}
