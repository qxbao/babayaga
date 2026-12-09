//! High-level Transformer, Attention, LayerNorm, RoPE, GeGLU, Selective Decision Head, Post-Head,
//! and Multi-LoRA operators built atop `crate::simd` and `crate::pool`.

use crate::pool::CpuThreadPool;
use crate::simd::{
    Q_BLOCK, Q8ActBuffer, axpy_f32, dot_f32, gemm_f16_range, gemm_f32_range, gemm_q4_0_range,
    gemm_q8_0_range, gemm_w8a16_range, layernorm_row_f32, quantize_act_q8, quantize_act_row_q8,
};
use laya_core::{
    ActHeadWeights, ForwardOutput, LinearWeight, LoraLinearDelta, QuantFormat, QuantQ4_0,
    QuantQ8_0, QuantW8A16, Result, ScorerWeights, SimdTier, gelu_erf_f32,
};

#[derive(Clone)]
pub enum CpuWeight {
    Q8_0(QuantQ8_0),
    Q4_0(QuantQ4_0),
    W8A16(QuantW8A16),
    Fp16 {
        data: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    Fp32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl CpuWeight {
    pub fn from_linear(lw: &LinearWeight, quant: QuantFormat) -> Result<Self> {
        let (rows, cols) = lw.shape();
        match quant {
            // Weight-only Q8_0 is the default CPU format (4x lower RAM BW, ~100% FP16/FP32 parity)
            QuantFormat::Auto | QuantFormat::Q8_0 => Ok(Self::Q8_0(lw.to_q8_0()?)),
            QuantFormat::Q4_0 => Ok(Self::Q4_0(lw.to_q4_0()?)),
            QuantFormat::W8A16 => Ok(Self::W8A16(lw.to_w8a16()?)),
            QuantFormat::Fp16 => Ok(Self::Fp16 {
                data: lw.to_f16_bits()?,
                rows,
                cols,
            }),
            QuantFormat::Fp32 => Ok(Self::Fp32 {
                data: lw.to_f32()?,
                rows,
                cols,
            }),
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Q8_0(q) => q.rows,
            Self::Q4_0(q) => q.rows,
            Self::W8A16(q) => q.rows,
            Self::Fp16 { rows, .. } | Self::Fp32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Q8_0(q) => q.cols,
            Self::Q4_0(q) => q.cols,
            Self::W8A16(q) => q.cols,
            Self::Fp16 { cols, .. } | Self::Fp32 { cols, .. } => *cols,
        }
    }

    pub fn memory_bytes(&self) -> u64 {
        match self {
            Self::Q8_0(q) => q.memory_bytes(),
            Self::Q4_0(q) => q.memory_bytes(),
            Self::W8A16(q) => q.memory_bytes(),
            Self::Fp16 { data, .. } => (data.len() * 2) as u64,
            Self::Fp32 { data, .. } => (data.len() * 4) as u64,
        }
    }

    pub fn needs_q8_act(&self) -> bool {
        matches!(self, Self::Q8_0(_) | Self::Q4_0(_) | Self::W8A16(_))
    }

    /// Compute `out[0..m_rows, 0..(n_end - n_start)] = x[0..m_rows, 0..cols] @ self[n_start..n_end, 0..cols]^T + bias[n_start..n_end]`
    /// with adaptive M-sharding vs N-sharding across `pool`!
    #[allow(clippy::too_many_arguments)]
    pub fn linear_subrows(
        &self,
        x: &[f32],
        m_rows: usize,
        bias: Option<&[f32]>,
        relu: bool,
        n_start: usize,
        n_end: usize,
        out: &mut [f32],
        act_buf: &mut Q8ActBuffer,
        pool: &CpuThreadPool,
        tier: SimdTier,
    ) {
        let out_cols = n_end - n_start;
        if m_rows == 0 || out_cols == 0 {
            return;
        }
        let cols = self.cols();
        debug_assert!(x.len() >= m_rows * cols);
        debug_assert!(out.len() >= m_rows * out_cols);

        if self.needs_q8_act() {
            quantize_activations_parallel(x, m_rows, cols, act_buf, pool, tier);
        }

        // Adaptive parallelization:
        // - When `m_rows` is small/medium (`m_rows < num_threads * 16`, e.g. `short_x1` M=59..72 or
        //   Selective Head `MS = 3..16`), shard along `N` (`par_col_bands` into `num_threads` coarse
        //   64-float / 256-byte cache-line-aligned column bands): each physical/big core reads ONLY
        //   `1 / num_threads` of the DRAM-resident weight matrix while `X` (~60 KB) stays 100% pinned
        //   in L1/L2 cache, cutting DRAM/L3 weight bandwidth by `num_threads`x with 0% load imbalance!
        // - When `m_rows` is large (`>= num_threads * 16`, e.g. `short_x3`, `long_x3`, `batch16x3`),
        //   shard along `M` (`par_row_chunks`) with `M_TILE = 256` L2 blocking!
        if pool.num_threads() <= 1 || m_rows >= pool.num_threads() * 16 {
            let act_ref: &Q8ActBuffer = act_buf;
            pool.par_row_chunks(&mut out[..m_rows * out_cols], m_rows, out_cols, |m_start, chunk| {
                let rows_here = chunk.len() / out_cols;
                self.dispatch_tile(
                    x, act_ref, m_start, rows_here, bias, relu,
                    n_start, n_end, chunk, out_cols, n_start, tier,
                );
            });
        } else {
            struct DisjointOutPtr(*mut f32);
            impl DisjointOutPtr {
                #[inline(always)]
                fn ptr(&self) -> *mut f32 {
                    self.0
                }
            }
            unsafe impl Send for DisjointOutPtr {}
            unsafe impl Sync for DisjointOutPtr {}

            let out_ptr = DisjointOutPtr(out.as_mut_ptr());
            let act_ref: &Q8ActBuffer = act_buf;
            pool.par_col_bands(out_cols, 64, |c_local_start, c_local_end| {
                let ns = n_start + c_local_start;
                let ne = n_start + c_local_end;
                let width = ne - ns;
                let span_len = (m_rows - 1) * out_cols + width;
                let sub_out = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.ptr().add(c_local_start), span_len)
                };
                self.dispatch_tile(
                    x, act_ref, 0, m_rows, bias, relu,
                    ns, ne, sub_out, out_cols, ns, tier,
                );
            });
        }
    }

    #[inline]
    pub fn linear(
        &self,
        x: &[f32],
        m_rows: usize,
        bias: Option<&[f32]>,
        relu: bool,
        out: &mut [f32],
        act_buf: &mut Q8ActBuffer,
        pool: &CpuThreadPool,
        tier: SimdTier,
    ) {
        self.linear_subrows(x, m_rows, bias, relu, 0, self.rows(), out, act_buf, pool, tier);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn dispatch_tile(
        &self,
        x: &[f32],
        act: &Q8ActBuffer,
        m_start: usize,
        m_rows: usize,
        bias: Option<&[f32]>,
        relu: bool,
        n_start: usize,
        n_end: usize,
        out: &mut [f32],
        out_stride: usize,
        out_col_offset: usize,
        tier: SimdTier,
    ) {
        match self {
            Self::Q8_0(q) => gemm_q8_0_range(
                act, m_start, m_rows, &q.qs, &q.scales, q.blocks_per_row,
                bias, relu, n_start, n_end, out, out_stride, out_col_offset, tier,
            ),
            Self::Q4_0(q) => gemm_q4_0_range(
                act, m_start, m_rows, &q.qs_packed, &q.scales, q.blocks_per_row,
                bias, relu, n_start, n_end, out, out_stride, out_col_offset, tier,
            ),
            Self::W8A16(q) => gemm_w8a16_range(
                act, m_start, m_rows, q.cols, &q.data_i8, &q.scales_f32,
                bias, relu, n_start, n_end, out, out_stride, out_col_offset, tier,
            ),
            Self::Fp16 { data, cols, .. } => gemm_f16_range(
                x, m_start, m_rows, *cols, data, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset, tier,
            ),
            Self::Fp32 { data, cols, .. } => gemm_f32_range(
                x, m_start, m_rows, *cols, data, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset, tier,
            ),
        }
    }
}

fn quantize_activations_parallel(
    x: &[f32],
    rows: usize,
    cols: usize,
    buf: &mut Q8ActBuffer,
    pool: &CpuThreadPool,
    tier: SimdTier,
) {
    let blocks_per_row = cols.div_ceil(Q_BLOCK);
    if pool.num_threads() <= 1 || rows < 64 {
        quantize_act_q8(x, rows, cols, buf, tier);
        return;
    }
    buf.ensure(rows, blocks_per_row);
    let cols_padded = blocks_per_row * Q_BLOCK;

    struct ActPtrs {
        qs: *mut i8,
        sc: *mut f32,
        sm: *mut i32,
    }
    impl ActPtrs {
        #[inline(always)]
        fn parts(&self) -> (*mut i8, *mut f32, *mut i32) {
            (self.qs, self.sc, self.sm)
        }
    }
    unsafe impl Send for ActPtrs {}
    unsafe impl Sync for ActPtrs {}

    let ptrs = ActPtrs {
        qs: buf.qs.as_mut_ptr(),
        sc: buf.scales.as_mut_ptr(),
        sm: buf.sums.as_mut_ptr(),
    };
    let rows_per_task = rows.div_ceil(pool.num_threads()).max(1);
    let num_tasks = rows.div_ceil(rows_per_task);
    pool.par_for(num_tasks, |t| {
        let r_start = t * rows_per_task;
        let r_end = (r_start + rows_per_task).min(rows);
        let (qp, sp, smp) = ptrs.parts();
        for r in r_start..r_end {
            let src = &x[r * cols..(r + 1) * cols];
            let dq = unsafe { std::slice::from_raw_parts_mut(qp.add(r * cols_padded), cols_padded) };
            let ds = unsafe { std::slice::from_raw_parts_mut(sp.add(r * blocks_per_row), blocks_per_row) };
            let dsum = unsafe { std::slice::from_raw_parts_mut(smp.add(r * blocks_per_row), blocks_per_row) };
            quantize_act_row_q8(src, cols, dq, ds, dsum, tier);
        }
    });
}

/// Apply Multi-LoRA low-rank delta `y[m] += scale * ((x[m] @ A^T) @ B^T)` using SIMD `dot_f32`.
pub fn apply_lora_delta_simd(
    delta: &LoraLinearDelta,
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    pool: &CpuThreadPool,
    tier: SimdTier,
) {
    let r = delta.rank;
    let k = delta.in_features;
    let n = delta.out_features;
    if r == 0 || rows == 0 || k == 0 || n == 0 {
        return;
    }

    pool.par_row_chunks(&mut y[..rows * n], rows, n, |m_start, y_chunk| {
        let rows_here = y_chunk.len() / n;
        let mut tmp_heap = if r > 64 { vec![0.0f32; r] } else { Vec::new() };
        let mut tmp_stack = [0.0f32; 64];
        let tmp: &mut [f32] = if r <= 64 {
            &mut tmp_stack[..r]
        } else {
            &mut tmp_heap[..r]
        };

        for ml in 0..rows_here {
            let x_row = &x[(m_start + ml) * k..(m_start + ml + 1) * k];
            for r_idx in 0..r {
                let a_row = &delta.lora_a[r_idx * k..(r_idx + 1) * k];
                tmp[r_idx] = dot_f32(x_row, a_row, tier) * delta.scale;
            }
            let y_row = &mut y_chunk[ml * n..(ml + 1) * n];
            if r >= 8 {
                for o_idx in 0..n {
                    let b_row = &delta.lora_b[o_idx * r..(o_idx + 1) * r];
                    y_row[o_idx] += dot_f32(tmp, b_row, tier);
                }
            } else {
                for o_idx in 0..n {
                    let b_row = &delta.lora_b[o_idx * r..(o_idx + 1) * r];
                    let mut acc = 0.0f32;
                    for r_idx in 0..r {
                        acc += tmp[r_idx] * b_row[r_idx];
                    }
                    y_row[o_idx] += acc;
                }
            }
        }
    });
}

/// Fused FP32 residual addition `x += r (+ res_bias)` followed by LayerNorm `y = LN(x, w, b, eps)`.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_layernorm(
    x: &mut [f32],
    r: &[f32],
    res_bias: Option<&[f32]>,
    ln_w: &[f32],
    ln_b: Option<&[f32]>,
    eps: f32,
    y: &mut [f32],
    rows: usize,
    d: usize,
    pool: &CpuThreadPool,
    tier: SimdTier,
) {
    if rows == 0 {
        return;
    }
    struct MutPair(*mut f32, *mut f32);
    impl MutPair {
        #[inline(always)]
        fn get(&self) -> (*mut f32, *mut f32) {
            (self.0, self.1)
        }
    }
    unsafe impl Send for MutPair {}
    unsafe impl Sync for MutPair {}

    let ptrs = MutPair(x.as_mut_ptr(), y.as_mut_ptr());
    let rows_per_task = rows.div_ceil(pool.num_threads()).max(1);
    let num_tasks = rows.div_ceil(rows_per_task);

    pool.par_for(num_tasks, |t| {
        let m_start = t * rows_per_task;
        let m_end = (m_start + rows_per_task).min(rows);
        let (xp, yp) = ptrs.get();
        for m in m_start..m_end {
            let base = m * d;
            let x_row = unsafe { std::slice::from_raw_parts_mut(xp.add(base), d) };
            let y_row = unsafe { std::slice::from_raw_parts_mut(yp.add(base), d) };
            let r_row = &r[base..base + d];
            axpy_f32(x_row, r_row, 1.0, tier);
            if let Some(rb) = res_bias {
                axpy_f32(x_row, rb, 1.0, tier);
            }
            layernorm_row_f32(x_row, ln_w, ln_b, eps, y_row, tier);
        }
    });
}

pub fn residual_add_inplace(
    x: &mut [f32],
    r: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    d: usize,
    pool: &CpuThreadPool,
    tier: SimdTier,
) {
    pool.par_row_chunks(&mut x[..rows * d], rows, d, |m_start, x_chunk| {
        let rows_here = x_chunk.len() / d;
        for ml in 0..rows_here {
            let x_row = &mut x_chunk[ml * d..(ml + 1) * d];
            let r_row = &r[(m_start + ml) * d..(m_start + ml + 1) * d];
            axpy_f32(x_row, r_row, 1.0, tier);
            if let Some(b) = bias {
                axpy_f32(x_row, b, 1.0, tier);
            }
        }
    });
}

/// Apply rotate-half RoPE in-place to `Q` and `K` (`heads 0..2*H`) of packed `qkv` `[B * L, 3 * H * Dh]`.
pub fn rope_qkv_inplace(
    qkv: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    batch_size: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    pool: &CpuThreadPool,
) {
    let m_rows = batch_size * seq_len;
    let stride = 3 * num_heads * head_dim;
    let half = head_dim / 2;
    let qk_heads = 2 * num_heads;

    pool.par_row_chunks(&mut qkv[..m_rows * stride], m_rows, stride, |m_start, chunk| {
        let rows_here = chunk.len() / stride;
        for ml in 0..rows_here {
            let pos = (m_start + ml) % seq_len;
            let cs = &cos[pos * half..(pos + 1) * half];
            let sn = &sin[pos * half..(pos + 1) * half];
            let row = &mut chunk[ml * stride..(ml + 1) * stride];
            for h in 0..qk_heads {
                let hb = h * head_dim;
                let (first, second) = row[hb..hb + head_dim].split_at_mut(half);
                for j in 0..half {
                    let x0 = first[j];
                    let x1 = second[j];
                    let c = cs[j];
                    let s = sn[j];
                    first[j] = x0 * c - x1 * s;
                    second[j] = x1 * c + x0 * s;
                }
            }
        }
    });
}

/// Exact `erf`-GeGLU `g_out[m, j] = gelu_erf(wi[m, j]) * wi[m, f_dim + j]` parallelized across rows.
pub fn fused_geglu(
    wi_out: &[f32],
    g_out: &mut [f32],
    rows: usize,
    f_dim: usize,
    pool: &CpuThreadPool,
) {
    pool.par_row_chunks(&mut g_out[..rows * f_dim], rows, f_dim, |m_start, g_chunk| {
        let rows_here = g_chunk.len() / f_dim;
        for ml in 0..rows_here {
            let wi_row = &wi_out[(m_start + ml) * 2 * f_dim..(m_start + ml + 1) * 2 * f_dim];
            let (a_half, b_half) = wi_row.split_at(f_dim);
            let dst = &mut g_chunk[ml * f_dim..(ml + 1) * f_dim];
            for j in 0..f_dim {
                dst[j] = gelu_erf_f32(a_half[j]) * b_half[j];
            }
        }
    });
}

/// Zero-mask-allocation Multi-Head Attention (`full_attention` when `window == 0`,
/// `sliding_attention` `|q - k| <= window` when `window > 0`) on packed `qkv` `[B, L, 3, H, Dh]`
/// writing directly into strided `out` `[B, L, H, Dh]` (zero transpose copy!).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_packed_qkv(
    qkv: &[f32],
    lens: &[i32],
    batch_size: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    window: usize,
    out: &mut [f32],
    pool: &CpuThreadPool,
    tier: SimdTier,
) {
    if batch_size == 0 || seq_len == 0 {
        return;
    }
    let d = num_heads * head_dim;
    let qkv_stride = 3 * d;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    struct OutPtr(*mut f32);
    impl OutPtr {
        #[inline(always)]
        fn ptr(&self) -> *mut f32 {
            self.0
        }
    }
    // SAFETY: Each `(b, h)` task writes strictly to `out[(b * seq_len + q) * d + h * head_dim .. + head_dim]`,
    // which is completely disjoint across all `(b, h)` pairs (and 256-byte cache-line aligned for Dh=64!).
    unsafe impl Send for OutPtr {}
    unsafe impl Sync for OutPtr {}

    let out_ptr = OutPtr(out.as_mut_ptr());
    let total_bh = batch_size * num_heads;

    pool.par_for(total_bh, |bh| {
        let b = bh / num_heads;
        let h = bh % num_heads;
        let valid_len = lens[b].clamp(0, seq_len as i32) as usize;

        let q_h_off = h * head_dim;
        let k_h_off = (num_heads + h) * head_dim;
        let v_h_off = (2 * num_heads + h) * head_dim;

        let mut scores_stack = [0.0f32; 1024];
        let mut scores_heap = if seq_len > 1024 {
            vec![0.0f32; seq_len]
        } else {
            Vec::new()
        };
        let scores_buf: &mut [f32] = if seq_len <= 1024 {
            &mut scores_stack[..seq_len]
        } else {
            &mut scores_heap[..seq_len]
        };

        let v0_base = (b * seq_len) * qkv_stride + v_h_off;
        let v0_slice = &qkv[v0_base..v0_base + head_dim];

        for q in 0..seq_len {
            let out_off = (b * seq_len + q) * d + q_h_off;
            let o_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(out_off), head_dim) };

            // Padded query tokens attend strictly to key 0 (matching `triton_kernels.py:558,593`),
            // producing bit-exact finite values in O(1) without wasted dot-products!
            if q >= valid_len || valid_len == 0 {
                o_slice.copy_from_slice(v0_slice);
                continue;
            }

            let (k_start, k_end) = if window > 0 {
                (q.saturating_sub(window), (q + window + 1).min(valid_len))
            } else {
                (0, valid_len)
            };

            let q_base = (b * seq_len + q) * qkv_stride + q_h_off;
            let q_slice = &qkv[q_base..q_base + head_dim];

            let span = k_end - k_start;
            let sc = &mut scores_buf[..span];
            let mut m_max = f32::NEG_INFINITY;
            for (idx, k) in (k_start..k_end).enumerate() {
                let k_base = (b * seq_len + k) * qkv_stride + k_h_off;
                let s = dot_f32(q_slice, &qkv[k_base..k_base + head_dim], tier) * scale;
                sc[idx] = s;
                if s > m_max {
                    m_max = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for s in sc.iter_mut() {
                let e = (*s - m_max).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            o_slice.fill(0.0);
            for (idx, k) in (k_start..k_end).enumerate() {
                let prob = sc[idx] * inv_sum;
                let v_base = (b * seq_len + k) * qkv_stride + v_h_off;
                axpy_f32(o_slice, &qkv[v_base..v_base + head_dim], prob, tier);
            }
        }
    });
}

/// Selective Decision-Head SDPA: only `S = 1 + K` selected queries (`q_sel` `[B, S, H, Dh]`)
/// attend to all valid keys in `kv` `[B, L, 2, H, Dh]`, writing `out_sel` `[B, S, H, Dh]`.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_selective(
    q_sel: &[f32],
    kv: &[f32],
    lens: &[i32],
    batch_size: usize,
    sel_len: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    out_sel: &mut [f32],
    pool: &CpuThreadPool,
    tier: SimdTier,
) {
    if batch_size == 0 || sel_len == 0 || seq_len == 0 {
        return;
    }
    let d = num_heads * head_dim;
    let kv_stride = 2 * d;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    struct OutPtr(*mut f32);
    impl OutPtr {
        #[inline(always)]
        fn ptr(&self) -> *mut f32 {
            self.0
        }
    }
    unsafe impl Send for OutPtr {}
    unsafe impl Sync for OutPtr {}

    let out_ptr = OutPtr(out_sel.as_mut_ptr());
    let total_bh = batch_size * num_heads;

    pool.par_for(total_bh, |bh| {
        let b = bh / num_heads;
        let h = bh % num_heads;
        let valid_len = lens[b].clamp(0, seq_len as i32) as usize;
        let q_h_off = h * head_dim;
        let k_h_off = h * head_dim;
        let v_h_off = (num_heads + h) * head_dim;

        let mut scores_stack = [0.0f32; 1024];
        let mut scores_heap = if seq_len > 1024 {
            vec![0.0f32; seq_len]
        } else {
            Vec::new()
        };
        let scores_buf: &mut [f32] = if seq_len <= 1024 {
            &mut scores_stack[..seq_len]
        } else {
            &mut scores_heap[..seq_len]
        };

        let v0_base = (b * seq_len) * kv_stride + v_h_off;
        let v0_slice = &kv[v0_base..v0_base + head_dim];

        for s_idx in 0..sel_len {
            let q_off = (b * sel_len + s_idx) * d + q_h_off;
            let o_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(q_off), head_dim) };

            if valid_len == 0 {
                o_slice.copy_from_slice(v0_slice);
                continue;
            }

            let q_slice = &q_sel[q_off..q_off + head_dim];
            let sc = &mut scores_buf[..valid_len];
            let mut m_max = f32::NEG_INFINITY;
            for k in 0..valid_len {
                let k_base = (b * seq_len + k) * kv_stride + k_h_off;
                let s = dot_f32(q_slice, &kv[k_base..k_base + head_dim], tier) * scale;
                sc[k] = s;
                if s > m_max {
                    m_max = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for s in sc.iter_mut() {
                let e = (*s - m_max).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            o_slice.fill(0.0);
            for (k, &e_val) in sc.iter().enumerate() {
                let prob = e_val * inv_sum;
                let v_base = (b * seq_len + k) * kv_stride + v_h_off;
                axpy_f32(o_slice, &kv[v_base..v_base + head_dim], prob, tier);
            }
        }
    });
}

/// SIMD-accelerated Post-Head (`scorer` + `-10000.0` mask + softmax/entropy/top2 + `act_head` + softmax),
/// matching `laya_core::eval_post_head_f32` in strict FP32 precision.
#[allow(clippy::too_many_arguments)]
pub fn eval_post_head_simd(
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
    tier: SimdTier,
) -> ForwardOutput {
    let b_sz = batch_size;
    let k_sz = num_markers;
    let d = hidden_size;
    let n_act = act_head.num_actions.max(2);
    let mut logits = vec![-10_000.0f32; b_sz * k_sz];
    let mut act_probs = vec![0.0f32; b_sz * 2];

    if b_sz == 0 {
        return ForwardOutput { logits, act_probs };
    }

    let mut normed = vec![0.0f32; d];
    let mut sc_h = vec![0.0f32; d];
    let in_cols = act_head.w1.cols;
    let mut act_in = vec![0.0f32; in_cols.max(d + 4)];
    let act_h_dim = act_head.hidden_dim;
    let mut act_h = vec![0.0f32; act_h_dim];
    let mut act_logits = vec![0.0f32; n_act];

    for b in 0..b_sz {
        for k in 0..k_sz {
            let idx = b * k_sz + k;
            if marker_mask[idx] == 0 {
                logits[idx] = -10_000.0;
                continue;
            }
            let mk = &markers[idx * d..(idx + 1) * d];
            layernorm_row_f32(mk, &scorer.ln_w, Some(&scorer.ln_b), scorer.ln_eps, &mut normed, tier);
            gemm_f32_range(
                &normed, 0, 1, d, scorer_w1_f32, Some(&scorer.b1), false,
                0, d, &mut sc_h, d, 0, tier,
            );
            for v in &mut sc_h {
                *v = gelu_erf_f32(*v);
            }
            logits[idx] = dot_f32(&sc_h, &scorer.w2, tier) + scorer.b2;
        }

        let (top1, top2, ent, k_clamped) = if k_sz == 0 {
            (1.0f32, 0.0f32, 0.0f32, 2.0f32)
        } else {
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
                let inv = 1.0 / sum_ex;
                for p in &mut probs {
                    *p *= inv;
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
            (top1, top2, ent, k_clamped)
        };

        act_in.fill(0.0);
        act_in[0..d].copy_from_slice(&pooled[b * d..(b + 1) * d]);
        act_in[d] = top1;
        act_in[d + 1] = top1 - top2;
        act_in[d + 2] = ent;
        act_in[d + 3] = k_clamped / 255.0;

        gemm_f32_range(
            &act_in[..in_cols], 0, 1, in_cols, act_w1_f32, Some(&act_head.b1), false,
            0, act_h_dim, &mut act_h, act_h_dim, 0, tier,
        );
        for v in &mut act_h {
            *v = gelu_erf_f32(*v);
        }

        for a in 0..act_head.num_actions {
            let w_row = &act_head.w2[a * act_h_dim..(a + 1) * act_h_dim];
            act_logits[a] = dot_f32(&act_h, w_row, tier) + act_head.b2[a];
        }

        let n_out = act_head.num_actions.min(2);
        let amax = act_logits[..n_out]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut asum = 0.0f32;
        for a in 0..n_out {
            let e = (act_logits[a] - amax).exp();
            act_probs[b * 2 + a] = e;
            asum += e;
        }
        if asum > 0.0 {
            let inv = 1.0 / asum;
            for a in 0..n_out {
                act_probs[b * 2 + a] *= inv;
            }
        }
    }

    ForwardOutput { logits, act_probs }
}
