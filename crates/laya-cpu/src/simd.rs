//! Multi-ISA runtime-dispatched SIMD microkernels (`Q8_0`, `Q4_0`, `W8A16`, `FP16`, `FP32`,
//! `dot_f32`, `axpy_f32`, `layernorm`) compiled with portable baseline ISA (`SSE2` on `x86_64`,
//! `NEON` on `aarch64`) so a single binary runs safely from Intel Celeron J3455 (`SSE4.2`, zero
//! AVX `SIGILL`!) to Ryzen 5600G/2200G & Xeon (`AVX2+FMA`), Core i5-12500 (`AVX-VNNI`), LG V50
//! Snapdragon 855 (`ARM64 dotprod sdot`), and Browser `wasm32` (`simd128`).

use half::f16;
use laya_core::SimdTier;
use laya_core::weights::Q_BLOCK_SIZE;

pub const Q_BLOCK: usize = Q_BLOCK_SIZE;

pub fn is_tier_supported_on_host(tier: SimdTier) -> bool {
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni => {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && (std::arch::is_x86_feature_detected!("avxvnni") || cpuid_avx_vnni())
        }
        #[cfg(not(target_arch = "x86_64"))]
        SimdTier::AvxVnni => false,

        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2Fma => {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        SimdTier::Avx2Fma => false,

        #[cfg(target_arch = "x86_64")]
        SimdTier::Sse42 => {
            std::arch::is_x86_feature_detected!("sse4.2")
                && std::arch::is_x86_feature_detected!("ssse3")
                && std::arch::is_x86_feature_detected!("sse4.1")
        }
        #[cfg(not(target_arch = "x86_64"))]
        SimdTier::Sse42 => false,

        #[cfg(target_arch = "aarch64")]
        SimdTier::Arm64DotProd => std::arch::is_aarch64_feature_detected!("dotprod"),
        #[cfg(not(target_arch = "aarch64"))]
        SimdTier::Arm64DotProd => false,

        #[cfg(target_arch = "aarch64")]
        SimdTier::Arm64Neon => true,
        #[cfg(not(target_arch = "aarch64"))]
        SimdTier::Arm64Neon => false,

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdTier::WasmSimd128 => true,
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        SimdTier::WasmSimd128 => false,

        SimdTier::Scalar => true,
    }
}

#[cfg(target_arch = "x86_64")]
fn cpuid_avx_vnni() -> bool {
    if core::arch::x86_64::__cpuid(0).eax < 7 {
        return false;
    }
    if core::arch::x86_64::__cpuid_count(7, 0).eax < 1 {
        return false;
    }
    (core::arch::x86_64::__cpuid_count(7, 1).eax & (1 << 4)) != 0
}

/// Reusable workspace for dynamic group-32 INT8 activation quantization (`Q8_0` / `Q4_0`).
#[derive(Default, Clone)]
pub struct Q8ActBuffer {
    pub qs: Vec<i8>,
    pub scales: Vec<f32>,
    pub sums: Vec<i32>,
}

impl Q8ActBuffer {
    pub fn ensure(&mut self, rows: usize, blocks_per_row: usize) {
        let q_len = rows * blocks_per_row * Q_BLOCK;
        let b_len = rows * blocks_per_row;
        if self.qs.len() < q_len {
            self.qs.resize(q_len, 0);
        }
        if self.scales.len() < b_len {
            self.scales.resize(b_len, 0.0);
        }
        if self.sums.len() < b_len {
            self.sums.resize(b_len, 0);
        }
    }
}

/// Quantize a single row `src[0..cols]` into `dst_q[0..blocks_per_row*32]`, `dst_s[0..blocks_per_row]`,
/// and `dst_sum[0..blocks_per_row]` using IEEE `roundTiesToEven` (bit-identical across all ISAs).
#[inline]
pub fn quantize_act_row_q8(
    src: &[f32],
    cols: usize,
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    dst_sum: &mut [i32],
    tier: SimdTier,
) {
    let blocks_per_row = cols.div_ceil(Q_BLOCK);
    let full_blocks = cols / Q_BLOCK;
    if full_blocks > 0 {
        match tier {
            #[cfg(target_arch = "x86_64")]
            SimdTier::AvxVnni | SimdTier::Avx2Fma if is_tier_supported_on_host(tier) => unsafe {
                quantize_row_q8_avx2(src, dst_q, dst_s, dst_sum, full_blocks);
            },
            #[cfg(target_arch = "x86_64")]
            SimdTier::Sse42 if is_tier_supported_on_host(tier) => unsafe {
                quantize_row_q8_sse42(src, dst_q, dst_s, dst_sum, full_blocks);
            },
            #[cfg(target_arch = "aarch64")]
            SimdTier::Arm64DotProd | SimdTier::Arm64Neon => unsafe {
                quantize_row_q8_neon(src, dst_q, dst_s, dst_sum, full_blocks);
            },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            SimdTier::WasmSimd128 => unsafe {
                quantize_row_q8_wasm(src, dst_q, dst_s, dst_sum, full_blocks);
            },
            _ => {
                quantize_row_q8_scalar(src, dst_q, dst_s, dst_sum, 0, full_blocks, cols);
            }
        }
    }
    if full_blocks < blocks_per_row {
        quantize_row_q8_scalar(src, dst_q, dst_s, dst_sum, full_blocks, blocks_per_row, cols);
    }
}

pub fn quantize_act_q8(
    x: &[f32],
    rows: usize,
    cols: usize,
    buf: &mut Q8ActBuffer,
    tier: SimdTier,
) {
    let blocks_per_row = cols.div_ceil(Q_BLOCK);
    buf.ensure(rows, blocks_per_row);
    let cols_padded = blocks_per_row * Q_BLOCK;
    for r in 0..rows {
        quantize_act_row_q8(
            &x[r * cols..(r + 1) * cols],
            cols,
            &mut buf.qs[r * cols_padded..(r + 1) * cols_padded],
            &mut buf.scales[r * blocks_per_row..(r + 1) * blocks_per_row],
            &mut buf.sums[r * blocks_per_row..(r + 1) * blocks_per_row],
            tier,
        );
    }
}

fn quantize_row_q8_scalar(
    src: &[f32],
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    dst_sum: &mut [i32],
    b_start: usize,
    b_end: usize,
    cols: usize,
) {
    for b in b_start..b_end {
        let base = b * Q_BLOCK;
        let valid = (cols - base).min(Q_BLOCK);
        let mut amax = 0.0f32;
        for j in 0..valid {
            amax = amax.max(src[base + j].abs());
        }
        let q_out = &mut dst_q[base..base + Q_BLOCK];
        if amax == 0.0 {
            q_out.fill(0);
            dst_s[b] = 0.0;
            dst_sum[b] = 0;
            continue;
        }
        let scale = amax / 127.0;
        let inv = 127.0 / amax;
        let mut s_acc = 0i32;
        for j in 0..valid {
            let q = (src[base + j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            q_out[j] = q;
            s_acc += q as i32;
        }
        for q in &mut q_out[valid..Q_BLOCK] {
            *q = 0;
        }
        dst_s[b] = scale;
        dst_sum[b] = s_acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_avx2(
    src: &[f32],
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    dst_sum: &mut [i32],
    full_blocks: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0f32);
        let min_v = _mm256_set1_ps(-127.0f32);
        let max_v = _mm256_set1_ps(127.0f32);
        let bias_u8 = _mm256_set1_epi8(-128i8);
        let zero = _mm256_setzero_si256();

        for b in 0..full_blocks {
            let p = src.as_ptr().add(b * 32);
            let v0 = _mm256_loadu_ps(p);
            let v1 = _mm256_loadu_ps(p.add(8));
            let v2 = _mm256_loadu_ps(p.add(16));
            let v3 = _mm256_loadu_ps(p.add(24));

            let m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
            let m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
            let m = _mm256_max_ps(m01, m23);

            let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
            let amax = _mm_cvtss_f32(m32);

            let q_ptr = dst_q.as_mut_ptr().add(b * 32) as *mut __m256i;
            if amax == 0.0 {
                _mm256_storeu_si256(q_ptr, zero);
                *dst_s.get_unchecked_mut(b) = 0.0;
                *dst_sum.get_unchecked_mut(b) = 0;
                continue;
            }

            let scale = amax / 127.0;
            let inv_v = _mm256_set1_ps(127.0 / amax);

            let i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, inv_v), min_v), max_v));
            let i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, inv_v), min_v), max_v));
            let i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, inv_v), min_v), max_v));
            let i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, inv_v), min_v), max_v));

            let s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            let s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            let q8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8);

            _mm256_storeu_si256(q_ptr, q8);
            *dst_s.get_unchecked_mut(b) = scale;

            let sad = _mm256_sad_epu8(_mm256_xor_si256(q8, bias_u8), zero);
            let sum128 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
            let total_u = (_mm_cvtsi128_si64(sum128) + _mm_extract_epi64(sum128, 1)) as i32;
            *dst_sum.get_unchecked_mut(b) = total_u - 4096;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,ssse3,sse4.1")]
unsafe fn quantize_row_q8_sse42(
    src: &[f32],
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    dst_sum: &mut [i32],
    full_blocks: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let sign_mask = _mm_set1_ps(-0.0f32);
        let min_v = _mm_set1_ps(-127.0f32);
        let max_v = _mm_set1_ps(127.0f32);
        let bias_u8 = _mm_set1_epi8(-128i8);
        let zero = _mm_setzero_si128();

        for b in 0..full_blocks {
            let p = src.as_ptr().add(b * 32);
            let mut m = _mm_setzero_ps();
            for g in 0..8 {
                let v = _mm_loadu_ps(p.add(g * 4));
                m = _mm_max_ps(m, _mm_andnot_ps(sign_mask, v));
            }
            let m64 = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
            let amax = _mm_cvtss_f32(m32);

            let q_ptr = dst_q.as_mut_ptr().add(b * 32) as *mut __m128i;
            if amax == 0.0 {
                _mm_storeu_si128(q_ptr, zero);
                _mm_storeu_si128(q_ptr.add(1), zero);
                *dst_s.get_unchecked_mut(b) = 0.0;
                *dst_sum.get_unchecked_mut(b) = 0;
                continue;
            }
            let scale = amax / 127.0;
            let inv_v = _mm_set1_ps(127.0 / amax);

            let q_half = |off: usize| -> __m128i {
                let x0 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(p.add(off)), inv_v), min_v), max_v));
                let x1 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(p.add(off + 4)), inv_v), min_v), max_v));
                let x2 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(p.add(off + 8)), inv_v), min_v), max_v));
                let x3 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(p.add(off + 12)), inv_v), min_v), max_v));
                _mm_packs_epi16(_mm_packs_epi32(x0, x1), _mm_packs_epi32(x2, x3))
            };
            let q_lo = q_half(0);
            let q_hi = q_half(16);
            _mm_storeu_si128(q_ptr, q_lo);
            _mm_storeu_si128(q_ptr.add(1), q_hi);
            *dst_s.get_unchecked_mut(b) = scale;

            let sad = _mm_add_epi64(
                _mm_sad_epu8(_mm_xor_si128(q_lo, bias_u8), zero),
                _mm_sad_epu8(_mm_xor_si128(q_hi, bias_u8), zero),
            );
            let total_u = (_mm_cvtsi128_si64(sad) + _mm_extract_epi64(sad, 1)) as i32;
            *dst_sum.get_unchecked_mut(b) = total_u - 4096;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_neon(
    src: &[f32],
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    dst_sum: &mut [i32],
    full_blocks: usize,
) {
    use core::arch::aarch64::*;
    unsafe {
        let min_v = vdupq_n_f32(-127.0);
        let max_v = vdupq_n_f32(127.0);
        let zero_i8 = vdupq_n_s8(0);
        for b in 0..full_blocks {
            let p = src.as_ptr().add(b * 32);
            let mut m = vdupq_n_f32(0.0);
            for g in 0..8 {
                let v = vld1q_f32(p.add(g * 4));
                m = vmaxq_f32(m, vabsq_f32(v));
            }
            let amax = vmaxvq_f32(m);
            let q_ptr = dst_q.as_mut_ptr().add(b * 32);
            if amax == 0.0 {
                vst1q_s8(q_ptr, zero_i8);
                vst1q_s8(q_ptr.add(16), zero_i8);
                *dst_s.get_unchecked_mut(b) = 0.0;
                *dst_sum.get_unchecked_mut(b) = 0;
                continue;
            }
            let scale = amax / 127.0;
            let inv_v = vdupq_n_f32(127.0 / amax);
            let q_half = |off: usize| -> int8x16_t {
                let i0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p.add(off)), inv_v), min_v), max_v));
                let i1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p.add(off + 4)), inv_v), min_v), max_v));
                let i2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p.add(off + 8)), inv_v), min_v), max_v));
                let i3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p.add(off + 12)), inv_v), min_v), max_v));
                let s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                let s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23))
            };
            let q_lo = q_half(0);
            let q_hi = q_half(16);
            vst1q_s8(q_ptr, q_lo);
            vst1q_s8(q_ptr.add(16), q_hi);
            *dst_s.get_unchecked_mut(b) = scale;
            let s16 = vpadalq_s8(vpaddlq_s8(q_lo), q_hi);
            *dst_sum.get_unchecked_mut(b) = vaddlvq_s16(s16) as i32;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn quantize_row_q8_wasm(
    src: &[f32],
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    dst_sum: &mut [i32],
    full_blocks: usize,
) {
    use core::arch::wasm32::*;
    unsafe {
        let min_v = f32x4_splat(-127.0);
        let max_v = f32x4_splat(127.0);
        let zero = i8x16_splat(0);
        for b in 0..full_blocks {
            let p = src.as_ptr().add(b * 32);
            let mut m = f32x4_splat(0.0);
            for g in 0..8 {
                m = f32x4_pmax(m, f32x4_abs(v128_load(p.add(g * 4) as *const v128)));
            }
            let amax = f32x4_extract_lane::<0>(m)
                .max(f32x4_extract_lane::<1>(m))
                .max(f32x4_extract_lane::<2>(m))
                .max(f32x4_extract_lane::<3>(m));
            let q_ptr = dst_q.as_mut_ptr().add(b * 32) as *mut v128;
            if amax == 0.0 {
                v128_store(q_ptr, zero);
                v128_store(q_ptr.add(1), zero);
                *dst_s.get_unchecked_mut(b) = 0.0;
                *dst_sum.get_unchecked_mut(b) = 0;
                continue;
            }
            let scale = amax / 127.0;
            let inv_v = f32x4_splat(127.0 / amax);
            let q_half = |off: usize| -> v128 {
                let r = |o: usize| {
                    i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_pmin(
                        max_v,
                        f32x4_pmax(min_v, f32x4_mul(v128_load(p.add(o) as *const v128), inv_v)),
                    )))
                };
                let s01 = i16x8_narrow_i32x4(r(off), r(off + 4));
                let s23 = i16x8_narrow_i32x4(r(off + 8), r(off + 12));
                i8x16_narrow_i16x8(s01, s23)
            };
            let q_lo = q_half(0);
            let q_hi = q_half(16);
            v128_store(q_ptr, q_lo);
            v128_store(q_ptr.add(1), q_hi);
            *dst_s.get_unchecked_mut(b) = scale;
            let sum32 = i32x4_add(
                i32x4_extadd_pairwise_i16x8(i16x8_extadd_pairwise_i8x16(q_lo)),
                i32x4_extadd_pairwise_i16x8(i16x8_extadd_pairwise_i8x16(q_hi)),
            );
            *dst_sum.get_unchecked_mut(b) = i32x4_extract_lane::<0>(sum32)
                + i32x4_extract_lane::<1>(sum32)
                + i32x4_extract_lane::<2>(sum32)
                + i32x4_extract_lane::<3>(sum32);
        }
    }
}

#[inline(always)]
fn finish_epilogue(mut v: f32, bias: Option<&[f32]>, n: usize, relu: bool) -> f32 {
    if let Some(b) = bias {
        v += b[n];
    }
    if relu && v < 0.0 { 0.0 } else { v }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
        _mm_cvtss_f32(s32)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum128_ps(v: core::arch::x86_64::__m128) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let s64 = _mm_add_ps(v, _mm_movehl_ps(v, v));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
        _mm_cvtss_f32(s32)
    }
}

// =============================================================================================
// 1. Q8_0 x Q8_Act Register-Blocked GEMM (`MR=4 x NR=2` + `1x4` + `1x1`)
// =============================================================================================

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_range(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
    tier: SimdTier,
) {
    if m_rows == 0 || n_start >= n_end {
        return;
    }
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni if is_tier_supported_on_host(tier) => unsafe {
            gemm_q8_0_avxvnni(
                act, m_start, m_rows, w_qs, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2Fma if is_tier_supported_on_host(tier) => unsafe {
            gemm_q8_0_avx2(
                act, m_start, m_rows, w_qs, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Sse42 if is_tier_supported_on_host(tier) => unsafe {
            gemm_q8_0_sse42(
                act, m_start, m_rows, w_qs, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Arm64DotProd if is_tier_supported_on_host(tier) => unsafe {
            gemm_q8_0_arm_dotprod(
                act, m_start, m_rows, w_qs, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Arm64Neon => unsafe {
            gemm_q8_0_arm_neon(
                act, m_start, m_rows, w_qs, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdTier::WasmSimd128 => unsafe {
            gemm_q8_0_wasm_simd128(
                act, m_start, m_rows, w_qs, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        _ => {
            gemm_q8_0_scalar(
                act, m_start, m_rows, w_qs, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_scalar(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    let row_q_stride = blocks_per_row * Q_BLOCK;
    let req_cols = n_end - out_col_offset;
    for ml in 0..m_rows {
        let m = m_start + ml;
        let x_q = &act.qs[m * row_q_stride..(m + 1) * row_q_stride];
        let x_s = &act.scales[m * blocks_per_row..(m + 1) * blocks_per_row];
        let out_row = &mut out[ml * out_stride..ml * out_stride + req_cols];
        for n in n_start..n_end {
            let w_q = &w_qs[n * row_q_stride..(n + 1) * row_q_stride];
            let w_s = &w_scales[n * blocks_per_row..(n + 1) * blocks_per_row];
            let mut sum_f = 0.0f32;
            for b in 0..blocks_per_row {
                let mut isum = 0i32;
                let base = b * Q_BLOCK;
                for j in 0..Q_BLOCK {
                    isum += (x_q[base + j] as i32) * (w_q[base + j] as i32);
                }
                sum_f += (isum as f32) * (x_s[b] * w_s[b]);
            }
            out_row[n - out_col_offset] = finish_epilogue(sum_f, bias, n, relu);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q8_0_avx2(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let ones16 = _mm256_set1_epi16(1);
        let row_q_stride = blocks_per_row * Q_BLOCK;
        // Keep up to 256 activation rows (~256 KB, fits inside 512 KB L2) in tile while streaming W once!
        const M_TILE: usize = 256;

        for m_tile in (0..m_rows).step_by(M_TILE) {
            let m_tile_end = (m_tile + M_TILE).min(m_rows);
            let mut n = n_start;

            // Primary MR=3 x NR=4 kernel (12 YMM accumulators + 4 scratch = 16 YMMs, 0 spills!)
            // with MR=2 x NR=4 and MR=1 x NR=4 exact remainder tiles (zero slow scalar-row fallback!).
            while n + 4 <= n_end {
                let wq0 = w_qs.as_ptr().add(n * row_q_stride);
                let wq1 = wq0.add(row_q_stride);
                let wq2 = wq1.add(row_q_stride);
                let wq3 = wq2.add(row_q_stride);
                let ws0 = w_scales.as_ptr().add(n * blocks_per_row);
                let ws1 = ws0.add(blocks_per_row);
                let ws2 = ws1.add(blocks_per_row);
                let ws3 = ws2.add(blocks_per_row);

                let mut ml = m_tile;
                while ml + 3 <= m_tile_end {
                    let m0 = m_start + ml;
                    let xq0 = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xq1 = xq0.add(row_q_stride);
                    let xq2 = xq1.add(row_q_stride);
                    let xs0 = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let xs1 = xs0.add(blocks_per_row);
                    let xs2 = xs1.add(blocks_per_row);

                    let mut c00 = _mm256_setzero_ps();
                    let mut c01 = _mm256_setzero_ps();
                    let mut c02 = _mm256_setzero_ps();
                    let mut c03 = _mm256_setzero_ps();
                    let mut c10 = _mm256_setzero_ps();
                    let mut c11 = _mm256_setzero_ps();
                    let mut c12 = _mm256_setzero_ps();
                    let mut c13 = _mm256_setzero_ps();
                    let mut c20 = _mm256_setzero_ps();
                    let mut c21 = _mm256_setzero_ps();
                    let mut c22 = _mm256_setzero_ps();
                    let mut c23 = _mm256_setzero_ps();

                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let dx0 = *xs0.add(b);
                        let dx1 = *xs1.add(b);
                        let dx2 = *xs2.add(b);

                        macro_rules! step_col3 {
                            ($wq:expr, $ws:expr, $a0:ident, $a1:ident, $a2:ident) => {{
                                let w = _mm256_loadu_si256($wq.add(q_off) as *const __m256i);
                                let aw = _mm256_abs_epi8(w);
                                let dw = *$ws.add(b);
                                let x0 = _mm256_loadu_si256(xq0.add(q_off) as *const __m256i);
                                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x0, w)), ones16);
                                $a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dw * dx0), $a0);

                                let x1 = _mm256_loadu_si256(xq1.add(q_off) as *const __m256i);
                                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x1, w)), ones16);
                                $a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(dw * dx1), $a1);

                                let x2 = _mm256_loadu_si256(xq2.add(q_off) as *const __m256i);
                                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x2, w)), ones16);
                                $a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(dw * dx2), $a2);
                            }};
                        }
                        step_col3!(wq0, ws0, c00, c10, c20);
                        step_col3!(wq1, ws1, c01, c11, c21);
                        step_col3!(wq2, ws2, c02, c12, c22);
                        step_col3!(wq3, ws3, c03, c13, c23);
                    }

                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    let o1 = o0.add(out_stride);
                    let o2 = o1.add(out_stride);
                    *o0 = finish_epilogue(hsum256_ps(c00), bias, n, relu);
                    *o0.add(1) = finish_epilogue(hsum256_ps(c01), bias, n + 1, relu);
                    *o0.add(2) = finish_epilogue(hsum256_ps(c02), bias, n + 2, relu);
                    *o0.add(3) = finish_epilogue(hsum256_ps(c03), bias, n + 3, relu);
                    *o1 = finish_epilogue(hsum256_ps(c10), bias, n, relu);
                    *o1.add(1) = finish_epilogue(hsum256_ps(c11), bias, n + 1, relu);
                    *o1.add(2) = finish_epilogue(hsum256_ps(c12), bias, n + 2, relu);
                    *o1.add(3) = finish_epilogue(hsum256_ps(c13), bias, n + 3, relu);
                    *o2 = finish_epilogue(hsum256_ps(c20), bias, n, relu);
                    *o2.add(1) = finish_epilogue(hsum256_ps(c21), bias, n + 1, relu);
                    *o2.add(2) = finish_epilogue(hsum256_ps(c22), bias, n + 2, relu);
                    *o2.add(3) = finish_epilogue(hsum256_ps(c23), bias, n + 3, relu);
                    ml += 3;
                }

                while ml < m_tile_end {
                    let m0 = m_start + ml;
                    let xq0 = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs0 = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let mut c0 = _mm256_setzero_ps();
                    let mut c1 = _mm256_setzero_ps();
                    let mut c2 = _mm256_setzero_ps();
                    let mut c3 = _mm256_setzero_ps();
                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let xv = _mm256_loadu_si256(xq0.add(q_off) as *const __m256i);
                        let dx = *xs0.add(b);
                        macro_rules! step1 {
                            ($wq:expr, $ws:expr, $acc:ident) => {{
                                let w = _mm256_loadu_si256($wq.add(q_off) as *const __m256i);
                                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xv, w)), ones16);
                                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(*$ws.add(b) * dx), $acc);
                            }};
                        }
                        step1!(wq0, ws0, c0);
                        step1!(wq1, ws1, c1);
                        step1!(wq2, ws2, c2);
                        step1!(wq3, ws3, c3);
                    }
                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    *o0 = finish_epilogue(hsum256_ps(c0), bias, n, relu);
                    *o0.add(1) = finish_epilogue(hsum256_ps(c1), bias, n + 1, relu);
                    *o0.add(2) = finish_epilogue(hsum256_ps(c2), bias, n + 2, relu);
                    *o0.add(3) = finish_epilogue(hsum256_ps(c3), bias, n + 3, relu);
                    ml += 1;
                }
                n += 4;
            }

            while n < n_end {
                let wq = w_qs.as_ptr().add(n * row_q_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                for ml in m_tile..m_tile_end {
                    let m0 = m_start + ml;
                    let xq = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let mut acc = _mm256_setzero_ps();
                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let xv = _mm256_loadu_si256(xq.add(q_off) as *const __m256i);
                        let w = _mm256_loadu_si256(wq.add(q_off) as *const __m256i);
                        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xv, w)), ones16);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(*ws.add(b) * *xs.add(b)), acc);
                    }
                    let col = n - out_col_offset;
                    *out.get_unchecked_mut(ml * out_stride + col) =
                        finish_epilogue(hsum256_ps(acc), bias, n, relu);
                }
                n += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dpbusd(
    a_u8: core::arch::x86_64::__m256i,
    b_i8: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    unsafe {
        let mut acc = core::arch::x86_64::_mm256_setzero_si256();
        core::arch::asm!(
            "{{vex}} vpdpbusd {acc:y}, {a:y}, {b:y}",
            acc = inout(ymm_reg) acc,
            a = in(ymm_reg) a_u8,
            b = in(ymm_reg) b_i8,
            options(pure, nomem, nostack)
        );
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q8_0_avxvnni(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let sign_flip = _mm256_set1_epi8(-128i8);
        let row_q_stride = blocks_per_row * Q_BLOCK;
        const M_TILE: usize = 256;

        for m_tile in (0..m_rows).step_by(M_TILE) {
            let m_tile_end = (m_tile + M_TILE).min(m_rows);
            let mut n = n_start;

            while n + 2 <= n_end {
                let wq0 = w_qs.as_ptr().add(n * row_q_stride);
                let wq1 = wq0.add(row_q_stride);
                let ws0 = w_scales.as_ptr().add(n * blocks_per_row);
                let ws1 = ws0.add(blocks_per_row);

                for ml in m_tile..m_tile_end {
                    let m0 = m_start + ml;
                    let xq = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let xsum = act.sums.as_ptr().add(m0 * blocks_per_row);
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut corr0 = 0.0f32;
                    let mut corr1 = 0.0f32;

                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let xv = _mm256_loadu_si256(xq.add(q_off) as *const __m256i);
                        let dx = *xs.add(b);
                        let bias_term = ((*xsum.add(b) * 128) as f32) * dx;
                        let w0_u = _mm256_xor_si256(_mm256_loadu_si256(wq0.add(q_off) as *const __m256i), sign_flip);
                        let w1_u = _mm256_xor_si256(_mm256_loadu_si256(wq1.add(q_off) as *const __m256i), sign_flip);
                        let dw0 = *ws0.add(b);
                        let dw1 = *ws1.add(b);
                        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpbusd(w0_u, xv)), _mm256_set1_ps(dw0 * dx), acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpbusd(w1_u, xv)), _mm256_set1_ps(dw1 * dx), acc1);
                        corr0 += dw0 * bias_term;
                        corr1 += dw1 * bias_term;
                    }
                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    *o0 = finish_epilogue(hsum256_ps(acc0) - corr0, bias, n, relu);
                    *o0.add(1) = finish_epilogue(hsum256_ps(acc1) - corr1, bias, n + 1, relu);
                }
                n += 2;
            }

            if n < n_end {
                let wq = w_qs.as_ptr().add(n * row_q_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                for ml in m_tile..m_tile_end {
                    let m0 = m_start + ml;
                    let xq = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let xsum = act.sums.as_ptr().add(m0 * blocks_per_row);
                    let mut acc = _mm256_setzero_ps();
                    let mut corr = 0.0f32;
                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let xv = _mm256_loadu_si256(xq.add(q_off) as *const __m256i);
                        let w_u = _mm256_xor_si256(_mm256_loadu_si256(wq.add(q_off) as *const __m256i), sign_flip);
                        let dx = *xs.add(b);
                        let dw = *ws.add(b);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpbusd(w_u, xv)), _mm256_set1_ps(dw * dx), acc);
                        corr += dw * ((*xsum.add(b) * 128) as f32) * dx;
                    }
                    let col = n - out_col_offset;
                    *out.get_unchecked_mut(ml * out_stride + col) =
                        finish_epilogue(hsum256_ps(acc) - corr, bias, n, relu);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,ssse3,sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q8_0_sse42(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let ones16 = _mm_set1_epi16(1);
        let row_q_stride = blocks_per_row * Q_BLOCK;
        const M_TILE: usize = 256;

        for m_tile in (0..m_rows).step_by(M_TILE) {
            let m_tile_end = (m_tile + M_TILE).min(m_rows);
            let mut n = n_start;

            while n + 2 <= n_end {
                let wq0 = w_qs.as_ptr().add(n * row_q_stride);
                let wq1 = wq0.add(row_q_stride);
                let ws0 = w_scales.as_ptr().add(n * blocks_per_row);
                let ws1 = ws0.add(blocks_per_row);

                for ml in m_tile..m_tile_end {
                    let m0 = m_start + ml;
                    let xq = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let mut acc0 = _mm_setzero_ps();
                    let mut acc1 = _mm_setzero_ps();

                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let x_lo = _mm_loadu_si128(xq.add(q_off) as *const __m128i);
                        let x_hi = _mm_loadu_si128(xq.add(q_off + 16) as *const __m128i);
                        let dx = *xs.add(b);

                        let w0_lo = _mm_loadu_si128(wq0.add(q_off) as *const __m128i);
                        let w0_hi = _mm_loadu_si128(wq0.add(q_off + 16) as *const __m128i);
                        let p0 = _mm_add_epi32(
                            _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w0_lo), _mm_sign_epi8(x_lo, w0_lo)), ones16),
                            _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w0_hi), _mm_sign_epi8(x_hi, w0_hi)), ones16),
                        );
                        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(p0), _mm_set1_ps(*ws0.add(b) * dx)));

                        let w1_lo = _mm_loadu_si128(wq1.add(q_off) as *const __m128i);
                        let w1_hi = _mm_loadu_si128(wq1.add(q_off + 16) as *const __m128i);
                        let p1 = _mm_add_epi32(
                            _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w1_lo), _mm_sign_epi8(x_lo, w1_lo)), ones16),
                            _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w1_hi), _mm_sign_epi8(x_hi, w1_hi)), ones16),
                        );
                        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(p1), _mm_set1_ps(*ws1.add(b) * dx)));
                    }
                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    *o0 = finish_epilogue(hsum128_ps(acc0), bias, n, relu);
                    *o0.add(1) = finish_epilogue(hsum128_ps(acc1), bias, n + 1, relu);
                }
                n += 2;
            }

            if n < n_end {
                let wq = w_qs.as_ptr().add(n * row_q_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                for ml in m_tile..m_tile_end {
                    let m0 = m_start + ml;
                    let xq = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let mut acc = _mm_setzero_ps();
                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let x_lo = _mm_loadu_si128(xq.add(q_off) as *const __m128i);
                        let x_hi = _mm_loadu_si128(xq.add(q_off + 16) as *const __m128i);
                        let w_lo = _mm_loadu_si128(wq.add(q_off) as *const __m128i);
                        let w_hi = _mm_loadu_si128(wq.add(q_off + 16) as *const __m128i);
                        let p = _mm_add_epi32(
                            _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w_lo), _mm_sign_epi8(x_lo, w_lo)), ones16),
                            _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w_hi), _mm_sign_epi8(x_hi, w_hi)), ones16),
                        );
                        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(p), _mm_set1_ps(*ws.add(b) * *xs.add(b))));
                    }
                    let col = n - out_col_offset;
                    *out.get_unchecked_mut(ml * out_stride + col) =
                        finish_epilogue(hsum128_ps(acc), bias, n, relu);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn sdot32(
    w_lo: core::arch::aarch64::int8x16_t,
    w_hi: core::arch::aarch64::int8x16_t,
    x_lo: core::arch::aarch64::int8x16_t,
    x_hi: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    unsafe {
        let mut acc = core::arch::aarch64::vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {acc:v}.4s, {wl:v}.16b, {xl:v}.16b",
            "sdot {acc:v}.4s, {wh:v}.16b, {xh:v}.16b",
            acc = inout(vreg) acc,
            wl = in(vreg) w_lo,
            xl = in(vreg) x_lo,
            wh = in(vreg) w_hi,
            xh = in(vreg) x_hi,
            options(pure, nomem, nostack)
        );
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q8_0_arm_dotprod(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::aarch64::*;
    unsafe {
        let row_q_stride = blocks_per_row * Q_BLOCK;
        const M_TILE: usize = 256;

        // ARM64 has 32 NEON registers -> MR=4 x NR=2 (8 accumulators) fits effortlessly!
        for m_tile in (0..m_rows).step_by(M_TILE) {
            let m_tile_end = (m_tile + M_TILE).min(m_rows);
            let mut n = n_start;

            while n + 2 <= n_end {
                let wq0 = w_qs.as_ptr().add(n * row_q_stride);
                let wq1 = wq0.add(row_q_stride);
                let ws0 = w_scales.as_ptr().add(n * blocks_per_row);
                let ws1 = ws0.add(blocks_per_row);

                let mut ml = m_tile;
                while ml + 4 <= m_tile_end {
                    let m0 = m_start + ml;
                    let xq0 = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xq1 = xq0.add(row_q_stride);
                    let xq2 = xq1.add(row_q_stride);
                    let xq3 = xq2.add(row_q_stride);
                    let xs0 = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let xs1 = xs0.add(blocks_per_row);
                    let xs2 = xs1.add(blocks_per_row);
                    let xs3 = xs2.add(blocks_per_row);

                    let mut a00 = vdupq_n_f32(0.0);
                    let mut a01 = vdupq_n_f32(0.0);
                    let mut a10 = vdupq_n_f32(0.0);
                    let mut a11 = vdupq_n_f32(0.0);
                    let mut a20 = vdupq_n_f32(0.0);
                    let mut a21 = vdupq_n_f32(0.0);
                    let mut a30 = vdupq_n_f32(0.0);
                    let mut a31 = vdupq_n_f32(0.0);

                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let w0_lo = vld1q_s8(wq0.add(q_off));
                        let w0_hi = vld1q_s8(wq0.add(q_off + 16));
                        let w1_lo = vld1q_s8(wq1.add(q_off));
                        let w1_hi = vld1q_s8(wq1.add(q_off + 16));
                        let dw0 = *ws0.add(b);
                        let dw1 = *ws1.add(b);

                        macro_rules! step_r {
                            ($xq:expr, $xs:expr, $c0:ident, $c1:ident) => {{
                                let xl = vld1q_s8($xq.add(q_off));
                                let xh = vld1q_s8($xq.add(q_off + 16));
                                let dx = *$xs.add(b);
                                $c0 = vfmaq_n_f32($c0, vcvtq_f32_s32(sdot32(w0_lo, w0_hi, xl, xh)), dw0 * dx);
                                $c1 = vfmaq_n_f32($c1, vcvtq_f32_s32(sdot32(w1_lo, w1_hi, xl, xh)), dw1 * dx);
                            }};
                        }
                        step_r!(xq0, xs0, a00, a01);
                        step_r!(xq1, xs1, a10, a11);
                        step_r!(xq2, xs2, a20, a21);
                        step_r!(xq3, xs3, a30, a31);
                    }

                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    let o1 = o0.add(out_stride);
                    let o2 = o1.add(out_stride);
                    let o3 = o2.add(out_stride);
                    *o0 = finish_epilogue(vaddvq_f32(a00), bias, n, relu);
                    *o0.add(1) = finish_epilogue(vaddvq_f32(a01), bias, n + 1, relu);
                    *o1 = finish_epilogue(vaddvq_f32(a10), bias, n, relu);
                    *o1.add(1) = finish_epilogue(vaddvq_f32(a11), bias, n + 1, relu);
                    *o2 = finish_epilogue(vaddvq_f32(a20), bias, n, relu);
                    *o2.add(1) = finish_epilogue(vaddvq_f32(a21), bias, n + 1, relu);
                    *o3 = finish_epilogue(vaddvq_f32(a30), bias, n, relu);
                    *o3.add(1) = finish_epilogue(vaddvq_f32(a31), bias, n + 1, relu);
                    ml += 4;
                }

                while ml < m_tile_end {
                    let m0 = m_start + ml;
                    let xq0 = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs0 = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let mut a0 = vdupq_n_f32(0.0);
                    let mut a1 = vdupq_n_f32(0.0);
                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let xl = vld1q_s8(xq0.add(q_off));
                        let xh = vld1q_s8(xq0.add(q_off + 16));
                        let dx = *xs0.add(b);
                        a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(sdot32(vld1q_s8(wq0.add(q_off)), vld1q_s8(wq0.add(q_off + 16)), xl, xh)), *ws0.add(b) * dx);
                        a1 = vfmaq_n_f32(a1, vcvtq_f32_s32(sdot32(vld1q_s8(wq1.add(q_off)), vld1q_s8(wq1.add(q_off + 16)), xl, xh)), *ws1.add(b) * dx);
                    }
                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    *o0 = finish_epilogue(vaddvq_f32(a0), bias, n, relu);
                    *o0.add(1) = finish_epilogue(vaddvq_f32(a1), bias, n + 1, relu);
                    ml += 1;
                }
                n += 2;
            }

            if n < n_end {
                let wq = w_qs.as_ptr().add(n * row_q_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                for ml in m_tile..m_tile_end {
                    let m0 = m_start + ml;
                    let xq = act.qs.as_ptr().add(m0 * row_q_stride);
                    let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
                    let mut acc = vdupq_n_f32(0.0);
                    for b in 0..blocks_per_row {
                        let q_off = b * 32;
                        let p = sdot32(
                            vld1q_s8(wq.add(q_off)),
                            vld1q_s8(wq.add(q_off + 16)),
                            vld1q_s8(xq.add(q_off)),
                            vld1q_s8(xq.add(q_off + 16)),
                        );
                        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), *ws.add(b) * *xs.add(b));
                    }
                    let col = n - out_col_offset;
                    *out.get_unchecked_mut(ml * out_stride + col) =
                        finish_epilogue(vaddvq_f32(acc), bias, n, relu);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q8_0_arm_neon(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::aarch64::*;
    unsafe {
        let row_q_stride = blocks_per_row * Q_BLOCK;
        for ml in 0..m_rows {
            let m0 = m_start + ml;
            let xq = act.qs.as_ptr().add(m0 * row_q_stride);
            let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
            for n in n_start..n_end {
                let wq = w_qs.as_ptr().add(n * row_q_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                let mut acc = vdupq_n_f32(0.0);
                for b in 0..blocks_per_row {
                    let q_off = b * 32;
                    let w0 = vld1q_s8(wq.add(q_off));
                    let w1 = vld1q_s8(wq.add(q_off + 16));
                    let x0 = vld1q_s8(xq.add(q_off));
                    let x1 = vld1q_s8(xq.add(q_off + 16));
                    let p0 = vaddq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)), vmull_high_s8(w0, x0));
                    let p1 = vaddq_s16(vmull_s8(vget_low_s8(w1), vget_low_s8(x1)), vmull_high_s8(w1, x1));
                    let sum32 = vpadalq_s16(vpaddlq_s16(p0), p1);
                    acc = vfmaq_n_f32(acc, vcvtq_f32_s32(sum32), *ws.add(b) * *xs.add(b));
                }
                let col = n - out_col_offset;
                *out.get_unchecked_mut(ml * out_stride + col) =
                    finish_epilogue(vaddvq_f32(acc), bias, n, relu);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q8_0_wasm_simd128(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_qs: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::wasm32::*;
    unsafe {
        let row_q_stride = blocks_per_row * Q_BLOCK;
        for ml in 0..m_rows {
            let m0 = m_start + ml;
            let xq = act.qs.as_ptr().add(m0 * row_q_stride);
            let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
            for n in n_start..n_end {
                let wq = w_qs.as_ptr().add(n * row_q_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                let mut acc = f32x4_splat(0.0);
                for b in 0..blocks_per_row {
                    let q_off = b * 32;
                    let w0 = v128_load(wq.add(q_off) as *const v128);
                    let w1 = v128_load(wq.add(q_off + 16) as *const v128);
                    let x0 = v128_load(xq.add(q_off) as *const v128);
                    let x1 = v128_load(xq.add(q_off + 16) as *const v128);
                    let p0 = i16x8_add(i16x8_extmul_low_i8x16(w0, x0), i16x8_extmul_high_i8x16(w0, x0));
                    let p1 = i16x8_add(i16x8_extmul_low_i8x16(w1, x1), i16x8_extmul_high_i8x16(w1, x1));
                    let sum32 = i32x4_add(i32x4_extadd_pairwise_i16x8(p0), i32x4_extadd_pairwise_i16x8(p1));
                    acc = f32x4_add(acc, f32x4_mul(f32x4_convert_i32x4(sum32), f32x4_splat(*ws.add(b) * *xs.add(b))));
                }
                let sum = f32x4_extract_lane::<0>(acc)
                    + f32x4_extract_lane::<1>(acc)
                    + f32x4_extract_lane::<2>(acc)
                    + f32x4_extract_lane::<3>(acc);
                let col = n - out_col_offset;
                *out.get_unchecked_mut(ml * out_stride + col) = finish_epilogue(sum, bias, n, relu);
            }
        }
    }
}

// =============================================================================================
// 2. Q4_0 x Q8_Act Multi-ISA GEMM (matches `laya_core::QuantQ4_0`: low nibble=2i, high=2i+1)
// =============================================================================================

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_0_range(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_packed: &[u8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
    tier: SimdTier,
) {
    if m_rows == 0 || n_start >= n_end {
        return;
    }
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni | SimdTier::Avx2Fma if is_tier_supported_on_host(SimdTier::Avx2Fma) => unsafe {
            gemm_q4_0_avx2(
                act, m_start, m_rows, w_packed, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Sse42 if is_tier_supported_on_host(SimdTier::Sse42) => unsafe {
            gemm_q4_0_sse42(
                act, m_start, m_rows, w_packed, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Arm64DotProd if is_tier_supported_on_host(SimdTier::Arm64DotProd) => unsafe {
            gemm_q4_0_arm_dotprod(
                act, m_start, m_rows, w_packed, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        },
        _ => {
            gemm_q4_0_scalar(
                act, m_start, m_rows, w_packed, w_scales, blocks_per_row, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_q4_0_scalar(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_packed: &[u8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    let row_q_stride = blocks_per_row * Q_BLOCK;
    let row_p_stride = blocks_per_row * (Q_BLOCK / 2);
    let req_cols = n_end - out_col_offset;
    for ml in 0..m_rows {
        let m = m_start + ml;
        let x_q = &act.qs[m * row_q_stride..(m + 1) * row_q_stride];
        let x_s = &act.scales[m * blocks_per_row..(m + 1) * blocks_per_row];
        let out_row = &mut out[ml * out_stride..ml * out_stride + req_cols];
        for n in n_start..n_end {
            let wp = &w_packed[n * row_p_stride..(n + 1) * row_p_stride];
            let ws = &w_scales[n * blocks_per_row..(n + 1) * blocks_per_row];
            let mut sum_f = 0.0f32;
            for b in 0..blocks_per_row {
                let mut isum = 0i32;
                let x_base = b * Q_BLOCK;
                let p_base = b * 16;
                for pair in 0..16 {
                    let byte = wp[p_base + pair];
                    let q0 = (byte & 0x0F) as i32 - 8;
                    let q1 = (byte >> 4) as i32 - 8;
                    isum += q0 * (x_q[x_base + 2 * pair] as i32)
                        + q1 * (x_q[x_base + 2 * pair + 1] as i32);
                }
                sum_f += (isum as f32) * (x_s[b] * ws[b]);
            }
            out_row[n - out_col_offset] = finish_epilogue(sum_f, bias, n, relu);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q4_0_avx2(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_packed: &[u8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let mask_lo = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let row_q_stride = blocks_per_row * Q_BLOCK;
        let row_p_stride = blocks_per_row * 16;

        for ml in 0..m_rows {
            let m0 = m_start + ml;
            let xq = act.qs.as_ptr().add(m0 * row_q_stride);
            let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
            let xsum = act.sums.as_ptr().add(m0 * blocks_per_row);
            for n in n_start..n_end {
                let wp = w_packed.as_ptr().add(n * row_p_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                let mut acc = _mm256_setzero_ps();
                let mut corr = 0.0f32;
                for b in 0..blocks_per_row {
                    let raw16 = _mm_loadu_si128(wp.add(b * 16) as *const __m128i);
                    let lo = _mm_and_si128(raw16, mask_lo);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                    // Unpack directly into unsigned [0..15] (`q + 8`), so `_mm256_maddubs_epi16(w_u, x_i8)`
                    // needs ZERO `abs` or `sign` instructions (max pair sum = 15*127*2 = 3810 << 32767)!
                    let w_u = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
                    let xv = _mm256_loadu_si256(xq.add(b * 32) as *const __m256i);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u, xv), ones16);
                    let dx = *xs.add(b);
                    let dw = *ws.add(b);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(dw * dx), acc);
                    corr += dw * ((*xsum.add(b) * 8) as f32) * dx;
                }
                let col = n - out_col_offset;
                *out.get_unchecked_mut(ml * out_stride + col) =
                    finish_epilogue(hsum256_ps(acc) - corr, bias, n, relu);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,ssse3,sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q4_0_sse42(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_packed: &[u8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let mask_lo = _mm_set1_epi8(0x0F);
        let ones16 = _mm_set1_epi16(1);
        let row_q_stride = blocks_per_row * Q_BLOCK;
        let row_p_stride = blocks_per_row * 16;

        for ml in 0..m_rows {
            let m0 = m_start + ml;
            let xq = act.qs.as_ptr().add(m0 * row_q_stride);
            let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
            let xsum = act.sums.as_ptr().add(m0 * blocks_per_row);
            for n in n_start..n_end {
                let wp = w_packed.as_ptr().add(n * row_p_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                let mut acc = _mm_setzero_ps();
                let mut corr = 0.0f32;
                for b in 0..blocks_per_row {
                    let raw16 = _mm_loadu_si128(wp.add(b * 16) as *const __m128i);
                    let lo = _mm_and_si128(raw16, mask_lo);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                    let w_lo_u = _mm_unpacklo_epi8(lo, hi);
                    let w_hi_u = _mm_unpackhi_epi8(lo, hi);
                    let x_lo = _mm_loadu_si128(xq.add(b * 32) as *const __m128i);
                    let x_hi = _mm_loadu_si128(xq.add(b * 32 + 16) as *const __m128i);
                    let p = _mm_add_epi32(
                        _mm_madd_epi16(_mm_maddubs_epi16(w_lo_u, x_lo), ones16),
                        _mm_madd_epi16(_mm_maddubs_epi16(w_hi_u, x_hi), ones16),
                    );
                    let dx = *xs.add(b);
                    let dw = *ws.add(b);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(p), _mm_set1_ps(dw * dx)));
                    corr += dw * ((*xsum.add(b) * 8) as f32) * dx;
                }
                let col = n - out_col_offset;
                *out.get_unchecked_mut(ml * out_stride + col) =
                    finish_epilogue(hsum128_ps(acc) - corr, bias, n, relu);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q4_0_arm_dotprod(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    w_packed: &[u8],
    w_scales: &[f32],
    blocks_per_row: usize,
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::aarch64::*;
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias8 = vdupq_n_s8(8);
        let row_q_stride = blocks_per_row * Q_BLOCK;
        let row_p_stride = blocks_per_row * 16;

        for ml in 0..m_rows {
            let m0 = m_start + ml;
            let xq = act.qs.as_ptr().add(m0 * row_q_stride);
            let xs = act.scales.as_ptr().add(m0 * blocks_per_row);
            for n in n_start..n_end {
                let wp = w_packed.as_ptr().add(n * row_p_stride);
                let ws = w_scales.as_ptr().add(n * blocks_per_row);
                let mut acc = vdupq_n_f32(0.0);
                for b in 0..blocks_per_row {
                    let raw = vld1q_u8(wp.add(b * 16));
                    let lo = vandq_u8(raw, mask_lo);
                    let hi = vshrq_n_u8(raw, 4);
                    let w_lo = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(lo, hi)), bias8);
                    let w_hi = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(lo, hi)), bias8);
                    let p = sdot32(w_lo, w_hi, vld1q_s8(xq.add(b * 32)), vld1q_s8(xq.add(b * 32 + 16)));
                    acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), *ws.add(b) * *xs.add(b));
                }
                let col = n - out_col_offset;
                *out.get_unchecked_mut(ml * out_stride + col) =
                    finish_epilogue(vaddvq_f32(acc), bias, n, relu);
            }
        }
    }
}

// =============================================================================================
// 3. FP32 & FP16 Reference / Post-Head / LoRA Multi-ISA GEMM & Vector Kernels
// =============================================================================================

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32], tier: SimdTier) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni | SimdTier::Avx2Fma if is_tier_supported_on_host(SimdTier::Avx2Fma) => unsafe {
            dot_f32_avx2(a.as_ptr(), b.as_ptr(), len)
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Sse42 if is_tier_supported_on_host(SimdTier::Sse42) => unsafe {
            dot_f32_sse42(a.as_ptr(), b.as_ptr(), len)
        },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Arm64DotProd | SimdTier::Arm64Neon => unsafe {
            dot_f32_neon(a.as_ptr(), b.as_ptr(), len)
        },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdTier::WasmSimd128 => unsafe { dot_f32_wasm(a.as_ptr(), b.as_ptr(), len) },
        _ => {
            let mut s = 0.0f32;
            for i in 0..len {
                s += a[i] * b[i];
            }
            s
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)), acc1);
            i += 16;
        }
        while i + 8 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,ssse3,sse4.1")]
unsafe fn dot_f32_sse42(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut i = 0;
        while i + 8 <= len {
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a.add(i)), _mm_loadu_ps(b.add(i))));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a.add(i + 4)), _mm_loadu_ps(b.add(i + 4))));
            i += 8;
        }
        let mut sum = hsum128_ps(_mm_add_ps(acc0, acc1));
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn dot_f32_wasm(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::wasm32::*;
    unsafe {
        let mut acc = f32x4_splat(0.0);
        let mut i = 0;
        while i + 4 <= len {
            acc = f32x4_add(acc, f32x4_mul(v128_load(a.add(i) as *const v128), v128_load(b.add(i) as *const v128)));
            i += 4;
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

/// `dst[i] += alpha * src[i]`
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32, tier: SimdTier) {
    debug_assert_eq!(dst.len(), src.len());
    let len = dst.len();
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni | SimdTier::Avx2Fma if is_tier_supported_on_host(SimdTier::Avx2Fma) => unsafe {
            axpy_f32_avx2(dst.as_mut_ptr(), src.as_ptr(), alpha, len);
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Sse42 if is_tier_supported_on_host(SimdTier::Sse42) => unsafe {
            axpy_f32_sse42(dst.as_mut_ptr(), src.as_ptr(), alpha, len);
        },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Arm64DotProd | SimdTier::Arm64Neon => unsafe {
            axpy_f32_neon(dst.as_mut_ptr(), src.as_ptr(), alpha, len);
        },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdTier::WasmSimd128 => unsafe {
            axpy_f32_wasm(dst.as_mut_ptr(), src.as_ptr(), alpha, len);
        },
        _ => {
            for i in 0..len {
                dst[i] += alpha * src[i];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: *mut f32, src: *const f32, alpha: f32, len: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let av = _mm256_set1_ps(alpha);
        let mut i = 0;
        while i + 8 <= len {
            let d = _mm256_loadu_ps(dst.add(i));
            let s = _mm256_loadu_ps(src.add(i));
            _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(av, s, d));
            i += 8;
        }
        while i < len {
            *dst.add(i) += alpha * *src.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,ssse3,sse4.1")]
unsafe fn axpy_f32_sse42(dst: *mut f32, src: *const f32, alpha: f32, len: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let av = _mm_set1_ps(alpha);
        let mut i = 0;
        while i + 4 <= len {
            let d = _mm_loadu_ps(dst.add(i));
            let s = _mm_loadu_ps(src.add(i));
            _mm_storeu_ps(dst.add(i), _mm_add_ps(d, _mm_mul_ps(av, s)));
            i += 4;
        }
        while i < len {
            *dst.add(i) += alpha * *src.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_f32_neon(dst: *mut f32, src: *const f32, alpha: f32, len: usize) {
    use core::arch::aarch64::*;
    unsafe {
        let mut i = 0;
        while i + 4 <= len {
            let d = vld1q_f32(dst.add(i));
            let s = vld1q_f32(src.add(i));
            vst1q_f32(dst.add(i), vfmaq_n_f32(d, s, alpha));
            i += 4;
        }
        while i < len {
            *dst.add(i) += alpha * *src.add(i);
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn axpy_f32_wasm(dst: *mut f32, src: *const f32, alpha: f32, len: usize) {
    use core::arch::wasm32::*;
    unsafe {
        let av = f32x4_splat(alpha);
        let mut i = 0;
        while i + 4 <= len {
            let d = v128_load(dst.add(i) as *const v128);
            let s = v128_load(src.add(i) as *const v128);
            v128_store(dst.add(i) as *mut v128, f32x4_add(d, f32x4_mul(av, s)));
            i += 4;
        }
        while i < len {
            *dst.add(i) += alpha * *src.add(i);
            i += 1;
        }
    }
}

/// FP32 GEMM `out[m_local, n - out_col_offset] = dot(x[m_start + m_local], w[n]) + bias[n]`
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_range(
    x: &[f32],
    m_start: usize,
    m_rows: usize,
    cols: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
    tier: SimdTier,
) {
    if m_rows == 0 || n_start >= n_end {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(tier, SimdTier::AvxVnni | SimdTier::Avx2Fma) && is_tier_supported_on_host(SimdTier::Avx2Fma) {
        unsafe {
            gemm_f32_avx2(
                x, m_start, m_rows, cols, w, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        }
        return;
    }

    let req_cols = n_end - out_col_offset;
    for ml in 0..m_rows {
        let x_row = &x[(m_start + ml) * cols..(m_start + ml + 1) * cols];
        let out_row = &mut out[ml * out_stride..ml * out_stride + req_cols];
        for n in n_start..n_end {
            let w_row = &w[n * cols..(n + 1) * cols];
            let sum = dot_f32(x_row, w_row, tier);
            out_row[n - out_col_offset] = finish_epilogue(sum, bias, n, relu);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_f32_avx2(
    x: &[f32],
    m_start: usize,
    m_rows: usize,
    cols: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        const M_TILE: usize = 256;
        for m_tile in (0..m_rows).step_by(M_TILE) {
            let m_tile_end = (m_tile + M_TILE).min(m_rows);
            let mut n = n_start;

            while n + 2 <= n_end {
                let w0 = w.as_ptr().add(n * cols);
                let w1 = w0.add(cols);
                let mut ml = m_tile;

                while ml + 4 <= m_tile_end {
                    let m0 = m_start + ml;
                    let x0 = x.as_ptr().add(m0 * cols);
                    let x1 = x0.add(cols);
                    let x2 = x1.add(cols);
                    let x3 = x2.add(cols);

                    let mut a00 = _mm256_setzero_ps();
                    let mut a01 = _mm256_setzero_ps();
                    let mut a10 = _mm256_setzero_ps();
                    let mut a11 = _mm256_setzero_ps();
                    let mut a20 = _mm256_setzero_ps();
                    let mut a21 = _mm256_setzero_ps();
                    let mut a30 = _mm256_setzero_ps();
                    let mut a31 = _mm256_setzero_ps();

                    let mut k = 0;
                    while k + 8 <= cols {
                        let wv0 = _mm256_loadu_ps(w0.add(k));
                        let wv1 = _mm256_loadu_ps(w1.add(k));
                        let xv0 = _mm256_loadu_ps(x0.add(k));
                        let xv1 = _mm256_loadu_ps(x1.add(k));
                        let xv2 = _mm256_loadu_ps(x2.add(k));
                        let xv3 = _mm256_loadu_ps(x3.add(k));
                        a00 = _mm256_fmadd_ps(xv0, wv0, a00);
                        a01 = _mm256_fmadd_ps(xv0, wv1, a01);
                        a10 = _mm256_fmadd_ps(xv1, wv0, a10);
                        a11 = _mm256_fmadd_ps(xv1, wv1, a11);
                        a20 = _mm256_fmadd_ps(xv2, wv0, a20);
                        a21 = _mm256_fmadd_ps(xv2, wv1, a21);
                        a30 = _mm256_fmadd_ps(xv3, wv0, a30);
                        a31 = _mm256_fmadd_ps(xv3, wv1, a31);
                        k += 8;
                    }

                    let mut s00 = hsum256_ps(a00);
                    let mut s01 = hsum256_ps(a01);
                    let mut s10 = hsum256_ps(a10);
                    let mut s11 = hsum256_ps(a11);
                    let mut s20 = hsum256_ps(a20);
                    let mut s21 = hsum256_ps(a21);
                    let mut s30 = hsum256_ps(a30);
                    let mut s31 = hsum256_ps(a31);
                    while k < cols {
                        let fw0 = *w0.add(k);
                        let fw1 = *w1.add(k);
                        s00 += *x0.add(k) * fw0;
                        s01 += *x0.add(k) * fw1;
                        s10 += *x1.add(k) * fw0;
                        s11 += *x1.add(k) * fw1;
                        s20 += *x2.add(k) * fw0;
                        s21 += *x2.add(k) * fw1;
                        s30 += *x3.add(k) * fw0;
                        s31 += *x3.add(k) * fw1;
                        k += 1;
                    }

                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    let o1 = o0.add(out_stride);
                    let o2 = o1.add(out_stride);
                    let o3 = o2.add(out_stride);
                    *o0 = finish_epilogue(s00, bias, n, relu);
                    *o0.add(1) = finish_epilogue(s01, bias, n + 1, relu);
                    *o1 = finish_epilogue(s10, bias, n, relu);
                    *o1.add(1) = finish_epilogue(s11, bias, n + 1, relu);
                    *o2 = finish_epilogue(s20, bias, n, relu);
                    *o2.add(1) = finish_epilogue(s21, bias, n + 1, relu);
                    *o3 = finish_epilogue(s30, bias, n, relu);
                    *o3.add(1) = finish_epilogue(s31, bias, n + 1, relu);
                    ml += 4;
                }

                while ml < m_tile_end {
                    let m0 = m_start + ml;
                    let xp = x.as_ptr().add(m0 * cols);
                    let s0 = dot_f32_avx2(xp, w0, cols);
                    let s1 = dot_f32_avx2(xp, w1, cols);
                    let col = n - out_col_offset;
                    let o0 = out.as_mut_ptr().add(ml * out_stride + col);
                    *o0 = finish_epilogue(s0, bias, n, relu);
                    *o0.add(1) = finish_epilogue(s1, bias, n + 1, relu);
                    ml += 1;
                }
                n += 2;
            }

            if n < n_end {
                let wp = w.as_ptr().add(n * cols);
                for ml in m_tile..m_tile_end {
                    let xp = x.as_ptr().add((m_start + ml) * cols);
                    let col = n - out_col_offset;
                    *out.get_unchecked_mut(ml * out_stride + col) =
                        finish_epilogue(dot_f32_avx2(xp, wp, cols), bias, n, relu);
                }
            }
        }
    }
}

/// FP16 weight-only GEMM (`w_f16` holds IEEE-754 `f16` bits). Uses hardware `f16c` ONLY when
/// dynamically detected on x86_64 (never emits `vcvtph2ps` on Celeron J3455!).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f16_range(
    x: &[f32],
    m_start: usize,
    m_rows: usize,
    cols: usize,
    w_f16: &[u16],
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
    tier: SimdTier,
) {
    if m_rows == 0 || n_start >= n_end {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(tier, SimdTier::AvxVnni | SimdTier::Avx2Fma)
        && is_tier_supported_on_host(SimdTier::Avx2Fma)
        && std::arch::is_x86_feature_detected!("f16c")
    {
        unsafe {
            gemm_f16_avx2_f16c(
                x, m_start, m_rows, cols, w_f16, bias, relu,
                n_start, n_end, out, out_stride, out_col_offset,
            );
        }
        return;
    }

    let _ = tier;
    let req_cols = n_end - out_col_offset;
    for ml in 0..m_rows {
        let x_row = &x[(m_start + ml) * cols..(m_start + ml + 1) * cols];
        let out_row = &mut out[ml * out_stride..ml * out_stride + req_cols];
        for n in n_start..n_end {
            let w_row = &w_f16[n * cols..(n + 1) * cols];
            let mut sum = 0.0f32;
            for k in 0..cols {
                sum += x_row[k] * f16::from_bits(w_row[k]).to_f32();
            }
            out_row[n - out_col_offset] = finish_epilogue(sum, bias, n, relu);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_f16_avx2_f16c(
    x: &[f32],
    m_start: usize,
    m_rows: usize,
    cols: usize,
    w_f16: &[u16],
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        for ml in 0..m_rows {
            let xp = x.as_ptr().add((m_start + ml) * cols);
            for n in n_start..n_end {
                let wp = w_f16.as_ptr().add(n * cols);
                let mut acc = _mm256_setzero_ps();
                let mut k = 0;
                while k + 8 <= cols {
                    let h = _mm_loadu_si128(wp.add(k) as *const __m128i);
                    let wv = _mm256_cvtph_ps(h);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(k)), wv, acc);
                    k += 8;
                }
                let mut sum = hsum256_ps(acc);
                while k < cols {
                    sum += *xp.add(k) * f16::from_bits(*wp.add(k)).to_f32();
                    k += 1;
                }
                let col = n - out_col_offset;
                *out.get_unchecked_mut(ml * out_stride + col) = finish_epilogue(sum, bias, n, relu);
            }
        }
    }
}

/// W8A16 per-channel symmetric INT8 weight x FP32 activation (`data_i8: [N, K]`, `scales: [N]`)
/// accelerated via `Q8ActBuffer` INT8 dot products across all SIMD tiers!
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a16_range(
    act: &Q8ActBuffer,
    m_start: usize,
    m_rows: usize,
    cols: usize,
    w_i8: &[i8],
    w_row_scales: &[f32],
    bias: Option<&[f32]>,
    relu: bool,
    n_start: usize,
    n_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
    tier: SimdTier,
) {
    let blocks_per_row = cols.div_ceil(Q_BLOCK);
    let row_q_stride = blocks_per_row * Q_BLOCK;
    let req_cols = n_end - out_col_offset;
    for ml in 0..m_rows {
        let m = m_start + ml;
        let xq = &act.qs[m * row_q_stride..(m + 1) * row_q_stride];
        let xs = &act.scales[m * blocks_per_row..(m + 1) * blocks_per_row];
        let out_row = &mut out[ml * out_stride..ml * out_stride + req_cols];
        for n in n_start..n_end {
            let wr = &w_i8[n * cols..(n + 1) * cols];
            let ws = w_row_scales[n];
            let sum_f = dot_w8_row_q8act(wr, cols, xq, xs, blocks_per_row, tier) * ws;
            out_row[n - out_col_offset] = finish_epilogue(sum_f, bias, n, relu);
        }
    }
}

#[inline]
fn dot_w8_row_q8act(
    wr: &[i8],
    cols: usize,
    xq: &[i8],
    xs: &[f32],
    blocks_per_row: usize,
    tier: SimdTier,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if matches!(tier, SimdTier::AvxVnni | SimdTier::Avx2Fma) && is_tier_supported_on_host(SimdTier::Avx2Fma) {
        unsafe {
            use core::arch::x86_64::*;
            let ones16 = _mm256_set1_epi16(1);
            let full = cols / Q_BLOCK;
            let mut acc = _mm256_setzero_ps();
            for b in 0..full {
                let off = b * 32;
                let w = _mm256_loadu_si256(wr.as_ptr().add(off) as *const __m256i);
                let x = _mm256_loadu_si256(xq.as_ptr().add(off) as *const __m256i);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)), ones16);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(*xs.as_ptr().add(b)), acc);
            }
            let mut s = hsum256_ps(acc);
            for b in full..blocks_per_row {
                let base = b * Q_BLOCK;
                let valid = (cols - base).min(Q_BLOCK);
                let mut isum = 0i32;
                for j in 0..valid {
                    isum += (wr[base + j] as i32) * (xq[base + j] as i32);
                }
                s += (isum as f32) * xs[b];
            }
            return s;
        }
    }
    let _ = tier;
    let mut s = 0.0f32;
    for b in 0..blocks_per_row {
        let base = b * Q_BLOCK;
        let valid = (cols - base).min(Q_BLOCK);
        let mut isum = 0i32;
        for j in 0..valid {
            isum += (wr[base + j] as i32) * (xq[base + j] as i32);
        }
        s += (isum as f32) * xs[b];
    }
    s
}

/// Strict FP32 LayerNorm on a single `[D]` row (`y = (x - mean) * rstd * w (+ b)`).
#[inline]
pub fn layernorm_row_f32(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    y: &mut [f32],
    tier: SimdTier,
) {
    let d = x.len();
    debug_assert_eq!(w.len(), d);
    debug_assert_eq!(y.len(), d);

    #[cfg(target_arch = "x86_64")]
    if matches!(tier, SimdTier::AvxVnni | SimdTier::Avx2Fma) && is_tier_supported_on_host(SimdTier::Avx2Fma) {
        unsafe {
            layernorm_row_avx2(x, w, b, eps, y);
        }
        return;
    }
    let _ = tier;

    let mean = x.iter().copied().sum::<f32>() / (d as f32);
    let mut var = 0.0f32;
    for &v in x {
        let diff = v - mean;
        var += diff * diff;
    }
    var /= d as f32;
    let rstd = 1.0 / (var + eps).sqrt();
    if let Some(bias) = b {
        for j in 0..d {
            y[j] = (x[j] - mean) * rstd * w[j] + bias[j];
        }
    } else {
        for j in 0..d {
            y[j] = (x[j] - mean) * rstd * w[j];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layernorm_row_avx2(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    y: &mut [f32],
) {
    use core::arch::x86_64::*;
    unsafe {
        let d = x.len();
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let yp = y.as_mut_ptr();

        let mut s_v = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= d {
            s_v = _mm256_add_ps(s_v, _mm256_loadu_ps(xp.add(i)));
            i += 8;
        }
        let mut sum = hsum256_ps(s_v);
        while i < d {
            sum += *xp.add(i);
            i += 1;
        }
        let mean = sum / (d as f32);
        let mean_v = _mm256_set1_ps(mean);

        let mut v_acc = _mm256_setzero_ps();
        i = 0;
        while i + 8 <= d {
            let diff = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mean_v);
            v_acc = _mm256_fmadd_ps(diff, diff, v_acc);
            i += 8;
        }
        let mut var = hsum256_ps(v_acc);
        while i < d {
            let diff = *xp.add(i) - mean;
            var += diff * diff;
            i += 1;
        }
        let rstd = 1.0 / (var / (d as f32) + eps).sqrt();
        let rstd_v = _mm256_set1_ps(rstd);

        if let Some(bias) = b {
            let bp = bias.as_ptr();
            i = 0;
            while i + 8 <= d {
                let diff = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mean_v);
                let scaled = _mm256_mul_ps(_mm256_mul_ps(diff, rstd_v), _mm256_loadu_ps(wp.add(i)));
                _mm256_storeu_ps(yp.add(i), _mm256_add_ps(scaled, _mm256_loadu_ps(bp.add(i))));
                i += 8;
            }
            while i < d {
                *yp.add(i) = (*xp.add(i) - mean) * rstd * *wp.add(i) + *bp.add(i);
                i += 1;
            }
        } else {
            i = 0;
            while i + 8 <= d {
                let diff = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mean_v);
                _mm256_storeu_ps(
                    yp.add(i),
                    _mm256_mul_ps(_mm256_mul_ps(diff, rstd_v), _mm256_loadu_ps(wp.add(i))),
                );
                i += 8;
            }
            while i < d {
                *yp.add(i) = (*xp.add(i) - mean) * rstd * *wp.add(i);
                i += 1;
            }
        }
    }
}
