// Self-contained AOT CUDA C++ kernels for Laya Native (`laya-cuda`).
// Targets Turing sm_75 (RTX 2060) SASS + forward-compatible compute_75 PTX (Ampere/Ada/Hopper/Blackwell).
// Zero PyTorch / Triton runtime dependencies; loaded via CUDA Driver API `cuModuleLoadData`.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

// ----------------------------------------------------------------------------- Warp / Block Reductions
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_8) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_8[wid] = v;
    __syncthreads();
    float total = (threadIdx.x < 8) ? smem_8[threadIdx.x] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem_8[0] = total;
    }
    __syncthreads();
    return smem_8[0];
}

// ----------------------------------------------------------------------------- 1. Embedding + LayerNorm
extern "C" __global__ void laya_emb_ln_f16(
    const int32_t* __restrict__ ids,
    const half* __restrict__ emb_w,
    const float* __restrict__ ln_w,
    float* __restrict__ X_out,
    half* __restrict__ Y_out,
    int M,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[8];

    int64_t tok_id = static_cast<int64_t>(ids[row]);
    const half* emb_row = emb_w + tok_id * D;
    size_t base = static_cast<size_t>(row) * D;

    if (D <= 2048) {
        float reg_x[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float v = __half2float(emb_row[c]);
                reg_x[i] = v;
                sum += v;
            }
        }
        float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

        float var_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float d = reg_x[i] - mean;
                var_sum += d * d;
            }
        }
        float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float out = (reg_x[i] - mean) * rstd * ln_w[c];
                X_out[base + c] = out;
                Y_out[base + c] = __float2half_rn(out);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        sum += __half2float(emb_row[c]);
    }
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = __half2float(emb_row[c]) - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += 256) {
        float out = (__half2float(emb_row[c]) - mean) * rstd * ln_w[c];
        X_out[base + c] = out;
        Y_out[base + c] = __float2half_rn(out);
    }
}

// ----------------------------------------------------------------------------- 2. Residual Add (+ Bias) + LayerNorm
extern "C" __global__ void laya_add_ln_f16(
    float* __restrict__ X,
    const half* __restrict__ R,
    const float* __restrict__ res_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    half* __restrict__ Y_out,
    int M,
    int D,
    float eps,
    int has_residual,
    int has_res_bias,
    int has_ln_bias
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[8];

    size_t base = static_cast<size_t>(row) * D;
    if (D <= 2048) {
        float reg_x[8];
        float sum = 0.0f;
        if (has_residual) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int c = threadIdx.x + i * 256;
                if (c < D) {
                    float x = X[base + c] + __half2float(R[base + c]);
                    if (has_res_bias) x += res_bias[c];
                    X[base + c] = x;
                    reg_x[i] = x;
                    sum += x;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int c = threadIdx.x + i * 256;
                if (c < D) {
                    float x = X[base + c];
                    reg_x[i] = x;
                    sum += x;
                }
            }
        }
        float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

        float var_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float d = reg_x[i] - mean;
                var_sum += d * d;
            }
        }
        float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float y = (reg_x[i] - mean) * rstd * ln_w[c];
                if (has_ln_bias) y += ln_b[c];
                Y_out[base + c] = __float2half_rn(y);
            }
        }
        return;
    }

    float sum = 0.0f;
    if (has_residual) {
        for (int c = threadIdx.x; c < D; c += 256) {
            float x = X[base + c] + __half2float(R[base + c]);
            if (has_res_bias) x += res_bias[c];
            X[base + c] = x;
            sum += x;
        }
    } else {
        for (int c = threadIdx.x; c < D; c += 256) {
            sum += X[base + c];
        }
    }
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = X[base + c] - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += 256) {
        float y = (X[base + c] - mean) * rstd * ln_w[c];
        if (has_ln_bias) y += ln_b[c];
        Y_out[base + c] = __float2half_rn(y);
    }
}

// ----------------------------------------------------------------------------- 3. Head Entry: TypeEmb + LN
extern "C" __global__ void laya_type_emb_ln_f16(
    const half* __restrict__ Y_in,
    const half* __restrict__ type_emb,
    const int32_t* __restrict__ qtype,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ X_out,
    half* __restrict__ Y_out,
    int M,
    int L,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[8];

    int b_idx = row / L;
    int64_t qt = static_cast<int64_t>(qtype[b_idx]);
    size_t base = static_cast<size_t>(row) * D;
    const half* te_row = type_emb + qt * D;

    if (D <= 2048) {
        float reg_x[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float x = __half2float(Y_in[base + c]) + __half2float(te_row[c]);
                X_out[base + c] = x;
                reg_x[i] = x;
                sum += x;
            }
        }
        float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

        float var_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float d = reg_x[i] - mean;
                var_sum += d * d;
            }
        }
        float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = threadIdx.x + i * 256;
            if (c < D) {
                float y = (reg_x[i] - mean) * rstd * ln_w[c] + ln_b[c];
                Y_out[base + c] = __float2half_rn(y);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float x = __half2float(Y_in[base + c]) + __half2float(te_row[c]);
        X_out[base + c] = x;
        sum += x;
    }
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = X_out[base + c] - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += 256) {
        float y = (X_out[base + c] - mean) * rstd * ln_w[c] + ln_b[c];
        Y_out[base + c] = __float2half_rn(y);
    }
}

extern "C" __global__ void laya_type_emb_add_f32(
    const half* __restrict__ Y_in,
    const half* __restrict__ type_emb,
    const int32_t* __restrict__ qtype,
    float* __restrict__ H_out,
    int M,
    int L,
    int D
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int b_idx = row / L;
    int64_t qt = static_cast<int64_t>(qtype[b_idx]);
    size_t base = static_cast<size_t>(row) * D;
    const half* te_row = type_emb + qt * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        H_out[base + c] = __half2float(Y_in[base + c]) + __half2float(te_row[c]);
    }
}

// ----------------------------------------------------------------------------- 4. Residual FP32 Add (+ Bias)
extern "C" __global__ void laya_residual_add_fp32(
    float* __restrict__ X,
    const half* __restrict__ R,
    const float* __restrict__ bias,
    int M,
    int D,
    int has_bias
) {
    int row = blockIdx.x;
    if (row >= M) return;
    size_t base = static_cast<size_t>(row) * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        float v = X[base + c] + __half2float(R[base + c]);
        if (has_bias) v += bias[c];
        X[base + c] = v;
    }
}

// ----------------------------------------------------------------------------- 5. Fused Bias (+ ReLU) In-Place
extern "C" __global__ void laya_bias_act_inplace_f16(
    half* __restrict__ X,
    const float* __restrict__ bias,
    int M,
    int N,
    int act_relu
) {
    int row = blockIdx.x;
    if (row >= M) return;
    size_t base = static_cast<size_t>(row) * N;
    if ((N & 1) == 0) {
        int N2 = N >> 1;
        __half2* X2 = reinterpret_cast<__half2*>(X + base);
        const float2* B2 = reinterpret_cast<const float2*>(bias);
        for (int c2 = blockIdx.y * 256 + threadIdx.x; c2 < N2; c2 += gridDim.y * 256) {
            __half2 hv = X2[c2];
            float2 bv = B2[c2];
            float v0 = __half2float(__low2half(hv)) + bv.x;
            float v1 = __half2float(__high2half(hv)) + bv.y;
            if (act_relu) {
                if (v0 < 0.0f) v0 = 0.0f;
                if (v1 < 0.0f) v1 = 0.0f;
            }
            X2[c2] = __floats2half2_rn(v0, v1);
        }
        return;
    }
    for (int c = blockIdx.y * 256 + threadIdx.x; c < N; c += gridDim.y * 256) {
        float v = __half2float(X[base + c]) + bias[c];
        if (act_relu && v < 0.0f) v = 0.0f;
        X[base + c] = __float2half_rn(v);
    }
}

// ----------------------------------------------------------------------------- 6. Exact erf-GeGLU
extern "C" __global__ void laya_geglu_f16(
    const half* __restrict__ Wi_out,
    half* __restrict__ G_out,
    int M,
    int F
) {
    int row = blockIdx.x;
    if (row >= M) return;
    size_t in_base = static_cast<size_t>(row) * (2 * F);
    size_t out_base = static_cast<size_t>(row) * F;
    if ((F & 1) == 0) {
        int F2 = F >> 1;
        const __half2* A2 = reinterpret_cast<const __half2*>(Wi_out + in_base);
        const __half2* B2 = reinterpret_cast<const __half2*>(Wi_out + in_base + F);
        __half2* G2 = reinterpret_cast<__half2*>(G_out + out_base);
        for (int c2 = blockIdx.y * 256 + threadIdx.x; c2 < F2; c2 += gridDim.y * 256) {
            __half2 av = A2[c2];
            __half2 bv = B2[c2];
            float a0 = __half2float(__low2half(av));
            float a1 = __half2float(__high2half(av));
            float b0 = __half2float(__low2half(bv));
            float b1 = __half2float(__high2half(bv));
            float g0 = 0.5f * a0 * (1.0f + erff(a0 * 0.7071067811865476f)) * b0;
            float g1 = 0.5f * a1 * (1.0f + erff(a1 * 0.7071067811865476f)) * b1;
            G2[c2] = __floats2half2_rn(g0, g1);
        }
        return;
    }
    for (int c = blockIdx.y * 256 + threadIdx.x; c < F; c += gridDim.y * 256) {
        float a = __half2float(Wi_out[in_base + c]);
        float b = __half2float(Wi_out[in_base + F + c]);
        float gelu_a = 0.5f * a * (1.0f + erff(a * 0.7071067811865476f));
        G_out[out_base + c] = __float2half_rn(gelu_a * b);
    }
}

// ----------------------------------------------------------------------------- 7. In-Place Rotate-Half RoPE on QKV
extern "C" __global__ void laya_rope_qkv_f16(
    half* __restrict__ qkv,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int M,
    int L,
    int H,
    int Dh
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int pos = row % L;
    int half_d = Dh >> 1;
    int total_pairs = 2 * H * half_d;
    size_t row_base = static_cast<size_t>(row) * (3 * H * Dh);
    const float* cs_row = cos_tab + static_cast<size_t>(pos) * half_d;
    const float* sn_row = sin_tab + static_cast<size_t>(pos) * half_d;

    for (int idx = threadIdx.x; idx < total_pairs; idx += 256) {
        int h_idx = idx / half_d;
        int d = idx - h_idx * half_d;
        float cs = cs_row[d];
        float sn = sn_row[d];
        size_t off = row_base + static_cast<size_t>(h_idx) * Dh + d;
        float x0 = __half2float(qkv[off]);
        float x1 = __half2float(qkv[off + half_d]);
        qkv[off]          = __float2half_rn(x0 * cs - x1 * sn);
        qkv[off + half_d] = __float2half_rn(x1 * cs + x0 * sn);
    }
}

// ----------------------------------------------------------------------------- 8. Selective Gather (X & Y)
extern "C" __global__ void laya_gather_xy(
    const float* __restrict__ X,
    const half* __restrict__ Y,
    const int32_t* __restrict__ sel_pos,
    int pos_stride,
    float* __restrict__ X_sel,
    half* __restrict__ Y_sel,
    int B,
    int L,
    int S,
    int D,
    int has_y
) {
    int idx = blockIdx.x;
    int b = idx / S;
    int s = idx - b * S;
    if (b >= B) return;
    int64_t p = static_cast<int64_t>(sel_pos[b * pos_stride + s]);
    if (p < 0) p = 0;
    if (p >= L) p = L - 1;
    size_t src = (static_cast<size_t>(b) * L + static_cast<size_t>(p)) * D;
    size_t dst = static_cast<size_t>(idx) * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        X_sel[dst + c] = X[src + c];
        if (has_y) {
            Y_sel[dst + c] = Y[src + c];
        }
    }
}

// ----------------------------------------------------------------------------- 9A. WMMA Zero-Copy FlashAttention v2 (Dh=64, 2 warps/CTA, 4 CTAs/SM, 52 TFLOPS)
// Grid: dim3(cdiv(L, 32), B * H), Block: 64 threads (2 warps, BQ=32, BC=32).
// Pre-scales Q by 1/sqrt(64)=0.125 so intra-tile Q@K^T and convex P@V run on full-rate
// sm_75 FP16 Tensor Cores (52 TFLOPS) while online softmax & cross-tile o_reg[32] stay FP32.
struct FlashAttn64Smem {
    union {
        half Qs[32][72];        // 4,608 B
        half Ss[2][16][40];     // 2,560 B
        half Pv[2][16][72];     // 4,608 B
    } u;
    half Ks[32][72];            // 4,608 B
    half Vs[32][72];            // 4,608 B
    half Ps[32][40];            // 2,560 B
};  // Total = 16,384 B (16 KB -> 4 CTAs / 8 warps per SM on Turing sm_75!)

extern "C" __global__ void __launch_bounds__(64, 4) laya_flash_attn_qkv_d64_f16(
    const half* __restrict__ qkv,
    const int32_t* __restrict__ lens,
    half* __restrict__ O,
    int B,
    int L,
    int H,
    int window
) {
    const int q_block = blockIdx.x * 32;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B || q_block >= L) return;

    const int tid = threadIdx.x;
    const int n_len = lens[b];
    if (n_len <= 0 || q_block >= n_len) {
        for (int idx = tid; idx < 32 * 8; idx += 64) {
            int r = idx >> 3;
            int d8 = (idx & 7) * 8;
            int q_idx = q_block + r;
            if (q_idx < L) {
                *reinterpret_cast<int4*>(O + ((static_cast<size_t>(b) * L + q_idx) * H + h) * 64 + d8) =
                    make_int4(0, 0, 0, 0);
            }
        }
        return;
    }

    __shared__ __align__(16) FlashAttn64Smem smem;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 1;
    const int sub = lane & 1;

    // 1. Load Q[q_block .. q_block+31] * 0.125 into smem.u.Qs, then into register fragments
    const __half2 h_scale = __floats2half2_rn(0.125f, 0.125f);
    for (int idx = tid; idx < 32 * 8; idx += 64) {
        int qr = idx >> 3;
        int d8 = (idx & 7) * 8;
        int q_idx = q_block + qr;
        int4 qv = make_int4(0, 0, 0, 0);
        if (q_idx < n_len) {
            qv = *reinterpret_cast<const int4*>(qkv + ((static_cast<size_t>(b) * L + q_idx) * 3 * H + h) * 64 + d8);
            __half2* h2 = reinterpret_cast<__half2*>(&qv);
            h2[0] = __hmul2(h2[0], h_scale);
            h2[1] = __hmul2(h2[1], h_scale);
            h2[2] = __hmul2(h2[2], h_scale);
            h2[3] = __hmul2(h2[3], h_scale);
        }
        *reinterpret_cast<int4*>(&smem.u.Qs[qr][d8]) = qv;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[4];
    #pragma unroll
    for (int d16 = 0; d16 < 4; ++d16) {
        wmma::load_matrix_sync(q_frag[d16], &smem.u.Qs[warp_id * 16][d16 * 16], 72);
    }
    __syncthreads();

    float o_reg[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) o_reg[j] = 0.0f;

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    const int q_idx = q_block + warp_id * 16 + r;

    const int k_start = (window > 0) ? max(0, ((q_block - window) / 32) * 32) : 0;
    const int k_end = (window > 0) ? min(n_len, q_block + 31 + window + 1) : n_len;

    for (int k_tile = k_start; k_tile < k_end; k_tile += 32) {
        for (int idx = tid; idx < 32 * 8; idx += 64) {
            int kr = idx >> 3;
            int d8 = (idx & 7) * 8;
            int k_idx = k_tile + kr;
            int4 kv_k = make_int4(0, 0, 0, 0);
            int4 kv_v = make_int4(0, 0, 0, 0);
            if (k_idx < n_len) {
                const half* base = qkv + (static_cast<size_t>(b) * L + k_idx) * (3 * H * 64);
                kv_k = *reinterpret_cast<const int4*>(base + (H + h) * 64 + d8);
                kv_v = *reinterpret_cast<const int4*>(base + (2 * H + h) * 64 + d8);
            }
            *reinterpret_cast<int4*>(&smem.Ks[kr][d8]) = kv_k;
            *reinterpret_cast<int4*>(&smem.Vs[kr][d8]) = kv_v;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, half> s_acc[2];
        wmma::fill_fragment(s_acc[0], __float2half(0.0f));
        wmma::fill_fragment(s_acc[1], __float2half(0.0f));
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb0, kb1;
            wmma::load_matrix_sync(kb0, &smem.Ks[0][d16 * 16], 72);
            wmma::load_matrix_sync(kb1, &smem.Ks[16][d16 * 16], 72);
            wmma::mma_sync(s_acc[0], q_frag[d16], kb0, s_acc[0]);
            wmma::mma_sync(s_acc[1], q_frag[d16], kb1, s_acc[1]);
        }
        wmma::store_matrix_sync(&smem.u.Ss[warp_id][0][0], s_acc[0], 40, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.u.Ss[warp_id][0][16], s_acc[1], 40, wmma::mem_row_major);
        __syncwarp();

        float m_loc = -1.0e30f;
        float vals[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            int k_idx = k_tile + c;
            bool ok = (q_idx < n_len) && (k_idx < n_len) &&
                      (window <= 0 || (k_idx >= q_idx - window && k_idx <= q_idx + window));
            float v = ok ? __half2float(smem.u.Ss[warp_id][r][c]) : -1.0e30f;
            vals[i] = v;
            m_loc = fmaxf(m_loc, v);
        }
        float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
        float m_new = fmaxf(m_prev, m_tile);
        bool has_any = (m_new > -1.0e20f);
        float alpha = has_any ? ((m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f) : 1.0f;
        float l_loc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            float p = (has_any && vals[i] > -1.0e20f) ? expf(vals[i] - m_new) : 0.0f;
            l_loc += p;
            smem.Ps[warp_id * 16 + r][c] = __float2half_rn(p);
        }
        float l_tile = l_loc + __shfl_xor_sync(0xffffffffu, l_loc, 1);
        if (has_any) {
            l_prev = l_prev * alpha + l_tile;
            m_prev = m_new;
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
        wmma::load_matrix_sync(pa0, &smem.Ps[warp_id * 16][0], 40);
        wmma::load_matrix_sync(pa1, &smem.Ps[warp_id * 16][16], 40);
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv_acc;
            wmma::fill_fragment(pv_acc, __float2half(0.0f));
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb0, vb1;
            wmma::load_matrix_sync(vb0, &smem.Vs[0][d16 * 16], 72);
            wmma::load_matrix_sync(vb1, &smem.Vs[16][d16 * 16], 72);
            wmma::mma_sync(pv_acc, pa0, vb0, pv_acc);
            wmma::mma_sync(pv_acc, pa1, vb1, pv_acc);
            wmma::store_matrix_sync(&smem.u.Pv[warp_id][0][d16 * 16], pv_acc, 72, wmma::mem_row_major);
        }
        __syncwarp();

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            __half2 pv2 = *reinterpret_cast<const __half2*>(&smem.u.Pv[warp_id][r][d]);
            o_reg[j * 2 + 0] = o_reg[j * 2 + 0] * alpha + __half2float(__low2half(pv2));
            o_reg[j * 2 + 1] = o_reg[j * 2 + 1] * alpha + __half2float(__high2half(pv2));
        }
        __syncthreads();
    }

    if (q_idx < L) {
        float inv_l = (q_idx < n_len && l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        half* out_ptr = O + ((static_cast<size_t>(b) * L + q_idx) * H + h) * 64;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            *reinterpret_cast<__half2*>(out_ptr + d) =
                __floats2half2_rn(o_reg[j * 2 + 0] * inv_l, o_reg[j * 2 + 1] * inv_l);
        }
    }
}

// ----------------------------------------------------------------------------- 9B. WMMA Selective Head FlashAttention v2 (Dh=64, 1 warp/CTA, 5 CTAs/SM)
struct SelAttn64Smem {
    union {
        half Qs[16][72];        // 2,304 B
        half Ss[16][40];        // 1,280 B
        half Pv[16][72];        // 2,304 B
    } u;
    half Ks[32][72];            // 4,608 B
    half Vs[32][72];            // 4,608 B
    half Ps[16][40];            // 1,280 B
};  // Total = 12,800 B (12.5 KB -> 5 CTAs per SM!)

extern "C" __global__ void __launch_bounds__(32, 5) laya_flash_attn_sel_d64_f16(
    const half* __restrict__ Q_sel,
    const half* __restrict__ KV,
    const int32_t* __restrict__ lens,
    half* __restrict__ O_sel,
    int B,
    int S,
    int L,
    int H
) {
    const int s_block = blockIdx.x * 16;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B || s_block >= S) return;

    const int lane = threadIdx.x;
    const int n_len = lens[b];
    if (n_len <= 0) {
        for (int idx = lane; idx < 16 * 8; idx += 32) {
            int sr = idx >> 3;
            int d8 = (idx & 7) * 8;
            int s_idx = s_block + sr;
            if (s_idx < S) {
                *reinterpret_cast<int4*>(O_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * 64 + d8) =
                    make_int4(0, 0, 0, 0);
            }
        }
        return;
    }

    __shared__ __align__(16) SelAttn64Smem smem;
    const int r = lane >> 1;
    const int sub = lane & 1;

    const __half2 h_scale = __floats2half2_rn(0.125f, 0.125f);
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        int sr = idx >> 3;
        int d8 = (idx & 7) * 8;
        int s_idx = s_block + sr;
        int4 qv = make_int4(0, 0, 0, 0);
        if (s_idx < S) {
            qv = *reinterpret_cast<const int4*>(Q_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * 64 + d8);
            __half2* h2 = reinterpret_cast<__half2*>(&qv);
            h2[0] = __hmul2(h2[0], h_scale);
            h2[1] = __hmul2(h2[1], h_scale);
            h2[2] = __hmul2(h2[2], h_scale);
            h2[3] = __hmul2(h2[3], h_scale);
        }
        *reinterpret_cast<int4*>(&smem.u.Qs[sr][d8]) = qv;
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[4];
    #pragma unroll
    for (int d16 = 0; d16 < 4; ++d16) {
        wmma::load_matrix_sync(q_frag[d16], &smem.u.Qs[0][d16 * 16], 72);
    }
    __syncwarp();

    float o_reg[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) o_reg[j] = 0.0f;

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    const int s_idx = s_block + r;

    for (int k_tile = 0; k_tile < n_len; k_tile += 32) {
        for (int idx = lane; idx < 32 * 8; idx += 32) {
            int kr = idx >> 3;
            int d8 = (idx & 7) * 8;
            int k_idx = k_tile + kr;
            int4 kv_k = make_int4(0, 0, 0, 0);
            int4 kv_v = make_int4(0, 0, 0, 0);
            if (k_idx < n_len) {
                const half* base = KV + (static_cast<size_t>(b) * L + k_idx) * (2 * H * 64);
                kv_k = *reinterpret_cast<const int4*>(base + h * 64 + d8);
                kv_v = *reinterpret_cast<const int4*>(base + (H + h) * 64 + d8);
            }
            *reinterpret_cast<int4*>(&smem.Ks[kr][d8]) = kv_k;
            *reinterpret_cast<int4*>(&smem.Vs[kr][d8]) = kv_v;
        }
        __syncwarp();

        wmma::fragment<wmma::accumulator, 16, 16, 16, half> s_acc[2];
        wmma::fill_fragment(s_acc[0], __float2half(0.0f));
        wmma::fill_fragment(s_acc[1], __float2half(0.0f));
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb0, kb1;
            wmma::load_matrix_sync(kb0, &smem.Ks[0][d16 * 16], 72);
            wmma::load_matrix_sync(kb1, &smem.Ks[16][d16 * 16], 72);
            wmma::mma_sync(s_acc[0], q_frag[d16], kb0, s_acc[0]);
            wmma::mma_sync(s_acc[1], q_frag[d16], kb1, s_acc[1]);
        }
        wmma::store_matrix_sync(&smem.u.Ss[0][0], s_acc[0], 40, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.u.Ss[0][16], s_acc[1], 40, wmma::mem_row_major);
        __syncwarp();

        float m_loc = -1.0e30f;
        float vals[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            int k_idx = k_tile + c;
            bool ok = (s_idx < S) && (k_idx < n_len);
            float v = ok ? __half2float(smem.u.Ss[r][c]) : -1.0e30f;
            vals[i] = v;
            m_loc = fmaxf(m_loc, v);
        }
        float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
        float m_new = fmaxf(m_prev, m_tile);
        bool has_any = (m_new > -1.0e20f);
        float alpha = has_any ? ((m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f) : 1.0f;
        float l_loc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = i * 2 + sub;
            float p = (has_any && vals[i] > -1.0e20f) ? expf(vals[i] - m_new) : 0.0f;
            l_loc += p;
            smem.Ps[r][c] = __float2half_rn(p);
        }
        float l_tile = l_loc + __shfl_xor_sync(0xffffffffu, l_loc, 1);
        if (has_any) {
            l_prev = l_prev * alpha + l_tile;
            m_prev = m_new;
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
        wmma::load_matrix_sync(pa0, &smem.Ps[0][0], 40);
        wmma::load_matrix_sync(pa1, &smem.Ps[0][16], 40);
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv_acc;
            wmma::fill_fragment(pv_acc, __float2half(0.0f));
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb0, vb1;
            wmma::load_matrix_sync(vb0, &smem.Vs[0][d16 * 16], 72);
            wmma::load_matrix_sync(vb1, &smem.Vs[16][d16 * 16], 72);
            wmma::mma_sync(pv_acc, pa0, vb0, pv_acc);
            wmma::mma_sync(pv_acc, pa1, vb1, pv_acc);
            wmma::store_matrix_sync(&smem.u.Pv[0][d16 * 16], pv_acc, 72, wmma::mem_row_major);
        }
        __syncwarp();

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            __half2 pv2 = *reinterpret_cast<const __half2*>(&smem.u.Pv[r][d]);
            o_reg[j * 2 + 0] = o_reg[j * 2 + 0] * alpha + __half2float(__low2half(pv2));
            o_reg[j * 2 + 1] = o_reg[j * 2 + 1] * alpha + __half2float(__high2half(pv2));
        }
        __syncwarp();
    }

    if (s_idx < S) {
        float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        half* out_ptr = O_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * 64;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = j * 4 + sub * 2;
            *reinterpret_cast<__half2*>(out_ptr + d) =
                __floats2half2_rn(o_reg[j * 2 + 0] * inv_l, o_reg[j * 2 + 1] * inv_l);
        }
    }
}

// ----------------------------------------------------------------------------- 9C. Generic SIMT Online-Softmax Attention Fallback (Dh != 64, Dh <= 128)
extern "C" __global__ void laya_simt_attn_qkv_f16(
    const half* __restrict__ qkv,
    const int32_t* __restrict__ lens,
    half* __restrict__ O,
    int B,
    int L,
    int H,
    int Dh,
    int window
) {
    // 1 warp (32 threads) per (q_idx, b, h)
    int q_idx = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    if (b >= B || q_idx >= L) return;

    int lane = threadIdx.x;
    int n_len = lens[b];
    half* out_ptr = O + ((static_cast<size_t>(b) * L + q_idx) * H + h) * Dh;
    if (n_len <= 0 || q_idx >= n_len) {
        for (int d = lane; d < Dh; d += 32) out_ptr[d] = __float2half(0.0f);
        return;
    }

    float scale = rsqrtf(static_cast<float>(Dh));
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const half* q_ptr = qkv + ((static_cast<size_t>(b) * L + q_idx) * 3 * H + h) * Dh;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) q_reg[i] = __half2float(q_ptr[d]) * scale;
    }

    int k_start = (window > 0) ? max(0, q_idx - window) : 0;
    int k_end = (window > 0) ? min(n_len, q_idx + window + 1) : n_len;
    float m_prev = -1.0e30f;
    float l_prev = 0.0f;

    for (int k_idx = k_start; k_idx < k_end; ++k_idx) {
        const half* base = qkv + (static_cast<size_t>(b) * L + k_idx) * (3 * H * Dh);
        const half* k_ptr = base + (H + h) * Dh;
        const half* v_ptr = base + (2 * H + h) * Dh;
        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) dot += q_reg[i] * __half2float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        float m_new = fmaxf(m_prev, dot);
        float alpha = (m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) o_reg[i] = o_reg[i] * alpha + p * __half2float(v_ptr[d]);
        }
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) out_ptr[d] = __float2half_rn(o_reg[i] * inv_l);
    }
}

extern "C" __global__ void laya_simt_attn_sel_f16(
    const half* __restrict__ Q_sel,
    const half* __restrict__ KV,
    const int32_t* __restrict__ lens,
    half* __restrict__ O_sel,
    int B,
    int S,
    int L,
    int H,
    int Dh
) {
    int s_idx = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    if (b >= B || s_idx >= S) return;

    int lane = threadIdx.x;
    int n_len = lens[b];
    half* out_ptr = O_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * Dh;
    if (n_len <= 0) {
        for (int d = lane; d < Dh; d += 32) out_ptr[d] = __float2half(0.0f);
        return;
    }

    float scale = rsqrtf(static_cast<float>(Dh));
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const half* q_ptr = Q_sel + ((static_cast<size_t>(b) * S + s_idx) * H + h) * Dh;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) q_reg[i] = __half2float(q_ptr[d]) * scale;
    }

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    for (int k_idx = 0; k_idx < n_len; ++k_idx) {
        const half* base = KV + (static_cast<size_t>(b) * L + k_idx) * (2 * H * Dh);
        const half* k_ptr = base + h * Dh;
        const half* v_ptr = base + (H + h) * Dh;
        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) dot += q_reg[i] * __half2float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        float m_new = fmaxf(m_prev, dot);
        float alpha = (m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            if (d < Dh) o_reg[i] = o_reg[i] * alpha + p * __half2float(v_ptr[d]);
        }
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < Dh) out_ptr[d] = __float2half_rn(o_reg[i] * inv_l);
    }
}

// ----------------------------------------------------------------------------- 10. Post-Head Kernels (In-Graph)
extern "C" __global__ void laya_scorer_ln_f16(
    const float* __restrict__ MK,
    int mk_stride0,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    half* __restrict__ Y_out,
    int B,
    int K_b,
    int D,
    float eps
) {
    int idx = blockIdx.x;
    int b = idx / K_b;
    int k = idx - b * K_b;
    if (b >= B) return;
    __shared__ float s_red[8];

    const float* src = MK + static_cast<size_t>(b) * mk_stride0 + static_cast<size_t>(k) * D;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) sum += src[c];
    float mean = block_reduce_sum_256(sum, s_red) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float d = src[c] - mean;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / static_cast<float>(D) + eps);

    half* dst = Y_out + static_cast<size_t>(idx) * D;
    for (int c = threadIdx.x; c < D; c += 256) {
        float y = (src[c] - mean) * rstd * ln_w[c] + ln_b[c];
        dst[c] = __float2half_rn(y);
    }
}

extern "C" __global__ void laya_scorer_gelu_linear2(
    const half* __restrict__ H_in,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    const int8_t* __restrict__ mmask_i8,
    int mmask_stride,
    float* __restrict__ logits_out,
    int B,
    int K_b,
    int D
) {
    int idx = blockIdx.x;
    int b = idx / K_b;
    int k = idx - b * K_b;
    if (b >= B) return;
    __shared__ float s_red[8];

    const half* row = H_in + static_cast<size_t>(idx) * D;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float x = __half2float(row[c]) + b1[c];
        float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
        acc += g * w2[c];
    }
    float raw = block_reduce_sum_256(acc, s_red) + b2[0];
    if (threadIdx.x == 0) {
        int8_t m_code = mmask_i8[b * mmask_stride + k];
        logits_out[idx] = (m_code > 0) ? raw : -10000.0f;
    }
}

extern "C" __global__ void laya_logits_to_act_in(
    const float* __restrict__ pooled,
    int pooled_stride,
    const float* __restrict__ logits_in,
    const int8_t* __restrict__ mmask_i8,
    int mmask_stride,
    half* __restrict__ act_in_out,
    int B,
    int K_b,
    int D,
    int D_pad
) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_feats[4];

    if (threadIdx.x == 0) {
        const float* lg = logits_in + static_cast<size_t>(b) * K_b;
        const int8_t* mm = mmask_i8 + static_cast<size_t>(b) * mmask_stride;
        int any_in = 0;
        int k_valid = 0;
        for (int k = 0; k < K_b; ++k) {
            if (mm[k] >= 0) any_in = 1;
            if (mm[k] > 0) k_valid += 1;
        }
        float m_max = -1.0e30f;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm && lg[k] > m_max) m_max = lg[k];
        }
        float sum_ex = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm) sum_ex += expf(lg[k] - m_max);
        }
        float inv_sum = (sum_ex > 0.0f) ? (1.0f / sum_ex) : 0.0f;
        float k_clamped = static_cast<float>(k_valid > 2 ? k_valid : 2);
        float ent_sum = 0.0f;
        float top1 = -1.0f;
        int top1_idx = 0;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm) {
                float p = expf(lg[k] - m_max) * inv_sum;
                float p_safe = fmaxf(p, 1.0e-9f);
                ent_sum -= p * logf(p_safe);
                if (p > top1) {
                    top1 = p;
                    top1_idx = k;
                }
            }
        }
        float top2 = 0.0f;
        for (int k = 0; k < K_b; ++k) {
            bool in_sm = any_in ? (mm[k] >= 0) : (k == 0);
            if (in_sm && k != top1_idx) {
                float p = expf(lg[k] - m_max) * inv_sum;
                if (p > top2) top2 = p;
            }
        }
        s_feats[0] = top1;
        s_feats[1] = top1 - top2;
        s_feats[2] = ent_sum / logf(k_clamped);
        s_feats[3] = k_clamped / 255.0f;
    }
    __syncthreads();

    const float* p_row = pooled + static_cast<size_t>(b) * pooled_stride;
    half* dst = act_in_out + static_cast<size_t>(b) * D_pad;
    for (int c = threadIdx.x; c < D_pad; c += 256) {
        float val = 0.0f;
        if (c < D) val = p_row[c];
        else if (c < D + 4) val = s_feats[c - D];
        dst[c] = __float2half_rn(val);
    }
}

extern "C" __global__ void laya_act_head_out(
    const half* __restrict__ act_h,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    const float* __restrict__ logits_in,
    float* __restrict__ act_logits_out,
    float* __restrict__ comb_out,
    int B,
    int K_b,
    int n_act,
    int act_h_dim
) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_red[8];

    const half* h_row = act_h + static_cast<size_t>(b) * act_h_dim;
    for (int a = 0; a < n_act; ++a) {
        const float* w_row = w2 + static_cast<size_t>(a) * act_h_dim;
        float acc = 0.0f;
        for (int c = threadIdx.x; c < act_h_dim; c += 256) {
            float x = __half2float(h_row[c]) + b1[c];
            float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
            acc += g * w_row[c];
        }
        float al = block_reduce_sum_256(acc, s_red) + b2[a];
        if (threadIdx.x == 0) {
            act_logits_out[static_cast<size_t>(b) * n_act + a] = al;
        }
    }
    __syncthreads();

    float* comb_row = comb_out + static_cast<size_t>(b) * (K_b + n_act);
    const float* lg_row = logits_in + static_cast<size_t>(b) * K_b;
    for (int k = threadIdx.x; k < K_b; k += 256) {
        comb_row[k] = lg_row[k];
    }
    if (threadIdx.x == 0) {
        const float* al_row = act_logits_out + static_cast<size_t>(b) * n_act;
        float m_max = -1.0e30f;
        for (int a = 0; a < n_act; ++a) m_max = fmaxf(m_max, al_row[a]);
        float denom = 0.0f;
        for (int a = 0; a < n_act; ++a) denom += expf(al_row[a] - m_max);
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int a = 0; a < n_act; ++a) {
            comb_row[K_b + a] = expf(al_row[a] - m_max) * inv_d;
        }
    }
}

// ----------------------------------------------------------------------------- 11. W8A16 Split-K WMMA + Dequant
__device__ __forceinline__ void fast_s8x4_to_h2x2(uint32_t s8x4, __half2 &out0, __half2 &out1) {
    uint32_t u = s8x4 ^ 0x80808080u;
    const uint32_t hi = 0x00640064u;
    uint32_t p0 = __byte_perm(u, hi, 0x4140u);
    uint32_t p1 = __byte_perm(u, hi, 0x4342u);
    const uint32_t bias_bits = 0x64806480u;
    out0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), *reinterpret_cast<const __half2*>(&bias_bits));
    out1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), *reinterpret_cast<const __half2*>(&bias_bits));
}

extern "C" __global__ void laya_dequant_w8_f16(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ scale,
    half* __restrict__ w_out,
    int N_rows,
    int K_cols
) {
    if ((K_cols & 3) == 0) {
        uint32_t idx4 = blockIdx.x * 256u + threadIdx.x;
        uint32_t k4 = static_cast<uint32_t>(K_cols) >> 2;
        uint32_t total4 = static_cast<uint32_t>(N_rows) * k4;
        if (idx4 >= total4) return;
        uint32_t n_idx = idx4 / k4;
        uint32_t s8x4 = reinterpret_cast<const uint32_t*>(w_i8)[idx4];
        __half2 h0, h1;
        fast_s8x4_to_h2x2(s8x4, h0, h1);
        __half2 sc2 = __floats2half2_rn(scale[n_idx], scale[n_idx]);
        uint2 out_u2;
        __half2 o0 = __hmul2(h0, sc2);
        __half2 o1 = __hmul2(h1, sc2);
        out_u2.x = *reinterpret_cast<const uint32_t*>(&o0);
        out_u2.y = *reinterpret_cast<const uint32_t*>(&o1);
        reinterpret_cast<uint2*>(w_out)[idx4] = out_u2;
        return;
    }
    size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    size_t total = static_cast<size_t>(N_rows) * K_cols;
    if (idx >= total) return;
    size_t n_idx = idx / static_cast<size_t>(K_cols);
    float v = static_cast<float>(w_i8[idx]) * scale[n_idx];
    w_out[idx] = __float2half_rn(v);
}

template<int BM, int SPLIT_K>
__device__ __forceinline__ void w8a16_sk_body(
    const half* __restrict__ A,
    const int8_t* __restrict__ B,
    const float* __restrict__ scale,
    half* __restrict__ C,
    float* __restrict__ workspace,
    int M, int N, int K
) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    const int m_base = by * BM;
    const int n_base = bx * 64;

    const int k_tiles_total = K / 32;
    const int k_tiles_per_split = (k_tiles_total + SPLIT_K - 1) / SPLIT_K;
    const int st_start = bz * k_tiles_per_split;
    const int st_end = min(k_tiles_total, st_start + k_tiles_per_split);
    if (st_start >= st_end) return;

    __shared__ __align__(16) half As[BM][40];
    __shared__ __align__(16) half Bs[64][40];

    constexpr int M_TILES = BM / 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[M_TILES];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        wmma::fill_fragment(acc[mi], 0.0f);
    }

    int r_b = tid >> 1;
    int c_b = (tid & 1) * 16;
    constexpr int A_ITERS = (BM * 4 + 127) / 128;

    int k0 = st_start * 32;
    int4 reg_a[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        int idx = it * 128 + tid;
        if (idx < BM * 4) {
            int gm = m_base + (idx >> 2);
            reg_a[it] = (gm < M)
                ? *reinterpret_cast<const int4*>(A + static_cast<size_t>(gm) * K + k0 + (idx & 3) * 8)
                : make_int4(0, 0, 0, 0);
        }
    }
    uint4 reg_q = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(n_base + r_b) * K + k0 + c_b);

    for (int st = st_start; st < st_end; ++st) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = it * 128 + tid;
            if (idx < BM * 4) {
                *reinterpret_cast<int4*>(&As[idx >> 2][(idx & 3) * 8]) = reg_a[it];
            }
        }
        __half2 h[8];
        fast_s8x4_to_h2x2(reg_q.x, h[0], h[1]);
        fast_s8x4_to_h2x2(reg_q.y, h[2], h[3]);
        fast_s8x4_to_h2x2(reg_q.z, h[4], h[5]);
        fast_s8x4_to_h2x2(reg_q.w, h[6], h[7]);
        *reinterpret_cast<int4*>(&Bs[r_b][c_b])     = *reinterpret_cast<int4*>(&h[0]);
        *reinterpret_cast<int4*>(&Bs[r_b][c_b + 8]) = *reinterpret_cast<int4*>(&h[4]);
        __syncthreads();

        if (st + 1 < st_end) {
            int kn = (st + 1) * 32;
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int idx = it * 128 + tid;
                if (idx < BM * 4) {
                    int gm = m_base + (idx >> 2);
                    reg_a[it] = (gm < M)
                        ? *reinterpret_cast<const int4*>(A + static_cast<size_t>(gm) * K + kn + (idx & 3) * 8)
                        : make_int4(0, 0, 0, 0);
                }
            }
            reg_q = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(n_base + r_b) * K + kn + c_b);
        }

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, &Bs[warp_id * 16][ks], 40);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, &As[mi * 16][ks], 40);
                wmma::mma_sync(acc[mi], a_frag, b_frag, acc[mi]);
            }
        }
        __syncthreads();
    }

    float* OutTile = reinterpret_cast<float*>(&Bs[0][0]);
    for (int mi = 0; mi < M_TILES; ++mi) {
        wmma::store_matrix_sync(OutTile + warp_id * 16, acc[mi], 64, wmma::mem_row_major);
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int r = idx >> 5;
            int c2 = (idx & 31) * 2;
            int gm = m_base + mi * 16 + r;
            if (gm < M) {
                int gn = n_base + c2;
                float2 raw = *reinterpret_cast<const float2*>(&OutTile[r * 64 + c2]);
                float v0 = raw.x * scale[gn];
                float v1 = raw.y * scale[gn + 1];
                if constexpr (SPLIT_K == 1) {
                    *reinterpret_cast<__half2*>(C + static_cast<size_t>(gm) * N + gn) = __floats2half2_rn(v0, v1);
                } else {
                    *reinterpret_cast<float2*>(workspace + (static_cast<size_t>(bz) * M + gm) * N + gn) =
                        make_float2(v0, v1);
                }
            }
        }
        __syncthreads();
    }
}

#define DEFINE_W8A16_SK(BM, SK) \
extern "C" __global__ void __launch_bounds__(128, 2) laya_w8a16_sk_##BM##_##SK( \
    const half* __restrict__ A, const int8_t* __restrict__ B, const float* __restrict__ scale, \
    half* __restrict__ C, float* __restrict__ workspace, int M, int N, int K \
) { w8a16_sk_body<BM, SK>(A, B, scale, C, workspace, M, N, K); }

DEFINE_W8A16_SK(16, 4)
DEFINE_W8A16_SK(16, 2)
DEFINE_W8A16_SK(16, 1)
DEFINE_W8A16_SK(48, 4)
DEFINE_W8A16_SK(48, 2)
DEFINE_W8A16_SK(48, 1)
DEFINE_W8A16_SK(80, 4)
DEFINE_W8A16_SK(80, 2)
DEFINE_W8A16_SK(80, 1)

template<int SPLIT_K>
__device__ __forceinline__ void w8a16_reduce_body(
    const float* __restrict__ workspace,
    half* __restrict__ C,
    int MN
) {
    int idx2 = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx2 < MN) {
        float2 acc = *reinterpret_cast<const float2*>(workspace + idx2);
        #pragma unroll
        for (int s = 1; s < SPLIT_K; ++s) {
            float2 p = *reinterpret_cast<const float2*>(workspace + static_cast<size_t>(s) * MN + idx2);
            acc.x += p.x;
            acc.y += p.y;
        }
        *reinterpret_cast<__half2*>(C + idx2) = __floats2half2_rn(acc.x, acc.y);
    }
}

extern "C" __global__ void laya_w8a16_reduce_4(const float* ws, half* C, int MN) { w8a16_reduce_body<4>(ws, C, MN); }
extern "C" __global__ void laya_w8a16_reduce_2(const float* ws, half* C, int MN) { w8a16_reduce_body<2>(ws, C, MN); }
