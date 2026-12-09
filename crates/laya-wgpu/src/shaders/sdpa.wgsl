// High-Throughput Online-Softmax Tiled Attention (FP32 accum, zero O(L^2) mask buffer!).
// - `sdpa_packed`: 1 thread = 1 query `(b, h, q)` (`workgroup_size(32, 1, 1)` = 32 queries sharing `BK = 8`
//   keys/values in `vec4<f32>` shared memory — ONLY 2 `workgroupBarrier()`s per 8 keys instead of 40!!).
// - `sdpa_selective`: `workgroup_size(16, 4, 1)` parallelizes across `Dh` for small `S = 1 + K`.

struct SdpaParams {
    batch_size: u32,
    q_len: u32,
    kv_len: u32,
    num_heads: u32,
    head_dim: u32,
    window: u32, // 0 = global attention, >0 = inclusive |q - k| <= window
    scale: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: SdpaParams;
@group(0) @binding(1) var<storage, read> q_or_qkv: array<f32>;
@group(0) @binding(2) var<storage, read> kv_in: array<f32>;
@group(0) @binding(3) var<storage, read> lens: array<i32>;
@group(0) @binding(4) var<storage, read_write> attn_out: array<f32>;

// BK = 8 keys * 32 vec4s (max Dh = 128) = 256 vec4s = 4 KB each (8.25 KB total < 16 KB WebGPU limit!)
var<workgroup> smem_k4: array<vec4<f32>, 256>;
var<workgroup> smem_v4: array<vec4<f32>, 256>;
var<workgroup> wg_dot: array<f32, 64>;

// Specialized zero-spill `Dh = 64` (16 x vec4<f32>) FlashAttention kernel for ModernBERT & mmBERT!
// Grid: (cdiv(q_len, 32), batch_size * num_heads, 1), workgroup_size(32, 1, 1)
@compute @workgroup_size(32, 1, 1)
fn sdpa_packed_dh64(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x; // 0..31
    let q_min = wg_id.x * 32u;
    let q_idx = q_min + tid;
    let bh = wg_id.y;
    let b = bh / params.num_heads;
    let h = bh - b * params.num_heads;

    let d_model = params.num_heads * 64u;
    let qkv_row_stride = 3u * d_model;

    let raw_len = select(0, lens[b], b < params.batch_size);
    let row_len = u32(max(raw_len, 0));
    let q_valid = (b < params.batch_size) && (q_idx < params.q_len) && (q_idx < row_len);

    var q_reg: array<vec4<f32>, 16>;
    var acc: array<vec4<f32>, 16>;
    for (var v: u32 = 0u; v < 16u; v = v + 1u) {
        q_reg[v] = vec4<f32>(0.0);
        acc[v] = vec4<f32>(0.0);
    }

    if (q_valid) {
        let q_base = (b * params.q_len + q_idx) * qkv_row_stride + h * 64u;
        for (var v: u32 = 0u; v < 16u; v = v + 1u) {
            let qo = q_base + v * 4u;
            q_reg[v] = vec4<f32>(
                q_or_qkv[qo + 0u],
                q_or_qkv[qo + 1u],
                q_or_qkv[qo + 2u],
                q_or_qkv[qo + 3u],
            ) * params.scale;
        }
    }

    var m_i: f32 = -1.0e30;
    var l_i: f32 = 0.0;

    let q_max_u = min(q_min + 31u, max(params.q_len, 1u) - 1u);
    var k_start: u32 = 0u;
    var k_end: u32 = params.kv_len;
    if (params.window > 0u) {
        if (q_min > params.window) {
            k_start = ((q_min - params.window) >> 4u) << 4u;
        }
        k_end = min(params.kv_len, q_max_u + params.window + 1u);
    }

    // BK = 16 keys * 16 vec4s = 256 vec4s (fits in existing smem_k4[256] & smem_v4[256]!)
    var k_tile = k_start;
    loop {
        if (k_tile >= k_end) {
            break;
        }
        // 32 threads load 16 * 16 = 256 vec4s (8 vec4s per thread, shift/mask division!)
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            let idx = tid + s * 32u;
            let kk = idx >> 4u;
            let vv = idx & 15u;
            let k_pos = k_tile + kk;
            var kv_k = vec4<f32>(0.0);
            var kv_v = vec4<f32>(0.0);
            if (b < params.batch_size && k_pos < params.kv_len && k_pos < row_len) {
                let row_off = (b * params.kv_len + k_pos) * qkv_row_stride;
                let ko = row_off + d_model + h * 64u + vv * 4u;
                let vo = row_off + 2u * d_model + h * 64u + vv * 4u;
                kv_k = vec4<f32>(q_or_qkv[ko + 0u], q_or_qkv[ko + 1u], q_or_qkv[ko + 2u], q_or_qkv[ko + 3u]);
                kv_v = vec4<f32>(q_or_qkv[vo + 0u], q_or_qkv[vo + 1u], q_or_qkv[vo + 2u], q_or_qkv[vo + 3u]);
            }
            smem_k4[idx] = kv_k;
            smem_v4[idx] = kv_v;
        }
        workgroupBarrier();

        if (q_valid) {
            for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
                let k_pos = k_tile + kk;
                var key_ok = k_pos < row_len;
                if (params.window > 0u && key_ok) {
                    key_ok = abs(i32(q_idx) - i32(k_pos)) <= i32(params.window);
                }
                if (key_ok) {
                    let kb = kk * 16u;
                    var score: f32 = 0.0;
                    for (var v: u32 = 0u; v < 16u; v = v + 1u) {
                        score = score + dot(q_reg[v], smem_k4[kb + v]);
                    }
                    let m_new = max(m_i, score);
                    let alpha = exp(m_i - m_new);
                    let beta = exp(score - m_new);
                    l_i = l_i * alpha + beta;
                    for (var v: u32 = 0u; v < 16u; v = v + 1u) {
                        acc[v] = acc[v] * alpha + beta * smem_v4[kb + v];
                    }
                    m_i = m_new;
                }
            }
        }
        workgroupBarrier();
        k_tile = k_tile + 16u;
    }

    if (b < params.batch_size && q_idx < params.q_len) {
        let out_base = (b * params.q_len + q_idx) * d_model + h * 64u;
        let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
        for (var v: u32 = 0u; v < 16u; v = v + 1u) {
            let oo = out_base + v * 4u;
            let ov = acc[v] * inv_l;
            attn_out[oo + 0u] = ov.x;
            attn_out[oo + 1u] = ov.y;
            attn_out[oo + 2u] = ov.z;
            attn_out[oo + 3u] = ov.w;
        }
    }
}

// Grid: (cdiv(q_len, 32), batch_size * num_heads, 1), workgroup_size(32, 1, 1)
@compute @workgroup_size(32, 1, 1)
fn sdpa_packed(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x; // 0..31
    let q_min = wg_id.x * 32u;
    let q_idx = q_min + tid;
    let bh = wg_id.y;
    let b = bh / params.num_heads;
    let h = bh - b * params.num_heads;

    let dh = params.head_dim;
    let dh4 = dh >> 2u; // 8 (Dh=32), 16 (Dh=64), 32 (Dh=128)
    let d_model = params.num_heads * dh;
    let qkv_row_stride = 3u * d_model;

    let raw_len = select(0, lens[b], b < params.batch_size);
    let row_len = u32(max(raw_len, 0));
    let q_valid = (b < params.batch_size) && (q_idx < params.q_len) && (q_idx < row_len);

    var q_reg: array<vec4<f32>, 32>;
    var acc: array<vec4<f32>, 32>;
    for (var v: u32 = 0u; v < 32u; v = v + 1u) {
        q_reg[v] = vec4<f32>(0.0);
        acc[v] = vec4<f32>(0.0);
    }

    if (q_valid) {
        let q_base = (b * params.q_len + q_idx) * qkv_row_stride + h * dh;
        for (var v: u32 = 0u; v < 32u; v = v + 1u) {
            if (v < dh4) {
                let qo = q_base + v * 4u;
                q_reg[v] = vec4<f32>(
                    q_or_qkv[qo + 0u],
                    q_or_qkv[qo + 1u],
                    q_or_qkv[qo + 2u],
                    q_or_qkv[qo + 3u],
                ) * params.scale;
            }
        }
    }

    var m_i: f32 = -1.0e30;
    var l_i: f32 = 0.0;

    let q_max_u = min(q_min + 31u, max(params.q_len, 1u) - 1u);
    var k_start: u32 = 0u;
    var k_end: u32 = params.kv_len;
    if (params.window > 0u) {
        if (q_min > params.window) {
            k_start = ((q_min - params.window) >> 3u) << 3u;
        }
        k_end = min(params.kv_len, q_max_u + params.window + 1u);
    }

    let total_kv_vec4 = 8u * dh4;
    var k_tile = k_start;
    loop {
        if (k_tile >= k_end) {
            break;
        }

        // 32 threads cooperatively load 8 keys & 8 values as vec4<f32>
        var idx = tid;
        loop {
            if (idx >= total_kv_vec4) {
                break;
            }
            let kk = idx / dh4;
            let vv = idx - kk * dh4;
            let k_pos = k_tile + kk;
            var kv_k = vec4<f32>(0.0);
            var kv_v = vec4<f32>(0.0);
            if (b < params.batch_size && k_pos < params.kv_len && k_pos < row_len) {
                let row_off = (b * params.kv_len + k_pos) * qkv_row_stride;
                let ko = row_off + d_model + h * dh + vv * 4u;
                let vo = row_off + 2u * d_model + h * dh + vv * 4u;
                kv_k = vec4<f32>(q_or_qkv[ko + 0u], q_or_qkv[ko + 1u], q_or_qkv[ko + 2u], q_or_qkv[ko + 3u]);
                kv_v = vec4<f32>(q_or_qkv[vo + 0u], q_or_qkv[vo + 1u], q_or_qkv[vo + 2u], q_or_qkv[vo + 3u]);
            }
            smem_k4[kk * 32u + vv] = kv_k;
            smem_v4[kk * 32u + vv] = kv_v;
            idx = idx + 32u;
        }
        workgroupBarrier();

        if (q_valid) {
            for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
                let k_pos = k_tile + kk;
                var key_ok = k_pos < row_len;
                if (params.window > 0u && key_ok) {
                    key_ok = abs(i32(q_idx) - i32(k_pos)) <= i32(params.window);
                }
                if (key_ok) {
                    let kb = kk * 32u;
                    var score: f32 = 0.0;
                    for (var v: u32 = 0u; v < 32u; v = v + 1u) {
                        if (v < dh4) {
                            score = score + dot(q_reg[v], smem_k4[kb + v]);
                        }
                    }
                    let m_new = max(m_i, score);
                    let alpha = exp(m_i - m_new);
                    let beta = exp(score - m_new);
                    l_i = l_i * alpha + beta;
                    for (var v: u32 = 0u; v < 32u; v = v + 1u) {
                        if (v < dh4) {
                            acc[v] = acc[v] * alpha + beta * smem_v4[kb + v];
                        }
                    }
                    m_i = m_new;
                }
            }
        }
        workgroupBarrier();

        k_tile = k_tile + 8u;
    }

    if (b < params.batch_size && q_idx < params.q_len) {
        let out_base = (b * params.q_len + q_idx) * d_model + h * dh;
        let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
        for (var v: u32 = 0u; v < 32u; v = v + 1u) {
            if (v < dh4) {
                let oo = out_base + v * 4u;
                let ov = acc[v] * inv_l;
                attn_out[oo + 0u] = ov.x;
                attn_out[oo + 1u] = ov.y;
                attn_out[oo + 2u] = ov.z;
                attn_out[oo + 3u] = ov.w;
            }
        }
    }
}

// Selective Head Attention: Q_sel [B, S, H * Dh], KV [B, L, 2 * H * Dh] -> attn_out [B, S, H * Dh]
// Grid: (cdiv(S, 4), B * H, 1), workgroup_size(16, 4, 1)
@compute @workgroup_size(16, 4, 1)
fn sdpa_selective(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..15
    let ty = lid.y; // 0..3
    let tid = ty * 16u + tx;

    let q_idx = wg_id.x * 4u + ty;
    let bh = wg_id.y;
    let b = bh / params.num_heads;
    let h = bh - b * params.num_heads;

    let dh = params.head_dim;
    let dh4 = dh >> 2u;
    let d_model = params.num_heads * dh;
    let kv_row_stride = 2u * d_model;

    let raw_len = select(0, lens[b], b < params.batch_size);
    let eff_len = u32(max(raw_len, 1));
    let q_valid = (b < params.batch_size) && (q_idx < params.q_len) && (tx < dh4);

    var q_v0 = vec4<f32>(0.0);
    var q_v1 = vec4<f32>(0.0);
    var acc_v0 = vec4<f32>(0.0);
    var acc_v1 = vec4<f32>(0.0);
    let has_v1 = (tx + 16u) < dh4;

    if (q_valid) {
        let q_base = (b * params.q_len + q_idx) * d_model + h * dh;
        let o0 = q_base + tx * 4u;
        q_v0 = vec4<f32>(q_or_qkv[o0], q_or_qkv[o0 + 1u], q_or_qkv[o0 + 2u], q_or_qkv[o0 + 3u]) * params.scale;
        if (has_v1) {
            let o1 = q_base + (tx + 16u) * 4u;
            q_v1 = vec4<f32>(q_or_qkv[o1], q_or_qkv[o1 + 1u], q_or_qkv[o1 + 2u], q_or_qkv[o1 + 3u]) * params.scale;
        }
    }

    var m_i: f32 = -1.0e30;
    var l_i: f32 = 0.0;
    let total_kv_vec4 = 8u * dh4;

    var k_tile: u32 = 0u;
    loop {
        if (k_tile >= params.kv_len) {
            break;
        }
        var idx = tid;
        loop {
            if (idx >= total_kv_vec4) {
                break;
            }
            let kk = idx / dh4;
            let vv = idx - kk * dh4;
            let k_pos = k_tile + kk;
            var kv_k = vec4<f32>(0.0);
            var kv_v = vec4<f32>(0.0);
            if (b < params.batch_size && k_pos < params.kv_len && k_pos < eff_len) {
                let row_off = (b * params.kv_len + k_pos) * kv_row_stride;
                let ko = row_off + h * dh + vv * 4u;
                let vo = row_off + d_model + h * dh + vv * 4u;
                kv_k = vec4<f32>(kv_in[ko], kv_in[ko + 1u], kv_in[ko + 2u], kv_in[ko + 3u]);
                kv_v = vec4<f32>(kv_in[vo], kv_in[vo + 1u], kv_in[vo + 2u], kv_in[vo + 3u]);
            }
            smem_k4[kk * 32u + vv] = kv_k;
            smem_v4[kk * 32u + vv] = kv_v;
            idx = idx + 64u;
        }
        workgroupBarrier();

        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            let k_pos = k_tile + kk;
            let key_ok = (b < params.batch_size) && (q_idx < params.q_len) && (k_pos < params.kv_len) && (k_pos < eff_len);
            var partial: f32 = 0.0;
            if (key_ok && tx < dh4) {
                let kb = kk * 32u;
                partial = dot(q_v0, smem_k4[kb + tx]);
                if (has_v1) {
                    partial = partial + dot(q_v1, smem_k4[kb + tx + 16u]);
                }
            }
            let red_base = ty * 16u;
            wg_dot[red_base + tx] = partial;
            workgroupBarrier();
            if (tx < 8u) { wg_dot[red_base + tx] = wg_dot[red_base + tx] + wg_dot[red_base + tx + 8u]; }
            workgroupBarrier();
            if (tx < 4u) { wg_dot[red_base + tx] = wg_dot[red_base + tx] + wg_dot[red_base + tx + 4u]; }
            workgroupBarrier();
            if (tx < 2u) { wg_dot[red_base + tx] = wg_dot[red_base + tx] + wg_dot[red_base + tx + 2u]; }
            workgroupBarrier();

            if (key_ok) {
                let score = wg_dot[red_base + 0u] + wg_dot[red_base + 1u];
                let m_new = max(m_i, score);
                let alpha = exp(m_i - m_new);
                let beta = exp(score - m_new);
                l_i = l_i * alpha + beta;
                if (tx < dh4) {
                    let vb = kk * 32u;
                    acc_v0 = acc_v0 * alpha + beta * smem_v4[vb + tx];
                    if (has_v1) {
                        acc_v1 = acc_v1 * alpha + beta * smem_v4[vb + tx + 16u];
                    }
                }
                m_i = m_new;
            }
            workgroupBarrier();
        }
        k_tile = k_tile + 8u;
    }

    if (q_valid) {
        let out_base = (b * params.q_len + q_idx) * d_model + h * dh;
        let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
        let o0 = out_base + tx * 4u;
        let v0 = acc_v0 * inv_l;
        attn_out[o0 + 0u] = v0.x;
        attn_out[o0 + 1u] = v0.y;
        attn_out[o0 + 2u] = v0.z;
        attn_out[o0 + 3u] = v0.w;
        if (has_v1) {
            let o1 = out_base + (tx + 16u) * 4u;
            let v1 = acc_v1 * inv_l;
            attn_out[o1 + 0u] = v1.x;
            attn_out[o1 + 1u] = v1.y;
            attn_out[o1 + 2u] = v1.z;
            attn_out[o1 + 3u] = v1.w;
        }
    }
}
