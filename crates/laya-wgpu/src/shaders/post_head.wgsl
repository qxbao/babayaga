// Fused Post-Head WGSL Shaders:
//   1. `scorer_ln`: LayerNorm over markers `X_sel[b, 1 + k, :]` -> `mk_norm[b * K + k, :]`
//   2. `scorer_gelu_linear2_mask`: `erf_gelu(sc_h) dot scorer_w2 + scorer_b2`, masked with `-10000.0`
//   3. `logits_to_act_in`: FP32 softmax + normalized entropy + top2 + concat `[pooled, feats]` -> `act_in[B, D + 4]`
//   4. `act_head_out_softmax`: `erf_gelu(act_h) @ act_w2^T + act_b2` -> softmax -> pack `[logits, act_probs]`

struct PostHeadParams {
    batch_size: u32,
    num_markers: u32, // K (>= 1)
    sel_stride: u32,  // S = 1 + K
    dim: u32,         // D
    act_h_dim: u32,   // e.g. 256
    n_act: u32,       // e.g. 2
    eps: f32,         // scorer_ln eps (1e-5)
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: PostHeadParams;
@group(0) @binding(1) var<storage, read> buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read> buf_c: array<f32>;
@group(0) @binding(4) var<storage, read> mmask: array<i32>; // [B * K], >0 valid, <=0 masked
@group(0) @binding(5) var<storage, read_write> out_a: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_b: array<f32>;

var<workgroup> wg_sum: array<f32, 256>;
var<workgroup> wg_act: array<f32, 8>;

fn erf_f32_exact(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1.0) {
        let x2 = x * x;
        var p: f32 = 8.0068741227e-05;
        p = p * x2 - 8.0537510803e-04;
        p = p * x2 + 5.1929578185e-03;
        p = p * x2 - 2.6856070384e-02;
        p = p * x2 + 1.1283634603e-01;
        p = p * x2 - 3.7612628937e-01;
        p = p * x2 + 1.1283792257e+00;
        return x * p;
    } else {
        let axc = min(ax, 4.0);
        let t = 1.0 / (1.0 + 0.5 * axc);
        var q: f32 = 9.0515613556e-02;
        q = q * t - 3.7275230885e-01;
        q = q * t + 4.2058002949e-01;
        q = q * t + 1.0168657638e-02;
        q = q * t + 2.9390150309e-01;
        q = q * t + 2.7485620975e-01;
        q = q * t + 2.8256475925e-01;
        let res = 1.0 - (t * q) * exp(-(axc * axc));
        return select(-res, res, x >= 0.0);
    }
}

fn exact_gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_f32_exact(x * 0.7071067811865476));
}

// 1. `scorer_ln`
// buf_a = x_sel [B * S * D], buf_b = scorer_ln_w [D], buf_c = scorer_ln_b [D], out_a = mk_norm [B * K * D]
// Grid: (B * K, 1, 1), workgroup_size(256, 1, 1)
@compute @workgroup_size(256, 1, 1)
fn scorer_ln(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = wg_id.x;
    let tid = lid.x;
    let total = params.batch_size * params.num_markers;
    let valid = idx < total;
    let d_len = params.dim;

    let b = idx / params.num_markers;
    let k = idx - b * params.num_markers;
    let src_base = (b * params.sel_stride + 1u + k) * d_len;

    var local_sum: f32 = 0.0;
    if (valid) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            local_sum = local_sum + buf_a[src_base + c];
            c = c + 256u;
        }
    }
    wg_sum[tid] = local_sum;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = wg_sum[0] / f32(d_len);
    workgroupBarrier();

    var local_var: f32 = 0.0;
    if (valid) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let diff = buf_a[src_base + c] - mean;
            local_var = local_var + diff * diff;
            c = c + 256u;
        }
    }
    wg_sum[tid] = local_var;
    workgroupBarrier();

    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rstd = inverseSqrt(wg_sum[0] / f32(d_len) + params.eps);

    if (valid) {
        let dst_base = idx * d_len;
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            out_a[dst_base + c] = (buf_a[src_base + c] - mean) * rstd * buf_b[c] + buf_c[c];
            c = c + 256u;
        }
    }
}

// 2. `scorer_gelu_linear2_mask`
// buf_a = sc_h [B * K * D] (already includes scorer_b1 from f32_matmul),
// buf_b = scorer_w2 [D], buf_c = scorer_b2 [1], mmask = [B * K], out_a = logits [B * K]
// Grid: (B * K, 1, 1), workgroup_size(256, 1, 1)
@compute @workgroup_size(256, 1, 1)
fn scorer_gelu_linear2_mask(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = wg_id.x;
    let tid = lid.x;
    let total = params.batch_size * params.num_markers;
    let valid = idx < total;
    let d_len = params.dim;

    var acc: f32 = 0.0;
    if (valid) {
        let base = idx * d_len;
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            acc = acc + exact_gelu(buf_a[base + c]) * buf_b[c];
            c = c + 256u;
        }
    }
    wg_sum[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u && valid) {
        let raw = wg_sum[0] + buf_c[0];
        let m_code = mmask[idx];
        out_a[idx] = select(-10000.0, raw, m_code > 0);
    }
}

// 3. `logits_to_act_in`
// buf_a = x_sel [B * S * D] (pooled at s = 0), buf_b = logits [B * K], mmask = [B * K], out_a = act_in [B * (D + 4)]
// Grid: (B, 1, 1), workgroup_size(256, 1, 1)
@compute @workgroup_size(256, 1, 1)
fn logits_to_act_in(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wg_id.x;
    let tid = lid.x;
    if (b >= params.batch_size) {
        return;
    }
    let d_len = params.dim;
    let d_out = d_len + 4u;
    let pooled_base = (b * params.sel_stride) * d_len;
    let dst_base = b * d_out;

    var c = tid;
    loop {
        if (c >= d_len) {
            break;
        }
        out_a[dst_base + c] = buf_a[pooled_base + c];
        c = c + 256u;
    }

    if (tid == 0u) {
        let k_cnt = params.num_markers;
        let lg_base = b * k_cnt;
        var m_max: f32 = -1.0e30;
        var k_valid_cnt: u32 = 0u;
        for (var k: u32 = 0u; k < k_cnt; k = k + 1u) {
            let lg = buf_b[lg_base + k];
            m_max = max(m_max, lg);
            if (mmask[lg_base + k] > 0) {
                k_valid_cnt = k_valid_cnt + 1u;
            }
        }

        var sum_exp: f32 = 0.0;
        for (var k: u32 = 0u; k < k_cnt; k = k + 1u) {
            sum_exp = sum_exp + exp(buf_b[lg_base + k] - m_max);
        }
        let inv_sum = select(1.0, 1.0 / sum_exp, sum_exp > 0.0);

        var ent_num: f32 = 0.0;
        var top1: f32 = -1.0;
        var top2: f32 = 0.0;
        for (var k: u32 = 0u; k < k_cnt; k = k + 1u) {
            let p = exp(buf_b[lg_base + k] - m_max) * inv_sum;
            let p_safe = max(p, 1.0e-9);
            ent_num = ent_num - p * log(p_safe);
            if (p > top1) {
                top2 = max(top1, 0.0);
                top1 = p;
            } else if (p > top2) {
                top2 = p;
            }
        }
        if (k_cnt < 2u) {
            top2 = 0.0;
        }
        let k_clamped = f32(max(k_valid_cnt, 2u));
        let ent = ent_num / log(k_clamped);

        out_a[dst_base + d_len + 0u] = top1;
        out_a[dst_base + d_len + 1u] = top1 - top2;
        out_a[dst_base + d_len + 2u] = ent;
        out_a[dst_base + d_len + 3u] = k_clamped / 255.0;
    }
}

// 4. `act_head_out_softmax`
// buf_a = act_h [B * act_h_dim] (includes act_b1), buf_b = act_w2 [n_act * act_h_dim],
// buf_c = act_b2 [n_act], out_a = logits [B * K] (read), out_b = comb_out [B * (K + n_act)]
// Grid: (B, 1, 1), workgroup_size(256, 1, 1)
@compute @workgroup_size(256, 1, 1)
fn act_head_out_softmax(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wg_id.x;
    let tid = lid.x;
    let valid_b = b < params.batch_size;
    let ah_len = params.act_h_dim;
    let n_act = params.n_act;
    let k_cnt = params.num_markers;
    let comb_stride = k_cnt + n_act;

    // Copy logits[b, 0..K] into comb_out[b, 0..K]
    if (valid_b) {
        var k = tid;
        loop {
            if (k >= k_cnt) {
                break;
            }
            out_b[b * comb_stride + k] = out_a[b * k_cnt + k];
            k = k + 256u;
        }
    }

    // Loop uniformly over `a in 0..n_act` (`n_act` is uniform!)
    var m_max: f32 = -1.0e30;

    for (var a: u32 = 0u; a < n_act; a = a + 1u) {
        var partial: f32 = 0.0;
        if (valid_b) {
            let h_base = b * ah_len;
            let w_base = a * ah_len;
            var c = tid;
            loop {
                if (c >= ah_len) {
                    break;
                }
                partial = partial + exact_gelu(buf_a[h_base + c]) * buf_b[w_base + c];
                c = c + 256u;
            }
        }
        wg_sum[tid] = partial;
        workgroupBarrier();

        var stride: u32 = 128u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride]; }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (tid == 0u && valid_b && a < 8u) {
            let al = wg_sum[0] + buf_c[a];
            wg_act[a] = al;
            m_max = max(m_max, al);
        }
        workgroupBarrier();
    }

    if (tid == 0u && valid_b) {
        var denom: f32 = 0.0;
        let capped_act = min(n_act, 8u);
        for (var a: u32 = 0u; a < capped_act; a = a + 1u) {
            denom = denom + exp(wg_act[a] - m_max);
        }
        let inv_denom = select(1.0, 1.0 / denom, denom > 0.0);
        for (var a: u32 = 0u; a < capped_act; a = a + 1u) {
            out_b[b * comb_stride + k_cnt + a] = exp(wg_act[a] - m_max) * inv_denom;
        }
    }
}
