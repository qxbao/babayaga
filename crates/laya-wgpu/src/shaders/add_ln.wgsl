// Fused FP32 Residual-Add (+ optional bias) + LayerNorm, plus Decision Head TypeEmb + LN.
// Keeps residual stream strictly in IEEE-754 FP32 so ModernBERT-large residuals (~3e4) never overflow.

struct AddLnParams {
    m_rows: u32,
    seq_len: u32,
    dim: u32,
    has_residual: u32,
    has_res_bias: u32,
    do_ln: u32,
    has_ln_bias: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> params: AddLnParams;
@group(0) @binding(1) var<storage, read_write> x_inout: array<f32>;
@group(0) @binding(2) var<storage, read> r_in: array<f32>;
@group(0) @binding(3) var<storage, read> res_bias: array<f32>;
@group(0) @binding(4) var<storage, read> ln_w: array<f32>;
@group(0) @binding(5) var<storage, read> ln_b: array<f32>;
@group(0) @binding(6) var<storage, read> qtype_in: array<i32>; // used by `type_emb_ln`
@group(0) @binding(7) var<storage, read_write> y_out: array<f32>;

var<workgroup> wg_sum: array<f32, 256>;

// Grid: (m_rows, 1, 1), workgroup_size(256, 1, 1)
@compute @workgroup_size(256, 1, 1)
fn add_ln(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = lid.x;
    let valid_row = row < params.m_rows;
    let d_len = params.dim;

    var local_sum: f32 = 0.0;
    if (valid_row) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let idx = row * d_len + c;
            var xv = x_inout[idx];
            if (params.has_residual != 0u) {
                var rv = r_in[idx];
                if (params.has_res_bias != 0u) {
                    rv = rv + res_bias[c];
                }
                xv = xv + rv;
                x_inout[idx] = xv;
            }
            local_sum = local_sum + xv;
            c = c + 256u;
        }
    }

    if (params.do_ln == 0u) {
        return;
    }

    wg_sum[tid] = local_sum;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = wg_sum[0] / f32(d_len);
    workgroupBarrier();

    var local_var: f32 = 0.0;
    if (valid_row) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let diff = x_inout[row * d_len + c] - mean;
            local_var = local_var + diff * diff;
            c = c + 256u;
        }
    }
    wg_sum[tid] = local_var;
    workgroupBarrier();

    stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rstd = inverseSqrt(wg_sum[0] / f32(d_len) + params.eps);

    if (valid_row) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let idx = row * d_len + c;
            var yv = (x_inout[idx] - mean) * rstd * ln_w[c];
            if (params.has_ln_bias != 0u) {
                yv = yv + ln_b[c];
            }
            y_out[idx] = yv;
            c = c + 256u;
        }
    }
}

// Decision Head Entry: X_out[row] = r_in[row] (encoder Y) + res_bias[qt * D + c] (type_emb),
// and optionally Y_out[row] = LN(X_out[row], ln_w, ln_b, eps) when `do_ln != 0`.
@compute @workgroup_size(256, 1, 1)
fn type_emb_ln(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = lid.x;
    let valid_row = row < params.m_rows;
    let d_len = params.dim;

    var qt: u32 = 0u;
    if (valid_row) {
        let b_idx = row / params.seq_len;
        let raw_qt = qtype_in[b_idx];
        if (raw_qt > 0 && raw_qt < 3) {
            qt = u32(raw_qt);
        }
    }

    var local_sum: f32 = 0.0;
    if (valid_row) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let idx = row * d_len + c;
            let xv = r_in[idx] + res_bias[qt * d_len + c];
            x_inout[idx] = xv;
            local_sum = local_sum + xv;
            c = c + 256u;
        }
    }

    if (params.do_ln == 0u) {
        return;
    }

    wg_sum[tid] = local_sum;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = wg_sum[0] / f32(d_len);
    workgroupBarrier();

    var local_var: f32 = 0.0;
    if (valid_row) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let diff = x_inout[row * d_len + c] - mean;
            local_var = local_var + diff * diff;
            c = c + 256u;
        }
    }
    wg_sum[tid] = local_var;
    workgroupBarrier();

    stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rstd = inverseSqrt(wg_sum[0] / f32(d_len) + params.eps);

    if (valid_row) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let idx = row * d_len + c;
            let yv = (x_inout[idx] - mean) * rstd * ln_w[c] + ln_b[c];
            y_out[idx] = yv;
            c = c + 256u;
        }
    }
}
