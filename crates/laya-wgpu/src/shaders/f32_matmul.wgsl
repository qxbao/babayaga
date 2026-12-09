// Portable Tiled FP32 Matmul: Y[M, N] = Act(X[M, K] * W[N, K]^T + bias[N])
// Used for calibration-critical heads (`scorer`, `act_head`) and exact FP32 reference mode.

struct F32MatmulParams {
    m_rows: u32,
    n_cols: u32,
    k_cols: u32,
    has_bias: u32,
    act_mode: u32, // 0 = none, 1 = ReLU
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: F32MatmulParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_f32: array<f32>;
@group(0) @binding(3) var<storage, read> bias_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;

var<workgroup> smem_a: array<f32, 512>; // [32, 16]
var<workgroup> smem_b: array<f32, 512>; // [32, 16]

fn apply_act(val: f32, act_mode: u32) -> f32 {
    if (act_mode == 1u) {
        return max(val, 0.0);
    }
    return val;
}

@compute @workgroup_size(8, 8, 1)
fn f32_matmul_tiled(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 8u + tx;

    let m_base = wg_id.y * 32u;
    let n_base = wg_id.x * 32u;
    let k_limit = params.k_cols;

    var acc0 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc1 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc3 = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    var k_base: u32 = 0u;
    loop {
        if (k_base >= k_limit) {
            break;
        }

        // 64 threads load 32 * 16 = 512 floats (8 floats each) for A and B
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let flat = tid + i * 64u;
            let r_loc = flat >> 4u;
            let c_loc = flat & 15u;
            let c_glob = k_base + c_loc;

            let ra_glob = m_base + r_loc;
            var av: f32 = 0.0;
            if (ra_glob < params.m_rows && c_glob < k_limit) {
                av = x_in[ra_glob * k_limit + c_glob];
            }
            smem_a[r_loc * 16u + c_loc] = av;

            let rb_glob = n_base + r_loc;
            var bv: f32 = 0.0;
            if (rb_glob < params.n_cols && c_glob < k_limit) {
                bv = w_f32[rb_glob * k_limit + c_glob];
            }
            smem_b[r_loc * 16u + c_loc] = bv;
        }

        workgroupBarrier();

        let r0 = ty * 4u;
        let c0 = tx * 4u;
        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            let a0 = smem_a[(r0 + 0u) * 16u + kk];
            let a1 = smem_a[(r0 + 1u) * 16u + kk];
            let a2 = smem_a[(r0 + 2u) * 16u + kk];
            let a3 = smem_a[(r0 + 3u) * 16u + kk];
            let b_vec = vec4<f32>(
                smem_b[(c0 + 0u) * 16u + kk],
                smem_b[(c0 + 1u) * 16u + kk],
                smem_b[(c0 + 2u) * 16u + kk],
                smem_b[(c0 + 3u) * 16u + kk],
            );
            acc0 = acc0 + a0 * b_vec;
            acc1 = acc1 + a1 * b_vec;
            acc2 = acc2 + a2 * b_vec;
            acc3 = acc3 + a3 * b_vec;
        }

        workgroupBarrier();
        k_base = k_base + 16u;
    }

    let c_glob_base = n_base + tx * 4u;
    var bias_vec = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (params.has_bias != 0u) {
        if (c_glob_base + 0u < params.n_cols) { bias_vec.x = bias_in[c_glob_base + 0u]; }
        if (c_glob_base + 1u < params.n_cols) { bias_vec.y = bias_in[c_glob_base + 1u]; }
        if (c_glob_base + 2u < params.n_cols) { bias_vec.z = bias_in[c_glob_base + 2u]; }
        if (c_glob_base + 3u < params.n_cols) { bias_vec.w = bias_in[c_glob_base + 3u]; }
    }

    let r_glob_base = m_base + ty * 4u;
    let n_total = params.n_cols;
    let act = params.act_mode;
    for (var ri: u32 = 0u; ri < 4u; ri = ri + 1u) {
        let rg = r_glob_base + ri;
        if (rg < params.m_rows) {
            var row_acc = acc0;
            if (ri == 1u) { row_acc = acc1; }
            if (ri == 2u) { row_acc = acc2; }
            if (ri == 3u) { row_acc = acc3; }
            row_acc = row_acc + bias_vec;
            let out_base = rg * n_total + c_glob_base;
            if (c_glob_base + 0u < n_total) { y_out[out_base + 0u] = apply_act(row_acc.x, act); }
            if (c_glob_base + 1u < n_total) { y_out[out_base + 1u] = apply_act(row_acc.y, act); }
            if (c_glob_base + 2u < n_total) { y_out[out_base + 2u] = apply_act(row_acc.z, act); }
            if (c_glob_base + 3u < n_total) { y_out[out_base + 3u] = apply_act(row_acc.w, act); }
        }
    }
}

@compute @workgroup_size(16, 4, 1)
fn f32_gemv(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k_lane = lid.x; // 0..15
    let col_sub = lid.y; // 0..3
    let row = wg_id.y;
    let col = wg_id.x * 4u + col_sub;

    let valid = (row < params.m_rows) && (col < params.n_cols);
    let k_limit = params.k_cols;
    let x_row_base = row * k_limit;
    let w_row_base = col * k_limit;

    var partial: f32 = 0.0;
    if (valid) {
        var k = k_lane * 4u;
        loop {
            if (k >= k_limit) {
                break;
            }
            if (k + 4u <= k_limit) {
                let xv = vec4<f32>(x_in[x_row_base + k], x_in[x_row_base + k + 1u], x_in[x_row_base + k + 2u], x_in[x_row_base + k + 3u]);
                let wv = vec4<f32>(w_f32[w_row_base + k], w_f32[w_row_base + k + 1u], w_f32[w_row_base + k + 2u], w_f32[w_row_base + k + 3u]);
                partial = partial + dot(xv, wv);
            } else {
                for (var j: u32 = 0u; j < 4u; j = j + 1u) {
                    if (k + j < k_limit) {
                        partial = partial + x_in[x_row_base + k + j] * w_f32[w_row_base + k + j];
                    }
                }
            }
            k = k + 64u;
        }
    }

    let red_base = col_sub * 16u;
    smem_a[red_base + k_lane] = partial;
    workgroupBarrier();

    if (k_lane < 8u) { smem_a[red_base + k_lane] = smem_a[red_base + k_lane] + smem_a[red_base + k_lane + 8u]; }
    workgroupBarrier();
    if (k_lane < 4u) { smem_a[red_base + k_lane] = smem_a[red_base + k_lane] + smem_a[red_base + k_lane + 4u]; }
    workgroupBarrier();
    if (k_lane < 2u) { smem_a[red_base + k_lane] = smem_a[red_base + k_lane] + smem_a[red_base + k_lane + 2u]; }
    workgroupBarrier();

    if (k_lane == 0u && valid) {
        var total = smem_a[red_base + 0u] + smem_a[red_base + 1u];
        if (params.has_bias != 0u) {
            total = total + bias_in[col];
        }
        y_out[row * params.n_cols + col] = apply_act(total, params.act_mode);
    }
}
