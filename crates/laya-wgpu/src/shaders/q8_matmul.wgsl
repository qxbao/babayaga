// High-Throughput Coalesced Q8_0 Weight-Only Matmul: Y[M, N] = Act(X[M, K] * W[N, K]^T + bias[N])
// - `q8_matmul_tiled`: BM=32, BN=64, BK=32 (8x8 = 64 threads = 1 Wave64 on Vega 7/8; each thread loads
//   1 complete 36-byte `BlockQ8` row coalesced and computes a 4x8 output micro-tile in 8 vec4 registers!
//   Uses 13.5 KB shared memory < 16 KB strict WebGPU minimum limit across all browsers & mobile GPUs).
// - `q8_gemv`: Fast small-M (M <= 8) K-parallel reduction kernel.

struct BlockQ8 {
    d: f32,
    qs: array<u32, 8>,
}

struct Q8MatmulParams {
    m_rows: u32,
    n_cols: u32,
    k_cols: u32,
    blocks_per_row: u32,
    has_bias: u32,
    act_mode: u32, // 0 = none, 1 = ReLU
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Q8MatmulParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_q8: array<BlockQ8>;
@group(0) @binding(3) var<storage, read> bias_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;

// smem_a: [32, 9] vec4 = 288 vec4s (4,608 B)
// smem_b: [64, 9] vec4 = 576 vec4s (9,216 B) -> Total = 13,824 B < 16,384 B WebGPU limit!
var<workgroup> smem_a: array<vec4<f32>, 288>;
var<workgroup> smem_b: array<vec4<f32>, 576>;

fn unpack_i8x4(packed_u32: u32) -> vec4<f32> {
    let s = bitcast<i32>(packed_u32);
    return vec4<f32>(
        f32((s << 24u) >> 24u),
        f32((s << 16u) >> 24u),
        f32((s << 8u) >> 24u),
        f32(s >> 24u),
    );
}

fn apply_act(val: f32, act_mode: u32) -> f32 {
    if (act_mode == 1u) {
        return max(val, 0.0);
    }
    return val;
}

// Grid: (cdiv(N, 64), cdiv(M, 32), 1), workgroup_size(8, 8, 1)
@compute @workgroup_size(8, 8, 1)
fn q8_matmul_tiled(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..7 -> 8 cols each = 64 cols
    let ty = lid.y; // 0..7 -> 4 rows each = 32 rows
    let tid = ty * 8u + tx; // 0..63

    let m_base = wg_id.y * 32u;
    let n_base = wg_id.x * 64u;

    var acc0_lo = vec4<f32>(0.0); var acc0_hi = vec4<f32>(0.0);
    var acc1_lo = vec4<f32>(0.0); var acc1_hi = vec4<f32>(0.0);
    var acc2_lo = vec4<f32>(0.0); var acc2_hi = vec4<f32>(0.0);
    var acc3_lo = vec4<f32>(0.0); var acc3_hi = vec4<f32>(0.0);

    let num_blocks = params.blocks_per_row;
    let k_limit = params.k_cols;

    let a_row_local = tid >> 1u; // 0..31
    let a_half = tid & 1u;       // 0..1
    let a_row_global = m_base + a_row_local;
    let a_valid = a_row_global < params.m_rows;

    // 1 thread = 1 entire BlockQ8 row (tid in 0..63)!
    let b_row_global = n_base + tid;
    let b_valid = b_row_global < params.n_cols;

    var blk_idx: u32 = 0u;
    loop {
        if (blk_idx >= num_blocks) {
            break;
        }
        let k_base = blk_idx * 32u;

        // Load A [32, 32] into smem_a [32, 9] vec4
        let a_smem_base = a_row_local * 9u + a_half * 4u;
        if (a_valid) {
            let k_sub = k_base + a_half * 16u;
            let x_row_off = a_row_global * k_limit + k_sub;
            if (k_sub + 16u <= k_limit) {
                smem_a[a_smem_base + 0u] = vec4<f32>(x_in[x_row_off + 0u], x_in[x_row_off + 1u], x_in[x_row_off + 2u], x_in[x_row_off + 3u]);
                smem_a[a_smem_base + 1u] = vec4<f32>(x_in[x_row_off + 4u], x_in[x_row_off + 5u], x_in[x_row_off + 6u], x_in[x_row_off + 7u]);
                smem_a[a_smem_base + 2u] = vec4<f32>(x_in[x_row_off + 8u], x_in[x_row_off + 9u], x_in[x_row_off + 10u], x_in[x_row_off + 11u]);
                smem_a[a_smem_base + 3u] = vec4<f32>(x_in[x_row_off + 12u], x_in[x_row_off + 13u], x_in[x_row_off + 14u], x_in[x_row_off + 15u]);
            } else {
                let r_off = a_row_global * k_limit;
                for (var v: u32 = 0u; v < 4u; v = v + 1u) {
                    let kc = k_sub + v * 4u;
                    var av = vec4<f32>(0.0);
                    if (kc + 0u < k_limit) { av.x = x_in[r_off + kc + 0u]; }
                    if (kc + 1u < k_limit) { av.y = x_in[r_off + kc + 1u]; }
                    if (kc + 2u < k_limit) { av.z = x_in[r_off + kc + 2u]; }
                    if (kc + 3u < k_limit) { av.w = x_in[r_off + kc + 3u]; }
                    smem_a[a_smem_base + v] = av;
                }
            }
        } else {
            smem_a[a_smem_base + 0u] = vec4<f32>(0.0);
            smem_a[a_smem_base + 1u] = vec4<f32>(0.0);
            smem_a[a_smem_base + 2u] = vec4<f32>(0.0);
            smem_a[a_smem_base + 3u] = vec4<f32>(0.0);
        }

        // Unpack 64 BlockQ8 blocks into smem_b [64, 9] vec4 (1 full BlockQ8 per thread!)
        let b_smem_base = tid * 9u;
        if (b_valid) {
            let blk = w_q8[b_row_global * num_blocks + blk_idx];
            let s = blk.d;
            smem_b[b_smem_base + 0u] = unpack_i8x4(blk.qs[0u]) * s;
            smem_b[b_smem_base + 1u] = unpack_i8x4(blk.qs[1u]) * s;
            smem_b[b_smem_base + 2u] = unpack_i8x4(blk.qs[2u]) * s;
            smem_b[b_smem_base + 3u] = unpack_i8x4(blk.qs[3u]) * s;
            smem_b[b_smem_base + 4u] = unpack_i8x4(blk.qs[4u]) * s;
            smem_b[b_smem_base + 5u] = unpack_i8x4(blk.qs[5u]) * s;
            smem_b[b_smem_base + 6u] = unpack_i8x4(blk.qs[6u]) * s;
            smem_b[b_smem_base + 7u] = unpack_i8x4(blk.qs[7u]) * s;
        } else {
            for (var z: u32 = 0u; z < 8u; z = z + 1u) {
                smem_b[b_smem_base + z] = vec4<f32>(0.0);
            }
        }

        workgroupBarrier();

        let r0 = ty * 4u;
        let c0 = tx * 8u;
        for (var kk4: u32 = 0u; kk4 < 8u; kk4 = kk4 + 1u) {
            let a0 = smem_a[(r0 + 0u) * 9u + kk4];
            let a1 = smem_a[(r0 + 1u) * 9u + kk4];
            let a2 = smem_a[(r0 + 2u) * 9u + kk4];
            let a3 = smem_a[(r0 + 3u) * 9u + kk4];

            let b0 = smem_b[(c0 + 0u) * 9u + kk4];
            let b1 = smem_b[(c0 + 1u) * 9u + kk4];
            let b2 = smem_b[(c0 + 2u) * 9u + kk4];
            let b3 = smem_b[(c0 + 3u) * 9u + kk4];
            let b4 = smem_b[(c0 + 4u) * 9u + kk4];
            let b5 = smem_b[(c0 + 5u) * 9u + kk4];
            let b6 = smem_b[(c0 + 6u) * 9u + kk4];
            let b7 = smem_b[(c0 + 7u) * 9u + kk4];

            acc0_lo = acc0_lo + vec4<f32>(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));
            acc0_hi = acc0_hi + vec4<f32>(dot(a0, b4), dot(a0, b5), dot(a0, b6), dot(a0, b7));
            acc1_lo = acc1_lo + vec4<f32>(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));
            acc1_hi = acc1_hi + vec4<f32>(dot(a1, b4), dot(a1, b5), dot(a1, b6), dot(a1, b7));
            acc2_lo = acc2_lo + vec4<f32>(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));
            acc2_hi = acc2_hi + vec4<f32>(dot(a2, b4), dot(a2, b5), dot(a2, b6), dot(a2, b7));
            acc3_lo = acc3_lo + vec4<f32>(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));
            acc3_hi = acc3_hi + vec4<f32>(dot(a3, b4), dot(a3, b5), dot(a3, b6), dot(a3, b7));
        }

        workgroupBarrier();
        blk_idx = blk_idx + 1u;
    }

    let c_glob_base = n_base + tx * 8u;
    var b_lo = vec4<f32>(0.0);
    var b_hi = vec4<f32>(0.0);
    let n_total = params.n_cols;
    if (params.has_bias != 0u) {
        if (c_glob_base + 0u < n_total) { b_lo.x = bias_in[c_glob_base + 0u]; }
        if (c_glob_base + 1u < n_total) { b_lo.y = bias_in[c_glob_base + 1u]; }
        if (c_glob_base + 2u < n_total) { b_lo.z = bias_in[c_glob_base + 2u]; }
        if (c_glob_base + 3u < n_total) { b_lo.w = bias_in[c_glob_base + 3u]; }
        if (c_glob_base + 4u < n_total) { b_hi.x = bias_in[c_glob_base + 4u]; }
        if (c_glob_base + 5u < n_total) { b_hi.y = bias_in[c_glob_base + 5u]; }
        if (c_glob_base + 6u < n_total) { b_hi.z = bias_in[c_glob_base + 6u]; }
        if (c_glob_base + 7u < n_total) { b_hi.w = bias_in[c_glob_base + 7u]; }
    }

    let r_glob_base = m_base + ty * 4u;
    let act = params.act_mode;

    for (var ri: u32 = 0u; ri < 4u; ri = ri + 1u) {
        let rg = r_glob_base + ri;
        if (rg < params.m_rows) {
            var r_lo = acc0_lo; var r_hi = acc0_hi;
            if (ri == 1u) { r_lo = acc1_lo; r_hi = acc1_hi; }
            if (ri == 2u) { r_lo = acc2_lo; r_hi = acc2_hi; }
            if (ri == 3u) { r_lo = acc3_lo; r_hi = acc3_hi; }
            r_lo = r_lo + b_lo;
            r_hi = r_hi + b_hi;
            let out_base = rg * n_total + c_glob_base;
            if (c_glob_base + 0u < n_total) { y_out[out_base + 0u] = apply_act(r_lo.x, act); }
            if (c_glob_base + 1u < n_total) { y_out[out_base + 1u] = apply_act(r_lo.y, act); }
            if (c_glob_base + 2u < n_total) { y_out[out_base + 2u] = apply_act(r_lo.z, act); }
            if (c_glob_base + 3u < n_total) { y_out[out_base + 3u] = apply_act(r_lo.w, act); }
            if (c_glob_base + 4u < n_total) { y_out[out_base + 4u] = apply_act(r_hi.x, act); }
            if (c_glob_base + 5u < n_total) { y_out[out_base + 5u] = apply_act(r_hi.y, act); }
            if (c_glob_base + 6u < n_total) { y_out[out_base + 6u] = apply_act(r_hi.z, act); }
            if (c_glob_base + 7u < n_total) { y_out[out_base + 7u] = apply_act(r_hi.w, act); }
        }
    }
}

var<workgroup> gemv_red: array<f32, 64>;

@compute @workgroup_size(16, 4, 1)
fn q8_gemv(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k_lane = lid.x;
    let col_sub = lid.y;
    let row = wg_id.y;
    let col = wg_id.x * 4u + col_sub;

    let valid = (row < params.m_rows) && (col < params.n_cols);
    let num_blocks = params.blocks_per_row;
    let k_limit = params.k_cols;
    let x_row_base = row * k_limit;
    let w_row_base = col * num_blocks;

    var partial: f32 = 0.0;
    if (valid) {
        var blk_idx = k_lane;
        loop {
            if (blk_idx >= num_blocks) {
                break;
            }
            let blk = w_q8[w_row_base + blk_idx];
            let k0 = blk_idx * 32u;
            var blk_dot: f32 = 0.0;
            if (k0 + 32u <= k_limit) {
                for (var w: u32 = 0u; w < 8u; w = w + 1u) {
                    let qv = unpack_i8x4(blk.qs[w]);
                    let xo = x_row_base + k0 + w * 4u;
                    let xv = vec4<f32>(x_in[xo + 0u], x_in[xo + 1u], x_in[xo + 2u], x_in[xo + 3u]);
                    blk_dot = blk_dot + dot(qv, xv);
                }
            } else {
                for (var w: u32 = 0u; w < 8u; w = w + 1u) {
                    let qv = unpack_i8x4(blk.qs[w]);
                    let kc = k0 + w * 4u;
                    var xv = vec4<f32>(0.0);
                    if (kc + 0u < k_limit) { xv.x = x_in[x_row_base + kc + 0u]; }
                    if (kc + 1u < k_limit) { xv.y = x_in[x_row_base + kc + 1u]; }
                    if (kc + 2u < k_limit) { xv.z = x_in[x_row_base + kc + 2u]; }
                    if (kc + 3u < k_limit) { xv.w = x_in[x_row_base + kc + 3u]; }
                    blk_dot = blk_dot + dot(qv, xv);
                }
            }
            partial = partial + blk_dot * blk.d;
            blk_idx = blk_idx + 16u;
        }
    }

    let red_base = col_sub * 16u;
    gemv_red[red_base + k_lane] = partial;
    workgroupBarrier();
    if (k_lane < 8u) { gemv_red[red_base + k_lane] = gemv_red[red_base + k_lane] + gemv_red[red_base + k_lane + 8u]; }
    workgroupBarrier();
    if (k_lane < 4u) { gemv_red[red_base + k_lane] = gemv_red[red_base + k_lane] + gemv_red[red_base + k_lane + 4u]; }
    workgroupBarrier();
    if (k_lane < 2u) { gemv_red[red_base + k_lane] = gemv_red[red_base + k_lane] + gemv_red[red_base + k_lane + 2u]; }
    workgroupBarrier();

    if (k_lane == 0u && valid) {
        var total = gemv_red[red_base + 0u] + gemv_red[red_base + 1u];
        if (params.has_bias != 0u) {
            total = total + bias_in[col];
        }
        y_out[row * params.n_cols + col] = apply_act(total, params.act_mode);
    }
}
