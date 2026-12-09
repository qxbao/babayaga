// Multi-LoRA Rank-r Adapter Delta: Y[M, N] += (X[M, K] @ A[r, K]^T) @ B[N, r]^T * scale
// Two lightweight passes recorded inside the same single CommandEncoder:
//   1. `lora_down`: tmp[M, r] = X[M, K] * A[r, K]^T   (K-parallel reduction per (m, rank_idx))
//   2. `lora_up_add`: Y[M, N] += (tmp[M, r] * B[N, r]^T) * scale

struct LoraParams {
    m_rows: u32,
    n_cols: u32,
    k_cols: u32,
    rank: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: LoraParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> lora_a: array<f32>; // [rank, k_cols]
@group(0) @binding(3) var<storage, read> lora_b: array<f32>; // [n_cols, rank]
@group(0) @binding(4) var<storage, read_write> lora_tmp: array<f32>; // [m_rows, rank]
@group(0) @binding(5) var<storage, read_write> y_inout: array<f32>;  // [m_rows, n_cols]

var<workgroup> wg_red: array<f32, 64>;

// Grid: (rank, m_rows, 1), workgroup_size(64, 1, 1)
@compute @workgroup_size(64, 1, 1)
fn lora_down(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r_idx = wg_id.x;
    let row = wg_id.y;
    let tid = lid.x;
    let valid = (row < params.m_rows) && (r_idx < params.rank);

    var acc: f32 = 0.0;
    if (valid) {
        let k_len = params.k_cols;
        let x_base = row * k_len;
        let a_base = r_idx * k_len;
        var k = tid;
        loop {
            if (k >= k_len) {
                break;
            }
            acc = acc + x_in[x_base + k] * lora_a[a_base + k];
            k = k + 64u;
        }
    }
    wg_red[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u && valid) {
        lora_tmp[row * params.rank + r_idx] = wg_red[0];
    }
}

// Grid: (cdiv(n_cols, 64), m_rows, 1), workgroup_size(64, 1, 1)
@compute @workgroup_size(64, 1, 1)
fn lora_up_add(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wg_id.x * 64u + lid.x;
    let row = wg_id.y;
    if (row >= params.m_rows || col >= params.n_cols) {
        return;
    }
    let r_len = params.rank;
    let t_base = row * r_len;
    let b_base = col * r_len;
    var dot_val: f32 = 0.0;
    for (var r: u32 = 0u; r < r_len; r = r + 1u) {
        dot_val = dot_val + lora_tmp[t_base + r] * lora_b[b_base + r];
    }
    let out_idx = row * params.n_cols + col;
    y_inout[out_idx] = y_inout[out_idx] + dot_val * params.scale;
}
