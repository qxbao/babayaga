// Rotate-half RoPE in place on packed QKV [B * L, 3 * H * Dh].
// Applies rotary embeddings to Q (heads 0..H-1) and K (heads H..2H-1); V (heads 2H..3H-1) is untouched.

struct RopeParams {
    m_rows: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    half_dim: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read> cos_tab: array<f32>; // [max_len, half_dim]
@group(0) @binding(2) var<storage, read> sin_tab: array<f32>; // [max_len, half_dim]
@group(0) @binding(3) var<storage, read_write> qkv: array<f32>; // [m_rows, 3 * num_heads * head_dim]

// Grid: (cdiv(2 * num_heads * half_dim, 64), m_rows, 1)
@compute @workgroup_size(64, 1, 1)
fn rope_qkv(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.y;
    let idx = wg_id.x * 64u + lid.x;
    let total_qk = 2u * params.num_heads * params.half_dim;
    if (row >= params.m_rows || idx >= total_qk) {
        return;
    }

    let pos = row % params.seq_len;
    let h = idx / params.half_dim;
    let d = idx - h * params.half_dim;

    let cs = cos_tab[pos * params.half_dim + d];
    let sn = sin_tab[pos * params.half_dim + d];

    let row_stride = 3u * params.num_heads * params.head_dim;
    let base = row * row_stride + h * params.head_dim + d;
    let pair = base + params.half_dim;

    let x0 = qkv[base];
    let x1 = qkv[pair];
    qkv[base] = x0 * cs - x1 * sn;
    qkv[pair] = x1 * cs + x0 * sn;
}
