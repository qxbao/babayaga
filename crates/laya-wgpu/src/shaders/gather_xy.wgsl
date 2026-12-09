// Selective Sequence Gather (`gather_xy`) + Post-Head (`scorer` + masked softmax/entropy/top2 + `act_head` softmax).

struct GatherParams {
    batch_size: u32,
    seq_len: u32,
    sel_len: u32,
    dim: u32,
    has_y: u32,
    pos_offset: u32,
    pos_stride: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: GatherParams;
@group(0) @binding(1) var<storage, read> x_src: array<f32>;
@group(0) @binding(2) var<storage, read> y_src: array<f32>;
@group(0) @binding(3) var<storage, read> sel_pos: array<i32>;
@group(0) @binding(4) var<storage, read_write> x_dst: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_dst: array<f32>;

// Grid: (cdiv(dim, 256), batch_size * sel_len, 1)
@compute @workgroup_size(256, 1, 1)
fn gather_xy(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wg_id.x * 256u + lid.x;
    let bs = wg_id.y;
    let total_bs = params.batch_size * params.sel_len;
    if (bs >= total_bs || col >= params.dim) {
        return;
    }
    let b = bs / params.sel_len;
    let s = bs - b * params.sel_len;
    let raw_p = sel_pos[b * params.pos_stride + params.pos_offset + s];
    let p = clamp(u32(max(raw_p, 0)), 0u, max(params.seq_len, 1u) - 1u);

    let src_idx = (b * params.seq_len + p) * params.dim + col;
    let dst_idx = bs * params.dim + col;
    x_dst[dst_idx] = x_src[src_idx];
    if (params.has_y != 0u) {
        y_dst[dst_idx] = y_src[src_idx];
    }
}
