// Portable WGSL Embedding Gather + FP32 LayerNorm -> X (FP32 residual) + Y (FP32 activation).
// Supports sharded vocab buffers (<= 115 MiB per shard) so 256k-vocab multilingual models
// fit comfortably within strict WebGPU 1.0 default 128 MiB storage buffer binding limits.

struct BlockQ8 {
    d: f32,
    qs: array<u32, 8>,
}

struct EmbLnParams {
    m_rows: u32,
    dim: u32,
    vocab_size: u32,
    shard_rows: u32,
    blocks_per_row: u32,
    has_ln_bias: u32,
    eps: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: EmbLnParams;
@group(0) @binding(1) var<storage, read> ids: array<i32>;
@group(0) @binding(2) var<storage, read> emb0: array<BlockQ8>;
@group(0) @binding(3) var<storage, read> emb1: array<BlockQ8>;
@group(0) @binding(4) var<storage, read> emb2: array<BlockQ8>;
@group(0) @binding(5) var<storage, read> ln_wb: array<f32>;
@group(0) @binding(6) var<storage, read_write> x_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> y_out: array<f32>;

var<workgroup> wg_sum: array<f32, 256>;

fn unpack_q8_elem(blk: BlockQ8, lane_in_blk: u32) -> f32 {
    let word_idx = lane_in_blk >> 2u;
    let byte_idx = lane_in_blk & 3u;
    let packed = bitcast<i32>(blk.qs[word_idx]);
    let shift_left = (3u - byte_idx) * 8u;
    let q = (packed << shift_left) >> 24u;
    return f32(q) * blk.d;
}

fn read_emb_q8(tok: u32, col: u32) -> f32 {
    let shard = tok / params.shard_rows;
    let local_row = tok - shard * params.shard_rows;
    let blk_idx = local_row * params.blocks_per_row + (col >> 5u);
    let lane = col & 31u;
    if (shard == 0u) {
        return unpack_q8_elem(emb0[blk_idx], lane);
    } else if (shard == 1u) {
        return unpack_q8_elem(emb1[blk_idx], lane);
    } else {
        return unpack_q8_elem(emb2[blk_idx], lane);
    }
}

@compute @workgroup_size(256, 1, 1)
fn emb_ln_q8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = lid.x;
    let valid_row = row < params.m_rows;
    let d_len = params.dim;

    var tok: u32 = 0u;
    if (valid_row) {
        let raw_id = ids[row];
        if (raw_id > 0 && u32(raw_id) < params.vocab_size) {
            tok = u32(raw_id);
        }
    }

    var local_sum: f32 = 0.0;
    if (valid_row) {
        var c = tid;
        loop {
            if (c >= d_len) {
                break;
            }
            let v = read_emb_q8(tok, c);
            x_out[row * d_len + c] = v;
            local_sum = local_sum + v;
            c = c + 256u;
        }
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
            let diff = x_out[row * d_len + c] - mean;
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
            let base_idx = row * d_len + c;
            let diff = x_out[base_idx] - mean;
            var normed = diff * rstd * ln_wb[c];
            if (params.has_ln_bias != 0u) {
                normed = normed + ln_wb[d_len + c];
            }
            x_out[base_idx] = normed;
            y_out[base_idx] = normed;
            c = c + 256u;
        }
    }
}
