//! Portable `Q8_0` GPU storage-buffer block packing (`36` bytes/block = `1 × f32` scale + `8 × u32`
//! packed little-endian `i8` weights) and streaming sharded vocab quantization (`<= 85 MiB`/shard).

use bytemuck::{Pod, Zeroable};
use laya_core::{EmbeddingStore, LinearWeight, QuantQ8_0, Result};

/// Maximum vocabulary rows per WebGPU storage buffer shard (`98,304` rows -> `<= 108 MiB` even at
/// `D = 1024`, keeping every buffer well below WebGPU's strict `128 MiB` default binding limit).
pub const EMB_SHARD_ROWS: usize = 98_304;

/// Matches `struct BlockQ8 { d: f32, qs: array<u32, 8> }` in WGSL (`36` bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuBlockQ8 {
    pub d: f32,
    pub qs: [u32; 8],
}

/// Pack a `laya_core::QuantQ8_0` planar matrix into contiguous `GpuBlockQ8` blocks `[rows, blocks_per_row]`.
pub fn pack_q8_blocks(q: &QuantQ8_0) -> Vec<GpuBlockQ8> {
    let total_blocks = q.rows * q.blocks_per_row;
    let mut blocks = Vec::with_capacity(total_blocks);
    for blk_idx in 0..total_blocks {
        let d = q.scales[blk_idx];
        let q_base = blk_idx * 32;
        let mut qs = [0u32; 8];
        for w in 0..8 {
            let o = q_base + w * 4;
            qs[w] = u32::from_le_bytes([
                q.qs[o] as u8,
                q.qs[o + 1] as u8,
                q.qs[o + 2] as u8,
                q.qs[o + 3] as u8,
            ]);
        }
        blocks.push(GpuBlockQ8 { d, qs });
    }
    blocks
}

pub fn linear_to_gpu_q8(lw: &LinearWeight) -> Result<(Vec<GpuBlockQ8>, usize)> {
    let q = lw.to_q8_0()?;
    let bpr = q.blocks_per_row;
    Ok((pack_q8_blocks(&q), bpr))
}

/// Streamingly quantize `[start_row .. end_row]` of `EmbeddingStore` into `GpuBlockQ8` without
/// materializing the full FP32 vocabulary table in host/WASM memory.
pub fn quantize_embedding_shard_q8(
    emb: &EmbeddingStore,
    start_row: usize,
    end_row: usize,
) -> Result<(Vec<GpuBlockQ8>, usize)> {
    let d = emb.hidden_size;
    let blocks_per_row = d.div_ceil(32);
    if start_row >= end_row || start_row >= emb.vocab_size {
        return Ok((
            vec![GpuBlockQ8 {
                d: 0.0,
                qs: [0u32; 8],
            }],
            blocks_per_row,
        ));
    }
    let clamped_end = end_row.min(emb.vocab_size);
    let num_rows = clamped_end - start_row;
    let mut out = Vec::with_capacity(num_rows * blocks_per_row);
    let mut row_f32 = vec![0.0f32; blocks_per_row * 32];

    for tok in start_row..clamped_end {
        emb.gather_row_f32(tok as u32, &mut row_f32[0..d])?;
        for pad in d..(blocks_per_row * 32) {
            row_f32[pad] = 0.0;
        }
        for b in 0..blocks_per_row {
            let blk = &row_f32[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in blk {
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let mut qs = [0u32; 8];
            for w in 0..8 {
                let o = w * 4;
                let q0 = (blk[o] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                let q1 = (blk[o + 1] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                let q2 = (blk[o + 2] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                let q3 = (blk[o + 3] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                qs[w] = u32::from_le_bytes([q0, q1, q2, q3]);
            }
            out.push(GpuBlockQ8 { d: scale, qs });
        }
    }

    Ok((out, blocks_per_row))
}
