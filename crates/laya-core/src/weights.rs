//! SafeTensors reader/writer (native `mmap` + WASM `&[u8]`), `Q8_0` / `Q4_0` / `W8A16` weight
//! quantizers, `.layaq` quantized pack I/O, and zero-copy `mmap` token embedding gather.

use crate::config::{AttentionLayerType, EncoderConfig};
use crate::error::{LayaError, Result};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

pub const Q_BLOCK_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantFormat {
    Auto,
    Fp32,
    Fp16,
    W8A16,
    Q8_0,
    Q4_0,
}

impl FromStr for QuantFormat {
    type Err = LayaError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "fp32" | "f32" | "32" => Ok(Self::Fp32),
            "fp16" | "f16" | "16" => Ok(Self::Fp16),
            "w8a16" | "int8" | "w8" => Ok(Self::W8A16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            other => Err(LayaError::Config(format!(
                "unsupported quantization format '{other}' (expected auto, fp32, fp16, w8a16, q8_0, or q4_0)"
            ))),
        }
    }
}

impl QuantFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::W8A16 => "w8a16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    I64,
}

impl TensorDtype {
    pub fn from_safetensors_str(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            other => Err(LayaError::Weights(format!(
                "unsupported SafeTensors dtype '{other}'"
            ))),
        }
    }

    pub fn as_safetensors_str(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I32 => "I32",
            Self::I64 => "I64",
        }
    }

    pub fn elem_bytes(&self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

enum ArchiveBacking {
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(memmap2::Mmap),
    Bytes(Vec<u8>),
}

impl ArchiveBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Mmap(m) => m.as_ref(),
            Self::Bytes(b) => b.as_slice(),
        }
    }
}

/// Zero-copy SafeTensors / `.layaq` container backed by `mmap` on native or `Vec<u8>` on WASM.
#[derive(Clone)]
pub struct SafeTensorsArchive {
    backing: Arc<ArchiveBacking>,
    data_offset: usize,
    tensors: Arc<HashMap<String, TensorInfo>>,
    metadata: Arc<HashMap<String, String>>,
}

impl SafeTensorsArchive {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_mmap(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| {
            LayaError::Weights(format!("failed opening '{}': {e}", path.display()))
        })?;
        // SAFETY: read-only memory map of an immutable checkpoint weight file on disk.
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| {
            LayaError::Weights(format!("failed mmapping '{}': {e}", path.display()))
        })?;
        Self::from_backing(ArchiveBacking::Mmap(mmap))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(ArchiveBacking::Bytes(bytes))
    }

    fn from_backing(backing: ArchiveBacking) -> Result<Self> {
        let buf = backing.as_slice();
        if buf.len() < 8 {
            return Err(LayaError::Weights("SafeTensors file shorter than 8 bytes".into()));
        }
        let header_len = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| LayaError::Weights("SafeTensors header length overflow".into()))?;
        if data_offset > buf.len() {
            return Err(LayaError::Weights(format!(
                "SafeTensors header ({header_len} bytes) exceeds file size ({} bytes)",
                buf.len()
            )));
        }

        let header_json: Map<String, Value> = serde_json::from_slice(&buf[8..data_offset])?;
        let payload_len = buf.len() - data_offset;
        let mut tensors = HashMap::with_capacity(header_json.len());
        let mut metadata = HashMap::new();

        for (name, val) in header_json {
            if name == "__metadata__" {
                if let Some(mobj) = val.as_object() {
                    for (mk, mv) in mobj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let obj = val.as_object().ok_or_else(|| {
                LayaError::Weights(format!("tensor entry '{name}' is not an object"))
            })?;
            let dtype_str = obj
                .get("dtype")
                .and_then(|x| x.as_str())
                .ok_or_else(|| LayaError::Weights(format!("tensor '{name}' missing dtype")))?;
            let dtype = TensorDtype::from_safetensors_str(dtype_str)?;
            let shape_arr = obj
                .get("shape")
                .and_then(|x| x.as_array())
                .ok_or_else(|| LayaError::Weights(format!("tensor '{name}' missing shape")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim.as_u64().ok_or_else(|| {
                    LayaError::Weights(format!("tensor '{name}' has invalid dim"))
                })? as usize;
                shape.push(d);
            }
            let offs = obj
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| {
                    LayaError::Weights(format!("tensor '{name}' missing data_offsets"))
                })?;
            let start = offs[0]
                .as_u64()
                .ok_or_else(|| LayaError::Weights(format!("invalid start offset on '{name}'")))?
                as usize;
            let end = offs[1]
                .as_u64()
                .ok_or_else(|| LayaError::Weights(format!("invalid end offset on '{name}'")))?
                as usize;
            let expected_bytes = shape
                .iter()
                .copied()
                .fold(1usize, usize::saturating_mul)
                .saturating_mul(dtype.elem_bytes());
            if start > end || end > payload_len || (end - start) != expected_bytes {
                return Err(LayaError::Weights(format!(
                    "tensor '{name}' byte range [{start}..{end}] mismatches expected {expected_bytes} bytes"
                )));
            }
            tensors.insert(
                name,
                TensorInfo {
                    dtype,
                    shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        Ok(Self {
            backing: Arc::new(backing),
            data_offset,
            tensors: Arc::new(tensors),
            metadata: Arc::new(metadata),
        })
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| LayaError::Weights(format!("missing tensor '{name}' in archive")))
    }

    #[inline]
    pub fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.info(name)?;
        let base = self.data_offset + info.data_start;
        let end = self.data_offset + info.data_end;
        Ok(&self.backing.as_slice()[base..end])
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.info(name)?;
        let bytes = self.raw_bytes(name)?;
        decode_bytes_to_f32(bytes, info.dtype)
    }

    pub fn read_f16_bits(&self, name: &str) -> Result<Vec<u16>> {
        let info = self.info(name)?;
        let bytes = self.raw_bytes(name)?;
        match info.dtype {
            TensorDtype::F16 => Ok(bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()),
            TensorDtype::BF16 => Ok(bytes
                .chunks_exact(2)
                .map(|c| {
                    let v = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                    f16::from_f32(v).to_bits()
                })
                .collect()),
            TensorDtype::F32 => Ok(bytes
                .chunks_exact(4)
                .map(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    f16::from_f32(v).to_bits()
                })
                .collect()),
            other => Err(LayaError::Weights(format!(
                "cannot read tensor '{name}' of dtype {:?} as f16",
                other
            ))),
        }
    }

    pub fn read_i8(&self, name: &str) -> Result<Vec<i8>> {
        let info = self.info(name)?;
        if info.dtype != TensorDtype::I8 {
            return Err(LayaError::Weights(format!(
                "expected I8 tensor for '{name}', got {:?}",
                info.dtype
            )));
        }
        Ok(self.raw_bytes(name)?.iter().map(|&b| b as i8).collect())
    }

    pub fn read_u8(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.info(name)?;
        if info.dtype != TensorDtype::U8 {
            return Err(LayaError::Weights(format!(
                "expected U8 tensor for '{name}', got {:?}",
                info.dtype
            )));
        }
        Ok(self.raw_bytes(name)?.to_vec())
    }
}

pub fn decode_bytes_to_f32(bytes: &[u8], dtype: TensorDtype) -> Result<Vec<f32>> {
    match dtype {
        TensorDtype::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        TensorDtype::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        TensorDtype::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        other => Err(LayaError::Weights(format!(
            "cannot decode dtype {:?} to f32",
            other
        ))),
    }
}

pub struct RawTensorWrite<'a> {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

/// Serialize a list of named tensors + optional metadata into a spec-compliant SafeTensors byte
/// buffer (8-byte aligned data offsets).
pub fn write_safetensors_bytes(
    tensors: &[RawTensorWrite<'_>],
    metadata: Option<&HashMap<String, String>>,
) -> Result<Vec<u8>> {
    let mut header = Map::new();
    if let Some(meta) = metadata
        && !meta.is_empty()
    {
        let mut m = Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(m));
    }

    let mut offset = 0usize;
    for t in tensors {
        let start = offset;
        let end = start + t.data.len();
        offset = end;
        header.insert(
            t.name.clone(),
            json!({
                "dtype": t.dtype.as_safetensors_str(),
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let total = 8 + header_bytes.len() + offset;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for t in tensors {
        out.extend_from_slice(t.data);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Weight-only quantization (`Q8_0`, `Q4_0`, `W8A16`)
// ---------------------------------------------------------------------------------------------

/// Symmetric group-32 INT8 weight matrix (`[rows, cols]` padded to `cols_padded = ceil32(cols)`).
/// Planar `qs` (`len % 32 == 0`, directly castable to `&[u32]` for WebGPU WGSL or 32-byte SIMD
/// loads) + planar `scales` (`f32` per 32-weight block).
#[derive(Debug, Clone)]
pub struct QuantQ8_0 {
    pub rows: usize,
    pub cols: usize,
    pub cols_padded: usize,
    pub blocks_per_row: usize,
    pub qs: Vec<i8>,
    pub scales: Vec<f32>,
}

impl QuantQ8_0 {
    pub fn memory_bytes(&self) -> u64 {
        (self.qs.len() + self.scales.len() * 4) as u64
    }

    /// Reinterpret `qs` as packed little-endian `u32` words (4 signed `i8` weights per `u32`) for
    /// portable WebGPU WGSL storage buffers.
    pub fn qs_as_u32_le(&self) -> Vec<u32> {
        self.qs
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
            .collect()
    }

    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let row_out = &mut out[r * self.cols..(r + 1) * self.cols];
            for b in 0..self.blocks_per_row {
                let s = self.scales[r * self.blocks_per_row + b];
                let q_base = (r * self.blocks_per_row + b) * Q_BLOCK_SIZE;
                let col_base = b * Q_BLOCK_SIZE;
                let valid = (self.cols - col_base).min(Q_BLOCK_SIZE);
                for j in 0..valid {
                    row_out[col_base + j] = (self.qs[q_base + j] as f32) * s;
                }
            }
        }
        out
    }
}

pub fn quantize_q8_0(weights: &[f32], rows: usize, cols: usize) -> QuantQ8_0 {
    assert_eq!(weights.len(), rows * cols);
    let blocks_per_row = cols.div_ceil(Q_BLOCK_SIZE);
    let cols_padded = blocks_per_row * Q_BLOCK_SIZE;
    let total_blocks = rows * blocks_per_row;
    let mut qs = vec![0i8; rows * cols_padded];
    let mut scales = vec![0.0f32; total_blocks];

    for r in 0..rows {
        let w_row = &weights[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let col_base = b * Q_BLOCK_SIZE;
            let valid = (cols - col_base).min(Q_BLOCK_SIZE);
            let slice = &w_row[col_base..col_base + valid];
            let mut amax = 0.0f32;
            for &v in slice {
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            scales[r * blocks_per_row + b] = scale;
            let q_base = (r * blocks_per_row + b) * Q_BLOCK_SIZE;
            for j in 0..valid {
                let q = (slice[j] * inv).round().clamp(-127.0, 127.0) as i8;
                qs[q_base + j] = q;
            }
        }
    }

    QuantQ8_0 {
        rows,
        cols,
        cols_padded,
        blocks_per_row,
        qs,
        scales,
    }
}

/// Symmetric group-32 4-bit weight matrix (`[-8..7]` stored unsigned `(q + 8) & 0x0F`, two weights
/// per byte: low nibble = `2*i`, high nibble = `2*i + 1`).
#[derive(Debug, Clone)]
pub struct QuantQ4_0 {
    pub rows: usize,
    pub cols: usize,
    pub cols_padded: usize,
    pub blocks_per_row: usize,
    pub qs_packed: Vec<u8>,
    pub scales: Vec<f32>,
}

impl QuantQ4_0 {
    pub fn memory_bytes(&self) -> u64 {
        (self.qs_packed.len() + self.scales.len() * 4) as u64
    }

    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let row_out = &mut out[r * self.cols..(r + 1) * self.cols];
            for b in 0..self.blocks_per_row {
                let s = self.scales[r * self.blocks_per_row + b];
                let p_base = (r * self.blocks_per_row + b) * (Q_BLOCK_SIZE / 2);
                let col_base = b * Q_BLOCK_SIZE;
                let valid = (self.cols - col_base).min(Q_BLOCK_SIZE);
                for j in 0..valid {
                    let byte = self.qs_packed[p_base + (j / 2)];
                    let nib = if j % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let q = (nib as i32) - 8;
                    row_out[col_base + j] = (q as f32) * s;
                }
            }
        }
        out
    }
}

pub fn quantize_q4_0(weights: &[f32], rows: usize, cols: usize) -> QuantQ4_0 {
    assert_eq!(weights.len(), rows * cols);
    let blocks_per_row = cols.div_ceil(Q_BLOCK_SIZE);
    let cols_padded = blocks_per_row * Q_BLOCK_SIZE;
    let total_blocks = rows * blocks_per_row;
    let mut qs_packed = vec![0x88u8; total_blocks * (Q_BLOCK_SIZE / 2)]; // 0 + 8 = 8 in both nibbles
    let mut scales = vec![0.0f32; total_blocks];

    for r in 0..rows {
        let w_row = &weights[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let col_base = b * Q_BLOCK_SIZE;
            let valid = (cols - col_base).min(Q_BLOCK_SIZE);
            let slice = &w_row[col_base..col_base + valid];
            let mut amax = 0.0f32;
            for &v in slice {
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            scales[r * blocks_per_row + b] = scale;
            let p_base = (r * blocks_per_row + b) * (Q_BLOCK_SIZE / 2);
            for pair in 0..(Q_BLOCK_SIZE / 2) {
                let idx0 = pair * 2;
                let idx1 = idx0 + 1;
                let q0 = if idx0 < valid {
                    ((slice[idx0] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8
                } else {
                    8u8
                };
                let q1 = if idx1 < valid {
                    ((slice[idx1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8
                } else {
                    8u8
                };
                qs_packed[p_base + pair] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
    }

    QuantQ4_0 {
        rows,
        cols,
        cols_padded,
        blocks_per_row,
        qs_packed,
        scales,
    }
}

/// Per-output-channel symmetric INT8 weight matrix (`W8A16`) matching Phase 1 CUDA Split-K WMMA.
#[derive(Debug, Clone)]
pub struct QuantW8A16 {
    pub rows: usize,
    pub cols: usize,
    pub data_i8: Vec<i8>,
    pub scales_f32: Vec<f32>,
}

impl QuantW8A16 {
    pub fn memory_bytes(&self) -> u64 {
        (self.data_i8.len() + self.scales_f32.len() * 4) as u64
    }

    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let s = self.scales_f32[r];
            let src = &self.data_i8[r * self.cols..(r + 1) * self.cols];
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for j in 0..self.cols {
                dst[j] = (src[j] as f32) * s;
            }
        }
        out
    }
}

pub fn quantize_w8a16(weights: &[f32], rows: usize, cols: usize) -> QuantW8A16 {
    assert_eq!(weights.len(), rows * cols);
    let mut data_i8 = vec![0i8; rows * cols];
    let mut scales_f32 = vec![0.0f32; rows];

    for r in 0..rows {
        let w_row = &weights[r * cols..(r + 1) * cols];
        let mut amax = 0.0f32;
        for &v in w_row {
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 1e-8 };
        let inv = 1.0 / scale;
        scales_f32[r] = scale;
        let dst = &mut data_i8[r * cols..(r + 1) * cols];
        for j in 0..cols {
            dst[j] = (w_row[j] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    QuantW8A16 {
        rows,
        cols,
        data_i8,
        scales_f32,
    }
}

// ---------------------------------------------------------------------------------------------
// Embedding Store (supports direct zero-RAM-copy gather from `mmap`!)
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct EmbeddingStore {
    archive: SafeTensorsArchive,
    tensor_name: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub dtype: TensorDtype,
}

impl EmbeddingStore {
    pub fn from_archive(archive: SafeTensorsArchive, tensor_name: &str) -> Result<Self> {
        let info = archive.info(tensor_name)?;
        if info.shape.len() != 2 {
            return Err(LayaError::Weights(format!(
                "embedding tensor '{tensor_name}' must be 2D, got {:?}",
                info.shape
            )));
        }
        Ok(Self {
            vocab_size: info.shape[0],
            hidden_size: info.shape[1],
            dtype: info.dtype,
            archive,
            tensor_name: tensor_name.to_string(),
        })
    }

    #[inline]
    pub fn raw_bytes(&self) -> Result<&[u8]> {
        self.archive.raw_bytes(&self.tensor_name)
    }

    pub fn to_f16_bits(&self) -> Result<Vec<u16>> {
        self.archive.read_f16_bits(&self.tensor_name)
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        self.archive.read_f32(&self.tensor_name)
    }

    /// Gather a single token's `[hidden_size]` embedding row directly from the `mmap`/byte slice
    /// into `out` without copying the full `[vocab_size, hidden_size]` matrix into RAM.
    #[inline]
    pub fn gather_row_f32(&self, token_id: u32, out: &mut [f32]) -> Result<()> {
        let d = self.hidden_size;
        if out.len() < d {
            return Err(LayaError::Weights("output slice too small for embedding row".into()));
        }
        let idx = (token_id as usize).min(self.vocab_size.saturating_sub(1));
        let raw = self.raw_bytes()?;
        let elem = self.dtype.elem_bytes();
        let row_bytes = &raw[idx * d * elem..(idx + 1) * d * elem];
        match self.dtype {
            TensorDtype::F16 => {
                for (j, chunk) in row_bytes.chunks_exact(2).enumerate() {
                    out[j] = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                }
            }
            TensorDtype::BF16 => {
                for (j, chunk) in row_bytes.chunks_exact(2).enumerate() {
                    out[j] = bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                }
            }
            TensorDtype::F32 => {
                for (j, chunk) in row_bytes.chunks_exact(4).enumerate() {
                    out[j] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            other => {
                return Err(LayaError::Weights(format!(
                    "unsupported embedding dtype {:?}",
                    other
                )));
            }
        }
        Ok(())
    }

    /// Gather `[token_ids.len(), hidden_size]` rows directly from `mmap` into `out`.
    pub fn gather_batch_f32(&self, token_ids: &[i32], out: &mut [f32]) -> Result<()> {
        let d = self.hidden_size;
        if out.len() < token_ids.len() * d {
            return Err(LayaError::Weights("output slice too small for embedding batch".into()));
        }
        for (i, &tid) in token_ids.iter().enumerate() {
            let safe_id = tid.max(0) as u32;
            self.gather_row_f32(safe_id, &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Structured Laya Checkpoint Weights & `.layaq` Pack Support
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct LinearWeight {
    archive: SafeTensorsArchive,
    name: String,
    pub rows: usize,
    pub cols: usize,
}

impl LinearWeight {
    pub fn from_archive(archive: &SafeTensorsArchive, name: &str) -> Result<Self> {
        if archive.contains(name) {
            let info = archive.info(name)?;
            if info.shape.len() != 2 {
                return Err(LayaError::Weights(format!(
                    "linear weight '{name}' must be 2D, got {:?}",
                    info.shape
                )));
            }
            return Ok(Self {
                archive: archive.clone(),
                name: name.to_string(),
                rows: info.shape[0],
                cols: info.shape[1],
            });
        }
        // Check `.layaq` pre-quantized `<name>.layaq_shape` or `<name>.scales`
        let shape_key = format!("{name}.orig_shape");
        if archive.contains(&shape_key) {
            let raw = archive.raw_bytes(&shape_key)?;
            if raw.len() == 16 {
                let r = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
                let c = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
                return Ok(Self {
                    archive: archive.clone(),
                    name: name.to_string(),
                    rows: r,
                    cols: c,
                });
            }
        }
        Err(LayaError::Weights(format!("missing linear weight '{name}'")))
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        if self.archive.contains(&self.name) {
            return self.archive.read_f32(&self.name);
        }
        let q8_qs = format!("{}.q8_qs", self.name);
        if self.archive.contains(&q8_qs) {
            return Ok(self.to_q8_0()?.dequantize_f32());
        }
        let q4_qs = format!("{}.q4_qs", self.name);
        if self.archive.contains(&q4_qs) {
            return Ok(self.to_q4_0()?.dequantize_f32());
        }
        let w8_qs = format!("{}.w8_qs", self.name);
        if self.archive.contains(&w8_qs) {
            return Ok(self.to_w8a16()?.dequantize_f32());
        }
        Err(LayaError::Weights(format!("cannot decode linear '{}'", self.name)))
    }

    pub fn to_f16_bits(&self) -> Result<Vec<u16>> {
        if self.archive.contains(&self.name) {
            return self.archive.read_f16_bits(&self.name);
        }
        let f = self.to_f32()?;
        Ok(f.into_iter().map(|v| f16::from_f32(v).to_bits()).collect())
    }

    pub fn to_q8_0(&self) -> Result<QuantQ8_0> {
        let qs_key = format!("{}.q8_qs", self.name);
        let sc_key = format!("{}.q8_scales", self.name);
        if self.archive.contains(&qs_key) && self.archive.contains(&sc_key) {
            let blocks_per_row = self.cols.div_ceil(Q_BLOCK_SIZE);
            let cols_padded = blocks_per_row * Q_BLOCK_SIZE;
            return Ok(QuantQ8_0 {
                rows: self.rows,
                cols: self.cols,
                cols_padded,
                blocks_per_row,
                qs: self.archive.read_i8(&qs_key)?,
                scales: self.archive.read_f32(&sc_key)?,
            });
        }
        let f = self.to_f32()?;
        Ok(quantize_q8_0(&f, self.rows, self.cols))
    }

    pub fn to_q4_0(&self) -> Result<QuantQ4_0> {
        let qs_key = format!("{}.q4_qs", self.name);
        let sc_key = format!("{}.q4_scales", self.name);
        if self.archive.contains(&qs_key) && self.archive.contains(&sc_key) {
            let blocks_per_row = self.cols.div_ceil(Q_BLOCK_SIZE);
            let cols_padded = blocks_per_row * Q_BLOCK_SIZE;
            return Ok(QuantQ4_0 {
                rows: self.rows,
                cols: self.cols,
                cols_padded,
                blocks_per_row,
                qs_packed: self.archive.read_u8(&qs_key)?,
                scales: self.archive.read_f32(&sc_key)?,
            });
        }
        let f = self.to_f32()?;
        Ok(quantize_q4_0(&f, self.rows, self.cols))
    }

    pub fn to_w8a16(&self) -> Result<QuantW8A16> {
        let qs_key = format!("{}.w8_qs", self.name);
        let sc_key = format!("{}.w8_scales", self.name);
        if self.archive.contains(&qs_key) && self.archive.contains(&sc_key) {
            return Ok(QuantW8A16 {
                rows: self.rows,
                cols: self.cols,
                data_i8: self.archive.read_i8(&qs_key)?,
                scales_f32: self.archive.read_f32(&sc_key)?,
            });
        }
        let f = self.to_f32()?;
        Ok(quantize_w8a16(&f, self.rows, self.cols))
    }
}

#[derive(Clone)]
pub struct EncoderLayerWeights {
    pub layer_idx: usize,
    pub attention_type: AttentionLayerType,
    pub sliding_window: usize,
    pub attn_norm_w: Option<Vec<f32>>,
    pub wqkv: LinearWeight,
    pub wo: LinearWeight,
    pub mlp_norm_w: Vec<f32>,
    pub wi: LinearWeight,
    pub wo2: LinearWeight,
}

#[derive(Clone)]
pub struct DecisionHeadLayerWeights {
    pub layer_idx: usize,
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub in_proj_w: LinearWeight,
    pub in_proj_b: Vec<f32>,
    pub out_proj_w: LinearWeight,
    pub out_proj_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub linear1_w: LinearWeight,
    pub linear1_b: Vec<f32>,
    pub linear2_w: LinearWeight,
    pub linear2_b: Vec<f32>,
}

#[derive(Clone)]
pub struct ScorerWeights {
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub ln_eps: f32,
    pub w1: LinearWeight,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: f32,
}

#[derive(Clone)]
pub struct ActHeadWeights {
    pub hidden_dim: usize,
    pub num_actions: usize,
    pub w1: LinearWeight,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

#[derive(Clone)]
pub struct LayaModelWeights {
    pub archive: SafeTensorsArchive,
    pub embeddings: EmbeddingStore,
    pub emb_norm_w: Vec<f32>,
    pub encoder_layers: Vec<EncoderLayerWeights>,
    pub final_norm_w: Vec<f32>,
    pub type_emb_w: Vec<f32>,
    pub head_layers: Vec<DecisionHeadLayerWeights>,
    pub scorer: ScorerWeights,
    pub act_head: ActHeadWeights,
}

impl LayaModelWeights {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_checkpoint_dir(
        dir: impl AsRef<Path>,
        enc_cfg: &EncoderConfig,
        num_head_layers: usize,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let path = if dir.join("model.safetensors").is_file() {
            dir.join("model.safetensors")
        } else if dir.join("model.q8_0.layaq").is_file() {
            dir.join("model.q8_0.layaq")
        } else if dir.join("model.q4_0.layaq").is_file() {
            dir.join("model.q4_0.layaq")
        } else {
            return Err(LayaError::Weights(format!(
                "no model.safetensors or .layaq found in '{}'",
                dir.display()
            )));
        };
        let archive = SafeTensorsArchive::open_mmap(path)?;
        Self::from_archive(archive, enc_cfg, num_head_layers)
    }

    pub fn from_safetensors_bytes(
        bytes: Vec<u8>,
        enc_cfg: &EncoderConfig,
        num_head_layers: usize,
    ) -> Result<Self> {
        let archive = SafeTensorsArchive::from_bytes(bytes)?;
        Self::from_archive(archive, enc_cfg, num_head_layers)
    }

    pub fn from_archive(
        archive: SafeTensorsArchive,
        enc_cfg: &EncoderConfig,
        num_head_layers: usize,
    ) -> Result<Self> {
        let embeddings =
            EmbeddingStore::from_archive(archive.clone(), "encoder.embeddings.tok_embeddings.weight")?;
        let emb_norm_w = archive.read_f32("encoder.embeddings.norm.weight")?;
        let win = enc_cfg.sliding_window_radius();

        let mut encoder_layers = Vec::with_capacity(enc_cfg.num_hidden_layers);
        for i in 0..enc_cfg.num_hidden_layers {
            let attn_norm_key = format!("encoder.layers.{i}.attn_norm.weight");
            let attn_norm_w = if i == 0 && !archive.contains(&attn_norm_key) {
                None
            } else {
                Some(archive.read_f32(&attn_norm_key)?)
            };
            let attention_type = enc_cfg
                .layer_types
                .get(i)
                .copied()
                .unwrap_or(AttentionLayerType::FullAttention);
            let sliding_window = match attention_type {
                AttentionLayerType::SlidingAttention => win,
                AttentionLayerType::FullAttention => 0,
            };
            encoder_layers.push(EncoderLayerWeights {
                layer_idx: i,
                attention_type,
                sliding_window,
                attn_norm_w,
                wqkv: LinearWeight::from_archive(
                    &archive,
                    &format!("encoder.layers.{i}.attn.Wqkv.weight"),
                )?,
                wo: LinearWeight::from_archive(
                    &archive,
                    &format!("encoder.layers.{i}.attn.Wo.weight"),
                )?,
                mlp_norm_w: archive.read_f32(&format!("encoder.layers.{i}.mlp_norm.weight"))?,
                wi: LinearWeight::from_archive(
                    &archive,
                    &format!("encoder.layers.{i}.mlp.Wi.weight"),
                )?,
                wo2: LinearWeight::from_archive(
                    &archive,
                    &format!("encoder.layers.{i}.mlp.Wo.weight"),
                )?,
            });
        }

        let final_norm_w = archive.read_f32("encoder.final_norm.weight")?;
        let type_emb_w = archive.read_f32("type_emb.weight")?;

        let mut head_layers = Vec::with_capacity(num_head_layers);
        for j in 0..num_head_layers {
            let p = format!("head.layers.{j}");
            head_layers.push(DecisionHeadLayerWeights {
                layer_idx: j,
                norm1_w: archive.read_f32(&format!("{p}.norm1.weight"))?,
                norm1_b: archive.read_f32(&format!("{p}.norm1.bias"))?,
                in_proj_w: LinearWeight::from_archive(
                    &archive,
                    &format!("{p}.self_attn.in_proj_weight"),
                )?,
                in_proj_b: archive.read_f32(&format!("{p}.self_attn.in_proj_bias"))?,
                out_proj_w: LinearWeight::from_archive(
                    &archive,
                    &format!("{p}.self_attn.out_proj.weight"),
                )?,
                out_proj_b: archive.read_f32(&format!("{p}.self_attn.out_proj.bias"))?,
                norm2_w: archive.read_f32(&format!("{p}.norm2.weight"))?,
                norm2_b: archive.read_f32(&format!("{p}.norm2.bias"))?,
                linear1_w: LinearWeight::from_archive(&archive, &format!("{p}.linear1.weight"))?,
                linear1_b: archive.read_f32(&format!("{p}.linear1.bias"))?,
                linear2_w: LinearWeight::from_archive(&archive, &format!("{p}.linear2.weight"))?,
                linear2_b: archive.read_f32(&format!("{p}.linear2.bias"))?,
            });
        }

        let sc_b2_vec = archive.read_f32("scorer.3.bias")?;
        let scorer = ScorerWeights {
            ln_w: archive.read_f32("scorer.0.weight")?,
            ln_b: archive.read_f32("scorer.0.bias")?,
            ln_eps: 1e-5,
            w1: LinearWeight::from_archive(&archive, "scorer.1.weight")?,
            b1: archive.read_f32("scorer.1.bias")?,
            w2: archive.read_f32("scorer.3.weight")?,
            b2: sc_b2_vec.first().copied().unwrap_or(0.0),
        };

        let ah_w1 = LinearWeight::from_archive(&archive, "act_head.0.weight")?;
        let ah_b2 = archive.read_f32("act_head.2.bias")?;
        let act_head = ActHeadWeights {
            hidden_dim: ah_w1.rows,
            num_actions: ah_b2.len(),
            w1: ah_w1,
            b1: archive.read_f32("act_head.0.bias")?,
            w2: archive.read_f32("act_head.2.weight")?,
            b2: ah_b2,
        };

        Ok(Self {
            archive,
            embeddings,
            emb_norm_w,
            encoder_layers,
            final_norm_w,
            type_emb_w,
            head_layers,
            scorer,
            act_head,
        })
    }
}

/// Export a checkpoint's `SafeTensorsArchive` into a pre-quantized `.layaq` SafeTensors buffer
/// (`Q8_0`, `Q4_0`, or `W8A16`), keeping 1D norms/biases in `F32` and `tok_embeddings` in `F16`
/// so reload via `mmap` or browser `loadFromBytes` requires zero runtime quantization.
pub fn export_layaq_bytes(archive: &SafeTensorsArchive, quant: QuantFormat) -> Result<Vec<u8>> {
    struct OwnedEntry {
        name: String,
        dtype: TensorDtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    let mut names: Vec<String> = archive.tensor_names().map(str::to_string).collect();
    names.sort();

    let mut owned: Vec<OwnedEntry> = Vec::new();
    for name in names {
        let info = archive.info(&name)?;
        let is_quantizable_2d = info.shape.len() == 2
            && name != "encoder.embeddings.tok_embeddings.weight"
            && name != "type_emb.weight"
            && name != "scorer.3.weight"
            && name != "act_head.2.weight";

        if !is_quantizable_2d {
            owned.push(OwnedEntry {
                name: name.clone(),
                dtype: info.dtype,
                shape: info.shape.clone(),
                bytes: archive.raw_bytes(&name)?.to_vec(),
            });
            continue;
        }

        let rows = info.shape[0];
        let cols = info.shape[1];
        let f32_vals = archive.read_f32(&name)?;
        let mut shape_bytes = Vec::with_capacity(16);
        shape_bytes.extend_from_slice(&(rows as u64).to_le_bytes());
        shape_bytes.extend_from_slice(&(cols as u64).to_le_bytes());
        owned.push(OwnedEntry {
            name: format!("{name}.orig_shape"),
            dtype: TensorDtype::I64,
            shape: vec![2],
            bytes: shape_bytes,
        });

        match quant {
            QuantFormat::Q8_0 | QuantFormat::Auto => {
                let q = quantize_q8_0(&f32_vals, rows, cols);
                owned.push(OwnedEntry {
                    name: format!("{name}.q8_qs"),
                    dtype: TensorDtype::I8,
                    shape: vec![rows, q.cols_padded],
                    bytes: q.qs.iter().map(|&b| b as u8).collect(),
                });
                owned.push(OwnedEntry {
                    name: format!("{name}.q8_scales"),
                    dtype: TensorDtype::F32,
                    shape: vec![rows, q.blocks_per_row],
                    bytes: bytemuck::cast_slice(&q.scales).to_vec(),
                });
            }
            QuantFormat::Q4_0 => {
                let q = quantize_q4_0(&f32_vals, rows, cols);
                owned.push(OwnedEntry {
                    name: format!("{name}.q4_qs"),
                    dtype: TensorDtype::U8,
                    shape: vec![rows, q.blocks_per_row * (Q_BLOCK_SIZE / 2)],
                    bytes: q.qs_packed,
                });
                owned.push(OwnedEntry {
                    name: format!("{name}.q4_scales"),
                    dtype: TensorDtype::F32,
                    shape: vec![rows, q.blocks_per_row],
                    bytes: bytemuck::cast_slice(&q.scales).to_vec(),
                });
            }
            QuantFormat::W8A16 => {
                let q = quantize_w8a16(&f32_vals, rows, cols);
                owned.push(OwnedEntry {
                    name: format!("{name}.w8_qs"),
                    dtype: TensorDtype::I8,
                    shape: vec![rows, cols],
                    bytes: q.data_i8.iter().map(|&b| b as u8).collect(),
                });
                owned.push(OwnedEntry {
                    name: format!("{name}.w8_scales"),
                    dtype: TensorDtype::F32,
                    shape: vec![rows],
                    bytes: bytemuck::cast_slice(&q.scales_f32).to_vec(),
                });
            }
            QuantFormat::Fp16 | QuantFormat::Fp32 => {
                owned.push(OwnedEntry {
                    name: name.clone(),
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    bytes: archive.raw_bytes(&name)?.to_vec(),
                });
            }
        }
    }

    let mut meta = archive.metadata().clone();
    meta.insert("format".to_string(), "layaq".to_string());
    meta.insert("quant".to_string(), quant.as_str().to_string());

    let writes: Vec<RawTensorWrite<'_>> = owned
        .iter()
        .map(|e| RawTensorWrite {
            name: e.name.clone(),
            dtype: e.dtype,
            shape: e.shape.clone(),
            data: &e.bytes,
        })
        .collect();
    write_safetensors_bytes(&writes, Some(&meta))
}
