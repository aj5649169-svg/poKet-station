//! Strict, bounded GGUF metadata reader.
//!
//! Only the header, metadata and tensor descriptors are read. Tensor payloads
//! stay on disk; the backend memory-maps and streams them to worker devices.
//! Every length, count, dimension and offset is checked before use.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::Serialize;
use thiserror::Error;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub const MAX_HEADER_ITEMS: u64 = 1_000_000;
pub const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
pub const MAX_ARRAY_ITEMS: u64 = 10_000_000;
pub const MAX_TENSOR_DIMS: u32 = 4;
pub const MAX_METADATA_DEPTH: u32 = 8;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("cannot open model {path}: {source}")]
    Open {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot read model {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("model is too short for a GGUF header: {0} bytes")]
    TruncatedHeader(u64),
    #[error("bad GGUF magic 0x{0:08x}; expected 0x{1:08x}")]
    BadMagic(u32, u32),
    #[error("unsupported GGUF version {0}; supported versions are 2 and 3")]
    UnsupportedVersion(u32),
    #[error("declared {count} {what} exceeds the supported limit {limit}")]
    CountLimit {
        what: &'static str,
        count: u64,
        limit: u64,
    },
    #[error("string length {0} exceeds the supported limit {1}")]
    StringTooLong(u64, u64),
    #[error("array length {0} exceeds the supported limit {1}")]
    ArrayTooLong(u64, u64),
    #[error("metadata nesting exceeds {0} levels")]
    NestingTooDeep(u32),
    #[error("value at offset {offset} runs past the {limit}-byte metadata region")]
    OutOfBounds { offset: u64, limit: u64 },
    #[error("length {0} cannot be represented on this platform")]
    LengthOverflow(u64),
    #[error("invalid UTF-8 in GGUF string: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
    #[error("unknown GGUF metadata value type {0}")]
    UnknownValueType(u32),
    #[error("tensor {0:?} has {1} dimensions; the limit is {2}")]
    TooManyDims(String, u32, u32),
    #[error("tensor {0:?} has zero extent in dimension {1}")]
    ZeroExtent(String, usize),
    #[error("metadata key {0:?} appears more than once")]
    DuplicateMetadataKey(String),
    #[error("tensor name {0:?} appears more than once")]
    DuplicateTensorName(String),
    #[error("tensor {name:?} offset {offset} is not aligned to {alignment} bytes")]
    MisalignedTensorOffset {
        name: String,
        offset: u64,
        alignment: u64,
    },
    #[error("tensor descriptors are not ordered by ascending data offset ({0:?} after {1:?})")]
    UnorderedTensorOffsets(String, String),
    #[error("tensor data region starts at {start} but the file is only {file} bytes")]
    MissingTensorData { start: u64, file: u64 },
    #[error("tensor {name:?} offset {offset} is outside the {available}-byte tensor region")]
    TensorOutOfBounds {
        name: String,
        offset: u64,
        available: u64,
    },
    #[error("model metadata is missing required key {0:?}")]
    MissingKey(String),
    #[error("model metadata key {key:?} has the wrong type")]
    WrongType { key: String },
    #[error("model metadata is invalid: {0}")]
    InvalidMetadata(String),
    #[error("arithmetic overflow while computing {0}")]
    Overflow(&'static str),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U8(v) => Some(u64::from(*v)),
            Value::U16(v) => Some(u64::from(*v)),
            Value::U32(v) => Some(u64::from(*v)),
            Value::U64(v) => Some(*v),
            Value::I8(v) if *v >= 0 => Some(*v as u64),
            Value::I16(v) if *v >= 0 => Some(*v as u64),
            Value::I32(v) if *v >= 0 => Some(*v as u64),
            Value::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F32(v) => Some(f64::from(*v)),
            Value::F64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub type_name: &'static str,
    pub offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightPrecision {
    F32,
    F16,
    Mixed,
    Quantized,
    Other,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrecisionSummary {
    pub f32_tensors: usize,
    pub f16_tensors: usize,
    pub quantized_tensors: usize,
    pub other_tensors: usize,
    pub dominant: WeightPrecision,
    pub note: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSummary {
    pub architecture: String,
    pub name: Option<String>,
    pub block_count: u32,
    pub embedding_length: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub head_dim: u64,
    pub context_length: u64,
    pub rope_dimension_count: Option<u64>,
    pub file_type: Option<u64>,
    pub tensor_count: usize,
    /// Padded descriptor size of all tensor payloads. This is a conservative
    /// estimate of resident weight bytes, not a measurement of allocation.
    pub weight_bytes: u64,
    /// Exact padded payload bytes for each `blk.N` transformer block.
    pub block_weight_bytes: Vec<u64>,
    /// Token embedding tensors; upstream keeps the input layer on the CPU.
    pub input_weight_bytes: u64,
    /// Output tensors, including output norm; upstream assigns these through
    /// the layer split (normally the final device bucket).
    pub output_weight_bytes: u64,
    pub file_bytes: u64,
    pub precision: PrecisionSummary,
}

impl ModelSummary {
    /// Bytes of FP16 KV cache for one transformer block at `ctx_tokens`.
    ///
    /// K and V each hold `ctx * n_head_kv * head_dim` elements of two bytes.
    /// Sliding-window or quantized KV caches are not modelled.
    pub fn kv_bytes_per_layer(&self, ctx_tokens: u64) -> Result<u64, GgufError> {
        ctx_tokens
            .checked_mul(self.head_count_kv)
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(2)) // K and V
            .and_then(|v| v.checked_mul(2)) // FP16
            .ok_or(GgufError::Overflow("KV cache bytes"))
    }
}

#[derive(Debug, Clone)]
pub struct GgufModel {
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_data_start: u64,
    pub file_bytes: u64,
}

impl GgufModel {
    pub fn from_path(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path).map_err(|source| GgufError::Open {
            path: path.to_path_buf(),
            source,
        })?;
        let file_bytes = file
            .metadata()
            .map_err(|source| GgufError::Io {
                path: path.to_path_buf(),
                source,
            })?
            .len();
        let mut reader = BufReader::new(file);
        Self::from_reader(&mut reader, file_bytes, path)
    }

    /// Parse from any reader whose total remaining length is `file_bytes`.
    /// `path` is used only for error context.
    pub fn from_reader<R: Read>(
        source: &mut R,
        file_bytes: u64,
        path: &Path,
    ) -> Result<Self, GgufError> {
        if file_bytes < 24 {
            return Err(GgufError::TruncatedHeader(file_bytes));
        }
        let mut reader = Reader {
            inner: source,
            pos: 0,
            limit: file_bytes,
            path,
        };

        let magic = reader.u32()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic, GGUF_MAGIC));
        }
        let version = reader.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = reader.u64()?;
        let kv_count = reader.u64()?;
        if tensor_count > MAX_HEADER_ITEMS {
            return Err(GgufError::CountLimit {
                what: "tensor descriptors",
                count: tensor_count,
                limit: MAX_HEADER_ITEMS,
            });
        }
        if kv_count > MAX_HEADER_ITEMS {
            return Err(GgufError::CountLimit {
                what: "metadata entries",
                count: kv_count,
                limit: MAX_HEADER_ITEMS,
            });
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = reader.string()?;
            let value = reader.value(0)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(GgufError::DuplicateMetadataKey(key));
            }
        }

        let mut tensors = Vec::with_capacity(
            usize::try_from(tensor_count).map_err(|_| GgufError::LengthOverflow(tensor_count))?,
        );
        let mut tensor_names = BTreeSet::new();
        for _ in 0..tensor_count {
            let name = reader.string()?;
            if !tensor_names.insert(name.clone()) {
                return Err(GgufError::DuplicateTensorName(name));
            }
            let n_dims = reader.u32()?;
            if n_dims > MAX_TENSOR_DIMS {
                return Err(GgufError::TooManyDims(name, n_dims, MAX_TENSOR_DIMS));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for dim in 0..n_dims {
                let extent = reader.u64()?;
                if extent == 0 {
                    return Err(GgufError::ZeroExtent(name, dim as usize));
                }
                dims.push(extent);
            }
            let ggml_type = reader.u32()?;
            let offset = reader.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                type_name: ggml_type_name(ggml_type),
                offset,
                byte_len: 0,
            });
        }

        let alignment = match metadata.get("general.alignment") {
            Some(value) => value.as_u64().ok_or_else(|| GgufError::WrongType {
                key: "general.alignment".to_owned(),
            })?,
            None => 32,
        };
        if alignment == 0 || !alignment.is_power_of_two() || alignment > 1 << 20 {
            return Err(GgufError::InvalidMetadata(format!(
                "general.alignment must be a power of two up to 1048576, got {alignment}"
            )));
        }
        let tensor_data_start =
            align_up(reader.pos, alignment).ok_or(GgufError::Overflow("tensor data alignment"))?;
        if tensor_data_start > file_bytes {
            return Err(GgufError::MissingTensorData {
                start: tensor_data_start,
                file: file_bytes,
            });
        }
        for tensor in &tensors {
            if tensor.offset % alignment != 0 {
                return Err(GgufError::MisalignedTensorOffset {
                    name: tensor.name.clone(),
                    offset: tensor.offset,
                    alignment,
                });
            }
        }
        let available = file_bytes - tensor_data_start;

        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_by_key(|&index| tensors[index].offset);
        for pair in order.windows(2) {
            let (previous, next) = (&tensors[pair[0]], &tensors[pair[1]]);
            if next.offset <= previous.offset {
                return Err(GgufError::UnorderedTensorOffsets(
                    next.name.clone(),
                    previous.name.clone(),
                ));
            }
        }
        for (position, &index) in order.iter().enumerate() {
            let start = tensors[index].offset;
            let end = order
                .get(position + 1)
                .map(|&next| tensors[next].offset)
                .unwrap_or(available);
            if start > available || end > available || end <= start {
                return Err(GgufError::TensorOutOfBounds {
                    name: tensors[index].name.clone(),
                    offset: start,
                    available,
                });
            }
            tensors[index].byte_len = end - start;
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            tensor_data_start,
            file_bytes,
        })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    fn required_u64(&self, key: String) -> Result<u64, GgufError> {
        self.get(&key)
            .ok_or(GgufError::MissingKey(key.clone()))?
            .as_u64()
            .ok_or(GgufError::WrongType { key })
    }

    pub fn summary(&self) -> Result<ModelSummary, GgufError> {
        let architecture = self
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or(GgufError::MissingKey("general.architecture".into()))?
            .to_owned();
        if architecture.is_empty()
            || !architecture
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(GgufError::InvalidMetadata(format!(
                "unsupported architecture name {architecture:?}"
            )));
        }

        let block_count = self.required_u64(format!("{architecture}.block_count"))?;
        let embedding_length = self.required_u64(format!("{architecture}.embedding_length"))?;
        let head_count = self.required_u64(format!("{architecture}.attention.head_count"))?;
        let head_count_kv = match self.get(&format!("{architecture}.attention.head_count_kv")) {
            Some(value) => value.as_u64().ok_or_else(|| GgufError::WrongType {
                key: format!("{architecture}.attention.head_count_kv"),
            })?,
            None => head_count,
        };
        let context_length = self.required_u64(format!("{architecture}.context_length"))?;
        let rope_dimension_count = match self.get(&format!("{architecture}.rope.dimension_count")) {
            Some(value) => Some(value.as_u64().ok_or_else(|| GgufError::WrongType {
                key: format!("{architecture}.rope.dimension_count"),
            })?),
            None => None,
        };
        let file_type = self.get("general.file_type").and_then(Value::as_u64);

        if block_count == 0 || block_count > 1024 {
            return Err(GgufError::InvalidMetadata(format!(
                "block_count {block_count} is outside 1..=1024"
            )));
        }
        if embedding_length == 0 || embedding_length > 1 << 20 {
            return Err(GgufError::InvalidMetadata(format!(
                "embedding_length {embedding_length} is outside 1..=1048576"
            )));
        }
        if head_count == 0 || head_count > embedding_length {
            return Err(GgufError::InvalidMetadata(format!(
                "head_count {head_count} is inconsistent with embedding_length {embedding_length}"
            )));
        }
        if embedding_length % head_count != 0 {
            return Err(GgufError::InvalidMetadata(format!(
                "embedding_length {embedding_length} is not divisible by head_count {head_count}"
            )));
        }
        if head_count_kv == 0 || head_count_kv > head_count {
            return Err(GgufError::InvalidMetadata(format!(
                "head_count_kv {head_count_kv} is outside 1..=head_count {head_count}"
            )));
        }
        if context_length == 0 {
            return Err(GgufError::InvalidMetadata(
                "context_length must be positive".into(),
            ));
        }
        if self.tensors.is_empty() {
            return Err(GgufError::InvalidMetadata(
                "model contains no tensor descriptors".into(),
            ));
        }

        let weight_bytes = self
            .tensors
            .iter()
            .try_fold(0u64, |total, tensor| total.checked_add(tensor.byte_len))
            .ok_or(GgufError::Overflow("total tensor bytes"))?;
        if weight_bytes == 0 {
            return Err(GgufError::InvalidMetadata(
                "total tensor bytes must be positive".into(),
            ));
        }

        let mut block_weight_bytes = vec![
            0u64;
            usize::try_from(block_count)
                .map_err(|_| GgufError::Overflow("block count"))?
        ];
        let mut input_weight_bytes = 0u64;
        let mut block_weight_total = 0u64;
        for tensor in &self.tensors {
            if let Some(rest) = tensor.name.strip_prefix("blk.") {
                let (index, _) = rest.split_once('.').ok_or_else(|| {
                    GgufError::InvalidMetadata(format!(
                        "tensor {:?} has a malformed block name",
                        tensor.name
                    ))
                })?;
                let index = index.parse::<usize>().map_err(|_| {
                    GgufError::InvalidMetadata(format!(
                        "tensor {:?} has a non-numeric block index",
                        tensor.name
                    ))
                })?;
                let slot = block_weight_bytes.get_mut(index).ok_or_else(|| {
                    GgufError::InvalidMetadata(format!(
                        "tensor {:?} references block {index} outside 0..{block_count}",
                        tensor.name
                    ))
                })?;
                *slot = slot
                    .checked_add(tensor.byte_len)
                    .ok_or(GgufError::Overflow("block tensor bytes"))?;
                block_weight_total = block_weight_total
                    .checked_add(tensor.byte_len)
                    .ok_or(GgufError::Overflow("block tensor total"))?;
            } else if tensor.name.starts_with("token_embd.") {
                input_weight_bytes = input_weight_bytes
                    .checked_add(tensor.byte_len)
                    .ok_or(GgufError::Overflow("input tensor bytes"))?;
            }
        }
        let output_weight_bytes = weight_bytes
            .checked_sub(input_weight_bytes)
            .and_then(|v| v.checked_sub(block_weight_total))
            .ok_or(GgufError::Overflow("output tensor bytes"))?;

        let mut f32_tensors = 0;
        let mut f16_tensors = 0;
        let mut quantized_tensors = 0;
        let mut other_tensors = 0;
        for tensor in &self.tensors {
            match tensor.ggml_type {
                0 => f32_tensors += 1,
                1 => f16_tensors += 1,
                2 | 3 | 6..=23 | 34 | 35 | 39..=42 => quantized_tensors += 1,
                _ => other_tensors += 1,
            }
        }
        let dominant = match (f32_tensors, f16_tensors, quantized_tensors, other_tensors) {
            (_, _, 0, 0) if f32_tensors > 0 && f16_tensors == 0 => WeightPrecision::F32,
            (_, _, 0, 0) if f16_tensors > 0 && f32_tensors == 0 => WeightPrecision::F16,
            (_, _, 0, 0) if f16_tensors > 0 && f32_tensors > 0 => WeightPrecision::Mixed,
            (0, 0, 0, _) => WeightPrecision::Other,
            (_, _, q, _) if q > 0 && f16_tensors + f32_tensors == 0 => WeightPrecision::Quantized,
            (_, _, q, _) if q > 0 => WeightPrecision::Mixed,
            _ => WeightPrecision::Other,
        };

        Ok(ModelSummary {
            name: self
                .get("general.name")
                .and_then(Value::as_str)
                .map(str::to_owned),
            architecture,
            block_count: u32::try_from(block_count)
                .map_err(|_| GgufError::Overflow("block_count conversion"))?,
            embedding_length,
            head_count,
            head_count_kv,
            head_dim: embedding_length / head_count,
            context_length,
            rope_dimension_count,
            file_type,
            tensor_count: self.tensors.len(),
            weight_bytes,
            block_weight_bytes,
            input_weight_bytes,
            output_weight_bytes,
            file_bytes: self.file_bytes,
            precision: PrecisionSummary {
                f32_tensors,
                f16_tensors,
                quantized_tensors,
                other_tensors,
                dominant,
                note: "derived from GGUF tensor types; the backend may repack weights at load time",
            },
        })
    }
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    value
        .checked_add(alignment.checked_sub(1)?)
        .map(|v| v & !(alignment - 1))
}

pub fn ggml_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        43 => "F8_E4M3",
        _ => "UNKNOWN",
    }
}

struct Reader<'a, R: Read> {
    inner: &'a mut R,
    pos: u64,
    limit: u64,
    path: &'a Path,
}

impl<R: Read> Reader<'_, R> {
    fn bytes(&mut self, count: u64) -> Result<Vec<u8>, GgufError> {
        let remaining = self.limit.saturating_sub(self.pos);
        if count > remaining {
            return Err(GgufError::OutOfBounds {
                offset: self.pos,
                limit: self.limit,
            });
        }
        let count = usize::try_from(count).map_err(|_| GgufError::LengthOverflow(count))?;
        let mut buffer = vec![0u8; count];
        self.inner
            .read_exact(&mut buffer)
            .map_err(|source| GgufError::Io {
                path: self.path.to_path_buf(),
                source,
            })?;
        self.pos = self
            .pos
            .checked_add(count as u64)
            .ok_or(GgufError::Overflow("reader position"))?;
        Ok(buffer)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.bytes(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn i16(&mut self) -> Result<i16, GgufError> {
        Ok(self.u16()? as i16)
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        let b = self.bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()?;
        if len > MAX_STRING_LEN {
            return Err(GgufError::StringTooLong(len, MAX_STRING_LEN));
        }
        let bytes = self.bytes(len)?;
        Ok(String::from_utf8(bytes)?)
    }

    fn value(&mut self, depth: u32) -> Result<Value, GgufError> {
        if depth > MAX_METADATA_DEPTH {
            return Err(GgufError::NestingTooDeep(MAX_METADATA_DEPTH));
        }
        let value_type = self.u32()?;
        match value_type {
            0 => Ok(Value::U8(self.u8()?)),
            1 => Ok(Value::I8(self.i8()?)),
            2 => Ok(Value::U16(self.u16()?)),
            3 => Ok(Value::I16(self.i16()?)),
            4 => Ok(Value::U32(self.u32()?)),
            5 => Ok(Value::I32(self.i32()?)),
            6 => Ok(Value::F32(self.f32()?)),
            7 => Ok(Value::Bool(self.u8()? != 0)),
            8 => Ok(Value::String(self.string()?)),
            9 => {
                let item_type = self.u32()?;
                let count = self.u64()?;
                if count > MAX_ARRAY_ITEMS {
                    return Err(GgufError::ArrayTooLong(count, MAX_ARRAY_ITEMS));
                }
                // Do not trust the declared item count for a large upfront
                // allocation; grow only as values are actually read.
                let initial = usize::try_from(count.min(4096))
                    .map_err(|_| GgufError::LengthOverflow(count))?;
                let mut items = Vec::with_capacity(initial);
                for _ in 0..count {
                    items.push(self.typed_value(item_type, depth + 1)?);
                }
                Ok(Value::Array(items))
            }
            10 => Ok(Value::U64(self.u64()?)),
            11 => Ok(Value::I64(self.i64()?)),
            12 => Ok(Value::F64(self.f64()?)),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }

    fn typed_value(&mut self, value_type: u32, depth: u32) -> Result<Value, GgufError> {
        if depth > MAX_METADATA_DEPTH {
            return Err(GgufError::NestingTooDeep(MAX_METADATA_DEPTH));
        }
        match value_type {
            0 => Ok(Value::U8(self.u8()?)),
            1 => Ok(Value::I8(self.i8()?)),
            2 => Ok(Value::U16(self.u16()?)),
            3 => Ok(Value::I16(self.i16()?)),
            4 => Ok(Value::U32(self.u32()?)),
            5 => Ok(Value::I32(self.i32()?)),
            6 => Ok(Value::F32(self.f32()?)),
            7 => Ok(Value::Bool(self.u8()? != 0)),
            8 => Ok(Value::String(self.string()?)),
            9 => {
                let item_type = self.u32()?;
                let count = self.u64()?;
                if count > MAX_ARRAY_ITEMS {
                    return Err(GgufError::ArrayTooLong(count, MAX_ARRAY_ITEMS));
                }
                // Do not trust the declared item count for a large upfront
                // allocation; grow only as values are actually read.
                let initial = usize::try_from(count.min(4096))
                    .map_err(|_| GgufError::LengthOverflow(count))?;
                let mut items = Vec::with_capacity(initial);
                for _ in 0..count {
                    items.push(self.typed_value(item_type, depth + 1)?);
                }
                Ok(Value::Array(items))
            }
            10 => Ok(Value::U64(self.u64()?)),
            11 => Ok(Value::I64(self.i64()?)),
            12 => Ok(Value::F64(self.f64()?)),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Builder {
        bytes: Vec<u8>,
    }

    impl Builder {
        fn new() -> Self {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor count
            bytes.extend_from_slice(&0u64.to_le_bytes()); // kv count
            Self { bytes }
        }

        fn u32(mut self, value: u32) -> Self {
            self.bytes.extend_from_slice(&value.to_le_bytes());
            self
        }

        fn u64(mut self, value: u64) -> Self {
            self.bytes.extend_from_slice(&value.to_le_bytes());
            self
        }

        fn string(mut self, value: &str) -> Self {
            self.bytes
                .extend_from_slice(&(value.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(value.as_bytes());
            self
        }

        fn build(self) -> Vec<u8> {
            self.bytes
        }
    }

    fn minimal_model() -> Vec<u8> {
        let mut builder = Builder::new();
        // Patch counts: 1 tensor, 8 metadata entries.
        let mut bytes = builder.bytes.clone();
        bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
        bytes[16..24].copy_from_slice(&8u64.to_le_bytes());
        builder.bytes = bytes;

        let entries: [(&str, u32); 8] = [
            ("general.architecture", 8),
            ("general.name", 8),
            ("llama.block_count", 4),
            ("llama.embedding_length", 4),
            ("llama.attention.head_count", 4),
            ("llama.attention.head_count_kv", 4),
            ("llama.context_length", 4),
            ("llama.rope.dimension_count", 4),
        ];
        for (key, kind) in entries {
            builder = builder.string(key).u32(kind);
            builder = match key {
                "general.architecture" | "general.name" => {
                    builder.string(if key == "general.name" {
                        "test model"
                    } else {
                        "llama"
                    })
                }
                "llama.block_count" => builder.u32(2),
                "llama.embedding_length" => builder.u32(8),
                "llama.attention.head_count" => builder.u32(2),
                "llama.attention.head_count_kv" => builder.u32(1),
                "llama.context_length" => builder.u32(32),
                "llama.rope.dimension_count" => builder.u32(4),
                _ => unreachable!(),
            };
        }
        // One F16 tensor descriptor at offset 0, extents 8 x 2.
        builder = builder
            .string("token_embd.weight")
            .u32(2)
            .u64(8)
            .u64(2)
            .u32(1)
            .u64(0);
        let mut bytes = builder.build();
        let padded = align_up(bytes.len() as u64, 32).unwrap();
        bytes.resize(padded as usize, 0);
        bytes.resize(padded as usize + 32, 0); // 8*2 bytes plus alignment padding
        bytes
    }

    #[test]
    fn parses_valid_model_and_reports_precision() {
        let bytes = minimal_model();
        let path = Path::new("fixture.gguf");
        let model = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, path).unwrap();
        assert_eq!(model.version, 3);
        assert_eq!(model.tensors.len(), 1);
        assert_eq!(model.tensors[0].byte_len, 32);
        let summary = model.summary().unwrap();
        assert_eq!(summary.architecture, "llama");
        assert_eq!(summary.block_count, 2);
        assert_eq!(summary.head_dim, 4);
        assert_eq!(summary.weight_bytes, 32);
        assert!(matches!(summary.precision.dominant, WeightPrecision::F16));
        assert_eq!(summary.kv_bytes_per_layer(8).unwrap(), 2 * 8 * 4 * 2);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = minimal_model();
        bytes[0..4].copy_from_slice(&0xdeadbeefu32.to_le_bytes());
        let error = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, Path::new("x"))
            .unwrap_err();
        assert!(matches!(error, GgufError::BadMagic(_, GGUF_MAGIC)));
    }

    #[test]
    fn rejects_truncated_metadata_instead_of_allocating() {
        let mut bytes = minimal_model();
        bytes.truncate(40);
        let error = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, Path::new("x"))
            .unwrap_err();
        assert!(matches!(error, GgufError::OutOfBounds { .. }));
    }

    #[test]
    fn rejects_duplicate_metadata_keys() {
        let mut builder = Builder::new();
        builder.bytes[16..24].copy_from_slice(&2u64.to_le_bytes());
        let builder = builder
            .string("general.architecture")
            .u32(8)
            .string("llama")
            .string("general.architecture")
            .u32(8)
            .string("llama");
        let bytes = builder.build();
        let error = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, Path::new("x"))
            .unwrap_err();
        assert!(matches!(
            error,
            GgufError::DuplicateMetadataKey(ref key) if key == "general.architecture"
        ));
    }

    #[test]
    fn rejects_duplicate_tensor_names() {
        let mut builder = Builder::new();
        builder.bytes[8..16].copy_from_slice(&2u64.to_le_bytes());
        for offset in [0u64, 32] {
            builder = builder
                .string("token_embd.weight")
                .u32(1)
                .u64(1)
                .u32(1)
                .u64(offset);
        }
        let mut bytes = builder.build();
        let padded = align_up(bytes.len() as u64, 32).unwrap();
        bytes.resize(padded as usize + 64, 0);
        let error = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, Path::new("x"))
            .unwrap_err();
        assert!(matches!(
            error,
            GgufError::DuplicateTensorName(ref name) if name == "token_embd.weight"
        ));
    }

    #[test]
    fn rejects_non_integer_alignment() {
        let mut builder = Builder::new();
        builder.bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        let bytes = builder
            .string("general.alignment")
            .u32(8)
            .string("32")
            .build();
        let error = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, Path::new("x"))
            .unwrap_err();
        assert!(matches!(
            error,
            GgufError::WrongType { ref key } if key == "general.alignment"
        ));
    }

    #[test]
    fn rejects_unaligned_tensor_offset() {
        let mut builder = Builder::new();
        builder.bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
        let builder = builder
            .string("token_embd.weight")
            .u32(1)
            .u64(1)
            .u32(1)
            .u64(1);
        let mut bytes = builder.build();
        let padded = align_up(bytes.len() as u64, 32).unwrap();
        bytes.resize(padded as usize + 64, 0);
        let error = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, Path::new("x"))
            .unwrap_err();
        assert!(matches!(
            error,
            GgufError::MisalignedTensorOffset { offset: 1, .. }
        ));
    }

    #[test]
    fn rejects_absurd_string_length() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        let error = GgufModel::from_reader(&mut &bytes[..], bytes.len() as u64, Path::new("x"))
            .unwrap_err();
        assert!(matches!(error, GgufError::StringTooLong(u64::MAX, _)));
    }
}
