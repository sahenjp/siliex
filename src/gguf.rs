use crate::quant::dequantize_row;
use crate::types::{
    DType, FfnActivation, ModelArch, ModelConfig, MoeRouting, NormKind, PosEmbKind, Result,
    RopeScalingType, SiliexError, TensorMeta, TensorView,
};
use std::collections::HashMap;
#[cfg(any(unix, windows))]
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::sync::Arc;

const GEMMA3_SWA_PATTERN_KEYS: [&str; 2] = [
    "gemma3.attention.sliding_window_pattern",
    "gemma3.sliding_window_pattern",
];

pub(crate) enum MappedBytes {
    #[cfg(any(unix, windows))]
    Mmap(Mapping),
    Owned(Vec<u8>),
}

impl MappedBytes {
    fn open(path: &str) -> io::Result<Self> {
        #[cfg(any(unix, windows))]
        {
            let file = File::open(path)?;
            let metadata = file.metadata()?;
            let len = usize::try_from(metadata.len())
                .ok()
                .filter(|&len| len <= isize::MAX as usize)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "file exceeds address space")
                })?;
            if metadata.is_file() && len != 0 {
                if let Some(mapping) = mapping::open(&file, len) {
                    return Ok(Self::Mmap(mapping));
                }
            }
        }
        std::fs::read(path).map(Self::Owned)
    }
}

impl Deref for MappedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            #[cfg(any(unix, windows))]
            Self::Mmap(mapping) => unsafe {
                std::slice::from_raw_parts(mapping.ptr.as_ptr(), mapping.len)
            },
            Self::Owned(bytes) => bytes,
        }
    }
}

#[cfg(any(unix, windows))]
pub(crate) struct Mapping {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

// The read-only view is shared like an immutable byte slice. The Arc keeps the
// mapping alive until every tensor view is dropped.
#[cfg(any(unix, windows))]
unsafe impl Send for Mapping {}
#[cfg(any(unix, windows))]
unsafe impl Sync for Mapping {}

#[cfg(unix)]
mod mapping {
    use super::{File, Mapping};
    use std::ffi::{c_int, c_void};
    use std::os::fd::AsRawFd;
    use std::ptr::{null_mut, NonNull};

    const PROT_READ: c_int = if cfg!(any(target_os = "hurd", target_os = "redox")) {
        4
    } else {
        1
    };
    const MAP_PRIVATE: c_int = if cfg!(target_os = "hurd") { 0 } else { 2 };

    #[cfg(all(
        target_pointer_width = "32",
        any(
            target_os = "android",
            target_os = "hurd",
            target_os = "solaris",
            target_os = "illumos",
            all(target_os = "linux", target_env = "uclibc")
        )
    ))]
    type Offset = i32;
    #[cfg(not(all(
        target_pointer_width = "32",
        any(
            target_os = "android",
            target_os = "hurd",
            target_os = "solaris",
            target_os = "illumos",
            all(target_os = "linux", target_env = "uclibc")
        )
    )))]
    type Offset = i64;

    unsafe extern "C" {
        #[cfg_attr(
            all(target_os = "linux", target_env = "gnu", target_pointer_width = "32"),
            link_name = "mmap64"
        )]
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: Offset,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    pub(super) fn open(file: &File, len: usize) -> Option<Mapping> {
        let ptr = unsafe { mmap(null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr.addr() == usize::MAX {
            return None;
        }
        match NonNull::new(ptr.cast()) {
            Some(ptr) => Some(Mapping { ptr, len }),
            None => {
                unsafe { munmap(ptr, len) };
                None
            }
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            unsafe { munmap(self.ptr.as_ptr().cast(), self.len) };
        }
    }
}

#[cfg(windows)]
mod mapping {
    use super::{File, Mapping};
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::ptr::{null, NonNull};

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            attrs: *const c_void,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            len: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(addr: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub(super) fn open(file: &File, len: usize) -> Option<Mapping> {
        let handle = NonNull::new(unsafe {
            CreateFileMappingW(file.as_raw_handle(), null(), PAGE_READONLY, 0, 0, null())
        })?;
        let ptr = unsafe {
            let ptr = MapViewOfFile(handle.as_ptr(), FILE_MAP_READ, 0, 0, len);
            // The view holds its own reference to the mapping object.
            CloseHandle(handle.as_ptr());
            ptr
        };
        NonNull::new(ptr.cast()).map(|ptr| Mapping { ptr, len })
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            unsafe { UnmapViewOfFile(self.ptr.as_ptr().cast()) };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValType {
    fn min_width(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 | Self::String => 8,
            Self::Array => 12,
        }
    }

    fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::Uint8,
            1 => Self::Int8,
            2 => Self::Uint16,
            3 => Self::Int16,
            4 => Self::Uint32,
            5 => Self::Int32,
            6 => Self::Float32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::Uint64,
            11 => Self::Int64,
            12 => Self::Float64,
            _ => return Err(SiliexError(format!("invalid GGUF value type: {v}"))),
        })
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(Vec<u8>),
    StrArray(Vec<Vec<u8>>),
    F32Array(Vec<f32>),
    I64Array(Vec<i64>),
    U64Array(Vec<u64>),
    /// Arrays whose element type is not needed by the runtime retain only their length.
    OpaqueArray(u64),
}

impl GgufValue {
    pub fn as_u64(&self, default: u64) -> u64 {
        match self {
            Self::U64(v) => *v,
            Self::I64(v) => *v as u64,
            _ => default,
        }
    }

    pub fn as_i64(&self, default: i64) -> i64 {
        match self {
            Self::I64(v) => *v,
            Self::U64(v) => *v as i64,
            _ => default,
        }
    }

    pub fn as_f32(&self, default: f32) -> f32 {
        match self {
            Self::F64(v) => *v as f32,
            Self::U64(v) => *v as f32,
            Self::I64(v) => *v as f32,
            _ => default,
        }
    }

    pub fn as_bool(&self, default: bool) -> bool {
        match self {
            Self::Bool(v) => *v,
            _ => default,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self, default: &str) -> String {
        self.as_bytes()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_else(|| default.to_string())
    }

    pub fn as_str_array(&self) -> Option<&[Vec<u8>]> {
        match self {
            Self::StrArray(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<&[f32]> {
        match self {
            Self::F32Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i64_array(&self) -> Option<&[i64]> {
        match self {
            Self::I64Array(v) => Some(v),
            _ => None,
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self
            .pos
            .checked_add(n)
            .is_none_or(|end| end > self.data.len())
        {
            return Err(SiliexError("unexpected EOF in GGUF".into()));
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn bounded_count(&self, count: u64, min_width: usize) -> Result<usize> {
        usize::try_from(count)
            .ok()
            .filter(|&n| n <= (self.data.len() - self.pos) / min_width)
            .ok_or_else(|| SiliexError("GGUF count exceeds remaining bytes".into()))
    }

    fn read_byte_slice(&mut self) -> Result<&'a [u8]> {
        let n = self.read_u64()?;
        self.take(self.bounded_count(n, 1)?)
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>> {
        Ok(self.read_byte_slice()?.to_vec())
    }

    fn read_array_header(&mut self) -> Result<(GgufValType, usize)> {
        let ty = GgufValType::from_u32(self.read_u32()?)?;
        let count = self.read_u64()?;
        Ok((ty, self.bounded_count(count, ty.min_width())?))
    }

    fn skip_elements(&mut self, ty: GgufValType, count: usize) -> Result<()> {
        let mut pending = Vec::new();
        let (mut ty, mut count) = (ty, count);
        loop {
            match ty {
                GgufValType::String => {
                    for _ in 0..count {
                        self.read_byte_slice()?;
                    }
                }
                GgufValType::Array if count != 0 => {
                    if count > 1 {
                        pending.try_reserve(1).map_err(allocation_error)?;
                        pending.push(count - 1);
                    }
                    (ty, count) = self.read_array_header()?;
                    continue;
                }
                _ => {
                    self.take(count * ty.min_width())?;
                }
            }
            let Some(next) = pending.pop() else {
                return Ok(());
            };
            (ty, count) = (GgufValType::Array, next);
        }
    }

    fn read_elements<T>(
        &mut self,
        count: usize,
        mut read: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let mut items = Vec::new();
        items.try_reserve_exact(count).map_err(allocation_error)?;
        for _ in 0..count {
            items.push(read(self)?);
        }
        Ok(items)
    }

    fn read_value(&mut self, key: &str, t: GgufValType) -> Result<GgufValue> {
        Ok(match t {
            GgufValType::Uint8 => GgufValue::U64(self.read_u8()? as u64),
            GgufValType::Int8 => GgufValue::I64(self.read_i8()? as i64),
            GgufValType::Uint16 => GgufValue::U64(self.read_u16()? as u64),
            GgufValType::Int16 => GgufValue::I64(self.read_i16()? as i64),
            GgufValType::Uint32 => GgufValue::U64(self.read_u32()? as u64),
            GgufValType::Int32 => GgufValue::I64(self.read_i32()? as i64),
            GgufValType::Uint64 => GgufValue::U64(self.read_u64()?),
            GgufValType::Int64 => GgufValue::I64(self.read_i64()?),
            GgufValType::Float32 => GgufValue::F64(self.read_f32()? as f64),
            GgufValType::Float64 => GgufValue::F64(self.read_f64()?),
            GgufValType::Bool => GgufValue::Bool(self.read_u8()? != 0),
            GgufValType::String => GgufValue::String(self.read_bytes()?),
            GgufValType::Array => {
                let (et, cnt) = self.read_array_header()?;
                match et {
                    GgufValType::String => {
                        GgufValue::StrArray(self.read_elements(cnt, Self::read_bytes)?)
                    }
                    GgufValType::Float32 => {
                        GgufValue::F32Array(self.read_elements(cnt, Self::read_f32)?)
                    }
                    GgufValType::Int32 => GgufValue::I64Array(
                        self.read_elements(cnt, |c| c.read_i32().map(i64::from))?,
                    ),
                    GgufValType::Int64 => {
                        GgufValue::I64Array(self.read_elements(cnt, Self::read_i64)?)
                    }
                    GgufValType::Bool
                        if GEMMA3_SWA_PATTERN_KEYS.contains(&key)
                            || key.ends_with(".attention.recurrent_layers")
                            || key.ends_with(".attention.sliding_window_pattern") =>
                    {
                        GgufValue::U64Array(
                            self.read_elements(cnt, |c| c.read_u8().map(u64::from))?,
                        )
                    }
                    GgufValType::Uint32 => GgufValue::U64Array(
                        self.read_elements(cnt, |c| c.read_u32().map(u64::from))?,
                    ),
                    GgufValType::Uint64 => {
                        GgufValue::U64Array(self.read_elements(cnt, Self::read_u64)?)
                    }
                    _ => {
                        self.skip_elements(et, cnt)?;
                        GgufValue::OpaqueArray(cnt as u64)
                    }
                }
            }
        })
    }
}

fn allocation_error(e: std::collections::TryReserveError) -> SiliexError {
    SiliexError(format!("cannot allocate GGUF metadata: {e}"))
}

/// GGUF v2/v3 reader with shared, read-only backing for zero-copy tensor views.
pub struct GgufFile {
    path: String,
    data: Arc<MappedBytes>,
    version: u32,
    alignment: u64,
    data_offset: u64,
    kv: HashMap<String, GgufValue>,
    tensors: Vec<TensorMeta>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Keep the model file immutable while this reader or any derived tensor
    /// view is alive. On Unix, truncating a mapped file can fault on access.
    pub fn open(path: impl AsRef<str>) -> Result<Self> {
        let path = path.as_ref().to_string();
        let bytes = MappedBytes::open(&path)
            .map_err(|e| SiliexError(format!("failed to read GGUF file {path}: {e}")))?;
        Self::from_data(path, bytes)
    }

    #[cfg(test)]
    pub(crate) fn from_test_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_data("<synthetic>".into(), MappedBytes::Owned(bytes))
    }

    fn from_data(path: String, bytes: MappedBytes) -> Result<Self> {
        if bytes.len() < 24 {
            return Err(SiliexError(format!("file too small to be GGUF: {path}")));
        }
        let mut f = Self {
            path,
            data: Arc::new(bytes),
            version: 3,
            alignment: 32,
            data_offset: 0,
            kv: HashMap::new(),
            tensors: Vec::new(),
            tensor_index: HashMap::new(),
        };
        f.parse()?;
        Ok(f)
    }

    pub fn path(&self) -> &str {
        &self.path
    }
    pub fn file_size(&self) -> usize {
        self.data.len()
    }
    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn kv(&self) -> &HashMap<String, GgufValue> {
        &self.kv
    }
    pub fn tensors(&self) -> &[TensorMeta] {
        &self.tensors
    }

    pub fn get_kv(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    fn tensor_range(&self, meta: &TensorMeta) -> Result<Range<usize>> {
        let invalid = || SiliexError(format!("invalid tensor size or offset: {}", meta.name));
        let len = meta.checked_n_bytes().ok_or_else(invalid)?;
        let start = self
            .data_offset
            .checked_add(meta.offset)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(invalid)?;
        let end = start
            .checked_add(len)
            .filter(|&n| n <= self.data.len())
            .ok_or_else(|| SiliexError(format!("tensor out of bounds: {}", meta.name)))?;
        Ok(start..end)
    }

    pub fn tensor_data(&self, meta: &TensorMeta) -> Result<&[u8]> {
        Ok(&self.data[self.tensor_range(meta)?])
    }

    pub fn tensor_view(&self, name: &str) -> Result<TensorView> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| SiliexError(format!("missing tensor: {name}")))?;
        let range = self.tensor_range(meta)?;
        Ok(TensorView::from_gguf(
            meta.clone(),
            Arc::clone(&self.data),
            range,
        ))
    }

    pub fn tensor_view_optional(&self, name: &str) -> Option<TensorView> {
        self.tensor_meta(name)?;
        self.tensor_view(name).ok()
    }

    fn has_layer_tensor(&self, leaf: &str) -> bool {
        self.tensors.iter().any(|meta| {
            meta.name
                .strip_prefix("blk.")
                .and_then(|name| name.split_once('.'))
                .is_some_and(|(_, name)| name == leaf)
        })
    }

    fn has_moe_tensors(&self) -> bool {
        self.has_layer_tensor("ffn_gate_inp.weight")
            || self.has_layer_tensor("ffn_gate_exps.weight")
            || self.has_layer_tensor("ffn_gate_up_exps.weight")
            || self.has_layer_tensor("ffn_up_exps.weight")
            || self.has_layer_tensor("ffn_down_exps.weight")
            || self.tensors.iter().any(|meta| {
                meta.name
                    .strip_prefix("blk.")
                    .and_then(|name| name.split_once('.'))
                    .and_then(|(_, name)| name.strip_prefix("ffn_gate."))
                    .and_then(|name| name.strip_suffix(".weight"))
                    .is_some_and(|index| {
                        !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit())
                    })
            })
    }

    fn infer_architecture(&self, arch_str: &str) -> ModelArch {
        let qk_norm = self.has_layer_tensor("attn_q_norm.weight")
            || self.has_layer_tensor("attn_k_norm.weight");
        let moe_hint = [arch_str, "llama"].iter().any(|prefix| {
            self.get_kv(&format!("{prefix}.expert_count"))
                .is_some_and(|v| v.as_u64(0) != 0)
        });
        if self.has_moe_tensors() || moe_hint {
            return if qk_norm {
                ModelArch::Qwen3Moe
            } else {
                ModelArch::Mixtral
            };
        }
        let post_norm = self.has_layer_tensor("post_attention_norm.weight")
            || self.has_layer_tensor("post_ffw_norm.weight");
        if post_norm && qk_norm {
            return ModelArch::Olmo2;
        }
        let layer_norm = self.has_layer_tensor("attn_norm.bias")
            || self.has_layer_tensor("ffn_norm.bias")
            || self.tensor_meta("output_norm.bias").is_some();
        if layer_norm {
            let parallel_hint = [arch_str, "llama"].iter().any(|prefix| {
                self.get_kv(&format!("{prefix}.use_parallel_residual"))
                    .is_some_and(|v| v.as_bool(v.as_u64(0) != 0))
            });
            return if parallel_hint || !self.has_layer_tensor("ffn_norm.weight") {
                ModelArch::Phi2
            } else {
                ModelArch::Starcoder2
            };
        }
        if qk_norm {
            ModelArch::Qwen3
        } else {
            ModelArch::Llama
        }
    }

    pub fn extract_config(&self) -> ModelConfig {
        let mut cfg = ModelConfig::default();
        if let Some(v) = self.get_kv("general.architecture") {
            cfg.arch_str = v.as_str("llama");
        }
        if let Some(v) = self.get_kv("general.name") {
            cfg.model_name = v.as_str("unknown");
        }

        let a = cfg.arch_str.clone();
        let explicit_arch = match a.as_str() {
            "llama" => Some(ModelArch::Llama),
            "gpt2" => Some(ModelArch::Gpt2),
            "qwen" | "qwen2moe" | "qwen2" => Some(ModelArch::Qwen2),
            "qwen3" => Some(ModelArch::Qwen3),
            "qwen3moe" => Some(ModelArch::Qwen3Moe),
            "mistral" => Some(ModelArch::Mistral),
            "mixtral" => Some(ModelArch::Mixtral),
            "gemma" | "gemma2" => Some(ModelArch::Gemma),
            "gemma3" => Some(ModelArch::Gemma3),
            "phi3" | "phimoe" => Some(ModelArch::Phi3),
            "plamo3" | "plamo2" | "plamo" => Some(ModelArch::Plamo3),
            "qwen35" | "qwen35moe" | "qwen3next" => Some(ModelArch::Qwen35),
            "llama4" => Some(ModelArch::Llama4),
            "gemma4" => Some(ModelArch::Gemma4),
            "deepseek2" | "deepseek" => Some(ModelArch::DeepSeek2),
            "gpt-oss" | "openai-moe" => Some(ModelArch::GptOss),
            "command-r" | "cohere2" => Some(ModelArch::CommandR),
            "olmo" | "olmoe" => Some(ModelArch::Olmo),
            "olmo2" => Some(ModelArch::Olmo2),
            "granite" | "granitemoe" | "granitehybrid" | "granitemoehybrid" => {
                Some(ModelArch::Granite)
            }
            "minicpm" | "minicpm3" => Some(ModelArch::Minicpm),
            "phi2" => Some(ModelArch::Phi2),
            "starcoder2" => Some(ModelArch::Starcoder2),
            "falcon" => Some(ModelArch::Falcon),
            "gptneox" | "stablelm" | "gptj" => Some(ModelArch::GptNeoX),
            "bloom" | "mpt" | "baichuan" => Some(ModelArch::Bloom),
            "chatglm" | "glm4" => Some(ModelArch::ChatGlm),
            "nemotron" | "nemotron_h" => Some(ModelArch::Nemotron),
            "mamba" | "mamba2" | "jamba" => Some(ModelArch::Mamba),
            "grok" | "dbrx" | "arctic" | "orion" | "exaone" | "smollm3" | "smollm"
            | "internlm2" | "deci" => Some(ModelArch::Llama),
            _ => None,
        };
        cfg.arch = explicit_arch.unwrap_or_else(|| self.infer_architecture(&a));
        if cfg.arch == ModelArch::Qwen3 && self.has_moe_tensors() {
            cfg.arch = ModelArch::Qwen3Moe;
        }

        let mut metadata_prefixes = vec![a.clone()];
        for prefix in [cfg.arch.name(), "llama"] {
            if !metadata_prefixes.iter().any(|p| p == prefix) {
                metadata_prefixes.push(prefix.to_string());
            }
        }
        let find_kv = |suffix: &str| {
            metadata_prefixes
                .iter()
                .find_map(|prefix| self.get_kv(&format!("{prefix}.{suffix}")))
        };
        let kv_u64 = |suffix: &str, default: u64| -> u64 {
            find_kv(suffix).map_or(default, |v| v.as_u64(default))
        };
        let kv_f32 = |suffix: &str, default: f32| -> f32 {
            find_kv(suffix).map_or(default, |v| v.as_f32(default))
        };

        let kv_array = |suffix: &str| -> Vec<usize> {
            match find_kv(suffix) {
                Some(GgufValue::I64Array(items)) => {
                    items.iter().map(|&n| n.max(0) as usize).collect()
                }
                Some(GgufValue::U64Array(items)) => items.iter().map(|&n| n as usize).collect(),
                _ => Vec::new(),
            }
        };
        let kv_bool = |suffix: &str, default: bool| {
            find_kv(suffix).map_or(default, |v| v.as_bool(v.as_u64(u64::from(default)) != 0))
        };
        cfg.context_length = kv_u64("context_length", 2048) as usize;
        cfg.n_embd = kv_u64("embedding_length", 0) as usize;
        cfg.n_layer = kv_u64("block_count", 0) as usize;
        cfg.n_head = kv_u64("attention.head_count", 0) as usize;
        cfg.n_head_kv = kv_u64("attention.head_count_kv", cfg.n_head as u64) as usize;
        cfg.head_counts = kv_array("attention.head_count");
        cfg.kv_head_counts = kv_array("attention.head_count_kv");
        if let Some(max) = cfg.head_counts.iter().max() {
            cfg.n_head = *max;
        }
        if let Some(max) = cfg.kv_head_counts.iter().max() {
            cfg.n_head_kv = *max;
        }
        cfg.n_ff = kv_u64("feed_forward_length", 0) as usize;
        cfg.head_dim = kv_u64("attention.key_length", 0) as usize;
        if cfg.head_dim == 0 && cfg.n_head > 0 {
            cfg.head_dim = cfg.n_embd / cfg.n_head;
        }

        cfg.rope_dim = kv_u64("rope.dimension_count", cfg.head_dim as u64) as usize;
        cfg.rope_freq_base = kv_f32(
            "rope.freq_base",
            if cfg.arch == ModelArch::Gemma3 {
                1_000_000.0
            } else {
                10_000.0
            },
        );
        cfg.rope_freq_base_local = kv_f32(
            "rope.freq_base_local",
            kv_f32(
                "rope.freq_base_swa",
                if matches!(
                    cfg.arch,
                    ModelArch::Llama4
                        | ModelArch::GptOss
                        | ModelArch::Olmo
                        | ModelArch::Olmo2
                        | ModelArch::CommandR
                ) {
                    cfg.rope_freq_base
                } else {
                    10_000.0
                },
            ),
        );
        cfg.rope_scale = 1.0;
        if let Some(v) = self.get_kv(&format!("{a}.rope.scale_linear")) {
            let s = v.as_f32(1.0);
            if s > 0.0 {
                cfg.rope_scale = 1.0 / s;
            }
        }
        if let Some(v) = self.get_kv(&format!("{a}.rope.scaling.type")) {
            cfg.rope_scaling_type = match v.as_str("none").as_str() {
                "linear" => RopeScalingType::Linear,
                "yarn" => RopeScalingType::Yarn,
                _ => RopeScalingType::None,
            };
        }
        cfg.rope_scaling_factor = kv_f32("rope.scaling.factor", 1.0).max(1e-6);
        cfg.rope_scaling_original_context_length =
            kv_u64("rope.scaling.original_context_length", 0) as usize;
        cfg.rope_scaling_attn_factor = kv_f32("rope.scaling.attn_factor", 1.0);
        if let Some(meta) = self.tensor_meta("rope_freqs.weight").or_else(|| {
            matches!(cfg.arch, ModelArch::Gemma4 | ModelArch::Llama4)
                .then(|| {
                    (0..cfg.n_layer)
                        .find_map(|i| self.tensor_meta(&format!("blk.{i}.rope_freqs.weight")))
                })
                .flatten()
        }) {
            if meta.dtype == DType::F32 && meta.n_elements() >= cfg.rope_dim / 2 {
                let n = cfg.rope_dim / 2;
                let mut freqs = vec![0.0; n];
                if self
                    .tensor_data(meta)
                    .ok()
                    .and_then(|data| dequantize_row(meta.dtype, data, &mut freqs).ok())
                    .is_some()
                {
                    cfg.rope_freqs = freqs;
                }
            }
        }
        cfg.attn_logit_softcapping = kv_f32(
            "attention.logit_softcapping",
            if a == "grok" { 30.0 } else { 0.0 },
        );
        cfg.final_logit_softcapping = kv_f32("final_logit_softcapping", 0.0);
        cfg.norm_eps = kv_f32(
            "attention.layer_norm_rms_epsilon",
            kv_f32("attention.layer_norm_epsilon", 1e-5),
        );
        cfg.sliding_window = kv_u64("attention.sliding_window", 0) as usize;
        if cfg.arch == ModelArch::Gemma3 {
            let pattern = GEMMA3_SWA_PATTERN_KEYS
                .iter()
                .find_map(|key| self.get_kv(key));
            if let Some(pattern) = pattern {
                cfg.sliding_window_pattern = pattern.as_u64(6) as usize;
                cfg.sliding_window_layers = match pattern {
                    GgufValue::I64Array(layers) => layers.iter().map(|&v| v != 0).collect(),
                    GgufValue::U64Array(layers) => layers.iter().map(|&v| v != 0).collect(),
                    _ => Vec::new(),
                };
            }
            // Gemma 3 27B scales by the embedding width per query head.
            let default_scale = if cfg.n_layer == 62 && cfg.n_embd == 5376 && cfg.n_head == 32 {
                1.0 / ((cfg.n_embd / cfg.n_head) as f32).sqrt()
            } else {
                0.0
            };
            cfg.attention_scale =
                kv_f32("attention.scale", kv_f32("attention_scale", default_scale));
        }
        cfg.n_expert = kv_u64("expert_count", 0) as usize;
        cfg.n_expert_used = kv_u64("expert_used_count", 0) as usize;
        cfg.expert_ff_dim = kv_u64("expert_feed_forward_length", 0) as usize;
        cfg.n_expert_shared = kv_u64("expert_shared_count", 0) as usize;
        if cfg.n_expert == 0 {
            if let Some(router) = (0..cfg.n_layer)
                .find_map(|l| self.tensor_meta(&format!("blk.{l}.ffn_gate_inp.weight")))
            {
                if router.dims.len() >= 2 {
                    cfg.n_expert = router.dims[1] as usize;
                }
            }
        }
        if cfg.expert_ff_dim == 0 {
            let expert_layer = kv_u64("leading_dense_block_count", 0);
            if let Some(experts) =
                self.tensor_meta(&format!("blk.{expert_layer}.ffn_gate_up_exps.weight"))
            {
                if experts.dims.len() == 3 {
                    cfg.expert_ff_dim = experts.dims[1] as usize / 2;
                }
            } else if let Some(experts) =
                self.tensor_meta(&format!("blk.{expert_layer}.ffn_up_exps.weight"))
            {
                if experts.dims.len() >= 2 {
                    cfg.expert_ff_dim = experts.dims[1] as usize;
                }
            } else if let Some(expert) = self.tensor_meta("blk.0.ffn_up.0.weight") {
                if expert.dims.len() >= 2 {
                    cfg.expert_ff_dim = expert.dims[1] as usize;
                }
            }
        }
        if cfg.n_expert_used == 0 {
            cfg.n_expert_used = cfg.n_expert.min(1);
        }

        if let Some(tok_embd) = self.tensor_meta("token_embd.weight") {
            if tok_embd.dims.len() >= 2 {
                cfg.vocab_size = tok_embd.dims[1] as usize;
                if cfg.n_embd == 0 {
                    cfg.n_embd = tok_embd.dims[0] as usize;
                }
            }
        }
        if cfg.vocab_size == 0 {
            if let Some(v) = self.get_kv("tokenizer.ggml.tokens") {
                if let Some(arr) = v.as_str_array() {
                    cfg.vocab_size = arr.len();
                }
            }
        }
        use ModelArch::*;
        cfg.ffn_activation = match (cfg.arch, a.as_str()) {
            (Gemma | Gemma3 | Gemma4, _) | (Llama, "grok") => FfnActivation::GeGlu,
            (GptOss, _) => FfnActivation::ClampedSwiGlu,
            (Nemotron, _) => FfnActivation::Relu2,
            (Gpt2 | Phi2 | Starcoder2 | Falcon, _)
            | (Bloom, "bloom" | "mpt")
            | (GptNeoX, "gptneox" | "gptj") => FfnActivation::Gelu,
            _ => FfnActivation::SwiGlu,
        };
        cfg.norm_kind = match (cfg.arch, a.as_str()) {
            (Olmo, "olmo") => NormKind::LayerNormNonParametric,
            (CommandR, _) => NormKind::LayerNormNoBias,
            (Gpt2 | Phi2 | Starcoder2 | Falcon, _)
            | (Phi3, "phimoe")
            | (Llama, "orion")
            | (Nemotron, "nemotron")
            | (Bloom, "bloom" | "mpt")
            | (GptNeoX, "gptneox" | "gptj" | "stablelm") => NormKind::LayerNorm,
            _ => NormKind::RmsNorm,
        };
        cfg.alibi_bias = kv_f32(
            "attention.max_alibi_bias",
            if (matches!(a.as_str(), "bloom" | "mpt") || (a == "baichuan" && cfg.n_layer == 40)) {
                8.0
            } else {
                0.0
            },
        );
        cfg.pos_emb_kind = match cfg.arch {
            Gpt2 => PosEmbKind::Learned,
            Mamba | Nemotron
                if matches!(a.as_str(), "mamba" | "mamba2" | "jamba" | "nemotron_h") =>
            {
                PosEmbKind::None
            }
            _ if cfg.alibi_bias > 0.0 => PosEmbKind::Alibi,
            Plamo3 | Qwen35 | Gemma4 | Phi2 | GptOss | Nemotron | Falcon | GptNeoX
                if a != "gptj" =>
            {
                PosEmbKind::RopeNeoX
            }
            _ if cfg.arch.uses_neox_rope()
                || matches!(
                    a.as_str(),
                    "olmo2" | "olmoe" | "minicpm3" | "dbrx" | "grok" | "orion" | "exaone"
                ) =>
            {
                PosEmbKind::RopeNeoX
            }
            _ => PosEmbKind::RopeNormal,
        };
        cfg.parallel_residual = kv_bool(
            "use_parallel_residual",
            cfg.arch == Phi2
                || matches!(
                    a.as_str(),
                    "command-r" | "cohere2" | "phi2" | "falcon" | "gptneox" | "gptj"
                ),
        );
        cfg.post_norm = cfg.arch == Olmo2
            || self.has_layer_tensor("post_attention_norm.weight")
            || self.has_layer_tensor("post_ffw_norm.weight")
            || matches!(
                a.as_str(),
                "olmo2" | "glm4" | "gemma2" | "gemma3" | "gemma4" | "plamo3" | "plamo2" | "grok"
            );
        let minicpm = a == "minicpm";
        cfg.embedding_scale = kv_f32(
            "embedding_scale",
            match cfg.arch {
                Gemma | Gemma3 | Gemma4 => (cfg.n_embd as f32).sqrt(),
                Minicpm if minicpm => 12.0,
                Llama if a == "grok" => 78.383_675,
                _ => 1.0,
            },
        );
        cfg.residual_scale = kv_f32(
            "residual_scale",
            if minicpm {
                1.4 / (cfg.n_layer.max(1) as f32).sqrt()
            } else {
                1.0
            },
        );
        cfg.logit_scale = kv_f32(
            "logit_scale",
            if minicpm {
                256.0 / cfg.n_embd.max(1) as f32
            } else if a == "grok" {
                0.577_350_26
            } else {
                1.0
            },
        );
        if cfg.arch == Granite && cfg.logit_scale != 0.0 {
            cfg.logit_scale = cfg.logit_scale.recip();
        }
        if cfg.arch != Gemma3 {
            cfg.attention_scale = kv_f32(
                "attention.scale",
                kv_f32(
                    "attention_scale",
                    f32::from(cfg.arch == Gemma4 || a == "grok"),
                ),
            );
        }
        cfg.has_attn_sinks =
            cfg.arch == GptOss || self.tensor_meta("blk.0.attn_sinks.weight").is_some();
        let llama4_swa = cfg.arch == Llama4
            && self
                .get_kv(&format!("{a}.attention.sliding_window"))
                .is_none_or(|v| v.as_u64(8192) > 0);
        if llama4_swa && cfg.sliding_window == 0 {
            cfg.sliding_window = 8192;
        }
        cfg.attn_temp_floor_scale = kv_f32(
            "attention.log_scale_floor",
            if llama4_swa { 8192.0 } else { 0.0 },
        );
        cfg.attn_temp_scale = kv_f32(
            "attention.log_scale_alpha",
            kv_f32(
                "attention.temperature_scale",
                if llama4_swa { 0.1 } else { 0.0 },
            ),
        );
        cfg.attn_temp_offset = kv_f32("attention.temperature_offset", 1.0);
        cfg.nope_interval = kv_u64(
            "rope.nope_layer_interval",
            kv_u64(
                "attention.no_rope_layer_interval",
                if llama4_swa || a == "smollm3" { 4 } else { 0 },
            ),
        ) as usize;
        cfg.qk_l2_norm = cfg.arch == Llama4 && cfg.n_expert != 128;
        cfg.qk_layer_norm = matches!(cfg.arch, CommandR)
            || self.has_layer_tensor("attn_q_norm.bias")
            || self.has_layer_tensor("attn_k_norm.bias")
            || matches!(a.as_str(), "stablelm" | "mpt");
        let full_qk_norm = (0..cfg.n_layer).any(|layer| {
            self.tensor_meta(&format!("blk.{layer}.attn_q_norm.weight"))
                .is_some_and(|meta| {
                    meta.dims.first().copied().unwrap_or(0) as usize == cfg.n_head * cfg.head_dim
                        && cfg.n_head * cfg.head_dim != cfg.head_dim
                })
        });
        cfg.qk_full_norm =
            cfg.arch == Olmo2 || full_qk_norm || matches!(a.as_str(), "olmo2" | "olmoe" | "mpt");
        if a == "stablelm" && self.tensor_meta("blk.0.ffn_norm.weight").is_none() {
            cfg.parallel_residual = true;
        }
        cfg.leading_dense_layers = kv_u64("leading_dense_block_count", 0) as usize;
        cfg.q_lora_rank = kv_u64("attention.q_lora_rank", 0) as usize;
        cfg.kv_lora_rank = kv_u64("attention.kv_lora_rank", 0) as usize;
        if cfg.kv_lora_rank != 0 {
            cfg.head_dim = kv_u64("attention.key_length_mla", cfg.head_dim as u64) as usize;
        }
        cfg.v_head_dim = if cfg.kv_lora_rank != 0 {
            kv_u64(
                "attention.value_length_mla",
                kv_u64("attention.value_length", cfg.head_dim as u64),
            )
        } else {
            kv_u64("attention.value_length", cfg.head_dim as u64)
        } as usize;
        cfg.qk_rope_head_dim = cfg.rope_dim;
        cfg.qk_nope_head_dim = cfg.head_dim.saturating_sub(cfg.qk_rope_head_dim);
        cfg.head_dim_local = kv_u64("attention.key_length_swa", cfg.head_dim as u64) as usize;
        cfg.v_head_dim_local = kv_u64("attention.value_length_swa", cfg.v_head_dim as u64) as usize;
        cfg.shared_kv_layers = kv_u64("attention.shared_kv_layers", 0) as usize;
        cfg.layer_embedding_dim = kv_u64("embedding_length_per_layer_input", 0) as usize;
        cfg.rope_dim_local = kv_u64("rope.dimension_count_swa", cfg.rope_dim as u64) as usize;
        if cfg.specialized_cpu() {
            let default_pattern = match cfg.arch {
                Plamo3 => 8,
                GptOss => 2,
                Llama4 => 4,
                Gemma4 => 6,
                Olmo2 => 4,
                Olmo if a == "olmo2" => 4,
                CommandR if a == "cohere2" => 4,
                _ => 0,
            };
            cfg.sliding_window_pattern =
                kv_u64("attention.sliding_window_pattern", default_pattern) as usize;
            cfg.sliding_window_layers = kv_array("attention.sliding_window_pattern")
                .into_iter()
                .map(|n| n != 0)
                .collect();
        }
        cfg.ssm_conv_kernel = kv_u64("ssm.conv_kernel", 0) as usize;
        cfg.ssm_state_size = kv_u64("ssm.state_size", 0) as usize;
        cfg.ssm_group_count = kv_u64("ssm.group_count", 1) as usize;
        cfg.ssm_time_step_rank = kv_u64("ssm.time_step_rank", 0) as usize;
        cfg.ssm_inner_size = kv_u64("ssm.inner_size", 0) as usize;
        cfg.ssm_dt_b_c_rms = kv_bool("ssm.dt_b_c_rms", false);
        cfg.ssm_norm_eps = kv_f32("ssm.norm_epsilon", cfg.norm_eps);
        cfg.full_attention_interval = kv_u64(
            "full_attention_interval",
            if cfg.arch == Qwen35 { 4 } else { 0 },
        ) as usize;
        if matches!(cfg.arch, Qwen35 | DeepSeek2 | Nemotron) {
            cfg.n_layer = cfg
                .n_layer
                .saturating_sub(kv_u64("nextn_predict_layers", 0) as usize);
        }
        let recurrent = kv_array("attention.recurrent_layers");
        cfg.recurrent_layers = (0..cfg.n_layer)
            .map(|layer| {
                recurrent.get(layer).map_or_else(
                    || {
                        (cfg.full_attention_interval != 0
                            && !(layer + 1).is_multiple_of(cfg.full_attention_interval))
                            || matches!(a.as_str(), "mamba" | "mamba2")
                            || self
                                .tensor_meta(&format!("blk.{layer}.ssm_in.weight"))
                                .is_some()
                    },
                    |&flag| flag != 0,
                )
            })
            .collect();
        cfg.rope_sections = kv_array("rope.dimension_sections");
        cfg.moe_routing = if kv_u64(
            "expert_gating_func",
            if cfg.arch == Llama4
                || (cfg.arch == DeepSeek2
                    && a != "deepseek"
                    && self
                        .tensor_meta(&format!(
                            "blk.{}.exp_probs_b.bias",
                            cfg.leading_dense_layers
                        ))
                        .is_some())
            {
                2
            } else {
                1
            },
        ) == 2
        {
            MoeRouting::Sigmoid
        } else {
            MoeRouting::Softmax
        };
        cfg.norm_top_k_prob = kv_bool(
            "expert_weights_norm",
            matches!(cfg.arch, Qwen3Moe | Mixtral | Granite)
                || matches!(
                    a.as_str(),
                    "qwen3moe"
                        | "qwen35moe"
                        | "qwen3next"
                        | "granitemoe"
                        | "gemma4"
                        | "grok"
                        | "dbrx"
                        | "arctic"
                        | "openai-moe"
                        | "gpt-oss"
                )
                || (cfg.arch != Llama4 && cfg.moe_routing == MoeRouting::Sigmoid),
        );
        cfg.expert_weights_scale = kv_f32("expert_weights_scale", 1.0);
        cfg.expert_group_count = kv_u64("expert_group_count", 1) as usize;
        cfg.expert_group_used_count =
            kv_u64("expert_group_used_count", cfg.expert_group_count as u64) as usize;
        cfg.attn_output_scale = kv_f32(
            "attention.output_scale",
            if a == "grok" { 0.088_388_346 } else { 1.0 },
        );
        cfg.router_logit_softcapping = kv_f32(
            "router_logit_softcapping",
            if a == "grok" { 30.0 } else { 0.0 },
        );
        cfg.qkv_clamp = kv_f32("attention.clamp_kqv", 0.0);
        cfg.rope_yarn_beta_fast = kv_f32(
            "rope.scaling.yarn_beta_fast",
            if a == "grok" { 8.0 } else { 32.0 },
        );
        cfg.rope_yarn_beta_slow = kv_f32("rope.scaling.yarn_beta_slow", 1.0);
        cfg.rope_yarn_ext_factor = kv_f32("rope.scaling.yarn_ext_factor", 1.0);
        cfg.rope_yarn_truncate = kv_bool("rope.scaling.yarn_truncate", true);
        if cfg.rope_scaling_type == RopeScalingType::Yarn && cfg.specialized_cpu() {
            cfg.rope_scaling_attn_factor *= kv_f32(
                "rope.scaling.yarn_attn_factor",
                1.0 + 0.1 * cfg.rope_scaling_factor.ln(),
            );
        }
        cfg.tie_embeddings = self.tensor_meta("output.weight").is_none();
        if cfg.n_ff == 0 {
            if let Some(up) = self.tensor_meta("blk.0.ffn_up.weight") {
                if up.dims.len() >= 2 {
                    cfg.n_ff = up.dims[1] as usize;
                }
            }
        }
        cfg
    }

    fn parse(&mut self) -> Result<()> {
        let mut c = Cursor::new(&self.data);
        if c.take(4)? != b"GGUF" {
            return Err(SiliexError("invalid GGUF magic".into()));
        }
        self.version = c.read_u32()?;
        if !(2..=3).contains(&self.version) {
            return Err(SiliexError(format!(
                "unsupported GGUF version: {}",
                self.version
            )));
        }
        let n_tensors = c.read_u64()?;
        let n_kv = c.read_u64()?;

        for _ in 0..n_kv {
            let key_bytes = c.read_bytes()?;
            let key = String::from_utf8_lossy(&key_bytes).into_owned();
            let vtype = GgufValType::from_u32(c.read_u32()?)?;
            let value = c.read_value(&key, vtype)?;
            self.kv.insert(key, value);
        }

        if let Some(al) = self.get_kv("general.alignment") {
            let a = al.as_u64(32);
            if a > 0 {
                self.alignment = a;
            }
        }

        let n_tensors = c.bounded_count(n_tensors, 24)?;
        self.tensors
            .try_reserve_exact(n_tensors)
            .map_err(allocation_error)?;
        for _ in 0..n_tensors {
            let name = String::from_utf8_lossy(c.read_byte_slice()?).into_owned();
            let ndims = c.read_u32()?;
            let ndims = c.bounded_count(u64::from(ndims), 8)?;
            let dims = c.read_elements(ndims, Cursor::read_u64)?;
            let dtype = DType::from_u32(c.read_u32()?);
            let offset = c.read_u64()?;
            let meta = TensorMeta {
                name: name.clone(),
                dims,
                dtype,
                offset,
            };
            self.tensor_index.insert(name, self.tensors.len());
            self.tensors.push(meta);
        }

        let rem = c.pos as u64 % self.alignment;
        let padding = if rem == 0 { 0 } else { self.alignment - rem };
        self.data_offset = (c.pos as u64)
            .checked_add(padding)
            .filter(|&n| n <= self.data.len() as u64)
            .ok_or_else(|| SiliexError("GGUF data section out of bounds".into()))?;
        for meta in &self.tensors {
            self.tensor_range(meta)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor_header(offset: u64, cols: u64, rows: u64) -> Vec<u8> {
        let mut bytes = b"GGUF\x03\0\0\0".to_vec();
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.push(b'w');
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&cols.to_le_bytes());
        bytes.extend_from_slice(&rows.to_le_bytes());
        bytes.extend_from_slice(&(DType::F32 as u32).to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes
    }

    fn path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("siliex-gguf-{}-{name}", std::process::id()))
    }

    #[test]
    #[cfg(any(unix, windows))]
    fn mapped_tensor_keeps_view_alive_and_releases_it() {
        use std::io::{Seek, SeekFrom, Write};

        let path = path("mapped");
        // A sparse file tests offsets above 4 GiB without allocating RAM for
        // the skipped portion or storing it on disk on sparse-aware filesystems.
        // Windows files need explicit sparse setup, so use a small offset there.
        let offset = if cfg!(all(unix, target_pointer_width = "64")) {
            1u64 << 32
        } else {
            32
        };
        let header = tensor_header(offset, 1, 1);
        let expected = 1.5f32.to_le_bytes();
        let mut file = File::create(&path).unwrap();
        file.write_all(&header).unwrap();
        file.seek(SeekFrom::Start(header.len() as u64 + offset))
            .unwrap();
        file.write_all(&expected).unwrap();
        drop(file);

        let gguf = GgufFile::open(path.to_str().unwrap()).unwrap();
        assert!(matches!(*gguf.data, MappedBytes::Mmap(_)));
        let backing = Arc::downgrade(&gguf.data);
        let view = gguf.tensor_view("w").unwrap();
        let data = gguf.tensor_data(gguf.tensor_meta("w").unwrap()).unwrap();
        assert_eq!(data.as_ptr(), view.data().as_ptr());
        drop(gguf);
        assert_eq!(view.data(), expected);
        assert!(backing.upgrade().is_some());
        drop(view);
        assert!(backing.upgrade().is_none());

        #[cfg(target_os = "linux")]
        assert!(!std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .contains(path.to_str().unwrap()));

        std::fs::remove_file(path).unwrap();
    }

    struct MetaBuilder {
        bytes: Vec<u8>,
        entries: u64,
    }

    impl MetaBuilder {
        fn new(arch: &str) -> Self {
            let mut out = Self {
                bytes: Vec::new(),
                entries: 0,
            };
            out.string("general.architecture", arch);
            for (key, value) in [
                ("context_length", 32),
                ("embedding_length", 1),
                ("block_count", 1),
                ("attention.head_count", 1),
                ("feed_forward_length", 1),
            ] {
                out.u32(&format!("{arch}.{key}"), value);
            }
            out
        }

        fn string(&mut self, key: &str, value: &str) {
            string_bytes(&mut self.bytes, key);
            self.bytes
                .extend_from_slice(&(GgufValType::String as u32).to_le_bytes());
            string_bytes(&mut self.bytes, value);
            self.entries += 1;
        }

        fn u32(&mut self, key: &str, value: u32) {
            string_bytes(&mut self.bytes, key);
            self.bytes
                .extend_from_slice(&(GgufValType::Uint32 as u32).to_le_bytes());
            self.bytes.extend_from_slice(&value.to_le_bytes());
            self.entries += 1;
        }

        fn f32(&mut self, key: &str, value: f32) {
            string_bytes(&mut self.bytes, key);
            self.bytes
                .extend_from_slice(&(GgufValType::Float32 as u32).to_le_bytes());
            self.bytes.extend_from_slice(&value.to_le_bytes());
            self.entries += 1;
        }

        fn build(self, tensors: Vec<(String, Vec<u64>, Vec<f32>)>) -> GgufFile {
            test_gguf(self.bytes, self.entries, tensors)
        }
    }

    fn string_bytes(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn test_gguf(
        metadata: Vec<u8>,
        entries: u64,
        tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
    ) -> GgufFile {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&entries.to_le_bytes());
        bytes.extend(metadata);
        let mut data = Vec::new();
        for (name, dims, values) in tensors {
            assert_eq!(values.len() as u64, dims.iter().product::<u64>());
            string_bytes(&mut bytes, &name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&(DType::F32 as u32).to_le_bytes());
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            data.extend(values.into_iter().flat_map(f32::to_le_bytes));
            data.resize(data.len().next_multiple_of(32), 0);
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(data);
        GgufFile::from_test_bytes(bytes).unwrap()
    }

    #[test]
    fn granite_scaling_keys_use_llama_defaults_and_attention_alias() {
        let mut scaled = MetaBuilder::new("granite");
        scaled.f32("granite.embedding_scale", 3.0);
        scaled.f32("granite.residual_scale", 0.25);
        scaled.f32("granite.attention_scale", 0.75);
        scaled.f32("granite.logit_scale", 2.0);
        let cfg = scaled.build(Vec::new()).extract_config();
        assert_eq!(cfg.arch, ModelArch::Granite);
        assert_eq!(cfg.embedding_scale, 3.0);
        assert_eq!(cfg.residual_scale, 0.25);
        assert_eq!(cfg.attention_scale, 0.75);
        assert_eq!(cfg.logit_scale, 0.5);

        let cfg = MetaBuilder::new("granite")
            .build(Vec::new())
            .extract_config();
        assert_eq!(cfg.embedding_scale, 1.0);
        assert_eq!(cfg.residual_scale, 1.0);
        assert_eq!(cfg.attention_scale, 0.0);
        assert_eq!(cfg.logit_scale, 1.0);
    }

    #[test]
    fn explicit_new_architecture_strings_are_not_aliased() {
        for (arch, expected) in [
            ("olmo2", ModelArch::Olmo2),
            ("starcoder2", ModelArch::Starcoder2),
            ("qwen3moe", ModelArch::Qwen3Moe),
            ("mixtral", ModelArch::Mixtral),
        ] {
            assert_eq!(
                MetaBuilder::new(arch)
                    .build(Vec::new())
                    .extract_config()
                    .arch,
                expected,
            );
        }
    }

    #[test]
    fn unknown_architecture_uses_tensor_structure_for_qwen_moe() {
        let tensors = vec![
            ("token_embd.weight".into(), vec![1, 1], vec![1.0]),
            ("blk.0.attn_qkv.weight".into(), vec![1, 3], vec![1.0; 3]),
            ("blk.0.attn_q_norm.weight".into(), vec![1], vec![1.0]),
            ("blk.0.ffn_gate_inp.weight".into(), vec![1, 2], vec![0.0; 2]),
            (
                "blk.0.ffn_gate_exps.weight".into(),
                vec![1, 1, 2],
                vec![1.0; 2],
            ),
            (
                "blk.0.ffn_up_exps.weight".into(),
                vec![1, 1, 2],
                vec![1.0; 2],
            ),
            (
                "blk.0.ffn_down_exps.weight".into(),
                vec![1, 1, 2],
                vec![1.0; 2],
            ),
        ];
        let cfg = MetaBuilder::new("custom-qwen-moe")
            .build(tensors)
            .extract_config();
        assert_eq!(cfg.arch, ModelArch::Qwen3Moe);
        assert_eq!(cfg.arch_str, "custom-qwen-moe");
        assert_eq!(cfg.n_expert, 2);
        assert_eq!(cfg.expert_ff_dim, 1);
        assert!(cfg.tie_embeddings);
    }

    #[test]
    fn unknown_architecture_uses_biases_and_missing_output_for_structure() {
        let tensors = vec![
            ("token_embd.weight".into(), vec![1, 1], vec![1.0]),
            ("blk.0.attn_qkv.weight".into(), vec![1, 3], vec![1.0; 3]),
            ("blk.0.attn_norm.bias".into(), vec![1], vec![0.0]),
            ("blk.0.ffn_norm.weight".into(), vec![1], vec![1.0]),
            ("blk.0.ffn_norm.bias".into(), vec![1], vec![0.0]),
        ];
        let cfg = MetaBuilder::new("custom-layer-norm")
            .build(tensors)
            .extract_config();
        assert_eq!(cfg.arch, ModelArch::Starcoder2);
        assert_eq!(cfg.norm_kind, NormKind::LayerNorm);
        assert_eq!(cfg.ffn_activation, FfnActivation::Gelu);
        assert!(cfg.tie_embeddings);
    }

    #[test]
    fn malformed_lengths_return_errors() {
        let path = path("malformed");
        std::fs::write(&path, []).unwrap();
        assert!(
            matches!(MappedBytes::open(path.to_str().unwrap()), Ok(MappedBytes::Owned(bytes)) if bytes.is_empty())
        );
        assert!(GgufFile::open(path.to_str().unwrap()).is_err());

        let mut array = b"GGUF\x03\0\0\0".to_vec();
        array.extend_from_slice(&0u64.to_le_bytes()); // Tensors
        array.extend_from_slice(&1u64.to_le_bytes()); // Metadata entries
        array.extend_from_slice(&1u64.to_le_bytes()); // Key length
        array.push(b'a');
        array.extend_from_slice(&(GgufValType::Array as u32).to_le_bytes());
        array.extend_from_slice(&(GgufValType::String as u32).to_le_bytes());
        array.extend_from_slice(&u64::MAX.to_le_bytes());

        let mut tensor_count = tensor_header(0, 1, 1);
        tensor_count[8..16].copy_from_slice(&u64::MAX.to_le_bytes());

        let mut rank = tensor_header(0, 1, 1);
        rank[33..37].copy_from_slice(&u32::MAX.to_le_bytes());

        for bytes in [
            array,
            tensor_count,
            rank,
            tensor_header(u64::MAX, 1, 1),
            tensor_header(0, u64::MAX, 2),
            tensor_header(0, 1, 1), // Missing tensor payload
        ] {
            std::fs::write(&path, bytes).unwrap();
            assert!(GgufFile::open(path.to_str().unwrap()).is_err());
        }
        std::fs::remove_file(path).unwrap();
    }
}
