use crate::gguf::MappedBytes;
use std::fmt;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct SiliexError(pub String);

impl fmt::Display for SiliexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SiliexError {}

impl From<std::io::Error> for SiliexError {
    fn from(e: std::io::Error) -> Self {
        Self(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, SiliexError>;

pub fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(SiliexError(msg.into()))
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    Unknown = 0xFFFF_FFFF,
}

impl DType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            _ => Self::Unknown,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1_M => "IQ1_M",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::MXFP4 => "MXFP4",
            Self::Unknown => "UNKNOWN",
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64
            | Self::Unknown => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4_NL
            | Self::MXFP4 => 32,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q8_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ1_S
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS
            | Self::IQ1_M
            | Self::TQ1_0
            | Self::TQ2_0 => 256,
        }
    }

    pub fn type_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ4_NL => 18,
            Self::IQ3_S => 110,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::F64 => 8,
            Self::IQ1_M => 56,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
            Self::MXFP4 => 17,
            Self::Unknown => 0,
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        (cols / self.block_size()) * self.type_bytes()
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: DType,
    pub offset: u64,
}

impl TensorMeta {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    pub fn n_bytes(&self) -> usize {
        if self.dims.is_empty() {
            return 0;
        }
        let cols = self.dims[0] as usize;
        let rows: usize = self.dims[1..].iter().map(|&d| d as usize).product();
        rows * self.dtype.row_bytes(cols)
    }

    pub(crate) fn checked_n_bytes(&self) -> Option<usize> {
        let Some((&cols, dims)) = self.dims.split_first() else {
            return Some(0);
        };
        let cols = usize::try_from(cols).ok()?;
        let rows = dims.iter().try_fold(1usize, |rows, &n| {
            rows.checked_mul(usize::try_from(n).ok()?)
        })?;
        rows.checked_mul(cols)?;
        let row_bytes = (cols / self.dtype.block_size()).checked_mul(self.dtype.type_bytes())?;
        rows.checked_mul(row_bytes)
    }
}

/// Reference-counted byte view of one tensor inside a GGUF file.  The backing
/// bytes are shared with `GgufFile`, so cloning a view is cheap and does not
/// duplicate model weights.
#[derive(Clone)]
pub struct TensorView {
    pub meta: TensorMeta,
    backing: TensorBacking,
    data_start: usize,
    data_len: usize,
}

#[derive(Clone)]
enum TensorBacking {
    Gguf(Arc<MappedBytes>),
    Owned(Arc<Vec<u8>>),
}

impl TensorView {
    pub fn new(
        meta: TensorMeta,
        backing: Arc<Vec<u8>>,
        data_start: usize,
        data_len: usize,
    ) -> Self {
        Self {
            meta,
            backing: TensorBacking::Owned(backing),
            data_start,
            data_len,
        }
    }

    pub(crate) fn from_gguf(
        meta: TensorMeta,
        backing: Arc<MappedBytes>,
        range: std::ops::Range<usize>,
    ) -> Self {
        Self {
            meta,
            backing: TensorBacking::Gguf(backing),
            data_start: range.start,
            data_len: range.len(),
        }
    }

    pub fn data(&self) -> &[u8] {
        let bytes: &[u8] = match &self.backing {
            TensorBacking::Gguf(backing) => backing,
            TensorBacking::Owned(backing) => backing,
        };
        &bytes[self.data_start..self.data_start + self.data_len]
    }

    pub fn dtype(&self) -> DType {
        self.meta.dtype
    }

    pub fn cols(&self) -> usize {
        self.meta.dims.first().copied().unwrap_or(0) as usize
    }

    pub fn rows(&self) -> usize {
        if self.meta.dims.len() < 2 {
            return 1;
        }
        self.meta.dims[1..].iter().map(|&d| d as usize).product()
    }

    /// View one expert matrix inside a stacked GGUF expert tensor. GGUF stores
    /// stacked experts as `[cols, rows, experts]` with complete row-major
    /// matrices contiguous in the final dimension.
    pub fn expert_slice(&self, expert: usize, rows_per_expert: usize) -> Result<Self> {
        if self.meta.dims.len() != 3 || rows_per_expert == 0 {
            return err(format!(
                "tensor {} is not a stacked expert matrix",
                self.meta.name
            ));
        }
        let experts = self.meta.dims[2] as usize;
        if expert >= experts || self.meta.dims[1] as usize != rows_per_expert {
            return err(format!(
                "expert index {expert} out of bounds for tensor {}",
                self.meta.name
            ));
        }
        let cols = self.cols();
        let bytes = rows_per_expert
            .checked_mul(self.dtype().row_bytes(cols))
            .ok_or_else(|| SiliexError(format!("expert tensor overflow: {}", self.meta.name)))?;
        let start = expert
            .checked_mul(bytes)
            .and_then(|off| self.data_start.checked_add(off))
            .ok_or_else(|| {
                SiliexError(format!("expert tensor offset overflow: {}", self.meta.name))
            })?;
        if start
            .checked_add(self.data_len - self.data_start.min(self.data_len))
            .is_none()
            || expert * bytes + bytes > self.data_len
        {
            return err(format!("expert tensor out of bounds: {}", self.meta.name));
        }
        let mut meta = self.meta.clone();
        meta.name = format!("{}.expert{expert}", self.meta.name);
        meta.dims.truncate(2);
        Ok(Self {
            meta,
            backing: self.backing.clone(),
            data_start: start,
            data_len: bytes,
        })
    }

    pub fn n_bytes(&self) -> usize {
        self.data_len
    }
    pub fn row_bytes(&self) -> usize {
        self.meta.dtype.row_bytes(self.cols())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen3,
    Mistral,
    Gemma,
    Gemma3,
    Phi3,
    Gpt2,
    Plamo3,
    Qwen35,
    Llama4,
    Gemma4,
    DeepSeek2,
    GptOss,
    CommandR,
    Olmo,
    Olmo2,
    Granite,
    Minicpm,
    Phi2,
    Starcoder2,
    Qwen3Moe,
    Mixtral,
    Falcon,
    GptNeoX,
    Bloom,
    ChatGlm,
    Nemotron,
    Mamba,
}

impl ModelArch {
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Mistral => "mistral",
            Self::Gemma => "gemma",
            Self::Gemma3 => "gemma3",
            Self::Phi3 => "phi3",
            Self::Gpt2 => "gpt2",
            Self::Plamo3 => "plamo3",
            Self::Qwen35 => "qwen35",
            Self::Llama4 => "llama4",
            Self::Gemma4 => "gemma4",
            Self::DeepSeek2 => "deepseek2",
            Self::GptOss => "gpt-oss",
            Self::CommandR => "command-r",
            Self::Olmo => "olmo",
            Self::Olmo2 => "olmo2",
            Self::Granite => "granite",
            Self::Minicpm => "minicpm",
            Self::Phi2 => "phi2",
            Self::Starcoder2 => "starcoder2",
            Self::Qwen3Moe => "qwen3moe",
            Self::Mixtral => "mixtral",
            Self::Falcon => "falcon",
            Self::GptNeoX => "gptneox",
            Self::Bloom => "bloom",
            Self::ChatGlm => "chatglm",
            Self::Nemotron => "nemotron",
            Self::Mamba => "mamba",
        }
    }

    pub fn is_gpt2(self) -> bool {
        self == Self::Gpt2
    }

    pub fn is_gemma(self) -> bool {
        matches!(self, Self::Gemma | Self::Gemma3)
    }

    pub fn uses_neox_rope(self) -> bool {
        matches!(
            self,
            Self::Qwen2
                | Self::Qwen3
                | Self::Qwen3Moe
                | Self::Gemma
                | Self::Gemma3
                | Self::Phi3
                | Self::Olmo2
                | Self::Starcoder2
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeScalingType {
    #[default]
    None,
    Linear,
    Yarn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FfnActivation {
    #[default]
    SwiGlu,
    GeGlu,
    Gelu,
    Relu2,
    ClampedSwiGlu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NormKind {
    #[default]
    RmsNorm,
    LayerNorm,
    LayerNormNoBias,
    LayerNormNonParametric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PosEmbKind {
    #[default]
    RopeNormal,
    RopeNeoX,
    Learned,
    Alibi,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeRouting {
    #[default]
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub arch_str: String,
    pub model_name: String,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff_dim: usize,
    pub n_expert_shared: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_local: f32,
    pub rope_scale: f32,
    pub rope_scaling_type: RopeScalingType,
    pub rope_scaling_factor: f32,
    pub rope_scaling_original_context_length: usize,
    pub rope_scaling_attn_factor: f32,
    pub rope_freqs: Vec<f32>,
    pub attn_logit_softcapping: f32,
    pub final_logit_softcapping: f32,
    pub norm_eps: f32,
    pub sliding_window: usize,
    pub sliding_window_pattern: usize,
    pub sliding_window_layers: Vec<bool>,
    pub attention_scale: f32,
    pub ffn_activation: FfnActivation,
    pub norm_kind: NormKind,
    pub pos_emb_kind: PosEmbKind,
    pub moe_routing: MoeRouting,
    pub parallel_residual: bool,
    pub post_norm: bool,
    pub embedding_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub has_attn_sinks: bool,
    pub alibi_bias: f32,
    pub attn_temp_floor_scale: f32,
    pub attn_temp_scale: f32,
    pub attn_temp_offset: f32,
    pub nope_interval: usize,
    pub qk_l2_norm: bool,
    pub qk_layer_norm: bool,
    pub qk_full_norm: bool,
    pub leading_dense_layers: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub head_dim_local: usize,
    pub v_head_dim_local: usize,
    pub shared_kv_layers: usize,
    pub layer_embedding_dim: usize,
    pub rope_dim_local: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub ssm_dt_b_c_rms: bool,
    pub ssm_norm_eps: f32,
    pub recurrent_layers: Vec<bool>,
    pub full_attention_interval: usize,
    pub rope_sections: Vec<usize>,
    pub norm_top_k_prob: bool,
    pub expert_weights_scale: f32,
    pub expert_group_count: usize,
    pub expert_group_used_count: usize,
    pub attn_output_scale: f32,
    pub router_logit_softcapping: f32,
    pub qkv_clamp: f32,
    pub rope_yarn_ext_factor: f32,
    pub rope_yarn_beta_fast: f32,
    pub rope_yarn_beta_slow: f32,
    pub rope_yarn_truncate: bool,
    pub head_counts: Vec<usize>,
    pub kv_head_counts: Vec<usize>,
    pub tie_embeddings: bool,
}

impl ModelConfig {
    pub(crate) fn specialized_cpu(&self) -> bool {
        !matches!(
            self.arch,
            ModelArch::Llama
                | ModelArch::Qwen2
                | ModelArch::Qwen3
                | ModelArch::Mistral
                | ModelArch::Gemma
                | ModelArch::Gemma3
                | ModelArch::Phi3
                | ModelArch::Gpt2
        ) || matches!(
            self.arch_str.as_str(),
            "qwen"
                | "qwen2moe"
                | "qwen3moe"
                | "phimoe"
                | "internlm2"
                | "exaone"
                | "grok"
                | "dbrx"
                | "arctic"
                | "orion"
                | "deci"
                | "smollm3"
                | "smollm"
        )
    }

    pub(crate) fn heads(&self, layer: usize) -> usize {
        self.head_counts.get(layer).copied().unwrap_or(self.n_head)
    }

    pub(crate) fn kv_heads(&self, layer: usize) -> usize {
        self.kv_head_counts
            .get(layer)
            .copied()
            .unwrap_or(self.n_head_kv)
    }

    pub(crate) fn kv_source(&self, layer: usize) -> usize {
        let kv_end = self.n_layer.saturating_sub(self.shared_kv_layers);
        if layer < kv_end {
            layer
        } else {
            kv_end.saturating_sub(if self.layer_sliding_window(layer) > 0 {
                2
            } else {
                1
            })
        }
    }

    pub(crate) fn is_recurrent(&self, layer: usize) -> bool {
        self.recurrent_layers.get(layer).copied().unwrap_or(false)
    }

    pub(crate) fn layer_sliding_window(&self, layer: usize) -> usize {
        let global = match self.arch {
            ModelArch::Gemma if self.arch_str == "gemma2" => layer % 2 == 1,
            ModelArch::Gemma3 => self.sliding_window_layers.get(layer).map_or_else(
                || {
                    self.sliding_window_pattern != 0
                        && (layer + 1).is_multiple_of(self.sliding_window_pattern)
                },
                |&local| !local,
            ),
            _ if !self.specialized_cpu() => false,
            _ => self.sliding_window_layers.get(layer).map_or_else(
                || {
                    self.sliding_window_pattern != 0
                        && (layer + 1).is_multiple_of(self.sliding_window_pattern)
                },
                |&local| !local,
            ),
        };
        if global {
            0
        } else {
            self.sliding_window
        }
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            arch: ModelArch::Llama,
            arch_str: "llama".into(),
            model_name: "unknown".into(),
            vocab_size: 0,
            context_length: 2048,
            n_embd: 0,
            n_layer: 0,
            n_head: 0,
            n_head_kv: 0,
            head_dim: 0,
            n_ff: 0,
            n_expert: 0,
            n_expert_used: 0,
            expert_ff_dim: 0,
            n_expert_shared: 0,
            rope_dim: 0,
            rope_freq_base: 10000.0,
            rope_freq_base_local: 10000.0,
            rope_scale: 1.0,
            rope_scaling_type: RopeScalingType::None,
            rope_scaling_factor: 1.0,
            rope_scaling_original_context_length: 0,
            rope_scaling_attn_factor: 1.0,
            rope_freqs: Vec::new(),
            attn_logit_softcapping: 0.0,
            final_logit_softcapping: 0.0,
            norm_eps: 1e-5,
            sliding_window: 0,
            sliding_window_pattern: 6,
            sliding_window_layers: Vec::new(),
            attention_scale: 0.0,
            ffn_activation: FfnActivation::default(),
            norm_kind: NormKind::default(),
            pos_emb_kind: PosEmbKind::default(),
            moe_routing: MoeRouting::default(),
            parallel_residual: false,
            post_norm: false,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            has_attn_sinks: false,
            alibi_bias: 0.0,
            attn_temp_floor_scale: 0.0,
            attn_temp_scale: 0.0,
            attn_temp_offset: 1.0,
            nope_interval: 0,
            qk_l2_norm: false,
            qk_layer_norm: false,
            qk_full_norm: false,
            leading_dense_layers: 0,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 0,
            head_dim_local: 0,
            v_head_dim_local: 0,
            shared_kv_layers: 0,
            layer_embedding_dim: 0,
            rope_dim_local: 0,
            q_lora_rank: 0,
            kv_lora_rank: 0,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_group_count: 0,
            ssm_time_step_rank: 0,
            ssm_inner_size: 0,
            ssm_dt_b_c_rms: false,
            ssm_norm_eps: 1e-5,
            recurrent_layers: Vec::new(),
            full_attention_interval: 0,
            rope_sections: Vec::new(),
            norm_top_k_prob: false,
            expert_weights_scale: 1.0,
            expert_group_count: 1,
            expert_group_used_count: 1,
            attn_output_scale: 1.0,
            router_logit_softcapping: 0.0,
            qkv_clamp: 0.0,
            rope_yarn_ext_factor: 1.0,
            rope_yarn_beta_fast: 32.0,
            rope_yarn_beta_slow: 1.0,
            rope_yarn_truncate: true,
            head_counts: Vec::new(),
            kv_head_counts: Vec::new(),
            tie_embeddings: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F32,
    F16,
    Q8_0,
}

impl KvDtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "q8" | "q8_0" | "q8-0" => Ok(Self::Q8_0),
            _ => err(format!("unknown kv dtype: {s} (expected: f32|f16|q8_0)")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 42,
        }
    }
}
