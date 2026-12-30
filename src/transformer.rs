use crate::backend::{BackendKind, ComputeBackend, MatmulOut};
use crate::backend_cuda::CudaBackend;
use crate::backend_opencl::{
    OpenClBackend, ARGMAX_GROUPS, PREFILL_BATCH as OPENCL_PREFILL_BATCH, Q8_1_BYTES,
};
use crate::gguf::GgufFile;
use crate::kv_cache::{AttentionBias, KvCache, RecurrentState};
use crate::moe::{ExpertKey, MoeExpertCache, MoeExpertWeights, MoeLayerWeights};
use crate::photon::{self, PhotonConfig, PhotonHierarchicalState, PhotonStats, PhotonWeights};
use crate::quant::*;
use crate::sampler::Sampler;
use crate::types::{
    DType, FfnActivation, KvDtype, ModelArch, ModelConfig, MoeRouting, NormKind, PosEmbKind,
    Result, RopeScalingType, SampleParams, SiliexError, TensorMeta, TensorView,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::borrow::Cow;
use std::sync::{Arc, Weak};

#[derive(Clone)]
pub(crate) struct RopeTable {
    pub(crate) max_pos: usize,
    pub(crate) half: usize,
    pub(crate) cos_tab: Vec<f32>,
    pub(crate) sin_tab: Vec<f32>,
    frequencies: Vec<f32>,
    frequency_scale: f32,
    amplitude: f32,
}

impl RopeTable {
    pub(crate) fn new() -> Self {
        Self {
            max_pos: 0,
            half: 0,
            cos_tab: Vec::new(),
            sin_tab: Vec::new(),
            frequencies: Vec::new(),
            frequency_scale: 1.0,
            amplitude: 1.0,
        }
    }

    pub(crate) fn init(
        &mut self,
        max_p: usize,
        head_dim: usize,
        rope_dim: usize,
        freq_base: f32,
        freq_scale: f32,
        config: &ModelConfig,
    ) {
        let rot_dim = rope_dim.min(head_dim);
        self.half = rot_dim / 2;
        self.max_pos = max_p;
        self.cos_tab = vec![0.0; self.max_pos * self.half];
        self.sin_tab = vec![0.0; self.max_pos * self.half];
        if self.half == 0 {
            return;
        }
        let inv_rot = 1.0 / rot_dim as f32;
        let mut freqs = vec![0.0f32; self.half];
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = freq_base.powf(-(2.0 * i as f32) * inv_rot);
        }
        for (dst, src) in freqs.iter_mut().zip(config.rope_freqs.iter()) {
            *dst /= src.max(1e-6);
        }
        let mut freq_scale = freq_scale;
        match config.rope_scaling_type {
            RopeScalingType::None => {}
            RopeScalingType::Linear => freq_scale /= config.rope_scaling_factor,
            RopeScalingType::Yarn => {
                let factor = config.rope_scaling_factor.max(1e-6);
                let original = config.rope_scaling_original_context_length.max(1) as f32;
                let beta_fast = 32.0f32;
                let beta_slow = 1.0f32;
                let low = (self.half as f32
                    * (original / (2.0 * std::f32::consts::PI * beta_fast)).ln()
                    / freq_base.ln())
                .floor();
                let high = (self.half as f32
                    * (original / (2.0 * std::f32::consts::PI * beta_slow)).ln()
                    / freq_base.ln())
                .ceil();
                let (low, high) = if config.specialized_cpu() {
                    let correction = |beta: f32| {
                        self.half as f32 * (original / (2.0 * std::f32::consts::PI * beta)).ln()
                            / freq_base.ln()
                    };
                    let low = correction(config.rope_yarn_beta_fast);
                    let high = correction(config.rope_yarn_beta_slow);
                    let (low, high) = if config.rope_yarn_truncate {
                        (low.floor(), high.ceil())
                    } else {
                        (low, high)
                    };
                    (low.max(0.0), high.min(rot_dim as f32 - 1.0))
                } else {
                    (low, high)
                };
                for (i, f) in freqs.iter_mut().enumerate() {
                    if config.specialized_cpu() {
                        let extrapolation = (1.0
                            - ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0))
                            * config.rope_yarn_ext_factor;
                        *f *= extrapolation + (1.0 - extrapolation) / factor;
                        continue;
                    }
                    let ramp = ((i as f32 - low) / (high - low).max(1.0)).clamp(0.0, 1.0);
                    *f = (*f / factor) * (1.0 - ramp) + *f * ramp;
                }
            }
        }
        let attn_factor = if config.rope_scaling_type == RopeScalingType::Yarn {
            config.rope_scaling_attn_factor
        } else {
            1.0
        };
        self.frequencies = freqs;
        self.frequency_scale = freq_scale;
        self.amplitude = attn_factor;
        for pos in 0..self.max_pos {
            let p = pos as f32 * freq_scale;
            let off = pos * self.half;
            for i in 0..self.half {
                let ang = p * self.frequencies[i];
                self.cos_tab[off + i] = ang.cos() * attn_factor;
                self.sin_tab[off + i] = ang.sin() * attn_factor;
            }
        }
    }

    fn position(&self, pos: usize) -> (Cow<'_, [f32]>, Cow<'_, [f32]>) {
        if pos < self.max_pos {
            let row = pos * self.half..(pos + 1) * self.half;
            (
                Cow::Borrowed(&self.cos_tab[row.clone()]),
                Cow::Borrowed(&self.sin_tab[row]),
            )
        } else {
            let pos = pos as f32 * self.frequency_scale;
            let (cos, sin) = self
                .frequencies
                .iter()
                .map(|f| {
                    let (s, c) = (pos * f).sin_cos();
                    (c * self.amplitude, s * self.amplitude)
                })
                .unzip::<_, _, Vec<_>, Vec<_>>();
            (Cow::Owned(cos), Cow::Owned(sin))
        }
    }
}

fn empty_tensor(name: &str) -> TensorView {
    TensorView::new(
        TensorMeta {
            name: name.into(),
            dims: vec![0],
            dtype: DType::F32,
            offset: 0,
        },
        Arc::new(Vec::new()),
        0,
        0,
    )
}

fn load_moe_layer(
    gguf: &GgufFile,
    prefix: &str,
    n_expert: usize,
    expert_ff: usize,
) -> Result<Option<MoeLayerWeights>> {
    let Some(router) = gguf.tensor_view_optional(&(prefix.to_string() + "ffn_gate_inp.weight"))
    else {
        return Ok(None);
    };
    if n_expert == 0 || expert_ff == 0 {
        return Err(SiliexError(format!("incomplete MoE metadata for {prefix}")));
    }
    let gate_s = gguf.tensor_view_optional(&(prefix.to_string() + "ffn_gate_exps.weight"));
    let up_s = gguf.tensor_view_optional(&(prefix.to_string() + "ffn_up_exps.weight"));
    let down_s = gguf.tensor_view_optional(&(prefix.to_string() + "ffn_down_exps.weight"));
    let mut experts = Vec::with_capacity(n_expert);
    let fused = gguf.tensor_view_optional(&format!("{prefix}ffn_gate_up_exps.weight"));
    if let (Some(gate), Some(up), Some(down)) = (gate_s, up_s, down_s) {
        for e in 0..n_expert {
            experts.push(MoeExpertWeights {
                gate: gate.expert_slice(e, expert_ff)?,
                up: up.expert_slice(e, expert_ff)?,
                down: down.expert_slice(e, down.meta.dims.get(1).copied().unwrap_or(0) as usize)?,
            });
        }
    } else if let (Some(fused), Some(down)) = (
        fused,
        gguf.tensor_view_optional(&format!("{prefix}ffn_down_exps.weight")),
    ) {
        for e in 0..n_expert {
            experts.push(MoeExpertWeights {
                gate: fused.expert_slice(e, 2 * expert_ff)?,
                up: empty_tensor("fused expert up"),
                down: down.expert_slice(e, down.meta.dims[1] as usize)?,
            });
        }
    } else {
        for e in 0..n_expert {
            experts.push(MoeExpertWeights {
                gate: gguf.tensor_view(&format!("{prefix}ffn_gate.{e}.weight"))?,
                up: gguf.tensor_view(&format!("{prefix}ffn_up.{e}.weight"))?,
                down: gguf.tensor_view(&format!("{prefix}ffn_down.{e}.weight"))?,
            });
        }
    }
    Ok(Some(MoeLayerWeights {
        router,
        experts,
        shared_gate: gguf.tensor_view_optional(&(prefix.to_string() + "ffn_gate_shexp.weight")),
        shared_up: gguf.tensor_view_optional(&(prefix.to_string() + "ffn_up_shexp.weight")),
        shared_down: gguf.tensor_view_optional(&(prefix.to_string() + "ffn_down_shexp.weight")),
    }))
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    attn_norm_bias: Vec<f32>,
    wqkv: Option<TensorView>,
    wqkv_bias: Vec<f32>,
    wq: Option<TensorView>,
    wk: Option<TensorView>,
    wv: Option<TensorView>,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wo: TensorView,
    bo: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
    ffn_norm_bias: Vec<f32>,
    ffn_gate: Option<TensorView>,
    ffn_up: TensorView,
    ffn_up_bias: Vec<f32>,
    ffn_down: TensorView,
    ffn_down_bias: Vec<f32>,
    moe: Option<MoeLayerWeights>,
    specialized: Option<CpuLayer>,
}

struct CpuLayer {
    cache_layer: usize,
    recurrent: Option<RecurrentWeights>,
    mla: Option<MlaWeights>,
    sinks: Vec<f32>,
    fused_gate_up: bool,
    shares_kv: bool,
    output_scale: f32,
    embedding: Option<LayerEmbedding>,
    ffn_gate_bias: Vec<f32>,
    q_norm_bias: Vec<f32>,
    k_norm_bias: Vec<f32>,
    attn_norm_alt: Vec<f32>,
    attn_norm_alt_bias: Vec<f32>,
    moe: Option<CpuMoe>,
}

struct LayerEmbedding {
    gate: TensorView,
    projection: TensorView,
    post_norm: Vec<f32>,
}

struct LayerEmbeddingInput {
    token: TensorView,
    model: TensorView,
    norm: Vec<f32>,
}

struct CpuMoe {
    router_bias: Vec<f32>,
    selection_bias: Vec<f32>,
    gate_bias: Vec<f32>,
    up_bias: Vec<f32>,
    down_bias: Vec<f32>,
    down_scale: Vec<f32>,
    shared_router: Option<TensorView>,
    fused_gate_up: bool,
    router_scale: Vec<f32>,
    experts_norm: Vec<f32>,
    dense_post_norm: Vec<f32>,
    experts_post_norm: Vec<f32>,
}

struct MlaWeights {
    q_a: Option<TensorView>,
    q_a_norm: Vec<f32>,
    q_b: TensorView,
    kv_a: TensorView,
    kv_a_norm: Vec<f32>,
    kv_b: Option<TensorView>,
    k_b: Option<TensorView>,
    v_b: Option<TensorView>,
}

struct RecurrentWeights {
    in_proj: TensorView,
    gate: Option<TensorView>,
    conv: Vec<f32>,
    conv_by_tap: Vec<f32>,
    conv_bias: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: TensorView,
    beta_alpha: Option<TensorView>,
    beta: Option<TensorView>,
    alpha: Option<TensorView>,
    scan: Option<MambaWeights>,
}

struct MambaWeights {
    x_proj: Option<TensorView>,
    dt_proj: Option<TensorView>,
    skip: Vec<f32>,
    dt_norm: Vec<f32>,
    b_norm: Vec<f32>,
    c_norm: Vec<f32>,
}

impl LayerWeights {
    fn split_qkv(&self) -> Option<[&TensorView; 3]> {
        Some([self.wq.as_ref()?, self.wk.as_ref()?, self.wv.as_ref()?])
    }

    fn matrices(&self) -> impl Iterator<Item = &TensorView> {
        [
            self.wqkv.as_ref(),
            self.wq.as_ref(),
            self.wk.as_ref(),
            self.wv.as_ref(),
            Some(&self.wo),
            self.ffn_gate.as_ref(),
            Some(&self.ffn_up),
            Some(&self.ffn_down),
        ]
        .into_iter()
        .flatten()
    }

    fn resident_weight_bytes(&self) -> usize {
        let vectors = [
            &self.attn_norm,
            &self.attn_norm_bias,
            &self.bo,
            &self.ffn_norm_bias,
            &self.ffn_down_bias,
            &self.wqkv_bias,
            &self.bq,
            &self.bk,
            &self.bv,
            &self.q_norm,
            &self.k_norm,
            &self.ffn_norm,
            &self.post_attention_norm,
            &self.post_ffw_norm,
            &self.ffn_up_bias,
        ];
        self.matrices().map(TensorView::n_bytes).sum::<usize>()
            + vectors.iter().map(|v| v.len() * 4).sum::<usize>()
    }

    fn supports_resident(&self, opencl: bool, gpt2: bool) -> bool {
        let supports_dtype = if opencl {
            OpenClBackend::supports_dtype
        } else {
            CudaBackend::supports_dtype
        };
        self.moe.is_none()
            && (gpt2
                || self.attn_norm_bias.is_empty()
                    && self.ffn_norm_bias.is_empty()
                    && self.bo.is_empty()
                    && self.ffn_down_bias.is_empty())
            && (!opencl || gpt2 || self.ffn_gate.is_some())
            && self.matrices().all(|w| supports_dtype(w.dtype()))
    }
}

const DEFAULT_CONTEXT: usize = 8192;
const DEFAULT_CPU_CONTEXT: usize = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuLayers {
    #[default]
    Auto,
    All,
    Count(usize),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TransformerOptions {
    pub context_size: Option<usize>,
    pub gpu_layers: GpuLayers,
    pub photon: bool,
    pub photon_compact: bool,
    pub vram_limit_bytes: Option<usize>,
    pub cuda_batch_slots: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidentPlan {
    layers: usize,
    context: usize,
    bytes: usize,
    device_output: bool,
}

pub fn gpu_resident_arch_supported(arch: ModelArch) -> bool {
    matches!(
        arch,
        ModelArch::Llama
            | ModelArch::Qwen2
            | ModelArch::Qwen3
            | ModelArch::Mistral
            | ModelArch::Phi3
            | ModelArch::Plamo3
            | ModelArch::Qwen35
            | ModelArch::Gpt2
    )
}

#[derive(Default)]
struct GpuResidentLayer {
    attn_norm: u64,
    attn_norm_bias: Option<u64>,
    bo: u64,
    ffn_norm_bias: Option<u64>,
    ffn_down_bias: u64,
    wqkv: u64,
    wqkv_bias: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    bq: u64,
    bk: u64,
    bv: u64,
    q_norm: u64,
    k_norm: u64,
    wo: u64,
    ffn_norm: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_up_bias: u64,
    ffn_down: u64,
    post_attention_norm: u64,
    post_ffw_norm: u64,
    delta: Option<CudaDeltaLayer>,
    mma_weights: [u64; 7],
}

type CudaProjection<'a> = (u64, &'a TensorView, usize);

struct CudaDeltaLayer {
    in_proj: u64,
    gate: u64,
    beta_alpha: u64,
    conv: u64,
    conv_state: u64,
    state: u64,
    params: u64,
    norm: u64,
}

impl CudaDeltaLayer {
    #[allow(clippy::too_many_arguments)]
    fn enqueue(
        &self,
        cuda: &CudaBackend,
        cfg: &ModelConfig,
        mixed: u64,
        beta_alpha: u64,
        out: u64,
        out_q8: u64,
        batch: u32,
        start: u32,
        step: u64,
    ) -> bool {
        cuda.launch_delta(
            mixed,
            self.gate != 0,
            beta_alpha,
            out,
            out_q8,
            self.conv,
            self.conv_state,
            self.state,
            self.params,
            self.norm,
            step,
            start,
            batch,
            cfg.ssm_state_size as u32,
            cfg.ssm_time_step_rank as u32,
            cfg.ssm_group_count as u32,
            cfg.ssm_conv_kernel as u32,
            cfg.norm_eps,
        )
    }
}

impl RecurrentWeights {
    // Both GGUF layouts use [beta; alpha] rows. A split pair is concatenated
    // once on upload, so decode and prefill can use the same projection.
    fn cuda_beta_alpha(&self) -> Option<(&TensorView, Option<&TensorView>)> {
        if let Some(ba) = &self.beta_alpha {
            Some((ba, None))
        } else {
            Some((self.beta.as_ref()?, Some(self.alpha.as_ref()?)))
        }
    }
}

impl LayerWeights {
    fn cuda_delta(&self) -> Option<&RecurrentWeights> {
        self.specialized.as_ref()?.recurrent.as_ref()
    }

    fn has_fused_gate_up(&self) -> bool {
        self.specialized
            .as_ref()
            .is_some_and(|cpu| cpu.fused_gate_up)
    }
}

impl GpuResidentLayer {
    fn batch_projections<'a>(
        &self,
        lw: &'a LayerWeights,
        use_mma: bool,
    ) -> Option<[Option<CudaProjection<'a>>; 7]> {
        let projection = |ptr, w: &'a TensorView| (ptr, w, w.rows());
        let (up_ptr, up, up_rows) = match &lw.ffn_gate {
            Some(gate) if self.ffn_up == 0 => (self.ffn_gate, gate, gate.rows() * 2),
            None => (self.ffn_up, &lw.ffn_up, lw.ffn_up.rows()),
            Some(_) => return None,
        };
        let (q, k, v, mixer_out, ba) = if let Some(delta) = &self.delta {
            let w = lw.cuda_delta()?;
            let (ba, alpha) = w.cuda_beta_alpha()?;
            let rows = ba.rows() + alpha.map_or(0, TensorView::rows);
            // The K slot is free for the separate Z projection in a recurrent layer.
            (
                projection(delta.in_proj, &w.in_proj),
                w.gate.as_ref().map(|g| projection(delta.gate, g)),
                None,
                &w.out,
                Some((delta.beta_alpha, ba, rows)),
            )
        } else if let Some(w) = &lw.wqkv {
            (projection(self.wqkv, w), None, None, &lw.wo, None)
        } else {
            let [wq, wk, wv] = lw.split_qkv()?;
            (
                projection(self.wq, wq),
                Some(projection(self.wk, wk)),
                Some(projection(self.wv, wv)),
                &lw.wo,
                None,
            )
        };
        let projections = [
            Some(q),
            k,
            v,
            Some(projection(self.wo, mixer_out)),
            Some((up_ptr, up, up_rows)),
            Some(projection(self.ffn_down, &lw.ffn_down)),
            ba,
        ];
        projections
            .iter()
            .flatten()
            .all(|&(ptr, w, rows)| {
                ptr != 0
                    && rows != 0
                    && CudaBackend::supports_prefill_matrix(w.dtype(), w.cols(), use_mma)
            })
            .then_some(projections)
    }
}

struct GpuPrefill {
    capacity: usize,
    tokens: u64,
    x: u64,
    norm: u64,
    attn: u64,
    q: u64,
    k: u64,
    v: u64,
    mixed: u64,
    beta_alpha: u64,
    ffn: u64,
    q8: u64,
    half: u64,
    split_k: u64,
    d_mma_pack_scratch: Option<(u64, usize)>,
}

impl GpuPrefill {
    const ROLLING_MMA_CAPACITY: usize = 64;
    const ROLLING_MMA_ARENA_BYTES: usize = 49 * 1024 * 1024;

    fn decode_capacity(&self) -> usize {
        if self.d_mma_pack_scratch.is_some() {
            8
        } else {
            self.capacity
        }
    }

    fn try_init(
        cuda: &mut CudaBackend,
        resident: &mut [GpuResidentLayer],
        layers: &[LayerWeights],
        config: &ModelConfig,
        decode_slots: usize,
        use_mma: bool,
    ) -> Option<Self> {
        let projections: Option<Vec<_>> = resident
            .iter()
            .zip(layers)
            .map(|(gl, lw)| gl.batch_projections(lw, use_mma))
            .collect();
        let projections = projections?;
        if use_mma && !cuda.has_tensor_cores() {
            return None;
        }
        let q_dim = config.n_head * config.head_dim;
        let kv_dim = config.n_head_kv * config.head_dim;
        let max_cols = config
            .n_embd
            .max(q_dim)
            .max(config.n_ff)
            .max(config.ssm_inner_size);
        let mixed_width = cuda_mixed_width(config, layers);

        let packed_bytes =
            |w: &TensorView, rows| CudaBackend::tensor_weight_bytes(w.dtype(), rows, w.cols());
        let matrices = || projections.iter().flatten().flatten();
        let (weight_bytes, min_pack_bytes, max_pack_bytes) = if use_mma {
            matrices().fold((0, 0, 0), |(total, min, max), &(_, w, rows)| {
                let packed = packed_bytes(w, rows);
                let tile = packed_bytes(w, rows.min(CudaBackend::MMA_PACK_ROW_ALIGNMENT));
                (total + packed, min.max(tile), max.max(packed))
            })
        } else {
            (0, 0, 0)
        };
        let available = cuda.available_vram();
        let mut allocate = |capacity: usize, rolling: bool| {
            let split_bytes = if use_mma {
                matrices()
                    .map(|&(_, w, rows)| cuda.tensor_gemm_scratch_bytes(rows, w.cols(), capacity))
                    .max()?
            } else {
                0
            };
            // The rolling path uses dp4a for batched decode to avoid packing
            // the weights again for every generation step. MMA models also
            // run the speculative verify through the dp4a batch kernels (the
            // single-token path's exact integer arithmetic), so the quantized
            // activation buffer must cover verify rows at full width.
            let (quant_rows, quant_cols) = if rolling {
                (decode_slots.min(8).next_multiple_of(4).max(8), max_cols)
            } else if use_mma {
                (decode_slots.next_multiple_of(4).max(8), max_cols)
            } else {
                (capacity, max_cols)
            };
            let workspace_bytes = [
                capacity * 4,
                capacity * config.n_embd * 4,
                capacity * config.n_embd * 4,
                capacity * q_dim.max(config.n_embd).max(config.ssm_inner_size) * 4,
                capacity * q_dim * 4,
                capacity * kv_dim * 4,
                capacity * kv_dim * 4,
                capacity * mixed_width * 4,
                capacity * config.ssm_time_step_rank * 8,
                capacity * config.n_ff * 8,
                quant_rows * quant_cols.div_ceil(32) * Q8_1_BYTES,
                if use_mma { capacity * max_cols * 2 } else { 0 },
            ]
            .map(|bytes| bytes.next_multiple_of(16));
            let split_bytes = split_bytes.next_multiple_of(16);
            let workspace_total = workspace_bytes.iter().sum::<usize>() + split_bytes;
            let packed_space = if rolling {
                let space = available
                    .min(Self::ROLLING_MMA_ARENA_BYTES)
                    .saturating_sub(workspace_total)
                    .min(max_pack_bytes);
                if space < min_pack_bytes {
                    return None;
                }
                space / 16 * 16
            } else {
                weight_bytes
            };
            let bytes = packed_space + workspace_total;
            if bytes > available {
                return None;
            }
            let arena = cuda.alloc_dev(bytes)?;
            Some((
                capacity,
                workspace_bytes,
                split_bytes,
                bytes,
                arena,
                packed_space,
            ))
        };
        // Keep the packed cache when it fits. The rolling arena includes the
        // packing, activation and split-K workspaces under one memory cap.
        let (arena_layout, rolling) = if use_mma {
            let cached = [CudaBackend::MAX_TENSOR_GEMM_TOKENS, 256, 128, 64]
                .into_iter()
                .find_map(|capacity| allocate(capacity, false));
            if let Some(cached) = cached {
                (cached, false)
            } else {
                (allocate(Self::ROLLING_MMA_CAPACITY, true)?, true)
            }
        } else {
            (allocate(8, false)?, false)
        };
        let (capacity, workspace_bytes, split_bytes, bytes, arena, packed_space) = arena_layout;
        let mut next = arena + packed_space as u64;
        let [tokens, x, norm, attn, q, k, v, mixed, beta_alpha, ffn, q8, half] = workspace_bytes
            .map(|size| {
                let ptr = next;
                next += size as u64;
                if size > 0 {
                    ptr
                } else {
                    0
                }
            });
        let split_k = if split_bytes > 0 { next } else { 0 };
        if use_mma {
            let mut candidates = Vec::new();
            for (layer, projections) in projections.iter().enumerate() {
                for (index, projection) in projections.iter().enumerate() {
                    if let Some((_, w, rows)) = *projection {
                        candidates.push((packed_bytes(w, rows), layer, index));
                    }
                }
            }
            let cache = if rolling {
                // KV and the rolling arena are already allocated. Packing the
                // smallest projections first fits the most into the cache.
                candidates.sort_unstable();
                let available = cuda.available_vram();
                let mut remaining = available;
                let count = candidates
                    .iter()
                    .take_while(|&&(size, _, _)| {
                        let Some(left) = remaining.checked_sub(size) else {
                            return false;
                        };
                        remaining = left;
                        true
                    })
                    .count();
                candidates.truncate(count);
                let cache_bytes = available - remaining;
                if cache_bytes == 0 {
                    None
                } else {
                    cuda.alloc_dev(cache_bytes).map(|ptr| (ptr, cache_bytes))
                }
            } else {
                Some((arena, bytes))
            };
            if let Some((cache, cache_bytes)) = cache {
                let mut dst = cache;
                let mut packed_layers = vec![[0; 7]; resident.len()];
                let packed = candidates.into_iter().all(|(size, layer, index)| {
                    let (src, w, rows) = projections[layer][index].expect("MMA pack candidate");
                    if !cuda.pack_tensor_weight(dst, src, w.dtype(), rows as u32, w.cols() as u32) {
                        return false;
                    }
                    packed_layers[layer][index] = dst;
                    dst += size as u64;
                    true
                });
                if packed && cuda.synchronize() {
                    for (layer, packed) in resident.iter_mut().zip(packed_layers) {
                        layer.mma_weights = packed;
                    }
                } else {
                    cuda.free_dev(cache, cache_bytes);
                    if !rolling {
                        return None;
                    }
                }
            }
        }
        Some(Self {
            capacity,
            tokens,
            x,
            norm,
            attn,
            q,
            k,
            v,
            mixed,
            beta_alpha,
            ffn,
            q8,
            half,
            split_k,
            d_mma_pack_scratch: rolling.then_some((arena, packed_space)),
        })
    }
}

fn cuda_mixed_width(cfg: &ModelConfig, layers: &[LayerWeights]) -> usize {
    let q_dim = cfg.n_head * cfg.head_dim;
    layers
        .iter()
        .map(|layer| {
            layer
                .cuda_delta()
                .map(|w| w.in_proj.rows() + w.gate.as_ref().map_or(0, TensorView::rows))
                .or_else(|| layer.wqkv.as_ref().map(TensorView::rows))
                .or_else(|| {
                    layer
                        .wq
                        .as_ref()
                        .map(TensorView::rows)
                        .filter(|&rows| rows > q_dim)
                })
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

// Device workspace for speculative verification. One row per verified token
// holds full-vocab logits, the reduced token id, argmax scratch, and packed
// (token, count) penalty entries, so a whole draft block crosses PCIe only
// as a [u32] id slice. The steps buffer feeds the decode-attention kernel
// with one (token, position, cache) record per verified row.
struct CudaSpecBatch {
    rows: usize,
    entry_cap: usize,
    ids: u64,
    logits: u64,
    scratch: u64,
    entries: u64,
    steps: u64,
    snap: u64,
    snap_pos: usize,
    /// Per-row recurrent state snapshots for the sequential greedy verify:
    /// slot `j` holds the hybrid state as of row `j`'s start, so a partial
    /// rejection can roll the recurrent state back without a replay.
    row_snaps: u64,
}

struct GpuResidentState {
    max_seq: usize,
    flash_partial: u64,
    prefill: Option<GpuPrefill>,
    decode_batch: Option<CudaDecodeBatch>,
    spec: Option<CudaSpecBatch>,
    x: u64,
    xb: u64,
    xb2: u64,
    qkv: u64,
    beta_alpha: u64,
    q: u64,
    k: u64,
    v: u64,
    hb: u64,
    hb2: u64,
    x_q8: u64,
    logits: u64,
    argmax: u64,
    k_cache: u64,
    v_cache: u64,
    rope_cos: u64,
    rope_sin: u64,
    rope_local: [u64; 2],
    delta_pos: usize,
    output_norm: u64,
    output_norm_bias: Option<u64>,
    pos_embd: u64,
    output_w: u64,
    tok_embd: u64,
    layers: Vec<GpuResidentLayer>,
}

struct CudaDecodeBatch {
    cache_base: u64,
    cache_bytes: usize,
    leases: Vec<Weak<()>>,
    logits: u64,
    ids: u64,
    argmax_scratch: u64,
    steps: u64,
}

impl CudaDecodeBatch {
    fn workspace_bytes(slots: usize, vocab: usize) -> usize {
        let padded = slots.next_multiple_of(8);
        padded * (vocab * 4 + 4 + std::mem::size_of::<CudaDecodeStep>())
            + slots * vocab.div_ceil(1024) * 8
    }

    fn new(cuda: &mut CudaBackend, slots: usize, cache_bytes: usize, vocab: usize) -> Option<Self> {
        let padded = slots.next_multiple_of(8);
        let logits_bytes = padded * vocab * 4;
        let scratch_bytes = slots * vocab.div_ceil(1024) * 8;
        let cache_area = (2 * slots * cache_bytes).next_multiple_of(8);
        let cache_base = cuda.alloc_dev(cache_area + Self::workspace_bytes(slots, vocab))?;
        cuda.enable_batch_decode_graphs();
        let logits = cache_base + cache_area as u64;
        let ids = logits + logits_bytes as u64;
        let argmax_scratch = ids + (padded * 4) as u64;
        Some(Self {
            cache_base,
            cache_bytes,
            leases: (0..slots).map(|_| Weak::new()).collect(),
            logits,
            ids,
            argmax_scratch,
            steps: argmax_scratch + scratch_bytes as u64,
        })
    }

    fn reserve(&mut self) -> Option<(usize, Arc<()>)> {
        let (slot, lease) = self
            .leases
            .iter_mut()
            .enumerate()
            .find(|(_, lease)| lease.strong_count() == 0)?;
        let owner = Arc::new(());
        *lease = Arc::downgrade(&owner);
        Some((slot, owner))
    }

    fn cache_for(&self, kv: &KvCache) -> Option<[u64; 2]> {
        let (slot, owner) = kv.cuda_slot.as_ref()?;
        if !self.leases.get(*slot)?.ptr_eq(&Arc::downgrade(owner)) {
            return None;
        }
        let k = self.cache_base + (2 * self.cache_bytes * slot) as u64;
        Some([k, k + self.cache_bytes as u64])
    }
}

impl GpuResidentState {
    fn slot_cache(&self, kv: &KvCache) -> Option<[u64; 2]> {
        self.decode_batch.as_ref()?.cache_for(kv)
    }

    fn cache_for(&self, kv: &KvCache) -> [u64; 2] {
        self.slot_cache(kv).unwrap_or([self.k_cache, self.v_cache])
    }
}

// The CUDA kernels use this same 24-byte layout for each slot.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CudaDecodeStep {
    token: u32,
    pos: u32,
    cache: [u64; 2],
}

#[derive(Clone, Copy)]
enum CudaBatchAttention {
    Prefill { cache: [u64; 2], start: usize },
    Decode { steps: u64 },
}

/// Which rows of a batched pass need LM-head logits. Hybrid prefills can skip
/// the final layer's projections entirely (`None`) or reduce them to the last
/// row (`Last`); speculative verification needs every row (`All`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum CudaBatchLogits {
    None,
    Last,
    All,
}

impl From<bool> for CudaBatchLogits {
    fn from(need_logits: bool) -> Self {
        if need_logits {
            Self::Last
        } else {
            Self::None
        }
    }
}

#[derive(Default)]
struct OpenClResidentLayer {
    attn_norm: usize,
    attn_norm_bias: usize,
    wqkv: usize,
    wqkv_bias: usize,
    q_norm: usize,
    k_norm: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    bq: usize,
    bk: usize,
    bv: usize,
    wo: usize,
    wo_bias: usize,
    ffn_norm: usize,
    ffn_norm_bias: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_up_bias: usize,
    ffn_down: usize,
    ffn_down_bias: usize,
}

struct OpenClResidentState {
    max_seq: usize,
    x: usize,
    xb: usize,
    xb2: usize,
    quant: usize,
    flash_partial: usize,
    qkv: usize,
    q: usize,
    k: usize,
    v: usize,
    hb: usize,
    hb2: usize,
    logits: usize,
    argmax: usize,
    argmax_ids: usize,
    argmax_vals: usize,
    k_cache: usize,
    v_cache: usize,
    rope_cos: usize,
    rope_sin: usize,
    output_norm: usize,
    output_norm_bias: usize,
    output_w: usize,
    tok_embd: usize,
    pos_embd: usize,
    layers: Vec<OpenClResidentLayer>,
}

pub struct Transformer {
    config: ModelConfig,
    options: TransformerOptions,
    backend: ComputeBackend,
    rope: RopeTable,
    rope_local: Option<RopeTable>,
    tok_embd: TensorView,
    pos_embd: Option<TensorView>,
    output: TensorView,
    output_norm: Vec<f32>,
    output_norm_bias: Vec<f32>,
    layers: Vec<LayerWeights>,
    moe_cache: MoeExpertCache,
    moe_scratch: MoeScratch,
    photon: Option<(PhotonConfig, Arc<PhotonWeights>)>,
    photon_stats: PhotonStats,
    gpu_res: Option<GpuResidentState>,
    ocl_res: Option<OpenClResidentState>,
    resident_owner: Option<usize>,
    x: Vec<f32>,
    xb: Vec<f32>,
    input_norm: Vec<f32>,
    layer_embedding: Option<LayerEmbeddingInput>,
    input_norm_bias: Vec<f32>,
    output_bias: Vec<f32>,
    xb2: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    norm_tmp: Vec<f32>,
    logits: Vec<f32>,
    blogits: Vec<f32>,
    bxs: Vec<f32>,
    bxbs: Vec<f32>,
    bxb2s: Vec<f32>,
    bqkvs: Vec<f32>,
    bqs: Vec<f32>,
    bks: Vec<f32>,
    bvs: Vec<f32>,
    bhbs: Vec<f32>,
    bhb2s: Vec<f32>,
    batch_specialized_cpu: bool,
    bqproj: Vec<f32>,
    delta_batch: DeltaBatchScratch,
}

impl Transformer {
    pub fn new(gguf: &GgufFile, n_threads: usize) -> Result<Self> {
        Self::with_backend(gguf, n_threads, BackendKind::Cpu)
    }

    pub fn with_backend(
        gguf: &GgufFile,
        n_threads: usize,
        backend_kind: BackendKind,
    ) -> Result<Self> {
        Self::with_options(gguf, n_threads, backend_kind, TransformerOptions::default())
    }

    pub fn with_options(
        gguf: &GgufFile,
        n_threads: usize,
        backend_kind: BackendKind,
        mut options: TransformerOptions,
    ) -> Result<Self> {
        let config = gguf.extract_config();
        if config.n_embd == 0
            || config.n_layer == 0
            || ((config.n_head == 0 || config.n_head_kv == 0)
                && !(0..config.n_layer).all(|l| config.is_recurrent(l)))
            || config.context_length == 0
        {
            return Err(SiliexError(
                "invalid or incomplete model configuration".into(),
            ));
        }
        if options.context_size == Some(0) {
            return Err(SiliexError("context size must be positive".into()));
        }
        if let GpuLayers::Count(n) = options.gpu_layers {
            if n > config.n_layer {
                return Err(SiliexError(format!(
                    "GPU layer count must be in 0..={}",
                    config.n_layer
                )));
            }
        }
        let specialized = config.specialized_cpu();
        let cuda_specialized = matches!(config.arch_str.as_str(), "plamo3" | "qwen35")
            && matches!(backend_kind, BackendKind::Auto | BackendKind::Cuda);
        let backend_kind =
            if specialized && !cuda_specialized || options.gpu_layers == GpuLayers::Count(0) {
                BackendKind::Cpu
            } else {
                backend_kind
            };
        let load_vec = |name: &str, required: bool| -> Result<Vec<f32>> {
            let Some(meta) = gguf.tensor_meta(name) else {
                return if required {
                    Err(SiliexError(format!("missing tensor: {name}")))
                } else {
                    Ok(Vec::new())
                };
            };
            let mut out = vec![0.0f32; meta.n_elements()];
            dequantize_row(meta.dtype, gguf.tensor_data(meta)?, &mut out)?;
            Ok(out)
        };

        let tok_embd = gguf.tensor_view("token_embd.weight")?;
        let pos_embd = gguf.tensor_view_optional("position_embd.weight");
        let output_norm = load_vec(
            "output_norm.weight",
            config.norm_kind != NormKind::LayerNormNonParametric,
        )?;
        let output_norm_bias = load_vec("output_norm.bias", false)?;
        let input_norm = load_vec("token_embd_norm.weight", false)?;
        let input_norm_bias = load_vec("token_embd_norm.bias", false)?;
        let layer_embedding = if config.layer_embedding_dim != 0 {
            Some(LayerEmbeddingInput {
                token: gguf.tensor_view("per_layer_token_embd.weight")?,
                model: gguf.tensor_view("per_layer_model_proj.weight")?,
                norm: load_vec("per_layer_proj_norm.weight", true)?,
            })
        } else {
            None
        };
        let output_bias = load_vec("output.bias", false)?;
        let output = gguf
            .tensor_view_optional("output.weight")
            .unwrap_or_else(|| tok_embd.clone());

        let mut layers = Vec::with_capacity(config.n_layer);
        let mut cache_layer = 0;
        for l in 0..config.n_layer {
            let p = format!("blk.{l}.");
            let tensor = |suffix: &str| gguf.tensor_view(&format!("{p}{suffix}"));
            let optional = |suffix: &str| gguf.tensor_view_optional(&format!("{p}{suffix}"));
            let vector = |suffix: &str| load_vec(&format!("{p}{suffix}"), false);
            let recurrent =
                if config.is_recurrent(l) {
                    let scan = if config.arch == ModelArch::Qwen35 {
                        None
                    } else {
                        Some(MambaWeights {
                            x_proj: optional("ssm_x.weight"),
                            dt_proj: optional("ssm_dt.weight"),
                            skip: vector("ssm_d")?,
                            dt_norm: if config.arch_str == "plamo2" {
                                vector("ssm_dt_norm")?
                            } else {
                                vector("ssm_dt_norm.weight")?
                            },
                            b_norm: if config.arch_str == "plamo2" {
                                vector("ssm_b_norm")?
                            } else {
                                vector("ssm_b_norm.weight")?
                            },
                            c_norm: if config.arch_str == "plamo2" {
                                vector("ssm_c_norm")?
                            } else {
                                vector("ssm_c_norm.weight")?
                            },
                        })
                    };
                    let in_proj = if scan.is_some() {
                        tensor("ssm_in.weight")?
                    } else if let Some(w) = optional("attn_qkv_gate.weight") {
                        w
                    } else if config.arch_str == "qwen3next" {
                        optional("attn_qkv.weight").map_or_else(|| tensor("ssm_in.weight"), Ok)?
                    } else {
                        tensor("attn_qkv.weight")?
                    };
                    let conv = vector("ssm_conv1d.weight")?;
                    let mut conv_by_tap = Vec::new();
                    if config.arch_str == "qwen35" && config.ssm_conv_kernel > 0 {
                        let taps = config.ssm_conv_kernel;
                        conv_by_tap.extend((0..taps).flat_map(|tap| {
                            conv.chunks_exact(taps).map(move |channel| channel[tap])
                        }));
                    }
                    Some(RecurrentWeights {
                        in_proj,
                        gate: optional("attn_gate.weight"),
                        conv,
                        conv_by_tap,
                        conv_bias: vector("ssm_conv1d.bias")?,
                        dt: vector("ssm_dt.bias")?,
                        a: vector("ssm_a")?,
                        norm: vector("ssm_norm.weight")?,
                        out: tensor("ssm_out.weight")?,
                        beta_alpha: optional("ssm_beta_alpha.weight")
                            .or_else(|| optional("ssm_ba.weight")),
                        beta: optional("ssm_beta.weight"),
                        alpha: optional("ssm_alpha.weight"),
                        scan,
                    })
                } else {
                    None
                };
            let mla = if config.kv_lora_rank != 0 && recurrent.is_none() {
                let q_a = optional("attn_q_a.weight");
                let q_b = if q_a.is_some() {
                    tensor("attn_q_b.weight")?
                } else {
                    tensor("attn_q.weight")?
                };
                Some(MlaWeights {
                    q_a,
                    q_a_norm: vector("attn_q_a_norm.weight")?,
                    q_b,
                    kv_a: tensor("attn_kv_a_mqa.weight")?,
                    kv_a_norm: vector("attn_kv_a_norm.weight")?,
                    kv_b: optional("attn_kv_b.weight"),
                    k_b: optional("attn_k_b.weight"),
                    v_b: optional("attn_v_b.weight"),
                })
            } else {
                None
            };
            let mut post_attention_norm = vector("post_attention_norm.weight")?;
            let mut post_ffw_norm = vector("post_ffw_norm.weight")?;
            if specialized && post_attention_norm.is_empty() {
                post_attention_norm = vector("post_attention_norm")?;
            }
            if specialized && post_ffw_norm.is_empty() {
                post_ffw_norm = vector("post_ffw_norm")?;
            }
            if config.arch_str == "grok" {
                post_attention_norm = vector("attn_output_norm.weight")?;
                if post_ffw_norm.is_empty() {
                    post_ffw_norm = vector("layer_output_norm.weight")?;
                }
            }
            let mut ffn_norm = vector("ffn_norm.weight")?;
            if matches!(config.arch, ModelArch::Qwen35 | ModelArch::GptOss)
                && !post_attention_norm.is_empty()
            {
                ffn_norm = std::mem::take(&mut post_attention_norm);
            }
            let ffn_gate = optional("ffn_gate.weight");
            let ffn_up = optional("ffn_up.weight").unwrap_or_else(|| empty_tensor("ffn_up.weight"));
            let ffn_down =
                optional("ffn_down.weight").unwrap_or_else(|| empty_tensor("ffn_down.weight"));
            let fused_gate_up = specialized
                && ffn_gate.is_none()
                && ffn_down.cols().checked_mul(2) == Some(ffn_up.rows())
                && ffn_up.rows() != 0;
            let ffn_only =
                config.arch_str == "nemotron_h" && optional("attn_output.weight").is_none();
            let attention = recurrent.is_none() && !ffn_only;
            let shared = config.kv_source(l);
            let shares_kv = shared != l;
            let moe = if !specialized || l >= config.leading_dense_layers {
                load_moe_layer(gguf, &p, config.n_expert, config.expert_ff_dim)?
            } else {
                None
            };
            let moe_cpu = if specialized && moe.is_some() {
                Some(CpuMoe {
                    router_bias: vector("ffn_gate_inp.bias")?,
                    selection_bias: vector("exp_probs_b.bias")?,
                    gate_bias: vector("ffn_gate_exps.bias")?,
                    up_bias: vector("ffn_up_exps.bias")?,
                    down_bias: vector("ffn_down_exps.bias")?,
                    down_scale: vector("ffn_down_exps.scale")?,
                    shared_router: optional("ffn_gate_inp_shexp.weight"),
                    fused_gate_up: optional("ffn_gate_up_exps.weight").is_some(),
                    router_scale: vector("ffn_gate_inp.scale")?,
                    experts_norm: if config.arch_str == "arctic" {
                        vector("ffn_norm_exps.weight")?
                    } else {
                        vector("ffn_pre_norm_2.weight")?
                    },
                    dense_post_norm: vector("post_ffw_norm_1.weight")?,
                    experts_post_norm: vector("post_ffw_norm_2.weight")?,
                })
            } else {
                None
            };
            // Recurrent QKV is already owned by in_proj and has a different width
            // from the full-attention QKV projection.
            let wqkv = if attention {
                optional("attn_qkv.weight")
            } else {
                None
            };
            let (wq, wk, wv) = if attention && mla.is_none() && wqkv.is_none() {
                (
                    Some(gguf.tensor_view(&(p.clone() + "attn_q.weight"))?),
                    if shares_kv {
                        None
                    } else {
                        Some(tensor("attn_k.weight")?)
                    },
                    if shares_kv || config.arch == ModelArch::Gemma4 {
                        optional("attn_v.weight")
                    } else {
                        Some(tensor("attn_v.weight")?)
                    },
                )
            } else {
                (None, None, None)
            };
            layers.push(LayerWeights {
                attn_norm: load_vec(&(p.clone() + "attn_norm.weight"), !specialized)?,
                attn_norm_bias: load_vec(&(p.clone() + "attn_norm.bias"), false)?,
                wqkv_bias: load_vec(&(p.clone() + "attn_qkv.bias"), false)?,
                wqkv,
                wq,
                wk,
                wv,
                bq: load_vec(&(p.clone() + "attn_q.bias"), false)?,
                bk: load_vec(&(p.clone() + "attn_k.bias"), false)?,
                bv: load_vec(&(p.clone() + "attn_v.bias"), false)?,
                q_norm: load_vec(&(p.clone() + "attn_q_norm.weight"), false)?,
                k_norm: load_vec(&(p.clone() + "attn_k_norm.weight"), false)?,
                wo: if attention {
                    tensor("attn_output.weight")?
                } else {
                    empty_tensor("attn_output.weight")
                },
                bo: load_vec(&(p.clone() + "attn_output.bias"), false)?,
                post_attention_norm,
                ffn_norm: if specialized || !ffn_norm.is_empty() {
                    ffn_norm
                } else {
                    load_vec(&(p.clone() + "ffn_norm.weight"), true)?
                },
                post_ffw_norm,
                ffn_norm_bias: load_vec(&(p.clone() + "ffn_norm.bias"), false)?,
                ffn_gate,
                ffn_up,
                ffn_up_bias: load_vec(&(p.clone() + "ffn_up.bias"), false)?,
                ffn_down,
                ffn_down_bias: load_vec(&(p.clone() + "ffn_down.bias"), false)?,
                moe,
                specialized: if specialized {
                    Some(CpuLayer {
                        cache_layer: if shares_kv { shared } else { cache_layer },
                        shares_kv,
                        output_scale: vector("layer_output_scale.weight")?
                            .first()
                            .copied()
                            .unwrap_or(1.0),
                        embedding: if layer_embedding.is_some() {
                            Some(LayerEmbedding {
                                gate: tensor("inp_gate.weight")?,
                                projection: tensor("proj.weight")?,
                                post_norm: vector("post_norm.weight")?,
                            })
                        } else {
                            None
                        },
                        recurrent,
                        mla,
                        sinks: vector("attn_sinks.weight")?,
                        fused_gate_up,
                        ffn_gate_bias: vector("ffn_gate.bias")?,
                        q_norm_bias: vector("attn_q_norm.bias")?,
                        k_norm_bias: vector("attn_k_norm.bias")?,
                        attn_norm_alt: vector("attn_norm_2.weight")?,
                        attn_norm_alt_bias: vector("attn_norm_2.bias")?,
                        moe: moe_cpu,
                    })
                } else {
                    None
                },
            });
            cache_layer += usize::from(attention && !shares_kv);
        }

        let mut rope = RopeTable::new();
        if matches!(
            config.pos_emb_kind,
            PosEmbKind::RopeNormal | PosEmbKind::RopeNeoX
        ) {
            rope.init(
                config
                    .context_length
                    .min(options.context_size.unwrap_or(32768)),
                config.head_dim,
                config.rope_dim,
                config.rope_freq_base,
                config.rope_scale,
                &config,
            );
        }
        let has_local_rope = config.sliding_window > 0
            && (matches!(
                config.arch,
                ModelArch::Gemma3
                    | ModelArch::Gemma4
                    | ModelArch::Plamo3
                    | ModelArch::Llama4
                    | ModelArch::GptOss
                    | ModelArch::Olmo2
            ) || matches!(config.arch_str.as_str(), "olmo2" | "cohere2"));
        let rope_local = has_local_rope.then(|| {
            let mut local = RopeTable::new();
            let local_config = if matches!(config.arch, ModelArch::Llama4 | ModelArch::GptOss)
                || config.arch_str == "cohere2"
            {
                let mut cloned = config.clone();
                cloned.rope_freqs.clear();
                cloned
            } else {
                ModelConfig::default()
            };
            local.init(
                rope.max_pos,
                config.head_dim_local,
                config.rope_dim_local,
                config.rope_freq_base_local,
                local_config.rope_scale,
                &local_config,
            );
            local
        });
        let q_dim = config.n_head * config.head_dim;
        let kv_dim = config.n_head_kv * config.head_dim;
        let max_projection_cols = config.n_embd.max(config.n_ff).max(config.expert_ff_dim);
        if specialized
            && (options.photon
                || options.photon_compact
                || photon::extract_photon_config(gguf).is_some())
        {
            return Err(SiliexError(
                "PHOTON requires the standard attention cache".into(),
            ));
        }
        let photon = match photon::extract_photon_config(gguf) {
            Some(config_photon) => {
                options.photon_compact = true;
                let weights = photon::extract_photon_weights(gguf, &config_photon, config.n_embd)
                    .map_err(SiliexError)?;
                Some((config_photon, Arc::new(weights)))
            }
            None if options.photon || options.photon_compact => {
                let config_photon = PhotonConfig::default();
                let weights = PhotonWeights::deterministic(&config_photon, config.n_embd);
                Some((config_photon, Arc::new(weights)))
            }
            None => None,
        };
        let batch_specialized_cpu =
            supports_specialized_batch(&config, &layers, &input_norm, layer_embedding.is_some());
        let delta_batch = if batch_specialized_cpu && config.arch == ModelArch::Qwen35 {
            DeltaBatchScratch::new(&config, &layers)
        } else {
            DeltaBatchScratch::default()
        };
        let gated_q_dim = if batch_specialized_cpu && config.arch == ModelArch::Qwen35 {
            q_dim
        } else {
            0
        };
        let max_ffn_up = if batch_specialized_cpu {
            layers
                .iter()
                .map(|layer| layer.ffn_up.rows())
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let mut out = Self {
            input_norm,
            layer_embedding,
            input_norm_bias,
            output_bias,
            x: vec![0.0; config.n_embd],
            xb: vec![0.0; config.n_embd],
            xb2: vec![0.0; q_dim.max(config.n_embd)],
            qkv: vec![0.0; q_dim + 2 * kv_dim],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            hb: vec![0.0; config.n_ff.max(config.expert_ff_dim)],
            hb2: vec![0.0; config.n_ff.max(config.expert_ff_dim)],
            norm_tmp: vec![0.0; config.head_dim],
            logits: vec![0.0; config.vocab_size],
            blogits: vec![0.0; 16 * config.vocab_size],
            bxs: vec![0.0; 64 * config.n_embd],
            bxbs: vec![0.0; 64 * config.n_embd],
            bxb2s: vec![0.0; 64 * q_dim.max(config.n_embd)],
            bqkvs: vec![0.0; 64 * (q_dim + gated_q_dim + 2 * kv_dim)],
            bqs: vec![0.0; 64 * q_dim],
            bks: vec![0.0; 64 * kv_dim],
            bvs: vec![0.0; 64 * kv_dim],
            bhbs: vec![0.0; 64 * config.n_ff.max(config.expert_ff_dim)],
            bhb2s: vec![0.0; 64 * max_ffn_up.max(config.n_ff).max(config.expert_ff_dim)],
            batch_specialized_cpu,
            bqproj: vec![0.0; 64 * 2 * gated_q_dim],
            delta_batch,
            moe_scratch: MoeScratch::new(config.n_expert, config.n_embd),
            config,
            options,
            backend: ComputeBackend::new(n_threads, backend_kind),
            rope,
            rope_local,
            tok_embd,
            pos_embd,
            output,
            output_norm,
            output_norm_bias,
            layers,
            moe_cache: MoeExpertCache::new(0),
            photon,
            photon_stats: PhotonStats::default(),
            gpu_res: None,
            ocl_res: None,
            resident_owner: None,
        };
        out.backend.prepare_activation_scratch(max_projection_cols);
        if let Some(limit) = options.vram_limit_bytes {
            out.backend.set_vram_limit(limit);
        }
        out.moe_cache = MoeExpertCache::new(out.backend.available_vram() / 2);
        if out.photon.is_none() {
            out.try_init_gpu_resident();
            out.try_init_opencl_resident();
        }
        let cuda = out.backend.cuda_mut().is_some();
        let opencl = out.backend.opencl_mut().is_some();
        let budgeted = out.supports_resident_arch(opencl)
            && ((cuda && out.layers[0].supports_resident(false, out.config.arch.is_gpt2()))
                || (opencl && out.layers[0].supports_resident(true, false)));
        if specialized || budgeted || options.gpu_layers != GpuLayers::Auto {
            out.backend.use_cpu_projections();
        }
        Ok(out)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    pub fn photon_config(&self) -> Option<PhotonConfig> {
        self.photon.as_ref().map(|(config, _)| *config)
    }

    pub fn photon_stats(&self) -> PhotonStats {
        self.photon_stats
    }

    pub fn moe_hit_rate(&self) -> f64 {
        let stats = self.moe_cache.telemetry();
        let accesses = stats.hits.saturating_add(stats.misses);
        if accesses == 0 {
            0.0
        } else {
            stats.hits as f64 / accesses as f64
        }
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.backend.vram_used()
    }

    fn track_photon(
        photon: &Option<(PhotonConfig, Arc<PhotonWeights>)>,
        stats: &mut PhotonStats,
        kv: &mut KvCache,
        hidden: &[f32],
    ) -> Result<()> {
        let Some((config, weights)) = photon else {
            return Ok(());
        };
        if kv.photon.is_none() {
            kv.photon = Some(
                PhotonHierarchicalState::with_shared_weights(
                    *config,
                    hidden.len(),
                    Arc::clone(weights),
                )
                .map_err(SiliexError)?,
            );
        }
        if let Some(state) = &mut kv.photon {
            if config.recgen_enabled && !kv.photon_prefill {
                state.step_recgen(hidden).map_err(SiliexError)?;
            } else {
                state.ingest_hidden(hidden).map_err(SiliexError)?;
            }
            *stats = state.stats();
            stats.dense_tokens = kv.len();
            stats.active_kv_entries = kv.active_kv_entries();
            if stats.active_kv_entries > 0 {
                stats.live_kv_compression_ratio =
                    stats.dense_tokens as f32 / stats.active_kv_entries as f32;
            }
        }
        Ok(())
    }

    pub fn threads(&self) -> usize {
        self.backend.cpu.pool.num_threads()
    }
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
    #[cfg(test)]
    pub(crate) fn has_gemma2_post_norms(&self) -> bool {
        self.layers
            .iter()
            .all(|lw| !lw.post_attention_norm.is_empty() && !lw.post_ffw_norm.is_empty())
    }

    pub fn backend_summary(&self) -> String {
        let backend = self.backend.summary();
        if let Some((layers, context)) = self.resident_options() {
            let mut summary = format!(
                "{backend}, resident layers {layers}/{}, context {context}",
                self.config.n_layer
            );
            if let Some(gpu) = &self.gpu_res {
                if let Some(prefill) = &gpu.prefill {
                    summary.push_str(if prefill.d_mma_pack_scratch.is_some() {
                        if gpu
                            .layers
                            .iter()
                            .flat_map(|layer| layer.mma_weights)
                            .any(|ptr| ptr != 0)
                        {
                            ", MMA prefill (hybrid pack)"
                        } else {
                            ", MMA prefill (rolling pack)"
                        }
                    } else if prefill.half != 0 {
                        ", MMA prefill"
                    } else {
                        ", dp4a prefill"
                    });
                    if let Some(batch) = &gpu.decode_batch {
                        summary.push_str(&format!(", {} CUDA decode slots", batch.leases.len()));
                    }
                }
            }
            return summary;
        }
        backend
    }

    fn resident_options(&self) -> Option<(usize, usize)> {
        self.gpu_res
            .as_ref()
            .map(|res| (res.layers.len(), res.max_seq))
            .or_else(|| {
                self.ocl_res
                    .as_ref()
                    .map(|res| (res.layers.len(), res.max_seq))
            })
    }

    pub fn context_size(&self) -> usize {
        self.resident_options().map_or_else(
            || {
                self.options
                    .context_size
                    .unwrap_or(DEFAULT_CPU_CONTEXT)
                    .min(self.config.context_length)
                    .max(1)
            },
            |(_, context)| context,
        )
    }

    pub fn new_kv_cache(&self, max_seq: usize, dtype: KvDtype) -> KvCache {
        let limit = self.resident_options().map_or(
            self.options
                .context_size
                .unwrap_or(self.config.context_length)
                .min(self.config.context_length),
            |(_, context)| context,
        );
        let cap = max_seq.min(limit).max(1);
        if self.config.specialized_cpu() {
            let cfg = &self.config;
            let n_attn = self
                .layers
                .iter()
                .filter(|l| l.wo.cols() > 0 && l.specialized.as_ref().is_some_and(|c| !c.shares_kv))
                .count();
            let (heads, width) = if cfg.kv_lora_rank != 0 {
                let split = self.layers.iter().all(|l| {
                    l.specialized
                        .as_ref()
                        .and_then(|c| c.mla.as_ref())
                        .is_some_and(|m| m.kv_b.is_none())
                });
                if split {
                    (1, cfg.kv_lora_rank + cfg.qk_rope_head_dim)
                } else {
                    (cfg.n_head, cfg.head_dim.max(cfg.v_head_dim))
                }
            } else {
                (
                    cfg.n_head_kv,
                    cfg.head_dim
                        .max(cfg.v_head_dim)
                        .max(cfg.head_dim_local)
                        .max(cfg.v_head_dim_local),
                )
            };
            return KvCache::new(n_attn, heads, width, cap, dtype);
        }
        let compact = self.photon_config().filter(|_| self.options.photon_compact);
        KvCache::with_compaction(
            self.config.n_layer,
            self.config.n_head_kv,
            self.config.head_dim,
            cap,
            dtype,
            compact,
        )
    }

    /// A cache for continuous decode. CUDA slots are leased until the cache is dropped.
    pub fn new_batch_kv_cache(&mut self, max_seq: usize, dtype: KvDtype) -> KvCache {
        let mut kv = self.new_kv_cache(max_seq, dtype);
        if dtype == KvDtype::F16 {
            kv.cuda_slot = self
                .gpu_res
                .as_mut()
                .and_then(|res| res.decode_batch.as_mut())
                .and_then(CudaDecodeBatch::reserve);
        }
        if kv.cuda_slot.is_none() {
            kv.use_cpu();
        }
        kv
    }

    /// CPU-resident cache for multi-slot batched decode. This avoids a
    /// one-time device-to-CPU replay when a GPU backend was initialized.
    pub fn new_cpu_kv_cache(&self, max_seq: usize, dtype: KvDtype) -> KvCache {
        let mut kv = self.new_kv_cache(max_seq, dtype);
        kv.use_cpu();
        kv
    }

    pub(crate) fn bind_inference_thread(
        &mut self,
    ) -> Result<Option<crate::backend_cuda::WorkerContext>> {
        self.backend
            .cuda_mut()
            .map(|cuda| {
                cuda.bind_worker_context().ok_or_else(|| {
                    SiliexError("could not bind CUDA context to inference worker".into())
                })
            })
            .transpose()
    }

    pub fn forward(&mut self, token: u32, pos: usize, kv: &mut KvCache) -> Result<&[f32]> {
        let resident_position = pos.min(kv.max_seq().saturating_sub(1));
        if self.config.specialized_cpu()
            && (!self.gpu_resident_usable(resident_position, kv)
                || self.config.arch == ModelArch::Qwen35 && pos != resident_position)
        {
            self.forward_cpu_token(token, pos, kv, true)?;
            return Ok(&self.logits);
        }
        self.prepare_compacted_cache(kv, pos)?;
        self.prepare_resident_cache(kv)?;
        let (pos, evicted) = if self.config.arch == ModelArch::Qwen35 {
            (pos, None)
        } else {
            kv.ensure_slot_with_eviction(pos)
        };
        if let Some(victim) = evicted {
            self.evict_resident_slot(kv, victim)?;
        }
        if self.gpu_resident_usable(pos, kv) {
            if !self.forward_gpu_resident(token, pos, kv, true)? {
                return Err(SiliexError("CUDA resident forward failed".into()));
            }
            let cuda = self
                .backend
                .cuda_mut()
                .ok_or_else(|| SiliexError("CUDA backend is unavailable".into()))?;
            let res = self
                .gpu_res
                .as_ref()
                .ok_or_else(|| SiliexError("CUDA resident state is unavailable".into()))?;
            if res.output_w == 0 {
                if !cuda.finish_logits(&mut self.x, res.x) {
                    return Err(SiliexError("CUDA hidden-state readback failed".into()));
                }
                self.run_layer_range(token, pos, kv, res.layers.len(), self.config.n_layer)?;
            } else if !cuda.finish_logits(&mut self.logits, res.logits) {
                return Err(SiliexError("CUDA GPU-resident logits copy failed".into()));
            }
        } else if self.opencl_resident_usable(pos, kv) {
            if !self.forward_opencl_resident(token, pos, kv, true)? {
                return Err(SiliexError("OpenCL resident forward failed".into()));
            }
            let ocl = self
                .backend
                .opencl_mut()
                .ok_or_else(|| SiliexError("OpenCL backend is unavailable".into()))?;
            let res = self
                .ocl_res
                .as_ref()
                .ok_or_else(|| SiliexError("OpenCL resident state is unavailable".into()))?;
            if res.output_w == 0 {
                if !ocl.finish_logits(&mut self.x, res.x) {
                    return Err(SiliexError("OpenCL hidden-state readback failed".into()));
                }
                self.run_layer_range(token, pos, kv, res.layers.len(), self.config.n_layer)?;
            } else if !ocl.finish_logits(&mut self.logits, res.logits) {
                return Err(SiliexError("OpenCL GPU-resident logits copy failed".into()));
            }
        } else {
            self.embed_token_into_hidden(token, pos)?;
            self.run_layer_range(token, pos, kv, 0, self.config.n_layer)?;
            return Ok(&self.logits);
        }
        for v in &mut self.logits {
            if !v.is_finite() {
                *v = -1e9;
            }
        }
        Ok(&self.logits)
    }

    fn forward_cpu_token(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        project_logits: bool,
    ) -> Result<()> {
        self.prepare_recurrent_cache(kv, pos)?;
        let pos = kv.ensure_slot(pos);
        let result = if self.batch_specialized_cpu && self.batch_cache_matches(kv) {
            self.run_causal_batch(&[token], pos, kv, None, project_logits)
        } else {
            self.embed_token_into_hidden(token, pos)?;
            self.run_cpu_layers(token, pos, kv, 0, self.config.n_layer, project_logits)
        };
        if result.is_err() && self.config.recurrent_layers.iter().any(|&r| r) {
            kv.invalidate_recurrent();
        }
        result
    }

    fn prepare_recurrent_cache(&mut self, kv: &mut KvCache, pos: usize) -> Result<()> {
        if !self.config.specialized_cpu() || !self.config.recurrent_layers.iter().any(|&r| r) {
            return Ok(());
        }
        if pos >= kv.max_seq() || pos > kv.len() {
            return Err(SiliexError(format!(
                "recurrent cache position {pos} is outside the available prefix or context"
            )));
        }
        kv.truncate(pos);
        if kv.recurrent_needs_replay() {
            // Replay the retained prefix using bounded state storage. A matrix
            // checkpoint for every token would dominate the KV cache.
            let history = kv.take_tokens();
            kv.clear();
            for (i, &token) in history.iter().enumerate() {
                if let Err(error) = self.forward_cpu_token(token, i, kv, false) {
                    for (p, &t) in history.iter().enumerate().skip(i) {
                        kv.record_token(p, t);
                    }
                    kv.invalidate_recurrent();
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn prepare_resident_cache(&mut self, kv: &mut KvCache) -> Result<()> {
        let Some((_, capacity)) = self.resident_options() else {
            return Ok(());
        };
        if kv.cpu_only()
            || kv.max_seq() > capacity
            || self.resident_owner == Some(kv.id())
            || self
                .gpu_res
                .as_ref()
                .is_some_and(|res| res.slot_cache(kv).is_some())
        {
            return Ok(());
        }
        self.resident_owner = Some(kv.id());
        self.record_cuda_delta_position(false, 0);
        if self.config.arch == ModelArch::Qwen35 && !kv.is_empty() {
            let result = self.replay_cuda_delta_prefix(kv);
            if result.is_err() {
                self.resident_owner = None;
            }
            return result;
        }
        self.replay_cache(kv)
    }

    fn prepare_cpu_cache(&mut self, kv: &mut KvCache) -> Result<()> {
        let was_resident = !kv.cpu_only()
            && self
                .resident_options()
                .is_some_and(|(_, cap)| kv.max_seq() <= cap);
        kv.use_cpu();
        if was_resident {
            self.replay_cache(kv)?;
        }
        Ok(())
    }

    fn prepare_compacted_cache(&mut self, kv: &mut KvCache, pos: usize) -> Result<()> {
        if kv.prepare_compact_write(pos) {
            let history = kv.take_tokens();
            kv.clear();
            if !history.is_empty() {
                self.prefill_inner(&history, kv)?;
            }
        }
        Ok(())
    }

    fn replay_cache(&mut self, kv: &mut KvCache) -> Result<()> {
        if kv.is_empty() {
            return Ok(());
        }
        let history = kv.take_tokens();
        for (pos, token) in history.into_iter().enumerate() {
            self.forward(token, pos, kv)?;
        }
        Ok(())
    }

    fn evict_resident_slot(&mut self, kv: &KvCache, victim: usize) -> Result<()> {
        let end = kv.max_seq() - 1;
        let nx = self.config.n_head_kv * self.config.head_dim;
        let hd = self.config.head_dim;
        let ok = if self.gpu_resident_usable(end, kv) {
            let res = self
                .gpu_res
                .as_ref()
                .ok_or_else(|| SiliexError("CUDA resident state is unavailable".into()))?;
            self.backend
                .cuda_mut()
                .ok_or_else(|| SiliexError("CUDA backend is unavailable".into()))?
                .evict_kv(
                    res.cache_for(kv),
                    res.layers.len() * nx,
                    hd,
                    res.max_seq,
                    victim,
                    end,
                )
        } else if self.opencl_resident_usable(end, kv) {
            let res = self
                .ocl_res
                .as_ref()
                .ok_or_else(|| SiliexError("OpenCL resident state is unavailable".into()))?;
            self.backend
                .opencl_mut()
                .ok_or_else(|| SiliexError("OpenCL backend is unavailable".into()))?
                .evict_kv(
                    [res.k_cache, res.v_cache],
                    res.layers.len() * nx,
                    hd,
                    res.max_seq,
                    victim,
                    end,
                )
        } else {
            true
        };
        if !ok {
            return Err(SiliexError("device KV eviction failed".into()));
        }
        Ok(())
    }

    pub fn snapshot_hidden(&self) -> Vec<f32> {
        self.x.clone()
    }

    /// LayerSkip early-exit forward through layers `0..active_layers`.
    pub fn forward_layers(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        active_layers: usize,
    ) -> Result<&[f32]> {
        self.prepare_cpu_cache(kv)?;
        self.prepare_recurrent_cache(kv, pos)?;
        let pos = kv.ensure_slot(pos);
        self.embed_token_into_hidden(token, pos)?;
        let end = active_layers.clamp(1, self.config.n_layer);
        self.run_layer_range(token, pos, kv, 0, end)?;
        Ok(&self.logits)
    }

    /// Resume a token's forward pass from a hidden state previously snapshot
    /// by `forward_layers`. The caller must pass the same token and position;
    /// draft layers already wrote their KV entries, so only the remaining
    /// layers are evaluated here.
    pub fn forward_from_layer(
        &mut self,
        hidden_in: &[f32],
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        start_layer: usize,
    ) -> Result<&[f32]> {
        if hidden_in.len() != self.config.n_embd {
            return Err(SiliexError(format!(
                "hidden state length mismatch: got {}, expected {}",
                hidden_in.len(),
                self.config.n_embd
            )));
        }
        self.prepare_cpu_cache(kv)?;
        self.x.copy_from_slice(hidden_in);
        let start = start_layer.min(self.config.n_layer);
        self.run_layer_range(token, pos, kv, start, self.config.n_layer)?;
        Ok(&self.logits)
    }

    pub fn forward_greedy(&mut self, token: u32, pos: usize, kv: &mut KvCache) -> Result<u32> {
        self.prepare_resident_cache(kv)?;
        if self.gpu_resident_usable(pos, kv)
            && self.gpu_res.as_ref().is_some_and(|res| res.output_w != 0)
        {
            if let Some(tok) = self.forward_gpu_resident_argmax(token, pos, kv)? {
                return Ok(tok);
            }
        }
        if self.opencl_resident_usable(pos, kv)
            && self.ocl_res.as_ref().is_some_and(|res| res.output_w != 0)
        {
            if let Some(tok) = self.forward_opencl_resident_argmax(token, pos, kv)? {
                return Ok(tok);
            }
        }
        let logits = self.forward(token, pos, kv)?;
        Ok(Sampler::argmax(logits))
    }

    pub fn prefill(&mut self, tokens: &[u32], kv: &mut KvCache) -> Result<&[f32]> {
        if self.photon.is_some() && !tokens.is_empty() {
            // Rebuild the hierarchy when a caller supplies a new prompt.
            kv.clear();
        }
        self.prefill_inner(tokens, kv)?;
        Ok(&self.logits)
    }

    fn prefill_inner(&mut self, tokens: &[u32], kv: &mut KvCache) -> Result<()> {
        if tokens.is_empty() {
            return Err(SiliexError("empty prompt tokens".into()));
        }
        self.prepare_resident_cache(kv)?;
        let start = kv.prefix_match_len(tokens).min(tokens.len() - 1);
        kv.truncate(start);
        self.prefill_from(&tokens[start..], start, kv)
    }

    /// Evaluate the next prompt chunk at its logical offset, even if earlier
    /// prompt tokens have already been evicted from the cache.
    pub(crate) fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        start: usize,
        kv: &mut KvCache,
    ) -> Result<&[f32]> {
        self.prepare_resident_cache(kv)?;
        self.prefill_from(tokens, start, kv)?;
        Ok(&self.logits)
    }

    fn prefill_from(&mut self, tokens: &[u32], start: usize, kv: &mut KvCache) -> Result<()> {
        let was_prefilling = kv.photon_prefill;
        kv.photon_prefill |= self.photon.is_some();
        let result = self.run_prefill(tokens, start, kv);
        kv.photon_prefill = was_prefilling;
        result
    }

    fn run_prefill(&mut self, tokens: &[u32], start: usize, kv: &mut KvCache) -> Result<()> {
        let end_pos = start + tokens.len();
        let mut offset = 0;
        if self.config.specialized_cpu()
            && (end_pos == 0
                || !self.gpu_resident_usable((end_pos - 1).min(kv.max_seq().saturating_sub(1)), kv))
        {
            if self.batch_specialized_cpu && self.batch_cache_matches(kv) {
                while offset < tokens.len() {
                    let pos = start + offset;
                    let n = (tokens.len() - offset)
                        .min(64)
                        .min(kv.max_seq().saturating_sub(pos));
                    if n >= 8 {
                        self.forward_specialized_batch(
                            &tokens[offset..offset + n],
                            pos,
                            kv,
                            offset + n == tokens.len(),
                        )?;
                        offset += n;
                    } else {
                        self.forward_cpu_token(
                            tokens[offset],
                            pos,
                            kv,
                            offset + 1 == tokens.len(),
                        )?;
                        offset += 1;
                    }
                }
                return Ok(());
            }
            for (offset, &token) in tokens.iter().enumerate() {
                self.forward_cpu_token(token, start + offset, kv, offset + 1 == tokens.len())?;
            }
            return Ok(());
        }
        if !kv.cpu_only()
            && self
                .resident_options()
                .is_some_and(|(_, cap)| kv.max_seq() <= cap)
            && (end_pos > kv.max_seq()
                || self.gpu_res.as_ref().is_some_and(|r| r.output_w == 0)
                || self.ocl_res.as_ref().is_some_and(|r| r.output_w == 0))
        {
            for (offset, &token) in tokens.iter().enumerate() {
                self.forward(token, start + offset, kv)?;
            }
            return Ok(());
        }
        if self.opencl_resident_usable(end_pos - 1, kv) {
            if let Some(ocl) = self.backend.opencl_mut() {
                ocl.profile_prefill(true);
            }
            while offset < tokens.len() {
                let end = (offset + OPENCL_PREFILL_BATCH).min(tokens.len());
                let last = end == tokens.len();
                if !self.prefill_opencl_resident(&tokens[offset..end], start + offset, kv, last)? {
                    if let Some(ocl) = self.backend.opencl_mut() {
                        ocl.finish_queue();
                        ocl.profile_prefill(false);
                    }
                    return Err(SiliexError(
                        "OpenCL GPU-resident prefill launch failed".into(),
                    ));
                }
                offset = end;
            }
            let copied = {
                let Some(ocl) = self.backend.opencl_mut() else {
                    return Err(SiliexError("OpenCL backend disappeared".into()));
                };
                let Some(res) = self.ocl_res.as_ref() else {
                    return Err(SiliexError("OpenCL resident state disappeared".into()));
                };
                let copied = ocl.finish_logits(&mut self.logits, res.logits);
                ocl.profile_prefill(false);
                copied
            };
            if copied {
                for v in self.logits.iter_mut() {
                    if !v.is_finite() {
                        *v = -1e9;
                    }
                }
                return Ok(());
            }
            return Err(SiliexError("OpenCL GPU-resident logits copy failed".into()));
        }
        if self.gpu_resident_usable(end_pos - 1, kv) {
            let capacity = self
                .gpu_res
                .as_ref()
                .and_then(|res| res.prefill.as_ref())
                .map_or(1, |batch| batch.capacity);
            while offset < tokens.len() {
                let batch = (tokens.len() - offset).min(capacity);
                // Short GPT-2 prompts use the same activation quantization as decode.
                // FP16 MMA can shift the first greedy choice on small Q8 models.
                let single = batch < 8 && (capacity == 8 || self.config.arch.is_gpt2());
                let batch = if single { 1 } else { batch };
                let end = offset + batch;
                let last = end == tokens.len();
                let pos = start + offset;
                let ok = if batch > 1 {
                    self.prefill_cuda_batch(&tokens[offset..end], pos, kv, last, false)?
                } else {
                    self.forward_gpu_resident(tokens[offset], pos, kv, last)?
                };
                if !ok {
                    return Err(SiliexError(
                        "CUDA GPU-resident prefill launch failed".into(),
                    ));
                }
                offset = end;
            }
            let cuda = self
                .backend
                .cuda_mut()
                .ok_or_else(|| SiliexError("CUDA backend disappeared".into()))?;
            let res = self
                .gpu_res
                .as_ref()
                .ok_or_else(|| SiliexError("CUDA resident state disappeared".into()))?;
            if !cuda.finish_logits(&mut self.logits, res.logits) {
                return Err(SiliexError("CUDA GPU-resident logits copy failed".into()));
            }
            for v in &mut self.logits {
                if !v.is_finite() {
                    *v = -1e9;
                }
            }
            return Ok(());
        }
        while offset < tokens.len() {
            let pos = start + offset;
            let remain = tokens.len() - offset;
            let room = kv.max_seq().saturating_sub(pos).max(1);
            let n = remain
                .min(64)
                .min(room)
                .min(kv.tokens_until_compaction(pos));
            if n > 1 && !self.layers.iter().any(|lw| lw.moe.is_some()) {
                self.forward_batch(&tokens[offset..offset + n], pos, kv)?;
                offset += n;
            } else {
                self.forward(tokens[offset], pos, kv)?;
                offset += 1;
            }
        }
        Ok(())
    }

    fn supports_device_embedding(&self, max_alloc: usize) -> bool {
        self.tok_embd.n_bytes() <= max_alloc
            && matches!(
                self.tok_embd.dtype(),
                DType::F32
                    | DType::F16
                    | DType::Q4_0
                    | DType::Q4_1
                    | DType::Q5_0
                    | DType::Q5_1
                    | DType::Q8_0
                    | DType::Q2_K
                    | DType::Q3_K
                    | DType::Q4_K
                    | DType::Q5_K
                    | DType::Q6_K
                    | DType::IQ4_NL
                    | DType::IQ4_XS
                    | DType::MXFP4
                    | DType::TQ1_0
                    | DType::TQ2_0
            )
    }

    fn supports_resident_arch(&self, opencl: bool) -> bool {
        let cfg = &self.config;
        if cfg.arch.is_gpt2() {
            let n = cfg.n_embd;
            let bias = |b: &[f32], len| b.is_empty() || b.len() == len;
            return n > 0
                && n.is_multiple_of(32)
                && cfg.n_ff.is_multiple_of(32)
                && cfg.n_head == cfg.n_head_kv
                && cfg.n_head * cfg.head_dim == n
                && (1..=128).contains(&cfg.head_dim)
                && self.output_bias.is_empty()
                && self.output_norm.len() == n
                && bias(&self.output_norm_bias, n)
                && self.pos_embd.as_ref().is_some_and(|p| {
                    matches!(p.dtype(), DType::F32 | DType::F16 | DType::BF16)
                        && p.cols() == n
                        && p.rows() >= cfg.context_length
                        && p.rows()
                            .checked_mul(n)
                            .is_some_and(|len| len <= u32::MAX as usize)
                })
                && self.layers.iter().all(|l| {
                    l.wqkv
                        .as_ref()
                        .is_some_and(|w| w.cols() == n && w.rows() == 3 * n)
                        && l.wo.cols() == n
                        && l.wo.rows() == n
                        && l.ffn_gate.is_none()
                        && l.ffn_up.rows() == cfg.n_ff
                        && l.ffn_up.cols() == n
                        && l.ffn_down.cols() == cfg.n_ff
                        && l.ffn_down.rows() == n
                        && l.attn_norm.len() == n
                        && l.ffn_norm.len() == n
                        && bias(&l.attn_norm_bias, n)
                        && bias(&l.ffn_norm_bias, n)
                        && bias(&l.wqkv_bias, 3 * n)
                        && bias(&l.bo, n)
                        && bias(&l.ffn_up_bias, cfg.n_ff)
                        && bias(&l.ffn_down_bias, n)
                });
        }
        let specialized_cuda = !opencl
            && self.batch_specialized_cpu
            && self.output_bias.is_empty()
            && cfg.attn_logit_softcapping == 0.0
            && cfg.final_logit_softcapping == 0.0
            && self.layers.iter().all(|layer| {
                let qkv_rows = (cfg.n_head + 2 * cfg.n_head_kv) * cfg.head_dim;
                layer.wqkv.as_ref().is_none_or(|w| w.rows() == qkv_rows)
                    && layer.ffn_down.cols() == cfg.n_ff
                    && layer.cuda_delta().is_none_or(|weights| {
                        let dk = cfg.ssm_state_size;
                        let heads = cfg.ssm_time_step_rank;
                        let groups = cfg.ssm_group_count;
                        let inner = cfg.ssm_inner_size;
                        let channels = 2 * groups * dk + inner;
                        (1..=128).contains(&dk)
                            && heads > 0
                            && groups > 0
                            && heads.is_multiple_of(groups)
                            && inner == heads * dk
                            && (1..=4).contains(&cfg.ssm_conv_kernel)
                            && weights.in_proj.cols() == cfg.n_embd
                            && match &weights.gate {
                                Some(gate) => {
                                    weights.in_proj.rows() == channels
                                        && gate.rows() == inner
                                        && gate.cols() == cfg.n_embd
                                        && CudaBackend::supports_dtype(gate.dtype())
                                }
                                None => weights.in_proj.rows() == channels + inner,
                            }
                            && weights.conv_by_tap.len() == channels * cfg.ssm_conv_kernel
                            && weights.conv_bias.is_empty()
                            && weights.a.len() == heads
                            && weights.dt.len() == heads
                            && weights.norm.len() == dk
                            && weights.out.cols() == inner
                            && weights.out.rows() == cfg.n_embd
                            && weights.cuda_beta_alpha().is_some_and(|(ba, alpha)| {
                                ba.cols() == cfg.n_embd
                                    && CudaBackend::supports_dtype(ba.dtype())
                                    && match alpha {
                                        None => ba.rows() == 2 * heads,
                                        Some(a) => {
                                            ba.rows() == heads
                                                && a.rows() == heads
                                                && a.cols() == cfg.n_embd
                                                && a.dtype() == ba.dtype()
                                        }
                                    }
                            })
                            && CudaBackend::supports_dtype(weights.in_proj.dtype())
                            && CudaBackend::supports_dtype(weights.out.dtype())
                    })
            });
        (!cfg.specialized_cpu() || specialized_cuda)
            && gpu_resident_arch_supported(cfg.arch)
            && self.pos_embd.is_none()
            && ((1..=128).contains(&cfg.head_dim) || specialized_cuda && cfg.head_dim == 256)
            && cfg.n_embd.is_multiple_of(32)
    }

    fn resident_weights(
        &self,
        opencl: bool,
        max_alloc: usize,
    ) -> (Vec<usize>, Option<usize>, usize) {
        let mut layers = Vec::new();
        if !self.supports_resident_arch(opencl) {
            return (layers, None, 0);
        }
        let limit = match self.options.gpu_layers {
            GpuLayers::Count(n) => n,
            GpuLayers::Auto | GpuLayers::All => self.config.n_layer,
        };
        for layer in self.layers.iter().take(limit) {
            if !layer.supports_resident(opencl, self.config.arch.is_gpt2())
                || layer.matrices().any(|w| w.n_bytes() > max_alloc)
            {
                break;
            }
            let delta_bytes = layer.cuda_delta().map_or(0, |w| {
                let cfg = &self.config;
                let (ba, alpha) = w.cuda_beta_alpha().expect("validated DeltaNet projections");
                w.in_proj.n_bytes()
                    + w.out.n_bytes()
                    + w.gate.as_ref().map_or(0, TensorView::n_bytes)
                    + ba.n_bytes()
                    + alpha.map_or(0, TensorView::n_bytes)
                    + 4 * (w.conv_by_tap.len()
                        + w.dt.len()
                        + w.a.len()
                        + w.norm.len()
                        + cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size
                        + (2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size)
                            * (cfg.ssm_conv_kernel - 1))
            });
            layers.push(layer.resident_weight_bytes() + delta_bytes);
        }
        if self.config.specialized_cpu() && layers.len() != self.layers.len() {
            return (Vec::new(), None, 0);
        }
        let device_embedding = self.supports_device_embedding(max_alloc);
        let embedding_bytes = if device_embedding {
            self.tok_embd.n_bytes()
                + self
                    .pos_embd
                    .as_ref()
                    .map_or(0, |p| p.rows() * p.cols() * 4)
        } else {
            0
        };
        let supports_dtype = if opencl {
            OpenClBackend::supports_dtype
        } else {
            CudaBackend::supports_dtype
        };
        let output_bytes = ((self.output_norm_bias.is_empty() || self.config.arch.is_gpt2())
            && supports_dtype(self.output.dtype())
            && self.output.n_bytes() <= max_alloc)
            .then(|| {
                let shared = device_embedding
                    && self.output.data().as_ptr() == self.tok_embd.data().as_ptr();
                let weights = if shared { 0 } else { self.output.n_bytes() };
                weights
                    + (self.output_norm.len() + self.output_norm_bias.len()) * 4
                    + self.config.vocab_size * 4
                    + if opencl {
                        4 + ARGMAX_GROUPS * 8
                    } else {
                        CudaBackend::argmax_bytes(self.config.vocab_size)
                    }
            });
        (layers, output_bytes, embedding_bytes)
    }

    fn resident_plan(&self, opencl: bool, budget: usize, max_alloc: usize) -> Option<ResidentPlan> {
        let cfg = &self.config;
        let (layers, output_bytes, embedding_bytes) = self.resident_weights(opencl, max_alloc);
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_cols = cfg.n_embd.max(q_dim).max(cfg.n_ff).max(cfg.ssm_inner_size);
        let scratch = if opencl {
            let fused_qkv_dim = if self.layers.iter().any(|l| l.wqkv.is_some()) {
                q_dim + 2 * kv_dim
            } else {
                0
            };
            OPENCL_PREFILL_BATCH
                * ((2 * cfg.n_embd + 2 * q_dim + 2 * kv_dim + 3 * cfg.n_ff + fused_qkv_dim) * 4
                    + max_cols.div_ceil(32) * Q8_1_BYTES)
        } else {
            (2 * cfg.n_embd
                + q_dim.max(cfg.n_embd).max(cfg.ssm_inner_size)
                + q_dim
                + 2 * kv_dim
                + 2 * cfg.n_ff
                + cuda_mixed_width(cfg, &self.layers)
                + 2 * cfg.ssm_time_step_rank)
                * 4
                + max_cols.div_ceil(32) * 40
        };
        let limit = cfg
            .context_length
            .min(self.options.context_size.unwrap_or(DEFAULT_CONTEXT))
            .max(1);
        let min_context = self.options.context_size.map_or(1, |_| limit);
        let batch_slots = if opencl || cfg.specialized_cpu() || self.options.cuda_batch_slots < 2 {
            0
        } else {
            self.options.cuda_batch_slots.min(16)
        };
        let mut weights = layers.iter().sum::<usize>() + scratch;
        for (i, &layer_bytes) in layers.iter().enumerate().rev() {
            let count = i + 1;
            let output = if count == cfg.n_layer {
                output_bytes.map(|size| size + embedding_bytes)
            } else {
                None
            };
            let kv_per_token = self.layers[..count]
                .iter()
                .filter(|l| l.cuda_delta().is_none())
                .count()
                * kv_dim
                * 2;
            let rope_per_token =
                (self.rope.half + self.rope_local.as_ref().map_or(0, |r| r.half)) * 4;
            let fits = |ctx, output| {
                let kv = kv_per_token * ctx;
                let rope = rope_per_token * ctx;
                let flash = if opencl {
                    OpenClBackend::flash_scratch_bytes(
                        cfg.n_head,
                        cfg.head_dim,
                        ctx,
                        OPENCL_PREFILL_BATCH,
                    )
                } else {
                    CudaBackend::flash_scratch_bytes(cfg.n_head, cfg.head_dim, ctx)
                };
                let extra_slots = if count == cfg.n_layer && output > 0 {
                    batch_slots
                } else {
                    0
                };
                let batch_logits = CudaDecodeBatch::workspace_bytes(extra_slots, cfg.vocab_size);
                let bytes = weights.saturating_add(output).saturating_add(
                    2 * kv
                        + (2 * kv * extra_slots).next_multiple_of(8)
                        + 2 * rope
                        + flash
                        + batch_logits,
                );
                (kv.max(rope).max(flash) <= max_alloc && bytes <= budget).then_some(bytes)
            };
            let device_output = output.is_some_and(|size| fits(min_context, size).is_some());
            if cfg.specialized_cpu() && !device_output {
                return None;
            }
            let output = if device_output {
                output.unwrap_or(0)
            } else {
                0
            };
            if let Some(mut bytes) = fits(min_context, output) {
                let (mut low, mut high) = (min_context, limit);
                while low < high {
                    let mid = low + (high - low).div_ceil(2);
                    if let Some(size) = fits(mid, output) {
                        low = mid;
                        bytes = size;
                    } else {
                        high = mid - 1;
                    }
                }
                return Some(ResidentPlan {
                    layers: count,
                    context: low,
                    bytes,
                    device_output,
                });
            }
            weights -= layer_bytes;
        }
        None
    }

    fn try_init_gpu_resident(&mut self) {
        let Some(cuda) = self.backend.cuda_mut() else {
            return;
        };
        let mut budget = cuda.available_vram();
        while let Some(plan) = self.resident_plan(false, budget, usize::MAX) {
            if let Some(res) = self.build_cuda_resident(plan) {
                self.gpu_res = Some(res);
                return;
            }
            if let Some(backend) = self.backend.cuda_mut() {
                backend.reset_resident();
            }
            budget = plan.bytes.saturating_mul(7) / 8;
        }
    }

    fn build_cuda_resident(&mut self, plan: ResidentPlan) -> Option<GpuResidentState> {
        let device_embedding = plan.device_output && self.supports_device_embedding(usize::MAX);
        let cuda = self.backend.cuda_mut()?;
        let q_dim = self.config.n_head * self.config.head_dim;
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        let max_cols = self
            .config
            .n_embd
            .max(q_dim)
            .max(self.config.n_ff)
            .max(self.config.ssm_inner_size);
        let max_seq = plan.context;
        let kv_bytes = self.layers[..plan.layers]
            .iter()
            .filter(|l| l.cuda_delta().is_none())
            .count()
            * kv_dim
            * max_seq
            * 2;
        let mixed_width = cuda_mixed_width(&self.config, &self.layers[..plan.layers]);
        let full = plan.device_output;
        let gpt2 = self.config.arch.is_gpt2();
        let rope_elements = max_seq * self.rope.half;
        let flash_bytes =
            CudaBackend::flash_scratch_bytes(self.config.n_head, self.config.head_dim, max_seq);
        cuda.begin_resident_upload(plan.bytes, plan.layers);
        let mut res = GpuResidentState {
            max_seq,
            flash_partial: if flash_bytes == 0 {
                0
            } else {
                cuda.alloc_dev(flash_bytes)?
            },
            prefill: None,
            decode_batch: None,
            spec: None,
            x: cuda.alloc_dev(self.config.n_embd * 4)?,
            xb: cuda.alloc_dev(self.config.n_embd * 4)?,
            xb2: cuda.alloc_dev(
                q_dim
                    .max(self.config.n_embd)
                    .max(self.config.ssm_inner_size)
                    * 4,
            )?,
            qkv: cuda.alloc_dev(mixed_width * 4)?,
            beta_alpha: cuda.alloc_dev(self.config.ssm_time_step_rank * 8)?,
            q: cuda.alloc_dev(q_dim * 4)?,
            k: cuda.alloc_dev(kv_dim * 4)?,
            v: cuda.alloc_dev(kv_dim * 4)?,
            hb: cuda.alloc_dev(self.config.n_ff * 8)?,
            hb2: 0,
            x_q8: cuda.alloc_dev(max_cols.div_ceil(32) * 40)?,
            logits: if full {
                cuda.alloc_dev(self.config.vocab_size * 4)?
            } else {
                0
            },
            argmax: if full {
                cuda.alloc_dev(CudaBackend::argmax_bytes(self.config.vocab_size))?
            } else {
                0
            },
            k_cache: 0,
            v_cache: 0,
            rope_cos: cuda.upload_f32_vec(&self.rope.cos_tab[..rope_elements])?,
            rope_sin: cuda.upload_f32_vec(&self.rope.sin_tab[..rope_elements])?,
            rope_local: if let Some(rope) = &self.rope_local {
                let elements = max_seq * rope.half;
                [
                    cuda.upload_f32_vec(&rope.cos_tab[..elements])?,
                    cuda.upload_f32_vec(&rope.sin_tab[..elements])?,
                ]
            } else {
                [0; 2]
            },
            delta_pos: 0,
            output_norm: if full {
                cuda.upload_f32_vec(&self.output_norm)?
            } else {
                0
            },
            output_norm_bias: if full && gpt2 {
                Some(cuda.upload_f32_vec(&self.output_norm_bias)?)
            } else {
                None
            },
            pos_embd: 0,
            output_w: if full {
                cuda.get_or_upload_weight(&self.output)?
            } else {
                0
            },
            tok_embd: 0,
            layers: Vec::with_capacity(plan.layers),
        };
        res.hb2 = res.hb + (self.config.n_ff * 4) as u64;
        if device_embedding {
            res.tok_embd = cuda.get_or_upload_weight(&self.tok_embd)?;
            if let Some(position) = &self.pos_embd {
                res.pos_embd = if position.dtype() == DType::F32 {
                    cuda.get_or_upload_weight(position)?
                } else {
                    // Convert the learned table once, outside the captured decode graph.
                    let mut table = vec![0.0; max_seq * position.cols()];
                    for (pos, row) in table.chunks_exact_mut(position.cols()).enumerate() {
                        lookup_row(position, pos, row).ok()?;
                    }
                    cuda.upload_f32_vec(&table)?
                };
            }
        }
        for lw in &self.layers[..plan.layers] {
            let mut gl = GpuResidentLayer {
                attn_norm: cuda.upload_f32_vec(&lw.attn_norm)?,
                attn_norm_bias: gpt2.then_some(cuda.upload_f32_vec(&lw.attn_norm_bias)?),
                bo: cuda.upload_f32_vec(&lw.bo)?,
                ffn_norm_bias: gpt2.then_some(cuda.upload_f32_vec(&lw.ffn_norm_bias)?),
                ffn_down_bias: cuda.upload_f32_vec(&lw.ffn_down_bias)?,
                wqkv: 0,
                wqkv_bias: cuda.upload_f32_vec(&lw.wqkv_bias)?,
                wq: 0,
                wk: 0,
                wv: 0,
                bq: cuda.upload_f32_vec(&lw.bq)?,
                bk: cuda.upload_f32_vec(&lw.bk)?,
                bv: cuda.upload_f32_vec(&lw.bv)?,
                q_norm: cuda.upload_f32_vec(&lw.q_norm)?,
                k_norm: cuda.upload_f32_vec(&lw.k_norm)?,
                post_attention_norm: cuda.upload_f32_vec(&lw.post_attention_norm)?,
                post_ffw_norm: cuda.upload_f32_vec(&lw.post_ffw_norm)?,
                wo: cuda.get_or_upload_weight(lw.cuda_delta().map_or(&lw.wo, |w| &w.out))?,
                ffn_norm: cuda.upload_f32_vec(&lw.ffn_norm)?,
                ffn_gate: 0,
                ffn_up: 0,
                ffn_up_bias: cuda.upload_f32_vec(&lw.ffn_up_bias)?,
                ffn_down: cuda.get_or_upload_weight(&lw.ffn_down)?,
                ..Default::default()
            };
            if let Some(w) = lw.cuda_delta() {
                let cfg = &self.config;
                let heads = cfg.ssm_time_step_rank;
                let dk = cfg.ssm_state_size;
                let channels = 2 * cfg.ssm_group_count * dk + cfg.ssm_inner_size;
                let (ba, alpha) = w.cuda_beta_alpha()?;
                let mut params = w.dt.clone();
                params.extend_from_slice(&w.a);
                gl.delta = Some(CudaDeltaLayer {
                    in_proj: cuda.get_or_upload_weight(&w.in_proj)?,
                    gate: match &w.gate {
                        Some(gate) => cuda.get_or_upload_weight(gate)?,
                        None => 0,
                    },
                    beta_alpha: match alpha {
                        Some(a) => cuda.upload_concat_weights2(ba, a)?,
                        None => cuda.get_or_upload_weight(ba)?,
                    },
                    conv: cuda.upload_f32_vec(&w.conv_by_tap)?,
                    conv_state: cuda.alloc_dev(channels * (cfg.ssm_conv_kernel - 1) * 4)?,
                    state: cuda.alloc_dev(heads * dk * dk * 4)?,
                    params: cuda.upload_f32_vec(&params)?,
                    norm: cuda.upload_f32_vec(&w.norm)?,
                });
            } else if let Some(w) = lw.wqkv.as_ref() {
                gl.wqkv = cuda.get_or_upload_weight(w)?;
            } else {
                let [wq, wk, wv] = lw.split_qkv()?;
                gl.wq = cuda.get_or_upload_weight(wq)?;
                gl.wk = cuda.get_or_upload_weight(wk)?;
                gl.wv = cuda.get_or_upload_weight(wv)?;
            }
            let gate_up = lw
                .ffn_gate
                .as_ref()
                .and_then(|gate| cuda.upload_concat_weights2(gate, &lw.ffn_up));
            if let Some(gate_up) = gate_up {
                gl.ffn_gate = gate_up;
            } else {
                gl.ffn_up = cuda.get_or_upload_weight(&lw.ffn_up)?;
                if let Some(gate) = lw.ffn_gate.as_ref() {
                    gl.ffn_gate = cuda.get_or_upload_weight(gate)?;
                }
            }
            res.layers.push(gl);
        }
        res.k_cache = cuda.alloc_dev(kv_bytes)?;
        res.v_cache = cuda.alloc_dev(kv_bytes)?;
        let batch_slots = if self.config.specialized_cpu() {
            0
        } else {
            self.options.cuda_batch_slots.min(16)
        };
        let batch_embedding = device_embedding && (self.rope.half > 0 || res.pos_embd != 0);
        if batch_slots > 1 && batch_embedding {
            res.decode_batch =
                CudaDecodeBatch::new(cuda, batch_slots, kv_bytes, self.config.vocab_size);
        }
        if !cuda.finish_resident_upload() {
            return None;
        }
        let decode_slots = res
            .decode_batch
            .as_ref()
            .map_or(0, |batch| batch.leases.len());
        if batch_embedding {
            res.prefill = GpuPrefill::try_init(
                cuda,
                &mut res.layers,
                &self.layers,
                &self.config,
                decode_slots,
                true,
            );
        }
        if batch_embedding && res.prefill.is_none() {
            res.prefill = GpuPrefill::try_init(
                cuda,
                &mut res.layers,
                &self.layers,
                &self.config,
                decode_slots,
                false,
            );
        }
        if self.config.specialized_cpu() && res.prefill.is_none() {
            return None;
        }
        let projections: Vec<_> = res
            .layers
            .iter()
            .zip(&self.layers)
            .filter_map(|(gl, lw)| gl.batch_projections(lw, false))
            .flatten()
            .flatten()
            .collect();
        cuda.cache_decode_weights(&projections);
        Some(res)
    }

    fn gpu_resident_usable(&self, pos: usize, kv: &KvCache) -> bool {
        self.gpu_res
            .as_ref()
            .is_some_and(|g| !kv.cpu_only() && pos < kv.max_seq() && kv.max_seq() <= g.max_seq)
    }

    /// Run exactly eight prompt tokens through the GPU-resident batch path.
    pub fn prefill_gpu_resident_batch8(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        need_logits: bool,
    ) -> Result<bool> {
        if tokens.len() != 8 {
            return Ok(false);
        }
        self.prepare_resident_cache(kv)?;
        self.prefill_cuda_batch(tokens, start_pos, kv, need_logits, false)
    }

    fn prefill_cuda_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        need_logits: bool,
        dp4a: bool,
    ) -> Result<bool> {
        let Some(end) = start_pos.checked_add(tokens.len()) else {
            return Ok(false);
        };
        if tokens.is_empty()
            || !self.gpu_resident_usable(end - 1, kv)
            || (!self.config.arch.is_gpt2() && (end > self.rope.max_pos || self.rope.half == 0))
        {
            return Ok(false);
        }
        self.prepare_cuda_delta_prefix(kv, start_pos)?;
        let res = self.gpu_res.as_ref().expect("checked CUDA residency");
        let attention = CudaBatchAttention::Prefill {
            cache: res.cache_for(kv),
            start: start_pos,
        };
        let ok =
            self.enqueue_cuda_batch(tokens, attention, CudaBatchLogits::from(need_logits), dp4a)?;
        self.record_cuda_delta_position(ok, end);
        if ok {
            for (i, &token) in tokens.iter().enumerate() {
                kv.record_token(start_pos + i, token);
            }
        }
        Ok(ok)
    }

    fn cuda_attention_scale(&self) -> f32 {
        if self.config.attention_scale == 0.0 {
            (self.config.head_dim as f32).sqrt().recip()
        } else {
            self.config.attention_scale
        }
    }

    fn cuda_layer_rope(&self, res: &GpuResidentState, window: u32) -> ([u64; 2], u32) {
        if let Some(local) = self.rope_local.as_ref().filter(|_| window != 0) {
            (res.rope_local, local.half as u32)
        } else {
            ([res.rope_cos, res.rope_sin], self.rope.half as u32)
        }
    }

    fn record_cuda_delta_position(&mut self, ok: bool, end: usize) {
        if let (ModelArch::Qwen35, Some(res)) = (self.config.arch, &mut self.gpu_res) {
            res.delta_pos = if ok { end } else { 0 };
        }
    }

    fn prepare_cuda_delta_prefix(&mut self, kv: &mut KvCache, pos: usize) -> Result<()> {
        if self.config.arch != ModelArch::Qwen35 {
            return Ok(());
        }
        if pos > kv.len() {
            return Err(SiliexError(format!(
                "recurrent cache position {pos} is outside the available prefix"
            )));
        }
        kv.truncate(pos);
        if pos == 0
            || self
                .gpu_res
                .as_ref()
                .is_some_and(|res| res.delta_pos == pos)
        {
            return Ok(());
        }

        self.replay_cuda_delta_prefix(kv)
    }

    fn replay_cuda_delta_prefix(&mut self, kv: &mut KvCache) -> Result<()> {
        // Rebuild the recurrent matrices for the retained prefix.
        let history = kv.take_tokens();
        if let Err(error) = self.run_prefill(&history, 0, kv) {
            for (i, &token) in history.iter().enumerate() {
                kv.record_token(i, token);
            }
            self.record_cuda_delta_position(false, 0);
            return Err(error);
        }
        Ok(())
    }

    fn enqueue_cuda_batch(
        &self,
        tokens: &[u32],
        attention: CudaBatchAttention,
        logits: CudaBatchLogits,
        dp4a: bool,
    ) -> Result<bool> {
        let Some(res) = &self.gpu_res else {
            return Ok(false);
        };
        let Some(work) = &res.prefill else {
            return Ok(false);
        };
        let decode = matches!(attention, CudaBatchAttention::Decode { .. });
        let capacity = if decode {
            work.decode_capacity()
        } else {
            work.capacity
        };
        // Speculative verification must reproduce the single-token greedy
        // path's choices, and the single path runs dp4a gemv kernels whose
        // exact integer arithmetic the f16 MMA path cannot match (measured
        // 0.2-0.5 logit deviations, enough to flip near-tie decisions). The
        // dp4a batch kernels only accept 4- or 8-row batches, so such passes
        // are padded with duplicate rows; padded rows write garbage K/V
        // beyond the logical cache length (overwritten before use) and their
        // projections feed nothing: the recurrent-state enqueue below only
        // advances the real rows.
        let tensor_cores =
            work.half != 0 && !(decode && work.d_mma_pack_scratch.is_some()) && !dp4a;
        let padded = if dp4a {
            if tokens.len() <= 4 {
                4
            } else {
                8
            }
        } else if decode {
            tokens.len().next_multiple_of(4)
        } else {
            tokens.len()
        };
        if tokens.is_empty()
            || padded > capacity
            || tokens.iter().any(|&t| t as usize >= self.tok_embd.rows())
        {
            return Ok(false);
        }
        let batch = if dp4a || decode && !tensor_cores {
            padded
        } else {
            tokens.len()
        } as u32;
        let Some(cuda) = self.backend.cuda() else {
            return Ok(false);
        };
        let q_dim = (self.config.n_head * self.config.head_dim) as u32;
        let hd = self.config.head_dim as u32;
        let n_embd = self.config.n_embd as u32;
        let n_ff = self.config.n_ff as u32;
        let eps = self.config.norm_eps;
        let neox = if self.config.specialized_cpu() {
            self.config.pos_emb_kind == PosEmbKind::RopeNeoX
        } else {
            self.config.arch.uses_neox_rope()
        };
        let scale = self.cuda_attention_scale();
        let kv_dim = self.config.n_head_kv as u32 * hd;
        let gemm = |out,
                    (weight, w, rows): CudaProjection<'_>,
                    packed,
                    bias,
                    residual,
                    input,
                    rows_in_batch: u32| {
            let cols = w.cols();
            if tensor_cores {
                cuda.launch_tensor_gemm_with_pack(
                    out,
                    work.split_k,
                    packed,
                    work.d_mma_pack_scratch,
                    weight,
                    w.dtype(),
                    rows as u32,
                    cols as u32,
                    work.half,
                    rows_in_batch,
                    bias,
                    residual,
                )
            } else if matches!(w.dtype(), DType::F32 | DType::F16 | DType::BF16) {
                (0..u64::from(rows_in_batch)).all(|row| {
                    cuda.launch_gemv_dev(
                        out + row * rows as u64 * 4,
                        weight,
                        w.dtype(),
                        rows,
                        cols,
                        input + row * cols as u64 * 4,
                        0,
                        bias,
                    )
                })
            } else {
                cuda.launch_dp4a_gemm(
                    out,
                    weight,
                    w.dtype(),
                    rows,
                    cols,
                    work.q8,
                    bias,
                    rows_in_batch,
                )
            }
        };
        let norm = |weight, bias, hidden, rows| {
            if !tensor_cores {
                cuda.launch_norm_q8_1(work.norm, work.q8, hidden, weight, bias, n_embd, eps, rows)
            } else if let Some(bias) = bias {
                cuda.launch_layernorm(work.norm, hidden, weight, bias, n_embd, eps, rows)
                    && cuda.cast_tensor_input(work.half, work.norm, n_embd, n_embd, rows)
            } else {
                cuda.launch_rmsnorm_f16(work.half, hidden, weight, n_embd, eps, rows)
            }
        };
        let mut profile = match attention {
            CudaBatchAttention::Prefill { start, .. } => {
                cuda.prefill_profile(start, 3 + 10 * self.layers.len())
            }
            CudaBatchAttention::Decode { .. } => None,
        };
        let mut mark = |stage| {
            if let Some(profile) = &mut profile {
                profile.mark(stage);
            }
        };
        let mut ok = match attention {
            CudaBatchAttention::Decode { steps } => cuda.launch_embed_batch(
                work.x,
                res.tok_embd,
                self.tok_embd.dtype(),
                n_embd,
                steps,
                padded as u32,
            ),
            CudaBatchAttention::Prefill { .. } => cuda.launch_embed_prefill(
                work.x,
                res.tok_embd,
                self.tok_embd.dtype(),
                n_embd,
                work.tokens,
                tokens,
            ),
        };
        if res.pos_embd != 0 {
            let (steps, start) = match attention {
                CudaBatchAttention::Decode { steps } => (steps, 0),
                CudaBatchAttention::Prefill { start, .. } => (0, start as u32),
            };
            ok = ok && cuda.launch_add_pos_emb(work.x, res.pos_embd, steps, n_embd, start, batch);
        }
        mark("embed_batch");

        for (l, lw) in self.layers.iter().enumerate() {
            let gl = &res.layers[l];
            let Some([Some(q), k, v, Some(wo), Some(up), Some(down), ba]) =
                gl.batch_projections(lw, tensor_cores)
            else {
                return Ok(false);
            };
            let [q_packed, k_packed, v_packed, wo_packed, up_packed, down_packed, ba_packed] =
                gl.mma_weights;
            let cache_layer = lw.specialized.as_ref().map_or(l, |cpu| cpu.cache_layer) as u32;
            let window = self.config.layer_sliding_window(l) as u32;
            let (rope, rope_half) = self.cuda_layer_rope(res, window);
            ok = ok && norm(gl.attn_norm, gl.attn_norm_bias, work.x, batch);
            mark(if res.pos_embd != 0 {
                "layernorm"
            } else {
                "rmsnorm"
            });
            if let Some(delta) = &gl.delta {
                let (Some(ba), CudaBatchAttention::Prefill { start, .. }) = (ba, attention) else {
                    return Ok(false);
                };
                ok = ok
                    && gemm(work.mixed, q, q_packed, 0, false, work.norm, batch)
                    && k.is_none_or(|gate| {
                        let z = work.mixed + 4 * q.2 as u64 * u64::from(batch);
                        gemm(z, gate, k_packed, 0, false, work.norm, batch)
                    })
                    && gemm(work.beta_alpha, ba, ba_packed, 0, false, work.norm, batch)
                    && delta.enqueue(
                        cuda,
                        &self.config,
                        work.mixed,
                        work.beta_alpha,
                        work.attn,
                        0,
                        tokens.len() as u32,
                        start as u32,
                        0,
                    );
            } else {
                let fused = lw.wqkv.is_some();
                let gated = q.2 == 2 * q_dim as usize && !fused;
                let q_out = if fused || gated { work.mixed } else { work.q };
                let q_bias = if fused { gl.wqkv_bias } else { gl.bq };
                ok = ok && gemm(q_out, q, q_packed, q_bias, false, work.norm, batch);
                if let (Some(k), Some(v)) = (k, v) {
                    ok = ok
                        && gemm(work.k, k, k_packed, gl.bk, false, work.norm, batch)
                        && gemm(work.v, v, v_packed, gl.bv, false, work.norm, batch);
                }
                if fused {
                    let stride = q_dim + 2 * kv_dim;
                    ok = ok
                        && cuda.launch_copy_heads(work.q, work.mixed, q_dim, stride, 0, batch)
                        && cuda.launch_copy_heads(work.k, work.mixed, kv_dim, stride, q_dim, batch)
                        && cuda.launch_copy_heads(
                            work.v,
                            work.mixed,
                            kv_dim,
                            stride,
                            q_dim + kv_dim,
                            batch,
                        );
                } else if gated {
                    ok = ok
                        && cuda.launch_copy_heads(
                            work.q,
                            work.mixed,
                            hd,
                            2 * hd,
                            0,
                            batch * self.config.n_head as u32,
                        );
                }
                mark("qkv_gemm");
                let nh = self.config.n_head as u32;
                let nkv = self.config.n_head_kv as u32;
                let fuse_norm = !decode
                    && tensor_cores
                    && hd == 128
                    && rope_half == 64
                    && neox
                    && gl.q_norm != 0
                    && gl.k_norm != 0;
                if !fuse_norm {
                    ok = ok
                        && cuda.launch_qk_norm(work.q, gl.q_norm, hd, eps, batch * nh)
                        && cuda.launch_qk_norm(work.k, gl.k_norm, hd, eps, batch * nkv);
                }
                ok = ok
                    && match attention {
                        CudaBatchAttention::Prefill {
                            cache: [k, v],
                            start,
                        } => {
                            let start = start as u32;
                            let ms = res.max_seq as u32;
                            let ready = if fuse_norm {
                                cuda.launch_norm_rope_128(
                                    [work.q, work.k, work.v],
                                    [gl.q_norm, gl.k_norm],
                                    eps,
                                    [k, v],
                                    rope,
                                    0,
                                    start,
                                    cache_layer,
                                    nh,
                                    nkv,
                                    ms,
                                    ms,
                                    batch,
                                )
                            } else {
                                cuda.launch_rope_batch(
                                    work.q, rope[0], rope[1], nh, hd, rope_half, neox, start, batch,
                                ) && cuda.launch_rope_batch(
                                    work.k, rope[0], rope[1], nkv, hd, rope_half, neox, start,
                                    batch,
                                ) && cuda.launch_kv_write_batch_f16(
                                    k,
                                    v,
                                    work.k,
                                    work.v,
                                    cache_layer,
                                    start,
                                    nkv,
                                    ms,
                                    hd,
                                    batch,
                                )
                            };
                            ready
                                && cuda.launch_flash_prefill_capped(
                                    work.attn,
                                    work.q,
                                    k,
                                    v,
                                    cache_layer,
                                    start,
                                    nh,
                                    nkv,
                                    ms,
                                    hd,
                                    scale,
                                    batch,
                                    window,
                                    self.config.attn_logit_softcapping,
                                )
                        }
                        CudaBatchAttention::Decode { steps } => {
                            cuda.launch_rope_kv_write_batch_f16(
                                [work.q, work.k, work.v],
                                rope,
                                steps,
                                cache_layer,
                                nh,
                                nkv,
                                hd,
                                res.max_seq as u32,
                                rope_half,
                                neox,
                                tokens.len() as u32,
                            ) && cuda.launch_flash_decode_batch_f16(
                                work.attn,
                                work.q,
                                steps,
                                cache_layer,
                                nh,
                                nkv,
                                res.max_seq as u32,
                                hd,
                                scale,
                                batch,
                                window,
                            )
                        }
                    };
                if gated {
                    ok = ok && cuda.launch_attention_gate(work.attn, work.mixed, hd, batch * nh);
                }
            }
            mark("attention");

            let mixer_width = wo.1.cols() as u32;
            let final_layer = tensor_cores
                && !decode
                && self.config.specialized_cpu()
                && l + 1 == self.layers.len();
            if final_layer && logits == CudaBatchLogits::None {
                return Ok(ok);
            }
            let first = if final_layer && logits == CudaBatchLogits::Last {
                batch - 1
            } else {
                0
            };
            let batch = batch - first;
            let hidden = work.x + u64::from(first * n_embd) * 4;
            let mixer = work.attn + u64::from(first * mixer_width) * 4;
            ok = ok
                && if tensor_cores {
                    cuda.cast_tensor_input(work.half, mixer, mixer_width, mixer_width, batch)
                } else {
                    cuda.launch_quantize_q8_1_batch(work.q8, work.attn, mixer_width, batch)
                };
            ok = ok
                && if tensor_cores && gl.post_attention_norm == 0 && gl.bo == 0 {
                    gemm(hidden, wo, wo_packed, 0, true, mixer, batch)
                } else {
                    gemm(work.norm, wo, wo_packed, gl.bo, false, mixer, batch)
                        && cuda.launch_norm_add(
                            hidden,
                            work.norm,
                            gl.post_attention_norm,
                            n_embd,
                            eps,
                            batch,
                        )
                };
            mark("wo_gemm");

            ok = ok && norm(gl.ffn_norm, gl.ffn_norm_bias, hidden, batch);
            mark(if res.pos_embd != 0 {
                "layernorm"
            } else {
                "rmsnorm"
            });
            let gated = lw.ffn_gate.is_some() || lw.has_fused_gate_up();
            let bias = if lw.ffn_gate.is_some() {
                0
            } else {
                gl.ffn_up_bias
            };
            let fused_silu = tensor_cores
                && gated
                && up_packed != 0
                && bias == 0
                && up.2 == 2 * n_ff as usize
                && cuda.can_fuse_silu(up.1.dtype(), up.2 as u32);
            ok = ok
                && if fused_silu {
                    cuda.launch_gate_up_silu(
                        work.ffn,
                        up_packed,
                        up.1.dtype(),
                        up.2 as u32,
                        up.1.cols() as u32,
                        work.half,
                        batch,
                    )
                } else {
                    gemm(work.ffn, up, up_packed, bias, false, work.norm, batch)
                };
            mark("gate_up_gemm");

            ok = ok
                && match (tensor_cores, gated) {
                    (true, true) if fused_silu => true,
                    (true, true) => cuda.launch_silu_mul_f16(work.half, work.ffn, n_ff, batch),
                    (true, false) => {
                        cuda.launch_gelu(work.ffn, n_ff * batch)
                            && cuda.cast_tensor_input(work.half, work.ffn, n_ff, n_ff, batch)
                    }
                    (false, true) => {
                        cuda.launch_silu_mul_batch(work.ffn, n_ff, batch)
                            && cuda.launch_quantize_q8_1_strided(
                                work.q8,
                                work.ffn,
                                n_ff,
                                n_ff * 2,
                                batch,
                            )
                    }
                    (false, false) => {
                        cuda.launch_gelu(work.ffn, n_ff * batch)
                            && cuda.launch_quantize_q8_1_batch(work.q8, work.ffn, n_ff, batch)
                    }
                };
            mark(if gated { "silu_mul" } else { "gelu" });
            ok = ok
                && if tensor_cores {
                    let residual = gl.post_ffw_norm == 0 && gl.ffn_down_bias == 0;
                    let dst = if residual { hidden } else { work.attn };
                    let input = if fused_silu { work.ffn } else { work.half };
                    cuda.launch_tensor_gemm_with_pack(
                        dst,
                        work.split_k,
                        down_packed,
                        work.d_mma_pack_scratch,
                        down.0,
                        down.1.dtype(),
                        down.2 as u32,
                        down.1.cols() as u32,
                        input,
                        batch,
                        gl.ffn_down_bias,
                        residual,
                    ) && (residual
                        || cuda.launch_norm_add(
                            hidden,
                            work.attn,
                            gl.post_ffw_norm,
                            n_embd,
                            eps,
                            batch,
                        ))
                } else {
                    let down_input_stride = if gated { 2 * n_ff } else { n_ff };
                    let float_down =
                        matches!(down.1.dtype(), DType::F32 | DType::F16 | DType::BF16);
                    let projected = if float_down {
                        (0..u64::from(batch)).all(|row| {
                            cuda.launch_gemv_dev(
                                work.attn + row * u64::from(n_embd) * 4,
                                down.0,
                                down.1.dtype(),
                                down.2,
                                down.1.cols(),
                                work.ffn + row * u64::from(down_input_stride) * 4,
                                0,
                                gl.ffn_down_bias,
                            )
                        })
                    } else {
                        gemm(
                            work.attn,
                            down,
                            down_packed,
                            gl.ffn_down_bias,
                            false,
                            work.ffn,
                            batch,
                        )
                    };
                    projected
                        && cuda.launch_norm_add(
                            hidden,
                            work.attn,
                            gl.post_ffw_norm,
                            n_embd,
                            eps,
                            batch,
                        )
                };
            mark("down_gemm");
            if !ok {
                return Ok(false);
            }
        }
        if logits != CudaBatchLogits::None && !decode {
            let last = work.x + (tokens.len() - 1) as u64 * u64::from(n_embd) * 4;
            ok =
                ok && cuda.launch_norm_q8_1(
                    res.xb,
                    res.x_q8,
                    last,
                    res.output_norm,
                    res.output_norm_bias,
                    n_embd,
                    eps,
                    1,
                ) && cuda.launch_gemv_dev(
                    res.logits,
                    res.output_w,
                    self.output.dtype(),
                    self.output.rows(),
                    self.output.cols(),
                    res.xb,
                    res.x_q8,
                    0,
                );
            mark("lm_head");
        }
        if let Some(profile) = profile {
            profile.report();
        }
        Ok(ok)
    }

    /// Run one token entirely on the CUDA device. When `need_logits` is false,
    /// the LM head is skipped and no host synchronization or copy is performed.
    pub fn forward_gpu_resident(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        need_logits: bool,
    ) -> Result<bool> {
        self.prepare_resident_cache(kv)?;
        self.forward_cuda_step(token, pos, kv, need_logits, false, usize::MAX)
    }

    fn forward_cuda_step(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        need_logits: bool,
        greedy: bool,
        layer_limit: usize,
    ) -> Result<bool> {
        if token as usize >= self.tok_embd.rows() || !self.gpu_resident_usable(pos, kv) {
            return Ok(false);
        }
        let layer_limit = layer_limit.min(self.layers.len());
        self.prepare_cuda_delta_prefix(kv, pos)?;
        let q_dim = self.config.n_head * self.config.head_dim;
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        let hd = self.config.head_dim;
        let n_embd = self.config.n_embd as u32;
        let eps = self.config.norm_eps;
        let neox = if self.config.specialized_cpu() {
            self.config.pos_emb_kind == PosEmbKind::RopeNeoX
        } else {
            self.config.arch.uses_neox_rope()
        };
        let scale = self.cuda_attention_scale();
        let seq = pos + 1;
        let host_embed = self.gpu_res.as_ref().is_some_and(|res| res.tok_embd == 0);
        if host_embed {
            self.embed_token_into_hidden(token, pos)?;
        }
        let cfg = &self.config;
        let rope_local = self.rope_local.as_ref();
        let rope_half = self.rope.half as u32;
        let rope_max = self.rope.max_pos as u32;
        let Some(cuda) = self.backend.cuda_mut() else {
            return Ok(false);
        };
        let Some(res) = self.gpu_res.as_ref() else {
            return Ok(false);
        };
        let cache = res.cache_for(kv);
        let independent_slot = res.slot_cache(kv).is_some();
        // Event timing uses one directly enqueued token and one graph replay.
        let mut profile = if greedy && matches!(pos, 127 | 1024) {
            cuda.decode_profile(pos, 5 + 10 * self.layers.len())
        } else {
            None
        };
        let mut graph_profile = if greedy && matches!(pos, 128 | 1025) {
            cuda.decode_profile(pos, 2)
        } else {
            None
        };
        let profiling = profile.is_some();
        if host_embed && !cuda.upload_hidden(res.x, &self.x) {
            return Ok(false);
        }
        let need_logits = need_logits && res.output_w != 0;
        let mut enqueue = |cuda: &mut CudaBackend, step| {
            macro_rules! mark {
                ($name:expr) => {
                    if let Some(p) = &mut profile {
                        p.mark($name);
                    }
                };
            }
            let mut ok = host_embed
                || cuda.launch_embed_step(
                    res.x,
                    res.tok_embd,
                    self.tok_embd.dtype(),
                    token,
                    self.config.n_embd as u32,
                    1.0,
                    step,
                );
            if res.pos_embd != 0 {
                ok =
                    ok && cuda.launch_add_pos_emb(res.x, res.pos_embd, step, n_embd, pos as u32, 1);
            }
            mark!("embed");
            for (l, (lw, gl)) in self
                .layers
                .iter()
                .zip(&res.layers)
                .enumerate()
                .take(layer_limit)
            {
                ok = ok
                    && cuda.launch_norm_q8_1(
                        res.xb,
                        res.x_q8,
                        res.x,
                        gl.attn_norm,
                        gl.attn_norm_bias,
                        n_embd,
                        eps,
                        1,
                    );
                mark!(if cfg.arch.is_gpt2() {
                    "layernorm_q8_1"
                } else {
                    "rmsnorm_q8_1"
                });
                let output = if let Some(delta) = &gl.delta {
                    let Some(w) = lw.cuda_delta() else {
                        return false;
                    };
                    let Some((ba, _)) = w.cuda_beta_alpha() else {
                        return false;
                    };
                    let project = |out, weight, w: &TensorView, rows| {
                        cuda.launch_gemv_dev(
                            out,
                            weight,
                            w.dtype(),
                            rows,
                            w.cols(),
                            res.xb,
                            res.x_q8,
                            0,
                        )
                    };
                    let out_q8 = if CudaBackend::gemv_uses_q8(w.out.dtype()) {
                        res.x_q8
                    } else {
                        0
                    };
                    ok = ok
                        && project(res.qkv, delta.in_proj, &w.in_proj, w.in_proj.rows())
                        && w.gate.as_ref().is_none_or(|gate| {
                            let z = res.qkv + 4 * w.in_proj.rows() as u64;
                            project(z, delta.gate, gate, gate.rows())
                        })
                        && project(
                            res.beta_alpha,
                            delta.beta_alpha,
                            ba,
                            2 * cfg.ssm_time_step_rank,
                        )
                        && delta.enqueue(
                            cuda,
                            cfg,
                            res.qkv,
                            res.beta_alpha,
                            res.xb2,
                            out_q8,
                            1,
                            pos as u32,
                            step,
                        );
                    mark!("delta");
                    &w.out
                } else {
                    let (dq, dk, dv);
                    let mut gated = false;
                    if let Some(w) = lw.wqkv.as_ref() {
                        ok = ok
                            && cuda.launch_gemv_dev(
                                res.qkv,
                                gl.wqkv,
                                w.dtype(),
                                w.rows(),
                                w.cols(),
                                res.xb,
                                res.x_q8,
                                gl.wqkv_bias,
                            );
                        dq = res.qkv;
                        dk = res.qkv + (q_dim * 4) as u64;
                        dv = res.qkv + ((q_dim + kv_dim) * 4) as u64;
                    } else {
                        let Some([wq, wk, wv]) = lw.split_qkv() else {
                            return false;
                        };
                        gated = wq.rows() == 2 * q_dim;
                        let q_out = if gated { res.qkv } else { res.q };
                        let weights = [gl.wq, gl.wk, gl.wv];
                        let tensors = [wq, wk, wv];
                        if CudaBackend::qkv_k_compatible(tensors, weights) {
                            ok = ok
                                && cuda.launch_qkv_k(
                                    [q_out, res.k, res.v],
                                    weights,
                                    [gl.bq, gl.bk, gl.bv],
                                    tensors,
                                    res.x_q8,
                                );
                        } else {
                            ok = ok
                                && cuda.launch_gemv_dev(
                                    q_out,
                                    gl.wq,
                                    wq.dtype(),
                                    wq.rows(),
                                    wq.cols(),
                                    res.xb,
                                    res.x_q8,
                                    gl.bq,
                                );
                            ok = ok
                                && cuda.launch_gemv_dev(
                                    res.k,
                                    gl.wk,
                                    wk.dtype(),
                                    wk.rows(),
                                    wk.cols(),
                                    res.xb,
                                    res.x_q8,
                                    gl.bk,
                                );
                            ok = ok
                                && cuda.launch_gemv_dev(
                                    res.v,
                                    gl.wv,
                                    wv.dtype(),
                                    wv.rows(),
                                    wv.cols(),
                                    res.xb,
                                    res.x_q8,
                                    gl.bv,
                                );
                        }
                        if gated {
                            ok = ok
                                && cuda.launch_copy_heads(
                                    res.q,
                                    res.qkv,
                                    hd as u32,
                                    2 * hd as u32,
                                    0,
                                    cfg.n_head as u32,
                                );
                        }
                        dq = res.q;
                        dk = res.k;
                        dv = res.v;
                    }
                    mark!("qkv_gemv");
                    let window = cfg.layer_sliding_window(l);
                    let start = if window == 0 {
                        0
                    } else {
                        seq.saturating_sub(window)
                    };
                    let cache_layer =
                        lw.specialized.as_ref().map_or(l, |cpu| cpu.cache_layer) as u32;
                    let (rope, half) = if let Some(local) = rope_local.filter(|_| window != 0) {
                        (res.rope_local, local.half as u32)
                    } else {
                        ([res.rope_cos, res.rope_sin], rope_half)
                    };
                    ok = ok
                        && cuda.launch_rope_kv_write_f16(
                            [dq, dk, dv],
                            [gl.q_norm, gl.k_norm],
                            eps,
                            cache,
                            rope,
                            step,
                            pos as u32,
                            cache_layer,
                            self.config.n_head as u32,
                            self.config.n_head_kv as u32,
                            hd as u32,
                            res.max_seq as u32,
                            half,
                            rope_max,
                            neox,
                        );
                    mark!("qk_norm+rope+kv_write");
                    let wo_uses_q8 = CudaBackend::gemv_uses_q8(lw.wo.dtype());
                    let attention_q8 = if wo_uses_q8 && hd.is_multiple_of(32) && !gated {
                        res.x_q8
                    } else {
                        0
                    };
                    ok = ok
                        && cuda.launch_flash_decode_step_f16(
                            res.xb2,
                            dq,
                            cache[0],
                            cache[1],
                            cache_layer,
                            start as u32,
                            seq as u32,
                            self.config.n_head as u32,
                            self.config.n_head_kv as u32,
                            res.max_seq as u32,
                            hd as u32,
                            scale,
                            step,
                            window as u32,
                            attention_q8,
                            res.flash_partial,
                        );
                    if gated {
                        ok = ok
                            && cuda.launch_attention_gate(
                                res.xb2,
                                res.qkv,
                                hd as u32,
                                cfg.n_head as u32,
                            );
                    }
                    if attention_q8 != 0 {
                        mark!("flash_decode+q8_1");
                    } else {
                        mark!("flash_decode");
                        if wo_uses_q8 {
                            ok = ok && cuda.launch_quantize_q8_1(res.x_q8, res.xb2, q_dim as u32);
                            mark!("attention_q8_1");
                        }
                    }
                    &lw.wo
                };
                ok = ok
                    && if gl.post_attention_norm != 0 || gl.bo != 0 {
                        cuda.launch_gemv_dev(
                            res.xb,
                            gl.wo,
                            output.dtype(),
                            output.rows(),
                            output.cols(),
                            res.xb2,
                            res.x_q8,
                            gl.bo,
                        ) && cuda.launch_norm_add(
                            res.x,
                            res.xb,
                            gl.post_attention_norm,
                            n_embd,
                            eps,
                            1,
                        )
                    } else {
                        cuda.launch_residual_gemv(res.x, res.xb, gl.wo, output, res.xb2, res.x_q8)
                    };
                mark!("wo_gemv");
                ok = ok
                    && cuda.launch_norm_q8_1(
                        res.xb,
                        res.x_q8,
                        res.x,
                        gl.ffn_norm,
                        gl.ffn_norm_bias,
                        n_embd,
                        eps,
                        1,
                    );
                mark!(if cfg.arch.is_gpt2() {
                    "layernorm_q8_1"
                } else {
                    "rmsnorm_q8_1"
                });
                if let Some(wg) = lw.ffn_gate.as_ref() {
                    if gl.ffn_up == 0 {
                        ok = ok
                            && cuda.launch_gemv_dev(
                                res.hb,
                                gl.ffn_gate,
                                wg.dtype(),
                                wg.rows() * 2,
                                wg.cols(),
                                res.xb,
                                res.x_q8,
                                0,
                            );
                    } else {
                        ok = ok
                            && cuda.launch_gemv_dev(
                                res.hb,
                                gl.ffn_gate,
                                wg.dtype(),
                                wg.rows(),
                                wg.cols(),
                                res.xb,
                                res.x_q8,
                                0,
                            );
                        ok = ok
                            && cuda.launch_gemv_dev(
                                res.hb2,
                                gl.ffn_up,
                                lw.ffn_up.dtype(),
                                lw.ffn_up.rows(),
                                lw.ffn_up.cols(),
                                res.xb,
                                res.x_q8,
                                0,
                            );
                    }
                    mark!("gate_up_gemv");
                    if CudaBackend::gemv_uses_q8(lw.ffn_down.dtype()) {
                        ok = ok
                            && cuda.launch_silu_mul_q8_1(
                                res.x_q8,
                                res.hb,
                                res.hb2,
                                self.config.n_ff as u32,
                            );
                    } else {
                        ok = ok && cuda.launch_silu_mul(res.hb, res.hb2, self.config.n_ff as u32);
                    }
                } else if lw.has_fused_gate_up() {
                    ok = ok
                        && cuda.launch_gemv_dev(
                            res.hb,
                            gl.ffn_up,
                            lw.ffn_up.dtype(),
                            lw.ffn_up.rows(),
                            lw.ffn_up.cols(),
                            res.xb,
                            res.x_q8,
                            gl.ffn_up_bias,
                        );
                    mark!("gate_up_gemv");
                    ok = ok
                        && if CudaBackend::gemv_uses_q8(lw.ffn_down.dtype()) {
                            cuda.launch_silu_mul_q8_1(res.x_q8, res.hb, res.hb2, cfg.n_ff as u32)
                        } else {
                            cuda.launch_silu_mul(res.hb, res.hb2, cfg.n_ff as u32)
                        };
                } else {
                    ok = ok
                        && cuda.launch_gemv_dev(
                            res.hb,
                            gl.ffn_up,
                            lw.ffn_up.dtype(),
                            lw.ffn_up.rows(),
                            lw.ffn_up.cols(),
                            res.xb,
                            res.x_q8,
                            gl.ffn_up_bias,
                        );
                    mark!("gate_up_gemv");
                    ok = ok && cuda.launch_gelu(res.hb, self.config.n_ff as u32);
                    if CudaBackend::gemv_uses_q8(lw.ffn_down.dtype()) {
                        ok = ok
                            && cuda.launch_quantize_q8_1(res.x_q8, res.hb, self.config.n_ff as u32);
                    }
                }
                mark!(if cfg.arch.is_gpt2() {
                    "gelu+q8_1"
                } else {
                    "silu_mul+q8_1"
                });
                ok = ok
                    && if gl.post_ffw_norm != 0 || gl.ffn_down_bias != 0 {
                        cuda.launch_gemv_dev(
                            res.xb,
                            gl.ffn_down,
                            lw.ffn_down.dtype(),
                            lw.ffn_down.rows(),
                            lw.ffn_down.cols(),
                            res.hb,
                            res.x_q8,
                            gl.ffn_down_bias,
                        ) && cuda.launch_norm_add(res.x, res.xb, gl.post_ffw_norm, n_embd, eps, 1)
                    } else {
                        cuda.launch_residual_gemv(
                            res.x,
                            res.xb,
                            gl.ffn_down,
                            &lw.ffn_down,
                            res.hb,
                            res.x_q8,
                        )
                    };
                mark!("down_gemv");
                if !ok {
                    return false;
                }
            }
            if need_logits {
                ok = ok
                    && cuda.launch_norm_q8_1(
                        res.xb,
                        res.x_q8,
                        res.x,
                        res.output_norm,
                        res.output_norm_bias,
                        n_embd,
                        eps,
                        1,
                    );
                mark!(if cfg.arch.is_gpt2() {
                    "layernorm_q8_1"
                } else {
                    "rmsnorm_q8_1"
                });
                ok = ok
                    && cuda.launch_gemv_dev(
                        res.logits,
                        res.output_w,
                        self.output.dtype(),
                        self.output.rows(),
                        self.output.cols(),
                        res.xb,
                        res.x_q8,
                        0,
                    );
            }
            mark!("lm_head_gemv");
            if greedy {
                ok =
                    ok && cuda.launch_argmax(res.argmax, res.logits, self.config.vocab_size as u32);
                mark!("argmax");
            }
            ok
        };
        let graph = if greedy
            && layer_limit == self.layers.len()
            && !profiling
            && !host_embed
            && !independent_slot
        {
            cuda.launch_greedy_graph(token, pos as u32, &mut enqueue)
        } else {
            None
        };
        if let (Some(true), Some(p)) = (graph, &mut graph_profile) {
            p.mark("graph_replay_with_step_upload");
            p.report();
        }
        let ok = graph.unwrap_or_else(|| enqueue(cuda, 0));
        if let Some(p) = profile {
            p.report();
        }
        self.record_cuda_delta_position(ok, seq);
        if ok {
            kv.record_token(pos, token);
        }
        Ok(ok)
    }

    /// Greedy decode step whose only per-token PCIe payload is the 4-byte token id.
    pub fn forward_gpu_resident_argmax(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
    ) -> Result<Option<u32>> {
        if !self.gpu_res.as_ref().is_some_and(|res| res.output_w != 0) {
            return Ok(None);
        }
        self.prepare_resident_cache(kv)?;
        if !self.forward_cuda_step(token, pos, kv, true, true, usize::MAX)? {
            return Ok(None);
        }
        let Some(cuda) = self.backend.cuda_mut() else {
            return Ok(None);
        };
        let Some(res) = self.gpu_res.as_ref() else {
            return Ok(None);
        };
        Ok(cuda.read_token(res.argmax))
    }

    /// Greedy token choice with the caller's history penalties applied on the
    /// device; the only PCIe payload is the 4-byte token id. Falls back to
    /// the plain device argmax when no penalty is configured.
    pub(crate) fn forward_gpu_resident_argmax_penalized(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        penalty: Option<&SpecPenalty>,
        history: &[u32],
    ) -> Result<Option<u32>> {
        let Some(penalty) = penalty else {
            return self.forward_gpu_resident_argmax(token, pos, kv);
        };
        if !self.gpu_res.as_ref().is_some_and(|res| res.output_w != 0) {
            return Ok(None);
        }
        let vocab = self.config.vocab_size;
        if !self.ensure_spec_batch(1, penalty.entry_cap(vocab)) {
            return Ok(None);
        }
        self.prepare_resident_cache(kv)?;
        // The captured greedy graph ends in an argmax over raw logits, so a
        // penalized step enqueues directly and reduces after the penalty pass.
        if !self.forward_cuda_step(token, pos, kv, true, false, usize::MAX)? {
            return Ok(None);
        }
        let Some(cuda) = self.backend.cuda_mut() else {
            return Ok(None);
        };
        let Some(res) = self.gpu_res.as_ref() else {
            return Ok(None);
        };
        let Some(spec) = res.spec.as_ref() else {
            return Ok(None);
        };
        let packed = penalty.pack(history, vocab);
        let count = (packed.len() / 8) as u32;
        let ok = (count == 0 || cuda.htod_bytes(spec.entries, &packed))
            && cuda.launch_spec_penalty(
                res.logits,
                spec.entries,
                count,
                penalty.repeat_penalty,
                penalty.frequency_penalty,
                penalty.presence_penalty,
            )
            && cuda.launch_argmax(res.argmax, res.logits, vocab as u32);
        if !ok {
            return Ok(None);
        }
        Ok(cuda.read_token(res.argmax))
    }

    /// LayerSkip draft step: greedy token choice from an early exit after
    /// `active_layers` transformer layers, fully on the device. The partial
    /// forward never replays the full-depth decode graph.
    pub fn forward_gpu_resident_layers_argmax(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        active_layers: usize,
    ) -> Result<Option<u32>> {
        if !self.gpu_res.as_ref().is_some_and(|res| res.output_w != 0)
            || self.config.specialized_cpu()
        {
            return Ok(None);
        }
        self.prepare_resident_cache(kv)?;
        if !self.forward_cuda_step(token, pos, kv, true, true, active_layers)? {
            return Ok(None);
        }
        let Some(cuda) = self.backend.cuda_mut() else {
            return Ok(None);
        };
        let Some(res) = self.gpu_res.as_ref() else {
            return Ok(None);
        };
        Ok(cuda.read_token(res.argmax))
    }

    /// Whether a causal verify batch of `tokens` rows starting at `start`
    /// can run as one device pass with the current resident state. Dense
    /// architectures reuse the batched decode kernels (per-row positions in
    /// one shared cache); hybrid (qwen35/plamo3) models must use the batched
    /// prefill path, which is the only one that advances recurrent state.
    pub(crate) fn cuda_spec_verify_ready(&self, tokens: usize, start: usize, kv: &KvCache) -> bool {
        let Some(end) = start.checked_add(tokens) else {
            return false;
        };
        let capacity = |res: &GpuResidentState| {
            res.prefill
                .as_ref()
                .map_or(0, |work| {
                    if self.config.specialized_cpu() {
                        work.capacity
                    } else {
                        work.decode_capacity()
                    }
                })
                // The dp4a verify kernels only accept 4- or 8-row batches.
                .min(8)
        };
        self.backend.cuda().is_some()
            && self.photon.is_none()
            && self.gpu_res.as_ref().is_some_and(|res| {
                res.output_w != 0 && tokens <= res.prefill.as_ref().map_or(0, |_| capacity(res))
            })
            && self.gpu_resident_usable(end - 1, kv)
            && (self.config.arch.is_gpt2() || (end <= self.rope.max_pos && self.rope.half != 0))
    }

    /// Grow (or lazily create) the speculative verification workspace.
    fn ensure_spec_batch(&mut self, rows: usize, entry_cap: usize) -> bool {
        let vocab = self.config.vocab_size;
        let hybrid_bytes = self.hybrid_delta_bytes();
        let Some(res) = self.gpu_res.as_mut() else {
            return false;
        };
        if res
            .spec
            .as_ref()
            .is_some_and(|spec| spec.rows >= rows && spec.entry_cap >= entry_cap)
        {
            return true;
        }
        if std::env::var_os("SILIEX_SPEC_DEBUG").is_some() {
            eprintln!(
                "[spec-verify] ensure_spec_batch reallocating rows={rows} entry_cap={entry_cap}"
            );
        }
        let Some(cuda) = self.backend.cuda_mut() else {
            return false;
        };
        let Some(ids) = cuda.alloc_dev(rows * 4) else {
            return false;
        };
        let Some(logits) = cuda.alloc_dev(rows * vocab * 4) else {
            return false;
        };
        let Some(scratch) = cuda.alloc_dev(rows * vocab.div_ceil(1024) * 8) else {
            return false;
        };
        let Some(entries) = cuda.alloc_dev(rows * entry_cap * 8) else {
            return false;
        };
        let Some(steps) = cuda.alloc_dev(16 * std::mem::size_of::<CudaDecodeStep>()) else {
            return false;
        };
        let snap = if hybrid_bytes == 0 {
            0
        } else {
            let Some(snap) = cuda.alloc_dev(hybrid_bytes) else {
                return false;
            };
            snap
        };
        let row_snaps = if hybrid_bytes == 0 {
            0
        } else {
            cuda.alloc_dev(8 * hybrid_bytes).unwrap_or(0)
        };
        res.spec = Some(CudaSpecBatch {
            rows,
            entry_cap,
            ids,
            logits,
            scratch,
            entries,
            steps,
            snap,
            snap_pos: 0,
            row_snaps,
        });
        true
    }

    /// Total recurrent state bytes (delta matrices plus conv history) of the
    /// resident hybrid layers.
    fn hybrid_delta_bytes(&self) -> usize {
        if !self.config.specialized_cpu() {
            return 0;
        }
        let Some(res) = self.gpu_res.as_ref() else {
            return 0;
        };
        let cfg = &self.config;
        let heads = cfg.ssm_time_step_rank;
        let dk = cfg.ssm_state_size;
        let channels = 2 * cfg.ssm_group_count * dk + cfg.ssm_inner_size;
        let per_layer = (heads * dk * dk + channels * (cfg.ssm_conv_kernel - 1)) * 4;
        res.layers.iter().filter(|gl| gl.delta.is_some()).count() * per_layer
    }

    /// Copy the recurrent state of every resident hybrid layer into the
    /// speculative workspace so a partially rejected block can roll it back.
    fn snapshot_hybrid_delta(&mut self) -> bool {
        // Reuse any existing workspace: `ensure_spec_batch(1, 1)` would shrink
        // a larger one (a smaller entry cap fails the grow-only guard and
        // reallocates), discarding rows a verification in flight depends on.
        let ready = self
            .gpu_res
            .as_ref()
            .and_then(|res| res.spec.as_ref())
            .is_some_and(|spec| spec.snap != 0);
        if !ready && !self.ensure_spec_batch(1, 1) {
            return false;
        }
        let (snap, delta_pos) = {
            let Some(res) = self.gpu_res.as_ref() else {
                return false;
            };
            let Some(spec) = res.spec.as_ref() else {
                return false;
            };
            (spec.snap, res.delta_pos)
        };
        if snap == 0 {
            return false;
        }
        let Some(cuda) = self.backend.cuda() else {
            return false;
        };
        if !cuda.sync_context() {
            return false;
        }
        let cfg = &self.config;
        let heads = cfg.ssm_time_step_rank;
        let dk = cfg.ssm_state_size;
        let channels = 2 * cfg.ssm_group_count * dk + cfg.ssm_inner_size;
        let state_bytes = heads * dk * dk * 4;
        let conv_bytes = channels * (cfg.ssm_conv_kernel - 1) * 4;
        let mut offset = 0u64;
        let ok = {
            let Some(res) = self.gpu_res.as_ref() else {
                return false;
            };
            res.layers
                .iter()
                .filter_map(|gl| gl.delta.as_ref())
                .all(|delta| {
                    let ok = cuda.copy_dev(snap + offset, delta.state, state_bytes)
                        && cuda.copy_dev(
                            snap + offset + state_bytes as u64,
                            delta.conv_state,
                            conv_bytes,
                        );
                    offset += (state_bytes + conv_bytes) as u64;
                    ok
                })
        };
        if let Some(res) = self.gpu_res.as_mut() {
            if let Some(spec) = res.spec.as_mut() {
                spec.snap_pos = delta_pos;
            }
        }
        ok
    }

    /// Restore the recurrent state snapshotted by `snapshot_hybrid_delta`.
    fn restore_hybrid_delta(&mut self) -> bool {
        let (snap, delta_pos) = {
            let Some(res) = self.gpu_res.as_ref() else {
                return false;
            };
            let Some(spec) = res.spec.as_ref() else {
                return false;
            };
            (spec.snap, spec.snap_pos)
        };
        if snap == 0 {
            return false;
        }
        let Some(cuda) = self.backend.cuda() else {
            return false;
        };
        if !cuda.sync_context() {
            return false;
        }
        let cfg = &self.config;
        let heads = cfg.ssm_time_step_rank;
        let dk = cfg.ssm_state_size;
        let channels = 2 * cfg.ssm_group_count * dk + cfg.ssm_inner_size;
        let state_bytes = heads * dk * dk * 4;
        let conv_bytes = channels * (cfg.ssm_conv_kernel - 1) * 4;
        let mut offset = 0u64;
        let ok = {
            let Some(res) = self.gpu_res.as_ref() else {
                return false;
            };
            res.layers
                .iter()
                .filter_map(|gl| gl.delta.as_ref())
                .all(|delta| {
                    let ok = cuda.copy_dev(delta.state, snap + offset, state_bytes)
                        && cuda.copy_dev(
                            delta.conv_state,
                            snap + offset + state_bytes as u64,
                            conv_bytes,
                        );
                    offset += (state_bytes + conv_bytes) as u64;
                    ok
                })
        };
        if ok {
            if let Some(res) = self.gpu_res.as_mut() {
                res.delta_pos = delta_pos;
            }
        }
        ok
    }

    /// Snapshot the recurrent state into per-row slot `slot` (the state as of
    /// row `slot`'s start) for the sequential greedy verify's exact rollback.
    fn snapshot_hybrid_delta_row(&mut self, slot: usize) -> bool {
        // Reuse any existing workspace: `ensure_spec_batch(1, 1)` would shrink
        // a larger one (see `snapshot_hybrid_delta`).
        let ready = self
            .gpu_res
            .as_ref()
            .and_then(|res| res.spec.as_ref())
            .is_some_and(|spec| spec.row_snaps != 0);
        if !ready && !self.ensure_spec_batch(1, 1) {
            return false;
        }
        let Some(base) = self
            .gpu_res
            .as_ref()
            .and_then(|res| res.spec.as_ref())
            .filter(|spec| spec.row_snaps != 0)
            .map(|spec| spec.row_snaps + slot as u64 * self.hybrid_delta_bytes() as u64)
        else {
            return false;
        };
        self.copy_hybrid_delta_packed(base, true, true)
    }

    /// Restore the recurrent state from per-row slot `slot`, rewinding the
    /// resident position to `pos`.
    fn restore_hybrid_delta_row(&mut self, slot: usize, pos: usize) -> bool {
        let Some(base) = self
            .gpu_res
            .as_ref()
            .and_then(|res| res.spec.as_ref())
            .filter(|spec| spec.row_snaps != 0)
            .map(|spec| spec.row_snaps + slot as u64 * self.hybrid_delta_bytes() as u64)
        else {
            return false;
        };
        if !self.copy_hybrid_delta_packed(base, false, false) {
            return false;
        }
        if let Some(res) = self.gpu_res.as_mut() {
            res.delta_pos = pos;
        }
        true
    }

    /// Copy the recurrent state of every delta layer between the layer
    /// buffers and a packed snapshot buffer at `base`; `to_snapshot` selects
    /// the direction. `asynchronous` issues stream-ordered copies that the
    /// caller may enqueue between kernel launches without host
    /// synchronization.
    fn copy_hybrid_delta_packed(
        &mut self,
        base: u64,
        to_snapshot: bool,
        asynchronous: bool,
    ) -> bool {
        let Some(cuda) = self.backend.cuda() else {
            return false;
        };
        if !asynchronous && !cuda.sync_context() {
            return false;
        }
        let cfg = &self.config;
        let heads = cfg.ssm_time_step_rank;
        let dk = cfg.ssm_state_size;
        let channels = 2 * cfg.ssm_group_count * dk + cfg.ssm_inner_size;
        let state_bytes = heads * dk * dk * 4;
        let conv_bytes = channels * (cfg.ssm_conv_kernel - 1) * 4;
        let mut offset = 0u64;
        let copy = |dst: u64, src: u64, bytes: usize| {
            if asynchronous {
                cuda.copy_dev_async(dst, src, bytes)
            } else {
                cuda.copy_dev(dst, src, bytes)
            }
        };
        let ok = {
            let Some(res) = self.gpu_res.as_ref() else {
                return false;
            };
            res.layers
                .iter()
                .filter_map(|gl| gl.delta.as_ref())
                .all(|delta| {
                    let ok = if to_snapshot {
                        copy(base + offset, delta.state, state_bytes)
                            && copy(
                                base + offset + state_bytes as u64,
                                delta.conv_state,
                                conv_bytes,
                            )
                    } else {
                        copy(delta.state, base + offset, state_bytes)
                            && copy(
                                delta.conv_state,
                                base + offset + state_bytes as u64,
                                conv_bytes,
                            )
                    };
                    offset += (state_bytes + conv_bytes) as u64;
                    ok
                })
        };
        ok
    }

    /// Sequential greedy verification through the exact single-token kernel
    /// path: every row runs the same kernel sequence (direct enqueue, no CUDA
    /// graph, no synchronization between rows) a standard greedy generation
    /// step uses, so each row's logits are bit-identical to plain generation.
    /// The penalty and argmax reductions run on the device with the same IEEE
    /// f32 arithmetic and first-index tie rule as the CPU sampler, so the
    /// reduced ids equal the choices a standard greedy run would make. Only
    /// `[u32; rows]` crosses back to the host, once per block.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn cuda_spec_verify_sequential(
        &mut self,
        tokens: &[u32],
        start: usize,
        kv: &mut KvCache,
        penalty: Option<&SpecPenalty>,
        windows: &[&[u32]],
    ) -> Result<Option<SpecVerify>> {
        let rows = tokens.len();
        if rows == 0 || rows > 8 || !self.cuda_spec_verify_ready(rows, start, kv) {
            return Ok(None);
        }
        let vocab = self.config.vocab_size;
        let entry_cap = penalty.map_or(0, |penalty| penalty.entry_cap(vocab));
        if !self.ensure_spec_batch(rows, entry_cap) {
            return Ok(None);
        }
        self.prepare_resident_cache(kv)?;
        // Hybrid models snapshot the recurrent state before every row (one
        // stream-ordered copy each) so a partial rejection can roll back
        // without replaying the committed prefix. The block-start snapshot
        // also gives every failure path a clean rollback.
        let hybrid = self.config.specialized_cpu();
        if hybrid && !self.snapshot_hybrid_delta() {
            return Ok(None);
        }
        let row_snaps = hybrid
            && self
                .gpu_res
                .as_ref()
                .and_then(|res| res.spec.as_ref())
                .is_some_and(|spec| spec.row_snaps != 0);
        // Pack every row's penalty window up front; one upload serves the
        // whole block.
        let row_entries: Vec<Vec<u8>> = penalty
            .map(|penalty| {
                windows
                    .iter()
                    .take(rows)
                    .map(|window| penalty.pack(window, vocab))
                    .collect()
            })
            .unwrap_or_default();
        if penalty.is_some() {
            let mut packed = vec![0u8; rows * entry_cap * 8];
            for (i, entries) in row_entries.iter().enumerate() {
                packed[i * entry_cap * 8..i * entry_cap * 8 + entries.len()]
                    .copy_from_slice(entries);
            }
            let Some(entries) = self
                .gpu_res
                .as_ref()
                .and_then(|res| res.spec.as_ref())
                .map(|spec| spec.entries)
                .filter(|&ptr| ptr != 0)
            else {
                return Ok(None);
            };
            let Some(cuda) = self.backend.cuda_mut() else {
                return Ok(None);
            };
            if !cuda.htod_bytes(entries, &packed) {
                return Ok(None);
            }
        }
        let mut failed = false;
        let mut result: Vec<u32> = Vec::with_capacity(rows);
        for j in 0..rows {
            if row_snaps && !self.snapshot_hybrid_delta_row(j) {
                failed = true;
                break;
            }
            match self.forward_cuda_step(tokens[j], start + j, kv, true, true, usize::MAX) {
                Ok(true) => {}
                Ok(false) => {
                    failed = true;
                    break;
                }
                Err(error) => {
                    let _ = self.rollback_hybrid_verify(kv, start, hybrid);
                    return Err(error);
                }
            }
            let (logits, argmax, entries) = {
                let Some(res) = self.gpu_res.as_ref() else {
                    failed = true;
                    break;
                };
                let Some(spec) = res.spec.as_ref() else {
                    failed = true;
                    break;
                };
                (res.logits, res.argmax, spec.entries)
            };
            let Some(cuda) = self.backend.cuda() else {
                failed = true;
                break;
            };
            let mut ok = true;
            if let Some(penalty) = penalty {
                let count = row_entries[j].len() / 8;
                if count > 0 {
                    ok = cuda.launch_spec_penalty(
                        logits,
                        entries + j as u64 * (entry_cap * 8) as u64,
                        count as u32,
                        penalty.repeat_penalty,
                        penalty.frequency_penalty,
                        penalty.presence_penalty,
                    );
                }
            }
            ok = ok && cuda.launch_argmax(argmax, logits, vocab as u32);
            if !ok {
                failed = true;
                break;
            }
            // One reduced id per row; a row whose choice disagrees with the
            // next proposal ends the block, so the rows after the first
            // mismatch are never launched.
            let Some(choice) = cuda.read_token(argmax) else {
                failed = true;
                break;
            };
            result.push(choice);
            if choice as usize >= vocab || (j + 1 < rows && choice != tokens[j + 1]) {
                // The committed prefix includes this row, so capture its
                // end state ("before row j+1") before stopping; the walk's
                // rollback restores exactly this snapshot.
                if row_snaps && j + 1 < rows && !self.snapshot_hybrid_delta_row(j + 1) {
                    failed = true;
                }
                break;
            }
        }
        if failed {
            if !self.rollback_hybrid_verify(kv, start, hybrid) {
                return Err(SiliexError("CUDA recurrent rollback failed".into()));
            }
            return Ok(None);
        }
        Ok(Some(SpecVerify::Ids(result)))
    }

    /// Roll the recurrent state and KV cursor back to the start of an
    /// aborted sequential verification.
    fn rollback_hybrid_verify(&mut self, kv: &mut KvCache, start: usize, hybrid: bool) -> bool {
        if hybrid && !self.restore_hybrid_delta() {
            return false;
        }
        kv.truncate(start);
        true
    }

    /// Verify one speculative block in a single batched device pass. Row `j`
    /// holds the target logits for the token at position `start + j`; greedy
    /// verification reads back only `[u32; rows]`, stochastic verification one
    /// full-vocab row per token. `windows[j]` is the penalty history of row `j`
    /// (only consulted when `penalty` is set and `greedy` is true).
    pub(crate) fn cuda_spec_verify(
        &mut self,
        tokens: &[u32],
        start: usize,
        kv: &mut KvCache,
        greedy: bool,
        penalty: Option<&SpecPenalty>,
        windows: &[&[u32]],
    ) -> Result<Option<SpecVerify>> {
        let rows = tokens.len();
        let vocab = self.config.vocab_size;
        let entry_cap = penalty.map_or(0, |penalty| penalty.entry_cap(vocab));
        if std::env::var_os("SILIEX_SPEC_DEBUG").is_some() {
            let current = self
                .gpu_res
                .as_ref()
                .and_then(|res| res.spec.as_ref())
                .map(|spec| (spec.rows, spec.entry_cap, spec.logits));
            eprintln!(
                "[spec-verify] rows={rows} entry_cap={entry_cap} workspace={current:?} ready={}",
                self.cuda_spec_verify_ready(tokens.len(), start, kv)
            );
        }
        if !self.cuda_spec_verify_ready(tokens.len(), start, kv) {
            return Ok(None);
        }
        if !self.ensure_spec_batch(rows, entry_cap) {
            return Ok(None);
        }
        self.prepare_resident_cache(kv)?;
        self.prepare_cuda_delta_prefix(kv, start)?;
        // Hybrid (qwen35/plamo3) layers only advance recurrent state through
        // the batched prefill path; snapshot it first so a partially rejected
        // block can roll back. Dense architectures use the decode-batch
        // kernels with per-row positions in the shared cache, which match the
        // greedy step kernels far more closely than the MMA prefill path.
        let hybrid = self.config.specialized_cpu();
        let cache = self
            .gpu_res
            .as_ref()
            .ok_or_else(|| SiliexError("CUDA resident state is unavailable".into()))?
            .cache_for(kv);
        if hybrid && !self.snapshot_hybrid_delta() {
            return Ok(None);
        }
        let device_steps = if hybrid {
            0
        } else {
            let mut steps = [CudaDecodeStep::default(); 16];
            for (j, &token) in tokens.iter().enumerate() {
                steps[j] = CudaDecodeStep {
                    token,
                    pos: (start + j) as u32,
                    cache,
                };
            }
            let padded = if rows <= 4 { 4 } else { 8 };
            for j in rows..padded {
                steps[j] = steps[j % rows.max(1)];
            }
            let step_bytes = unsafe {
                // All record fields are initialized and the ABI has no padding.
                std::slice::from_raw_parts(
                    steps.as_ptr().cast(),
                    padded * std::mem::size_of::<CudaDecodeStep>(),
                )
            };
            let Some(device_steps) = self
                .gpu_res
                .as_ref()
                .and_then(|res| res.spec.as_ref())
                .map(|spec| spec.steps)
                .filter(|&ptr| ptr != 0)
            else {
                return Ok(None);
            };
            let Some(cuda) = self.backend.cuda_mut() else {
                return Ok(None);
            };
            if !cuda.htod_bytes(device_steps, step_bytes) {
                return Ok(None);
            }
            device_steps
        };
        {
            let attention = if hybrid {
                CudaBatchAttention::Prefill { cache, start }
            } else {
                CudaBatchAttention::Decode {
                    steps: device_steps,
                }
            };
            let mut ok = self.enqueue_cuda_batch(tokens, attention, CudaBatchLogits::All, true)?;
            if !ok && std::env::var_os("SILIEX_SPEC_DEBUG").is_some() {
                eprintln!("[spec-verify] enqueue_cuda_batch returned false (rows={rows}, hybrid={hybrid})");
            }
            let Some(cuda) = self.backend.cuda_mut() else {
                return Ok(None);
            };
            let Some(res) = self.gpu_res.as_ref() else {
                return Ok(None);
            };
            let Some(work) = res.prefill.as_ref() else {
                return Ok(None);
            };
            let Some(spec) = res.spec.as_ref() else {
                return Ok(None);
            };
            let n_embd = self.config.n_embd as u32;
            let eps = self.config.norm_eps;
            let row_bytes = (vocab * 4) as u64;
            // The single-token greedy path projects the LM head with the same
            // norm+gemv kernels, so a verified argmax matches a plain step.
            for i in 0..rows {
                let hidden = work.x + (i * self.config.n_embd) as u64 * 4;
                ok =
                    ok && cuda.launch_norm_q8_1(
                        res.xb,
                        res.x_q8,
                        hidden,
                        res.output_norm,
                        res.output_norm_bias,
                        n_embd,
                        eps,
                        1,
                    ) && cuda.launch_gemv_dev(
                        spec.logits + i as u64 * row_bytes,
                        res.output_w,
                        self.output.dtype(),
                        self.output.rows(),
                        self.output.cols(),
                        res.xb,
                        res.x_q8,
                        0,
                    );
            }
            if let Some(penalty) = penalty.filter(|_| greedy) {
                let stride = (entry_cap * 8) as u64;
                let row_entries: Vec<Vec<u8>> = windows
                    .iter()
                    .take(rows)
                    .map(|window| penalty.pack(window, vocab))
                    .collect();
                let mut packed = vec![0u8; rows * entry_cap * 8];
                for (i, entries) in row_entries.iter().enumerate() {
                    packed[i * entry_cap * 8..i * entry_cap * 8 + entries.len()]
                        .copy_from_slice(entries);
                }
                ok = ok && cuda.htod_bytes(spec.entries, &packed);
                for (i, entries) in row_entries.iter().enumerate() {
                    ok = ok
                        && cuda.launch_spec_penalty(
                            spec.logits + i as u64 * row_bytes,
                            spec.entries + i as u64 * stride,
                            (entries.len() / 8) as u32,
                            penalty.repeat_penalty,
                            penalty.frequency_penalty,
                            penalty.presence_penalty,
                        );
                }
            }
            let result = if greedy {
                ok = ok
                    && cuda.launch_argmax_batch(
                        spec.ids,
                        spec.scratch,
                        spec.logits,
                        vocab as u32,
                        rows as u32,
                    );
                let mut ids = vec![0u32; rows];
                ok = ok && cuda.read_tokens(&mut ids, spec.ids);
                ok.then_some(SpecVerify::Ids(ids))
            } else {
                let mut logits = vec![0.0; rows * vocab];
                ok = ok && cuda.finish_logits(&mut logits, spec.logits);
                ok.then_some(SpecVerify::Logits(logits))
            };
            match result {
                Some(result) => {
                    for (i, &token) in tokens.iter().enumerate() {
                        kv.record_token(start + i, token);
                    }
                    Ok(Some(result))
                }
                None => {
                    if std::env::var_os("SILIEX_SPEC_DEBUG").is_some() {
                        eprintln!("[spec-verify] batch aborted (greedy={greedy}, rows={rows})");
                    }
                    Err(SiliexError("CUDA speculative verify launch failed".into()))
                }
            }
        }
    }

    fn try_init_opencl_resident(&mut self) {
        let Some(ocl) = self.backend.opencl_mut() else {
            return;
        };
        let mut budget = ocl.available_vram();
        let max_alloc = ocl.max_alloc_bytes();
        while let Some(plan) = self.resident_plan(true, budget, max_alloc) {
            if std::env::var_os("SILIEX_OPENCL_DEBUG").is_some() {
                eprintln!(
                    "[opencl] resident plan layers={}/{} context={} bytes={} output={}",
                    plan.layers, self.config.n_layer, plan.context, plan.bytes, plan.device_output
                );
            }
            if let Some(res) = self.build_opencl_resident(plan) {
                self.ocl_res = Some(res);
                return;
            }
            if std::env::var_os("SILIEX_OPENCL_DEBUG").is_some() {
                eprintln!("[opencl] resident build failed");
            }
            if let Some(backend) = self.backend.opencl_mut() {
                backend.reset_resident();
            }
            budget = plan.bytes.saturating_mul(7) / 8;
        }
    }

    fn build_opencl_resident(&mut self, plan: ResidentPlan) -> Option<OpenClResidentState> {
        let max_alloc = self.backend.opencl_mut()?.max_alloc_bytes();
        let device_embedding = plan.device_output && self.supports_device_embedding(max_alloc);
        let ocl = self.backend.opencl_mut()?;
        let q_dim = self.config.n_head * self.config.head_dim;
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        let max_seq = plan.context;
        let kv_bytes = plan.layers * kv_dim * max_seq * 2;
        let full = plan.device_output;
        let rope_elements = max_seq * self.rope.half;
        let batch = OPENCL_PREFILL_BATCH;
        let mut res = OpenClResidentState {
            max_seq,
            x: ocl.alloc_dev(batch * self.config.n_embd * 4)?,
            xb: ocl.alloc_dev(batch * self.config.n_embd * 4)?,
            xb2: ocl.alloc_dev(batch * q_dim * 4)?,
            quant: ocl.alloc_dev(
                batch
                    * self
                        .config
                        .n_ff
                        .max(q_dim)
                        .max(self.config.n_embd)
                        .div_ceil(32)
                    * Q8_1_BYTES,
            )?,
            qkv: if self.layers[..plan.layers].iter().any(|l| l.wqkv.is_some()) {
                ocl.alloc_dev(batch * (q_dim + 2 * kv_dim) * 4)?
            } else {
                0
            },
            q: ocl.alloc_dev(batch * q_dim * 4)?,
            k: ocl.alloc_dev(batch * kv_dim * 4)?,
            v: ocl.alloc_dev(batch * kv_dim * 4)?,
            hb: ocl.alloc_dev(2 * batch * self.config.n_ff * 4)?,
            hb2: ocl.alloc_dev(batch * self.config.n_ff * 4)?,
            flash_partial: ocl.alloc_dev(OpenClBackend::flash_scratch_bytes(
                self.config.n_head,
                self.config.head_dim,
                max_seq,
                batch,
            ))?,
            logits: if full {
                ocl.alloc_dev(self.config.vocab_size * 4)?
            } else {
                0
            },
            argmax: if full { ocl.alloc_dev(4)? } else { 0 },
            argmax_ids: if full {
                ocl.alloc_dev(ARGMAX_GROUPS * 4)?
            } else {
                0
            },
            argmax_vals: if full {
                ocl.alloc_dev(ARGMAX_GROUPS * 4)?
            } else {
                0
            },
            k_cache: 0,
            v_cache: 0,
            rope_cos: ocl.upload_f32_vec(&self.rope.cos_tab[..rope_elements])?,
            rope_sin: ocl.upload_f32_vec(&self.rope.sin_tab[..rope_elements])?,
            output_norm: if full {
                ocl.upload_f32_vec(&self.output_norm)?
            } else {
                0
            },
            output_norm_bias: if full && self.config.arch.is_gpt2() {
                ocl.upload_f32_vec(&self.output_norm_bias)?
            } else {
                0
            },
            output_w: if full {
                ocl.get_or_upload_weight(&self.output)?
            } else {
                0
            },
            tok_embd: 0,
            pos_embd: 0,
            layers: Vec::with_capacity(plan.layers),
        };
        if device_embedding {
            res.tok_embd = ocl.get_or_upload_weight(&self.tok_embd)?;
            if let Some(position) = &self.pos_embd {
                res.pos_embd = if position.dtype() == DType::F32 {
                    ocl.get_or_upload_weight(position)?
                } else {
                    let mut table = vec![0.0; max_seq.min(position.rows()) * position.cols()];
                    for (pos, row) in table.chunks_exact_mut(position.cols()).enumerate() {
                        lookup_row(position, pos, row).ok()?;
                    }
                    ocl.upload_f32_vec(&table)?
                };
            }
        }
        for lw in &self.layers[..plan.layers] {
            let gate = lw.ffn_gate.as_ref();
            let pair = gate
                .filter(|_| lw.ffn_up_bias.is_empty())
                .and_then(|gate| ocl.upload_weight_pair(gate, &lw.ffn_up));
            let (ffn_gate, ffn_up) = match pair {
                Some(packed) => (packed, 0),
                None => {
                    let ffn_gate = match gate {
                        Some(gate) => ocl.get_or_upload_weight(gate)?,
                        None => 0,
                    };
                    (ffn_gate, ocl.get_or_upload_weight(&lw.ffn_up)?)
                }
            };
            let mut layer = OpenClResidentLayer {
                attn_norm: ocl.upload_f32_vec(&lw.attn_norm)?,
                attn_norm_bias: ocl.upload_f32_vec(&lw.attn_norm_bias)?,
                wqkv: 0,
                wq: 0,
                wk: 0,
                wv: 0,
                wqkv_bias: ocl.upload_f32_vec(&lw.wqkv_bias)?,
                q_norm: ocl.upload_f32_vec(&lw.q_norm)?,
                k_norm: ocl.upload_f32_vec(&lw.k_norm)?,
                bq: ocl.upload_f32_vec(&lw.bq)?,
                bk: ocl.upload_f32_vec(&lw.bk)?,
                bv: ocl.upload_f32_vec(&lw.bv)?,
                wo: ocl.get_or_upload_weight(&lw.wo)?,
                wo_bias: ocl.upload_f32_vec(&lw.bo)?,
                ffn_norm: ocl.upload_f32_vec(&lw.ffn_norm)?,
                ffn_norm_bias: ocl.upload_f32_vec(&lw.ffn_norm_bias)?,
                ffn_gate,
                ffn_up,
                ffn_up_bias: ocl.upload_f32_vec(&lw.ffn_up_bias)?,
                ffn_down: ocl.get_or_upload_weight(&lw.ffn_down)?,
                ffn_down_bias: ocl.upload_f32_vec(&lw.ffn_down_bias)?,
            };
            if let Some(w) = &lw.wqkv {
                layer.wqkv = ocl.get_or_upload_weight(w)?;
            } else {
                let [wq, wk, wv] = lw.split_qkv()?;
                layer.wq = ocl.get_or_upload_weight(wq)?;
                layer.wk = ocl.get_or_upload_weight(wk)?;
                layer.wv = ocl.get_or_upload_weight(wv)?;
            }
            res.layers.push(layer);
        }
        res.k_cache = ocl.alloc_dev(kv_bytes)?;
        res.v_cache = ocl.alloc_dev(kv_bytes)?;
        ocl.try_migrate_resident().then_some(res)
    }

    fn opencl_resident_usable(&self, pos: usize, kv: &KvCache) -> bool {
        self.ocl_res
            .as_ref()
            .is_some_and(|g| !kv.cpu_only() && pos < kv.max_seq() && kv.max_seq() <= g.max_seq)
    }

    /// Run one token entirely on the device. Prefill uses the same layer
    /// sequence with workspace for multiple tokens.
    pub fn forward_opencl_resident(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        need_logits: bool,
    ) -> Result<bool> {
        self.prepare_resident_cache(kv)?;
        self.prefill_opencl_resident(&[token], pos, kv, need_logits)
    }

    fn prefill_opencl_resident(
        &mut self,
        tokens: &[u32],
        pos: usize,
        kv: &mut KvCache,
        need_logits: bool,
    ) -> Result<bool> {
        let batch = tokens.len();
        if batch == 0
            || batch > OPENCL_PREFILL_BATCH
            || !self.opencl_resident_usable(pos + batch - 1, kv)
            || tokens.iter().any(|&id| id as usize >= self.tok_embd.rows())
        {
            return Ok(false);
        }
        let cfg = &self.config;
        let hd = cfg.head_dim;
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let nh = cfg.n_head;
        let nhkv = cfg.n_head_kv;
        let eps = cfg.norm_eps;
        let window = cfg.sliding_window;
        let rope_half = if pos < self.rope.max_pos {
            self.rope.half
        } else {
            0
        };
        let neox = cfg.arch.uses_neox_rope();
        let scale = 1.0 / (hd as f32).sqrt();
        let host_embed = self.ocl_res.as_ref().is_some_and(|res| res.tok_embd == 0)
            || std::env::var_os("SILIEX_OCL_HOST_EMBED").is_some();
        let mut host_x = Vec::new();
        if host_embed {
            host_x.resize(batch * n_embd, 0.0);
            for (i, (&token, x)) in tokens
                .iter()
                .zip(host_x.chunks_exact_mut(n_embd))
                .enumerate()
            {
                self.embed_token(token, pos + i, x)?;
            }
        }
        let Some(ocl) = self.backend.opencl_mut() else {
            return Ok(false);
        };
        let Some(res) = self.ocl_res.as_ref() else {
            return Ok(false);
        };
        let embedded = if host_embed {
            ocl.write_f32_buffer(res.x, &host_x)
        } else {
            ocl.launch_embed(res.x, res.tok_embd, self.tok_embd.dtype(), tokens, n_embd)
                && (res.pos_embd == 0
                    || ocl.launch_add_pos_emb(res.x, res.pos_embd, n_embd, batch, pos))
        };
        if !embedded {
            return Ok(false);
        }

        // The in-order queue lets projections and attention reuse this workspace.
        let gemm_scratch = (
            res.flash_partial,
            OpenClBackend::flash_scratch_bytes(nh, hd, res.max_seq, OPENCL_PREFILL_BATCH),
        );
        for (l, (lw, gl)) in self.layers.iter().zip(&res.layers).enumerate() {
            let project = |out, weight, w: &TensorView, input, bias, residual| {
                ocl.project(
                    out,
                    weight,
                    w.dtype(),
                    w.rows(),
                    w.cols(),
                    input,
                    res.quant,
                    bias,
                    residual,
                    batch,
                    w.cols(),
                    gemm_scratch,
                )
            };
            let normed = if self.config.arch.is_gpt2() {
                ocl.launch_layernorm(
                    res.xb,
                    res.quant,
                    res.x,
                    gl.attn_norm,
                    gl.attn_norm_bias,
                    n_embd,
                    eps,
                    0,
                    batch,
                )
            } else {
                ocl.launch_rmsnorm(
                    res.xb,
                    res.quant,
                    res.x,
                    gl.attn_norm,
                    n_embd,
                    eps,
                    0,
                    batch,
                )
            };
            if !normed {
                return Ok(false);
            }
            let qkv = if let Some(w) = &lw.wqkv {
                project(res.qkv, gl.wqkv, w, res.xb, gl.wqkv_bias, 0)
                    && ocl.split_qkv([res.q, res.k, res.v], res.qkv, nh * hd, nhkv * hd, batch)
            } else {
                let [wq, wk, wv] = lw
                    .split_qkv()
                    .ok_or_else(|| SiliexError("missing QKV projection weights".into()))?;
                (batch == 1)
                    .then(|| {
                        ocl.project_qkv_k(
                            res.quant,
                            [
                                (res.q, gl.wq, gl.bq, wq),
                                (res.k, gl.wk, gl.bk, wk),
                                (res.v, gl.wv, gl.bv, wv),
                            ],
                        )
                    })
                    .flatten()
                    .unwrap_or_else(|| {
                        project(res.q, gl.wq, wq, res.xb, gl.bq, 0)
                            && project(res.k, gl.wk, wk, res.xb, gl.bk, 0)
                            && project(res.v, gl.wv, wv, res.xb, gl.bv, 0)
                    })
            };
            let attn_quant = if OpenClBackend::uses_quantized_activation(lw.wo.dtype()) {
                res.quant
            } else {
                0
            };
            if !(qkv
                && ocl.launch_qk_norm(
                    res.q,
                    gl.q_norm,
                    res.k,
                    gl.k_norm,
                    hd,
                    eps,
                    batch * nh,
                    batch * nhkv,
                )
                && ocl.launch_rope_kv_write(
                    res.q,
                    res.k,
                    res.v,
                    res.k_cache,
                    res.v_cache,
                    res.rope_cos,
                    res.rope_sin,
                    l,
                    pos,
                    nh,
                    nhkv,
                    hd,
                    rope_half,
                    neox,
                    res.max_seq,
                    batch,
                )
                && ocl.launch_flash(
                    res.xb2,
                    attn_quant,
                    res.flash_partial,
                    res.q,
                    res.k_cache,
                    res.v_cache,
                    l,
                    pos,
                    window,
                    nh,
                    nhkv,
                    res.max_seq,
                    hd,
                    scale,
                    batch,
                )
                && project(res.x, gl.wo, &lw.wo, res.xb2, gl.wo_bias, res.x)
                && (if self.config.arch.is_gpt2() {
                    ocl.launch_layernorm(
                        res.xb,
                        res.quant,
                        res.x,
                        gl.ffn_norm,
                        gl.ffn_norm_bias,
                        n_embd,
                        eps,
                        0,
                        batch,
                    )
                } else {
                    ocl.launch_rmsnorm(res.xb, res.quant, res.x, gl.ffn_norm, n_embd, eps, 0, batch)
                }))
            {
                return Ok(false);
            }

            let gpt2 = self.config.arch.is_gpt2();
            let packed = gl.ffn_up == 0;
            let projected = if gpt2 {
                project(res.hb2, gl.ffn_up, &lw.ffn_up, res.xb, gl.ffn_up_bias, 0)
                    && ocl.launch_gelu_q8_1(res.hb2, res.quant, n_ff, batch)
            } else if packed {
                let wg = lw
                    .ffn_gate
                    .as_ref()
                    .ok_or_else(|| SiliexError("missing FFN gate weights".into()))?;
                ocl.project(
                    res.hb,
                    gl.ffn_gate,
                    wg.dtype(),
                    2 * wg.rows(),
                    wg.cols(),
                    res.xb,
                    res.quant,
                    0,
                    0,
                    batch,
                    wg.cols(),
                    gemm_scratch,
                )
            } else {
                let wg = lw
                    .ffn_gate
                    .as_ref()
                    .ok_or_else(|| SiliexError("missing FFN gate weights".into()))?;
                project(res.hb, gl.ffn_gate, wg, res.xb, 0, 0)
                    && project(res.hb2, gl.ffn_up, &lw.ffn_up, res.xb, gl.ffn_up_bias, 0)
            };
            let (ffn_src, ffn_stride) = if gpt2 {
                (res.hb2, n_ff)
            } else if packed {
                (res.hb, 2 * n_ff)
            } else {
                (res.hb, n_ff)
            };
            if !(projected
                && (gpt2 || ocl.launch_silu_mul(res.hb, res.hb2, res.quant, n_ff, batch, packed))
                && ocl.project(
                    res.x,
                    gl.ffn_down,
                    lw.ffn_down.dtype(),
                    lw.ffn_down.rows(),
                    lw.ffn_down.cols(),
                    ffn_src,
                    res.quant,
                    gl.ffn_down_bias,
                    res.x,
                    batch,
                    ffn_stride,
                    gemm_scratch,
                ))
            {
                return Ok(false);
            }
        }
        if need_logits && res.output_w != 0 {
            let final_norm = if self.config.arch.is_gpt2() {
                ocl.launch_layernorm(
                    res.xb,
                    res.quant,
                    res.x,
                    res.output_norm,
                    res.output_norm_bias,
                    n_embd,
                    eps,
                    batch - 1,
                    1,
                )
            } else {
                ocl.launch_rmsnorm(
                    res.xb,
                    res.quant,
                    res.x,
                    res.output_norm,
                    n_embd,
                    eps,
                    batch - 1,
                    1,
                )
            };
            if !final_norm
                || !ocl.project(
                    res.logits,
                    res.output_w,
                    self.output.dtype(),
                    self.output.rows(),
                    self.output.cols(),
                    res.xb,
                    res.quant,
                    0,
                    0,
                    1,
                    n_embd,
                    gemm_scratch,
                )
            {
                return Ok(false);
            }
        }
        for (i, &token) in tokens.iter().enumerate() {
            kv.record_token(pos + i, token);
        }
        Ok(true)
    }

    pub fn forward_opencl_resident_argmax(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
    ) -> Result<Option<u32>> {
        if !self.ocl_res.as_ref().is_some_and(|res| res.output_w != 0) {
            return Ok(None);
        }
        if !self.forward_opencl_resident(token, pos, kv, true)? {
            return Ok(None);
        }
        let Some(ocl) = self.backend.opencl_mut() else {
            return Ok(None);
        };
        let Some(res) = self.ocl_res.as_ref() else {
            return Ok(None);
        };
        Ok(ocl.finish_argmax(
            res.argmax,
            res.argmax_ids,
            res.argmax_vals,
            res.logits,
            self.config.vocab_size as u32,
        ))
    }

    fn embed_token_into_hidden(&mut self, token: u32, pos: usize) -> Result<()> {
        if self.config.specialized_cpu() {
            lookup_row(&self.tok_embd, token as usize, &mut self.x)?;
            self.x
                .iter_mut()
                .for_each(|x| *x *= self.config.embedding_scale);
            if !self.input_norm.is_empty() {
                norm_cpu(
                    &mut self.xb,
                    &self.x,
                    &self.input_norm,
                    &self.input_norm_bias,
                    &self.config,
                );
                self.x.copy_from_slice(&self.xb);
            }
            if let Some(pe) = &self.pos_embd {
                lookup_row(pe, pos, &mut self.xb)?;
                vec_add(&mut self.x, &self.xb);
            }
            return Ok(());
        }
        embed_token_impl(
            &self.tok_embd,
            self.pos_embd.as_ref(),
            self.config.arch,
            self.config.n_embd,
            token,
            pos,
            &mut self.x,
            &mut self.xb,
        )
    }

    fn embed_token(&mut self, token: u32, pos: usize, dst: &mut [f32]) -> Result<()> {
        embed_token_impl(
            &self.tok_embd,
            self.pos_embd.as_ref(),
            self.config.arch,
            self.config.n_embd,
            token,
            pos,
            dst,
            &mut self.xb,
        )
    }

    fn run_layer_range(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        start_l: usize,
        end_l: usize,
    ) -> Result<()> {
        if self.config.specialized_cpu() {
            let result = self.run_cpu_layers(token, pos, kv, start_l, end_l, true);
            if result.is_err() && self.config.recurrent_layers.iter().any(|&r| r) {
                kv.invalidate_recurrent();
            }
            return result;
        }
        let is_gpt2 = self.config.arch.is_gpt2();
        let neox = self.config.arch.uses_neox_rope();
        let q_dim = self.config.n_head * self.config.head_dim;
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        let hd = self.config.head_dim;

        let mut profile = crate::cpu_profile::Stamp::new();
        for l in start_l..end_l.min(self.config.n_layer) {
            {
                let lw = &self.layers[l];
                if is_gpt2 || !lw.attn_norm_bias.is_empty() {
                    layer_norm(
                        &mut self.xb,
                        &self.x,
                        &lw.attn_norm,
                        opt(&lw.attn_norm_bias),
                        self.config.norm_eps,
                    );
                } else {
                    rms_norm(&mut self.xb, &self.x, &lw.attn_norm, self.config.norm_eps);
                }
                profile.mark("RMSNorm/residual");
                project_qkv(
                    &mut self.backend,
                    lw,
                    &self.xb,
                    &mut self.qkv,
                    &mut self.q,
                    &mut self.k,
                    &mut self.v,
                    q_dim,
                    kv_dim,
                )?;
                profile.mark("QKV");

                rms_norm_heads(
                    &mut self.q,
                    &lw.q_norm,
                    hd,
                    self.config.norm_eps,
                    &mut self.norm_tmp,
                );
                rms_norm_heads(
                    &mut self.k,
                    &lw.k_norm,
                    hd,
                    self.config.norm_eps,
                    &mut self.norm_tmp,
                );
            }

            let window = self.config.layer_sliding_window(l);
            let rope = self
                .rope_local
                .as_ref()
                .filter(|_| window > 0)
                .unwrap_or(&self.rope);
            if !is_gpt2 && rope.half > 0 && pos < rope.max_pos {
                let off = pos * rope.half;
                let cr = &rope.cos_tab[off..off + rope.half];
                let sr = &rope.sin_tab[off..off + rope.half];
                rope_inplace_cached(&mut self.q, self.config.n_head, hd, rope.half, cr, sr, neox);
                rope_inplace_cached(
                    &mut self.k,
                    self.config.n_head_kv,
                    hd,
                    rope.half,
                    cr,
                    sr,
                    neox,
                );
            }

            kv.append(l, pos, &self.k, &self.v);
            profile.mark("RoPE/KV write");
            kv.attend_batch_scaled(
                &self.backend.cpu.pool,
                l,
                pos,
                self.config.n_head,
                window,
                &self.q[..q_dim],
                &mut self.xb2[..q_dim],
                self.config.attn_logit_softcapping,
                self.config.attention_scale,
            );
            profile.mark("Attention");
            {
                let lw = &self.layers[l];
                matmul_vec(
                    &mut self.backend,
                    &mut self.xb,
                    &lw.wo,
                    &self.xb2,
                    opt(&lw.bo),
                )?;
                profile.mark("Wo");
                if !lw.post_attention_norm.is_empty() {
                    rms_norm_in_place(&mut self.xb, &lw.post_attention_norm, self.config.norm_eps);
                }
                vec_add(&mut self.x, &self.xb);

                if is_gpt2 || !lw.ffn_norm_bias.is_empty() {
                    layer_norm(
                        &mut self.xb,
                        &self.x,
                        &lw.ffn_norm,
                        opt(&lw.ffn_norm_bias),
                        self.config.norm_eps,
                    );
                } else {
                    rms_norm(&mut self.xb, &self.x, &lw.ffn_norm, self.config.norm_eps);
                }
                profile.mark("RMSNorm/residual");
                if let Some(moe) = &lw.moe {
                    moe_ffn_one(
                        &mut self.backend,
                        &mut self.moe_cache,
                        &mut self.moe_scratch,
                        l,
                        moe,
                        &self.xb[..self.config.n_embd],
                        &mut self.xb2[..self.config.n_embd],
                        &mut self.hb,
                        &mut self.hb2,
                        self.config.arch,
                        self.config.n_expert_used,
                    )?;
                    self.xb[..self.config.n_embd].copy_from_slice(&self.xb2[..self.config.n_embd]);
                } else {
                    let fused = self.backend.cpu_only()
                        && !is_gpt2
                        && lw.ffn_norm_bias.is_empty()
                        && !self.config.arch.is_gemma()
                        && lw.ffn_gate.as_ref().is_some_and(|gate| {
                            self.backend.cpu.try_gated_ffn_k(
                                Some(gate),
                                &lw.ffn_up,
                                &lw.ffn_down,
                                &self.x,
                                &lw.ffn_norm,
                                self.config.norm_eps,
                                &mut self.hb,
                                &mut self.hb2,
                            )
                        });
                    if fused {
                        profile.mark("Gate+Up+activation");
                        self.backend.cpu.matmul_ffn_down_k(
                            &mut self.xb,
                            &lw.ffn_down,
                            opt(&lw.ffn_down_bias),
                        )?;
                    } else {
                        ffn_forward(
                            &mut self.backend,
                            lw,
                            &self.xb,
                            &mut self.hb,
                            &mut self.hb2,
                            self.config.arch,
                        )?;
                        profile.mark("Gate+Up+activation");
                        matmul_vec(
                            &mut self.backend,
                            &mut self.xb,
                            &lw.ffn_down,
                            &self.hb,
                            opt(&lw.ffn_down_bias),
                        )?;
                    }
                }
                profile.mark("Down");
                if !lw.post_ffw_norm.is_empty() {
                    rms_norm_in_place(&mut self.xb, &lw.post_ffw_norm, self.config.norm_eps);
                }
                vec_add(&mut self.x, &self.xb);
            }
        }

        let outw = self.output.clone();
        let fused = self.backend.cpu_only()
            && !is_gpt2
            && self.output_norm_bias.is_empty()
            && self.backend.cpu.try_matmul_rms_k(
                &mut self.logits,
                &outw,
                &self.x,
                &self.output_norm,
                self.config.norm_eps,
            );
        if !fused {
            if is_gpt2 || !self.output_norm_bias.is_empty() {
                layer_norm(
                    &mut self.xb,
                    &self.x,
                    &self.output_norm,
                    opt(&self.output_norm_bias),
                    self.config.norm_eps,
                );
            } else {
                rms_norm(
                    &mut self.xb,
                    &self.x,
                    &self.output_norm,
                    self.config.norm_eps,
                );
            }
            profile.mark("RMSNorm/residual");
            matmul_vec(&mut self.backend, &mut self.logits, &outw, &self.xb, None)?;
        }
        profile.mark("LM-head");
        sanitize_logits(&mut self.logits, self.config.final_logit_softcapping);
        kv.record_token(pos, token);
        Self::track_photon(&self.photon, &mut self.photon_stats, kv, &self.x)?;
        Ok(())
    }

    fn run_cpu_layers(
        &mut self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        start_layer: usize,
        end_layer: usize,
        project_logits: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let eps = cfg.norm_eps;
        let mut layer_inputs = Vec::new();
        if let Some(embedding) = &self.layer_embedding {
            let width = cfg.layer_embedding_dim;
            let total = width * cfg.n_layer;
            let mut token_embedding = vec![0.0; cfg.n_embd];
            lookup_row(&self.tok_embd, token as usize, &mut token_embedding)?;
            token_embedding
                .iter_mut()
                .for_each(|x| *x *= cfg.embedding_scale);
            layer_inputs = project_cpu(&mut self.backend, &embedding.model, &token_embedding, &[])?;
            if layer_inputs.len() != total
                || embedding.token.cols() != total
                || embedding.norm.len() != width
            {
                return Err(SiliexError("invalid per-layer embedding dimensions".into()));
            }
            let mut input = vec![0.0; total];
            lookup_row(&embedding.token, token as usize, &mut input)?;
            for layer_input in layer_inputs.chunks_exact_mut(width) {
                rms_norm_in_place(layer_input, &embedding.norm, eps * cfg.n_embd as f32);
            }
            for (p, t) in layer_inputs.iter_mut().zip(input) {
                *p = *p * std::f32::consts::FRAC_1_SQRT_2 + t;
            }
        }
        for (index, layer) in self
            .layers
            .iter()
            .enumerate()
            .take(end_layer)
            .skip(start_layer)
        {
            let cpu = layer.specialized.as_ref().expect("CPU layer weights");
            norm_cpu(
                &mut self.xb,
                &self.x,
                &layer.attn_norm,
                &layer.attn_norm_bias,
                cfg,
            );
            let expert_residual = if cfg.arch_str == "arctic" && layer.moe.is_some() {
                Some(self.x.clone())
            } else {
                None
            };
            let ffn_input = if cpu.attn_norm_alt.is_empty() {
                None
            } else {
                Some(self.xb.clone())
            };
            if ffn_input.is_some() {
                norm_cpu(
                    &mut self.xb,
                    &self.x,
                    &cpu.attn_norm_alt,
                    &cpu.attn_norm_alt_bias,
                    cfg,
                );
            }
            let mut attn = if let Some(weights) = &cpu.recurrent {
                recurrent_step(
                    &mut self.backend,
                    cfg,
                    weights,
                    &self.xb,
                    pos,
                    kv.recurrent_state(index),
                )?
            } else if layer.wo.cols() == 0 {
                vec![0.0; cfg.n_embd]
            } else {
                let local = cfg.layer_sliding_window(index) > 0;
                let rope = self
                    .rope_local
                    .as_ref()
                    .filter(|_| local)
                    .unwrap_or(&self.rope);
                cpu_attention(
                    &mut self.backend,
                    cfg,
                    layer,
                    rope,
                    index,
                    pos,
                    &self.xb,
                    kv,
                )?
            };

            if cfg.post_norm && !layer.post_attention_norm.is_empty() {
                rms_norm_in_place(&mut attn, &layer.post_attention_norm, eps);
            }
            if cfg.attn_output_scale != 1.0 {
                attn.iter_mut().for_each(|x| *x *= cfg.attn_output_scale);
            }
            if !cfg.parallel_residual {
                add_residual(&mut self.x, &attn, cfg.residual_scale);
            }
            if layer.ffn_down.cols() != 0 || layer.moe.is_some() {
                if let Some(input) = ffn_input {
                    self.xb.copy_from_slice(&input);
                } else if layer.wo.cols() == 0 && cpu.recurrent.is_none() {
                    // Nemotron-H feed-forward blocks use the mixer input norm.
                } else if !cfg.parallel_residual || !layer.ffn_norm.is_empty() {
                    if cfg.arch == ModelArch::Olmo2 || cfg.arch_str == "olmo2" {
                        self.xb.copy_from_slice(&self.x);
                    } else {
                        norm_cpu(
                            &mut self.xb,
                            &self.x,
                            &layer.ffn_norm,
                            &layer.ffn_norm_bias,
                            cfg,
                        );
                    }
                }
                let mut ffn = if let Some((moe, weights)) = layer.moe.as_ref().zip(cpu.moe.as_ref())
                {
                    if cfg.arch == ModelArch::Gemma4 {
                        let mut dense =
                            cpu_ffn(&mut self.backend, cfg.ffn_activation, layer, &self.xb)?;
                        rms_norm_in_place(&mut dense, &weights.dense_post_norm, eps);
                        let mut experts_in = self.x.clone();
                        rms_norm_in_place(&mut experts_in, &weights.experts_norm, eps);
                        let mut router_in = self.x.clone();
                        let scale = rms_scale(&router_in, eps) / (cfg.n_embd as f32).sqrt();
                        for (value, weight) in router_in.iter_mut().zip(&weights.router_scale) {
                            *value *= scale * weight;
                        }
                        let mut experts = cpu_moe(
                            &mut self.backend,
                            cfg,
                            moe,
                            weights,
                            &experts_in,
                            &router_in,
                        )?;
                        rms_norm_in_place(&mut experts, &weights.experts_post_norm, eps);
                        add_residual(&mut dense, &experts, 1.0);
                        dense
                    } else if let Some(mut x) = expert_residual {
                        rms_norm_in_place(&mut x, &weights.experts_norm, eps);
                        let mut experts = cpu_moe(&mut self.backend, cfg, moe, weights, &x, &x)?;
                        let dense =
                            cpu_ffn(&mut self.backend, cfg.ffn_activation, layer, &self.xb)?;
                        add_residual(&mut experts, &dense, 1.0);
                        experts
                    } else if cfg.arch_str == "grok" && layer.ffn_up.cols() != 0 {
                        let mut out =
                            cpu_moe(&mut self.backend, cfg, moe, weights, &self.xb, &self.xb)?;
                        let dense =
                            cpu_ffn(&mut self.backend, cfg.ffn_activation, layer, &self.xb)?;
                        add_residual(&mut out, &dense, 1.0);
                        out.iter_mut()
                            .for_each(|x| *x *= std::f32::consts::FRAC_1_SQRT_2);
                        out
                    } else {
                        cpu_moe(&mut self.backend, cfg, moe, weights, &self.xb, &self.xb)?
                    }
                } else {
                    cpu_ffn(&mut self.backend, cfg.ffn_activation, layer, &self.xb)?
                };
                if cfg.post_norm && !layer.post_ffw_norm.is_empty() {
                    rms_norm_in_place(&mut ffn, &layer.post_ffw_norm, eps);
                }
                add_residual(&mut self.x, &ffn, cfg.residual_scale);
            }
            if cfg.parallel_residual {
                add_residual(&mut self.x, &attn, cfg.residual_scale);
            }
            if let Some(embedding) = &cpu.embedding {
                let mut gate = project_cpu(&mut self.backend, &embedding.gate, &self.x, &[])?;
                let width = cfg.layer_embedding_dim;
                if gate.len() != width {
                    return Err(SiliexError("invalid per-layer embedding gate".into()));
                }
                gelu_tanh(&mut gate);
                for (g, value) in gate
                    .iter_mut()
                    .zip(&layer_inputs[index * width..(index + 1) * width])
                {
                    *g *= value;
                }
                let mut residual =
                    project_cpu(&mut self.backend, &embedding.projection, &gate, &[])?;
                rms_norm_in_place(&mut residual, &embedding.post_norm, eps);
                add_residual(&mut self.x, &residual, 1.0);
            }
            if cpu.output_scale != 1.0 {
                self.x.iter_mut().for_each(|x| *x *= cpu.output_scale);
            }
        }
        if project_logits {
            norm_cpu(
                &mut self.xb,
                &self.x,
                &self.output_norm,
                &self.output_norm_bias,
                cfg,
            );
            matmul_vec(
                &mut self.backend,
                &mut self.logits,
                &self.output,
                &self.xb,
                opt(&self.output_bias),
            )?;
            self.logits.iter_mut().for_each(|v| *v *= cfg.logit_scale);
            sanitize_logits(&mut self.logits, cfg.final_logit_softcapping);
        }
        kv.record_token(pos, token);
        Ok(())
    }

    /// Variable-size (up to 64-token) batched prefill. Weight projections are
    /// evaluated as GEMMs, followed by attention over each query's causal prefix.
    /// The LM head is evaluated solely for the final token.
    fn forward_batch(&mut self, toks: &[u32], base_pos: usize, kv: &mut KvCache) -> Result<()> {
        self.forward_causal_batch(toks, base_pos, kv, None)
    }

    fn batch_cache_matches(&self, kv: &KvCache) -> bool {
        kv.head_dim() == self.config.head_dim
            && kv.n_head_kv() == self.config.n_head_kv
            && self
                .layers
                .iter()
                .rfind(|lw| lw.wo.cols() != 0)
                .is_none_or(|lw| {
                    lw.specialized
                        .as_ref()
                        .is_some_and(|c| c.cache_layer < kv.n_layer())
                })
    }

    fn forward_causal_batch(
        &mut self,
        toks: &[u32],
        base_pos: usize,
        kv: &mut KvCache,
        all_logits: Option<&mut [f32]>,
    ) -> Result<()> {
        if self.config.specialized_cpu() {
            let vocab = self.config.vocab_size;
            let mut all_logits = all_logits;
            for (i, &token) in toks.iter().enumerate() {
                self.forward(token, base_pos + i, kv)?;
                if let Some(logits) = all_logits.as_deref_mut() {
                    logits[i * vocab..(i + 1) * vocab].copy_from_slice(&self.logits);
                }
            }
            return Ok(());
        }
        self.run_causal_batch(toks, base_pos, kv, all_logits, true)
    }

    fn forward_specialized_batch(
        &mut self,
        toks: &[u32],
        base_pos: usize,
        kv: &mut KvCache,
        project_logits: bool,
    ) -> Result<()> {
        self.prepare_recurrent_cache(kv, base_pos)?;
        let result = self.run_causal_batch(toks, base_pos, kv, None, project_logits);
        if result.is_err() && self.config.arch == ModelArch::Qwen35 {
            kv.invalidate_recurrent();
        }
        result
    }

    fn run_causal_batch(
        &mut self,
        toks: &[u32],
        base_pos: usize,
        kv: &mut KvCache,
        all_logits: Option<&mut [f32]>,
        project_logits: bool,
    ) -> Result<()> {
        let batch = toks.len();
        debug_assert!(batch > 0);
        let n_embd = self.config.n_embd;
        let q_dim = self.config.n_head * self.config.head_dim;
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        let hd = self.config.head_dim;
        let is_gpt2 = self.config.arch.is_gpt2();
        let specialized = self.config.specialized_cpu();
        let neox = if specialized {
            self.config.pos_emb_kind == PosEmbKind::RopeNeoX
        } else {
            self.config.arch.uses_neox_rope()
        };

        for (t, &token) in toks.iter().enumerate() {
            let hidden = &mut self.bxs[t * n_embd..(t + 1) * n_embd];
            embed_token_impl(
                &self.tok_embd,
                self.pos_embd.as_ref(),
                self.config.arch,
                n_embd,
                token,
                base_pos + t,
                hidden,
                &mut self.xb,
            )?;
        }

        let mut profile = crate::cpu_profile::Stamp::new();
        for l in 0..self.config.n_layer {
            let lw = &self.layers[l];
            for (hidden, input) in self.bxs[..batch * n_embd]
                .chunks_exact(n_embd)
                .zip(self.bxbs[..batch * n_embd].chunks_exact_mut(n_embd))
            {
                if specialized {
                    norm_cpu(
                        input,
                        hidden,
                        &lw.attn_norm,
                        &lw.attn_norm_bias,
                        &self.config,
                    );
                } else if is_gpt2 || !lw.attn_norm_bias.is_empty() {
                    layer_norm(
                        input,
                        hidden,
                        &lw.attn_norm,
                        opt(&lw.attn_norm_bias),
                        self.config.norm_eps,
                    );
                } else {
                    rms_norm(input, hidden, &lw.attn_norm, self.config.norm_eps);
                }
            }
            profile.mark("RMSNorm/residual");
            let cpu = lw.specialized.as_ref();
            if let Some(weights) = cpu.and_then(|c| c.recurrent.as_ref()) {
                self.delta_batch.project(
                    &mut self.backend,
                    &self.config,
                    weights,
                    &self.bxbs[..batch * n_embd],
                    &mut self.bxb2s[..batch * n_embd],
                    batch,
                    base_pos,
                    kv.recurrent_state(l),
                )?;
                self.bxbs[..batch * n_embd].copy_from_slice(&self.bxb2s[..batch * n_embd]);
                profile.mark("DeltaNet");
                self.finish_layer_batch(l, batch, &mut profile)?;
                continue;
            }
            let gated = self.config.arch == ModelArch::Qwen35
                && lw.wq.as_ref().map_or_else(
                    || {
                        lw.wqkv
                            .as_ref()
                            .is_some_and(|w| w.rows() == 2 * (q_dim + kv_dim))
                    },
                    |w| w.rows() == 2 * q_dim,
                );
            let query_width = if gated { 2 * q_dim } else { q_dim };
            let qkv_len = query_width + 2 * kv_dim;
            let qmat = if gated {
                &mut self.bqproj[..batch * query_width]
            } else {
                &mut self.bqs[..batch * q_dim]
            };
            project_qkv_batch(
                &mut self.backend,
                lw,
                &self.bxbs[..batch * n_embd],
                &mut self.bqkvs[..batch * qkv_len],
                qmat,
                &mut self.bks[..batch * kv_dim],
                &mut self.bvs[..batch * kv_dim],
                batch,
                query_width,
                kv_dim,
            )?;
            if gated {
                for (src, q) in self.bqproj[..batch * query_width]
                    .chunks_exact_mut(query_width)
                    .zip(self.bqs[..batch * q_dim].chunks_exact_mut(q_dim))
                {
                    for (head, q) in q.chunks_exact_mut(hd).enumerate() {
                        let start = head * 2 * hd;
                        q.copy_from_slice(&src[start..start + hd]);
                        src.copy_within(start + hd..start + 2 * hd, head * hd);
                    }
                }
            }
            rms_norm_heads(
                &mut self.bqs[..batch * q_dim],
                &lw.q_norm,
                hd,
                self.config.norm_eps,
                &mut self.norm_tmp,
            );
            rms_norm_heads(
                &mut self.bks[..batch * kv_dim],
                &lw.k_norm,
                hd,
                self.config.norm_eps,
                &mut self.norm_tmp,
            );
            profile.mark("QKV");

            let window = self.config.layer_sliding_window(l);
            let rope = self
                .rope_local
                .as_ref()
                .filter(|_| window > 0)
                .unwrap_or(&self.rope);
            let cache_layer = cpu.map_or(l, |c| c.cache_layer);
            for t in 0..batch {
                let p = base_pos + t;
                if !is_gpt2 && rope.half > 0 && (specialized || p < rope.max_pos) {
                    let (cr, sr) = rope.position(p);
                    rope_inplace_cached(
                        &mut self.bqs[t * q_dim..(t + 1) * q_dim],
                        self.config.n_head,
                        hd,
                        rope.half,
                        &cr,
                        &sr,
                        neox,
                    );
                    rope_inplace_cached(
                        &mut self.bks[t * kv_dim..(t + 1) * kv_dim],
                        self.config.n_head_kv,
                        hd,
                        rope.half,
                        &cr,
                        &sr,
                        neox,
                    );
                }
                kv.append(
                    cache_layer,
                    p,
                    &self.bks[t * kv_dim..(t + 1) * kv_dim],
                    &self.bvs[t * kv_dim..(t + 1) * kv_dim],
                );
            }
            profile.mark("RoPE/KV write");
            kv.attend_batch_scaled(
                &self.backend.cpu.pool,
                cache_layer,
                base_pos,
                self.config.n_head,
                window,
                &self.bqs[..batch * q_dim],
                &mut self.bxb2s[..batch * q_dim],
                self.config.attn_logit_softcapping,
                self.config.attention_scale,
            );
            profile.mark("Attention");

            // All queries contribute to cache eviction statistics. Only the last
            // token needs the final layer's output projection and feed-forward.
            let last_only = specialized && l + 1 == self.config.n_layer && batch > 1;
            let first = if last_only { batch - 1 } else { 0 };
            let rows = batch - first;
            if gated {
                for (out, gate) in self.bxb2s[first * q_dim..batch * q_dim]
                    .chunks_exact_mut(q_dim)
                    .zip(
                        self.bqproj[first * query_width..batch * query_width]
                            .chunks_exact(query_width),
                    )
                {
                    for (value, &gate) in out.iter_mut().zip(gate) {
                        *value *= sigmoid(gate);
                    }
                }
            }
            self.backend.matmul_batch(
                &mut self.bxbs[..rows * n_embd],
                &lw.wo,
                &self.bxb2s[first * q_dim..batch * q_dim],
                rows,
                opt(&lw.bo),
            )?;
            profile.mark("Wo");
            if last_only {
                self.bxs.copy_within(first * n_embd..batch * n_embd, 0);
            }
            self.finish_layer_batch(l, rows, &mut profile)?;
            if last_only {
                self.bxs.copy_within(..n_embd, first * n_embd);
            }
        }

        let last_hidden = (batch - 1) * n_embd;
        if specialized {
            self.x
                .copy_from_slice(&self.bxs[last_hidden..last_hidden + n_embd]);
        }
        if let Some(out) = all_logits {
            self.project_batch_logits(batch, out)?;
            let last = (batch - 1) * self.config.vocab_size;
            self.logits.copy_from_slice(&out[last..]);
        } else if specialized && project_logits {
            self.project_specialized_logits()?;
            profile.mark("LM-head");
        } else if project_logits {
            let last = last_hidden;
            if is_gpt2 || !self.output_norm_bias.is_empty() {
                layer_norm(
                    &mut self.xb,
                    &self.bxs[last..last + n_embd],
                    &self.output_norm,
                    opt(&self.output_norm_bias),
                    self.config.norm_eps,
                );
            } else {
                rms_norm(
                    &mut self.xb,
                    &self.bxs[last..last + n_embd],
                    &self.output_norm,
                    self.config.norm_eps,
                );
            }
            profile.mark("RMSNorm/residual");
            let outw = self.output.clone();
            self.backend
                .matmul_vec(&mut self.logits, &outw, &self.xb, None)?;
            profile.mark("LM-head");
            sanitize_logits(&mut self.logits, self.config.final_logit_softcapping);
        }
        for t in 0..batch {
            let hidden = &self.bxs[t * n_embd..(t + 1) * n_embd];
            kv.record_token(base_pos + t, toks[t]);
            Self::track_photon(&self.photon, &mut self.photon_stats, kv, hidden)?;
        }
        Ok(())
    }

    fn project_specialized_logits(&mut self) -> Result<()> {
        let fused = self.output_bias.is_empty()
            && self.backend.cpu.try_matmul_rms_k(
                &mut self.logits,
                &self.output,
                &self.x,
                &self.output_norm,
                self.config.norm_eps,
            );
        if !fused {
            norm_cpu(
                &mut self.xb,
                &self.x,
                &self.output_norm,
                &self.output_norm_bias,
                &self.config,
            );
            self.backend.matmul_vec(
                &mut self.logits,
                &self.output,
                &self.xb,
                opt(&self.output_bias),
            )?;
        }
        sanitize_logits(&mut self.logits, self.config.final_logit_softcapping);
        Ok(())
    }

    fn reserve_causal_batch(&mut self, batch: usize) {
        let n_embd = self.config.n_embd;
        let q_dim = self.config.n_head * self.config.head_dim;
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        let n_ff = self.config.n_ff.max(self.config.expert_ff_dim);
        for (buffer, width) in [
            (&mut self.bxs, n_embd),
            (&mut self.bxbs, n_embd),
            (&mut self.bxb2s, n_embd.max(q_dim)),
            (&mut self.bqkvs, q_dim + 2 * kv_dim),
            (&mut self.bqs, q_dim),
            (&mut self.bks, kv_dim),
            (&mut self.bvs, kv_dim),
            (&mut self.bhbs, n_ff),
            (&mut self.bhb2s, n_ff),
        ] {
            buffer.resize(buffer.len().max(batch * width), 0.0);
        }
    }

    fn project_batch_logits(&mut self, batch: usize, out: &mut [f32]) -> Result<()> {
        let n_embd = self.config.n_embd;
        let vocab = self.config.vocab_size;
        // Match the decode LM head's projection and rounding for each row.
        for (hidden, logits) in self.bxs[..batch * n_embd]
            .chunks_exact(n_embd)
            .zip(out.chunks_exact_mut(vocab))
        {
            let fused = self.backend.cpu_only()
                && !self.config.arch.is_gpt2()
                && self.output_norm_bias.is_empty()
                && self.backend.cpu.try_matmul_rms_k(
                    logits,
                    &self.output,
                    hidden,
                    &self.output_norm,
                    self.config.norm_eps,
                );
            if !fused {
                if self.config.arch.is_gpt2() || !self.output_norm_bias.is_empty() {
                    layer_norm(
                        &mut self.xb,
                        hidden,
                        &self.output_norm,
                        opt(&self.output_norm_bias),
                        self.config.norm_eps,
                    );
                } else {
                    rms_norm(
                        &mut self.xb,
                        hidden,
                        &self.output_norm,
                        self.config.norm_eps,
                    );
                }
                self.backend
                    .matmul_vec(logits, &self.output, &self.xb, None)?;
            }
            sanitize_logits(logits, self.config.final_logit_softcapping);
        }
        Ok(())
    }

    fn finish_layer_batch(
        &mut self,
        layer: usize,
        batch: usize,
        profile: &mut crate::cpu_profile::Stamp,
    ) -> Result<()> {
        let lw = &self.layers[layer];
        let n_embd = self.config.n_embd;
        let hidden_len = batch * n_embd;
        let n_ff = lw.ffn_down.cols();
        for (hidden, input) in self.bxs[..hidden_len]
            .chunks_exact_mut(n_embd)
            .zip(self.bxbs[..hidden_len].chunks_exact_mut(n_embd))
        {
            if !lw.post_attention_norm.is_empty() {
                rms_norm_in_place(input, &lw.post_attention_norm, self.config.norm_eps);
            }
            vec_add(hidden, input);
        }
        let specialized = self.config.specialized_cpu();
        let fused = batch == 1
            && specialized
            && self.backend.cpu.try_gated_ffn_k(
                lw.ffn_gate.as_ref(),
                &lw.ffn_up,
                &lw.ffn_down,
                &self.bxs[..n_embd],
                &lw.ffn_norm,
                self.config.norm_eps,
                &mut self.hb,
                &mut self.hb2,
            );
        if fused {
            profile.mark("Gate+Up+activation");
            self.backend.cpu.matmul_ffn_down_k(
                &mut self.bxbs[..n_embd],
                &lw.ffn_down,
                opt(&lw.ffn_down_bias),
            )?;
        } else {
            for (hidden, input) in self.bxs[..hidden_len]
                .chunks_exact(n_embd)
                .zip(self.bxbs[..hidden_len].chunks_exact_mut(n_embd))
            {
                if specialized {
                    norm_cpu(input, hidden, &lw.ffn_norm, &lw.ffn_norm_bias, &self.config);
                } else if self.config.arch.is_gpt2() || !lw.ffn_norm_bias.is_empty() {
                    layer_norm(
                        input,
                        hidden,
                        &lw.ffn_norm,
                        opt(&lw.ffn_norm_bias),
                        self.config.norm_eps,
                    );
                } else {
                    rms_norm(input, hidden, &lw.ffn_norm, self.config.norm_eps);
                }
            }
            profile.mark("RMSNorm/residual");
            if let Some(moe) = &lw.moe {
                for input in self.bxbs[..hidden_len].chunks_exact_mut(n_embd) {
                    let output = &mut self.bxb2s[..n_embd];
                    moe_ffn_one(
                        &mut self.backend,
                        &mut self.moe_cache,
                        &mut self.moe_scratch,
                        layer,
                        moe,
                        input,
                        output,
                        &mut self.hb,
                        &mut self.hb2,
                        self.config.arch,
                        self.config.n_expert_used,
                    )?;
                    input.copy_from_slice(output);
                }
            } else {
                ffn_forward_batch(
                    &mut self.backend,
                    lw,
                    &self.bxbs[..hidden_len],
                    &mut self.bhbs[..batch * n_ff],
                    &mut self.bhb2s[..batch * lw.ffn_up.rows()],
                    batch,
                    self.config.arch,
                )?;
                profile.mark("Gate+Up+activation");
                self.backend.matmul_batch(
                    &mut self.bxbs[..hidden_len],
                    &lw.ffn_down,
                    &self.bhbs[..batch * n_ff],
                    batch,
                    opt(&lw.ffn_down_bias),
                )?;
            }
        }
        profile.mark("Down");
        for (hidden, output) in self.bxs[..hidden_len]
            .chunks_exact_mut(n_embd)
            .zip(self.bxbs[..hidden_len].chunks_exact_mut(n_embd))
        {
            if !lw.post_ffw_norm.is_empty() {
                rms_norm_in_place(output, &lw.post_ffw_norm, self.config.norm_eps);
            }
            vec_add(hidden, output);
        }
        Ok(())
    }

    fn cuda_batch_capacity(&self, kvs: &[&mut KvCache]) -> Option<usize> {
        let res = self.gpu_res.as_ref()?;
        let work = res.prefill.as_ref()?;
        (kvs.len() > 1
            && kvs
                .iter()
                .all(|kv| !kv.cpu_only() && res.slot_cache(kv).is_some()))
        .then_some(work.decode_capacity())
    }

    fn decode_cuda_batch(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        kvs: &mut [&mut KvCache],
        greedy_ids: Option<&mut [u32]>,
        output_offset: usize,
    ) -> Result<()> {
        if tokens.iter().any(|&t| t as usize >= self.tok_embd.rows()) {
            return Err(SiliexError("token is outside the vocabulary".into()));
        }
        let mut steps = [CudaDecodeStep::default(); 16];
        for (((kv, &pos), &token), step) in
            kvs.iter_mut().zip(positions).zip(tokens).zip(&mut steps)
        {
            let (pos, evicted) = kv.ensure_slot_with_eviction(pos);
            if let Some(victim) = evicted {
                self.evict_resident_slot(kv, victim)?;
            }
            let cache = self
                .gpu_res
                .as_ref()
                .and_then(|res| res.slot_cache(kv))
                .ok_or_else(|| SiliexError("CUDA decode slot was released".into()))?;
            *step = CudaDecodeStep {
                token,
                pos: pos as u32,
                cache,
            };
        }
        let padded = tokens.len().next_multiple_of(4);
        for i in tokens.len()..padded {
            steps[i] = steps[i % tokens.len()];
        }
        let res = self
            .gpu_res
            .as_ref()
            .ok_or_else(|| SiliexError("CUDA batch resident storage disappeared".into()))?;
        let batch = res
            .decode_batch
            .as_ref()
            .ok_or_else(|| SiliexError("CUDA batch KV storage disappeared".into()))?;
        let cuda = self
            .backend
            .cuda()
            .ok_or_else(|| SiliexError("CUDA backend disappeared".into()))?;
        let step_bytes = unsafe {
            // All record fields are initialized and the ABI has no padding.
            std::slice::from_raw_parts(
                steps.as_ptr().cast(),
                padded * std::mem::size_of::<CudaDecodeStep>(),
            )
        };
        let batch_size = tokens.len();
        let greedy = greedy_ids.is_some();
        let attention = CudaBatchAttention::Decode { steps: batch.steps };
        let output = cuda.launch_decode_batch(batch.steps, step_bytes, batch_size, greedy, || {
            self.enqueue_cuda_batch(tokens, attention, CudaBatchLogits::None, false)
                .is_ok_and(|ok| ok)
                && self.enqueue_cuda_batch_output(res, batch, cuda, batch_size, greedy)
        });
        let vocab = self.config.vocab_size;
        let finished = output
            && if let Some(ids) = greedy_ids {
                cuda.read_batch_tokens(ids, batch.ids)
            } else {
                let logits =
                    &mut self.blogits[output_offset * vocab..(output_offset + batch_size) * vocab];
                let copied = cuda.finish_logits(logits, batch.logits);
                for value in logits {
                    if !value.is_finite() {
                        *value = -1e9;
                    }
                }
                copied
            };
        if !finished {
            cuda.synchronize();
            return Err(SiliexError("CUDA batch decode failed".into()));
        }
        for (kv, step) in kvs.iter_mut().zip(steps) {
            kv.record_token(step.pos as usize, step.token);
        }
        Ok(())
    }

    fn enqueue_cuda_batch_output(
        &self,
        res: &GpuResidentState,
        batch: &CudaDecodeBatch,
        cuda: &CudaBackend,
        batch_size: usize,
        greedy: bool,
    ) -> bool {
        let Some(work) = &res.prefill else {
            return false;
        };
        let n_embd = self.config.n_embd;
        let vocab = self.config.vocab_size;
        let eps = self.config.norm_eps;
        let norm_bytes = (n_embd * 4) as u64;
        let quant_bytes = (n_embd.div_ceil(32) * Q8_1_BYTES) as u64;
        let output = if CudaBackend::supports_prefill_matrix(self.output.dtype(), n_embd, false) {
            cuda.launch_norm_q8_1(
                work.norm,
                work.q8,
                work.x,
                res.output_norm,
                res.output_norm_bias,
                n_embd as u32,
                eps,
                batch_size.next_multiple_of(4) as u32,
            ) && (0..batch_size).step_by(8).all(|i| {
                let rows = (batch_size - i).min(8).next_multiple_of(4) as u32;
                cuda.launch_dp4a_gemm(
                    batch.logits + (i * vocab * 4) as u64,
                    res.output_w,
                    self.output.dtype(),
                    vocab,
                    n_embd,
                    work.q8 + i as u64 * quant_bytes,
                    0,
                    rows,
                )
            })
        } else {
            (0..batch_size).all(|i| {
                let norm = work.norm + i as u64 * norm_bytes;
                let q8 = work.q8 + i as u64 * quant_bytes;
                cuda.launch_norm_q8_1(
                    norm,
                    q8,
                    work.x + i as u64 * norm_bytes,
                    res.output_norm,
                    res.output_norm_bias,
                    n_embd as u32,
                    eps,
                    1,
                ) && cuda.launch_gemv_dev(
                    batch.logits + (i * vocab * 4) as u64,
                    res.output_w,
                    self.output.dtype(),
                    vocab,
                    n_embd,
                    norm,
                    q8,
                    0,
                )
            })
        };
        output
            && (!greedy
                || cuda.launch_argmax_batch(
                    batch.ids,
                    batch.argmax_scratch,
                    batch.logits,
                    vocab as u32,
                    batch_size as u32,
                ))
    }

    /// Greedy batched decode returns only token IDs from the CUDA device.
    pub fn forward_batch_greedy(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        kvs: &mut [&mut KvCache],
    ) -> Result<Vec<u32>> {
        Self::validate_decode_batch(tokens, positions, kvs)?;
        if let Some(capacity) = self.cuda_batch_capacity(kvs) {
            let mut ids = vec![0; tokens.len()];
            for offset in (0..tokens.len()).step_by(capacity) {
                let end = (offset + capacity).min(tokens.len());
                self.decode_cuda_batch(
                    &tokens[offset..end],
                    &positions[offset..end],
                    &mut kvs[offset..end],
                    Some(&mut ids[offset..end]),
                    offset,
                )?;
            }
            return Ok(ids);
        }
        let vocab = self.config.vocab_size;
        Ok(self
            .forward_batch_decode(tokens, positions, kvs)?
            .chunks_exact(vocab)
            .map(Sampler::argmax)
            .collect())
    }

    fn validate_decode_batch(
        tokens: &[u32],
        positions: &[usize],
        kvs: &[&mut KvCache],
    ) -> Result<()> {
        let batch = tokens.len();
        if batch == 0 || batch > 16 || positions.len() != batch || kvs.len() != batch {
            return Err(SiliexError("invalid batched decode shape".into()));
        }
        Ok(())
    }

    /// Decode one token for several independent KV-cache slots in a single
    /// batched weight pass. RoPE, KV writes, and causal attention read the
    /// position and cache pointers for each sequence from device metadata.
    pub fn forward_batch_decode(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        kvs: &mut [&mut KvCache],
    ) -> Result<&[f32]> {
        Self::validate_decode_batch(tokens, positions, kvs)?;
        let batch = tokens.len();
        let vocab = self.config.vocab_size;
        if let Some(capacity) = self.cuda_batch_capacity(kvs) {
            for offset in (0..batch).step_by(capacity) {
                let end = (offset + capacity).min(batch);
                self.decode_cuda_batch(
                    &tokens[offset..end],
                    &positions[offset..end],
                    &mut kvs[offset..end],
                    None,
                    offset,
                )?;
            }
            return Ok(&self.blogits[..batch * vocab]);
        }
        if self.config.specialized_cpu()
            || batch == 1
            || kvs.iter().any(|kv| kv.cuda_slot.is_some())
        {
            for (i, ((&token, &pos), kv)) in
                tokens.iter().zip(positions).zip(kvs.iter_mut()).enumerate()
            {
                self.forward(token, pos, kv)?;
                self.blogits[i * vocab..(i + 1) * vocab].copy_from_slice(&self.logits);
            }
            return Ok(&self.blogits[..batch * vocab]);
        }
        let mut pos = positions.to_vec();
        for (t, kv) in kvs.iter_mut().enumerate() {
            self.prepare_cpu_cache(kv)?;
            self.prepare_compacted_cache(kv, pos[t])?;
            pos[t] = kv.ensure_slot(pos[t]);
        }

        let n_embd = self.config.n_embd;
        let q_dim = self.config.n_head * self.config.head_dim;
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        let hd = self.config.head_dim;
        let qkv_len = q_dim + 2 * kv_dim;
        let is_gpt2 = self.config.arch.is_gpt2();
        let neox = self.config.arch.uses_neox_rope();
        for t in 0..batch {
            embed_token_impl(
                &self.tok_embd,
                self.pos_embd.as_ref(),
                self.config.arch,
                n_embd,
                tokens[t],
                pos[t],
                &mut self.bxs[t * n_embd..(t + 1) * n_embd],
                &mut self.xb,
            )?;
        }

        let mut profile = crate::cpu_profile::Stamp::new();
        for l in 0..self.config.n_layer {
            let window = self.config.layer_sliding_window(l);
            let rope = self
                .rope_local
                .as_ref()
                .filter(|_| window > 0)
                .unwrap_or(&self.rope);
            let lw = &self.layers[l];
            for t in 0..batch {
                let xin = &self.bxs[t * n_embd..(t + 1) * n_embd];
                let xout = &mut self.bxbs[t * n_embd..(t + 1) * n_embd];
                if is_gpt2 || !lw.attn_norm_bias.is_empty() {
                    layer_norm(
                        xout,
                        xin,
                        &lw.attn_norm,
                        opt(&lw.attn_norm_bias),
                        self.config.norm_eps,
                    );
                } else {
                    rms_norm(xout, xin, &lw.attn_norm, self.config.norm_eps);
                }
            }
            project_qkv_batch(
                &mut self.backend,
                lw,
                &self.bxbs[..batch * n_embd],
                &mut self.bqkvs[..batch * qkv_len],
                &mut self.bqs[..batch * q_dim],
                &mut self.bks[..batch * kv_dim],
                &mut self.bvs[..batch * kv_dim],
                batch,
                q_dim,
                kv_dim,
            )?;
            rms_norm_heads(
                &mut self.bqs[..batch * q_dim],
                &lw.q_norm,
                hd,
                self.config.norm_eps,
                &mut self.norm_tmp,
            );
            rms_norm_heads(
                &mut self.bks[..batch * kv_dim],
                &lw.k_norm,
                hd,
                self.config.norm_eps,
                &mut self.norm_tmp,
            );

            for t in 0..batch {
                let p = pos[t];
                if !is_gpt2 && rope.half > 0 && p < rope.max_pos {
                    let off = p * rope.half;
                    let cr = &rope.cos_tab[off..off + rope.half];
                    let sr = &rope.sin_tab[off..off + rope.half];
                    rope_inplace_cached(
                        &mut self.bqs[t * q_dim..(t + 1) * q_dim],
                        self.config.n_head,
                        hd,
                        rope.half,
                        cr,
                        sr,
                        neox,
                    );
                    rope_inplace_cached(
                        &mut self.bks[t * kv_dim..(t + 1) * kv_dim],
                        self.config.n_head_kv,
                        hd,
                        rope.half,
                        cr,
                        sr,
                        neox,
                    );
                }
                kvs[t].append(
                    l,
                    p,
                    &self.bks[t * kv_dim..(t + 1) * kv_dim],
                    &self.bvs[t * kv_dim..(t + 1) * kv_dim],
                );
                let q = &self.bqs[t * q_dim..(t + 1) * q_dim];
                let out = &mut self.bxb2s[t * q_dim..(t + 1) * q_dim];
                kvs[t].attend_batch_scaled(
                    &self.backend.cpu.pool,
                    l,
                    p,
                    self.config.n_head,
                    window,
                    q,
                    out,
                    self.config.attn_logit_softcapping,
                    self.config.attention_scale,
                );
            }

            self.backend.matmul_batch(
                &mut self.bxbs[..batch * n_embd],
                &lw.wo,
                &self.bxb2s[..batch * q_dim],
                batch,
                opt(&lw.bo),
            )?;
            self.finish_layer_batch(l, batch, &mut profile)?;
        }

        for t in 0..batch {
            let xin = &self.bxs[t * n_embd..(t + 1) * n_embd];
            let xout = &mut self.bxbs[t * n_embd..(t + 1) * n_embd];
            if is_gpt2 || !self.output_norm_bias.is_empty() {
                layer_norm(
                    xout,
                    xin,
                    &self.output_norm,
                    opt(&self.output_norm_bias),
                    self.config.norm_eps,
                );
            } else {
                rms_norm(xout, xin, &self.output_norm, self.config.norm_eps);
            }
        }
        let outw = self.output.clone();
        self.backend.matmul_batch(
            &mut self.blogits[..batch * self.config.vocab_size],
            &outw,
            &self.bxbs[..batch * n_embd],
            batch,
            None,
        )?;
        sanitize_logits(
            &mut self.blogits[..batch * self.config.vocab_size],
            self.config.final_logit_softcapping,
        );
        for t in 0..batch {
            let hidden = &self.bxs[t * n_embd..(t + 1) * n_embd];
            kvs[t].record_token(pos[t], tokens[t]);
            Self::track_photon(&self.photon, &mut self.photon_stats, kvs[t], hidden)?;
        }
        Ok(&self.blogits[..batch * self.config.vocab_size])
    }
}

/// Result of one device-side speculative verification pass.
pub(crate) enum SpecVerify {
    /// One reduced token id per verified row.
    Ids(Vec<u32>),
    /// Full-vocab logits rows, `rows * vocab` floats.
    Logits(Vec<f32>),
}

/// History penalty terms replicated on the device so greedy speculative
/// choices stay bit-identical to `Sampler::sample` with the same settings.
#[derive(Clone, Copy)]
pub(crate) struct SpecPenalty {
    repeat_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    last_n: usize,
}

impl SpecPenalty {
    fn none_if_identity(params: &SampleParams) -> Option<Self> {
        if params.repeat_penalty == 1.0
            && params.frequency_penalty == 0.0
            && params.presence_penalty == 0.0
        {
            return None;
        }
        let last_n = if params.repeat_last_n > 0 {
            params.repeat_last_n as usize
        } else {
            usize::MAX
        };
        Some(Self {
            repeat_penalty: params.repeat_penalty,
            frequency_penalty: params.frequency_penalty,
            presence_penalty: params.presence_penalty,
            last_n,
        })
    }

    fn entry_cap(&self, vocab: usize) -> usize {
        self.last_n.min(vocab).max(1)
    }

    /// Pack the distinct (token, count) pairs of the penalty window as
    /// little-endian u32 pairs. The device transform is per-token, so the
    /// entry order does not affect the result.
    fn pack(&self, history: &[u32], vocab: usize) -> Vec<u8> {
        let start = history.len().saturating_sub(self.last_n);
        let mut window: Vec<u32> = history[start..]
            .iter()
            .copied()
            .filter(|&token| (token as usize) < vocab)
            .collect();
        window.sort_unstable();
        let mut packed = Vec::with_capacity(window.len() * 8);
        let mut i = 0;
        while i < window.len() {
            let token = window[i];
            let mut count = 1;
            while i + count < window.len() && window[i + count] == token {
                count += 1;
            }
            packed.extend_from_slice(&token.to_le_bytes());
            packed.extend_from_slice(&(count as u32).to_le_bytes());
            i += count;
        }
        packed
    }
}

/// A generation session using one draft model and one target model with
/// matching token IDs. Verification uses a single causal batch per block.
pub struct SpeculativeDecoder<'a> {
    target: &'a mut Transformer,
    draft: &'a mut Transformer,
    target_kv: KvCache,
    draft_kv: KvCache,
    max_draft: usize,
    history: Vec<u32>,
    output: Vec<u32>,
    target_next: Vec<f32>,
    draft_next: Vec<f32>,
    verified_logits: Vec<f32>,
    draft_probs: Vec<Vec<f64>>,
    target_probs: Vec<f64>,
    sampler: SpeculativeSampler,
    pending: Option<u32>,
    finished: bool,
    drafted: usize,
    accepted: usize,
    /// Target verification runs as one batched device pass.
    gpu_verify: bool,
    /// Greedy draft steps stay on the device (argmax-only readback).
    gpu_draft: bool,
    greedy: bool,
    penalty: Option<SpecPenalty>,
}

impl<'a> SpeculativeDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        target: &'a mut Transformer,
        draft: &'a mut Transformer,
        prompt: &[u32],
        params: SampleParams,
        max_draft: usize,
        context: usize,
        dtype: KvDtype,
    ) -> Result<Self> {
        if max_draft == 0 {
            return Err(SiliexError("draft length must be positive".into()));
        }
        let vocab = target.config.vocab_size;
        if vocab == 0 || draft.config.vocab_size != vocab {
            return Err(SiliexError(
                "draft and target vocabulary sizes differ".into(),
            ));
        }
        if target.photon.is_some() || draft.photon.is_some() {
            return Err(SiliexError(
                "draft decoding requires dense KV caches without PHOTON".into(),
            ));
        }
        let greedy = params.temperature <= 0.0;
        let penalty = SpecPenalty::none_if_identity(&params);
        // Probe device-resident verification before committing cache modes.
        let mut target_kv = target.new_kv_cache(context, dtype);
        let probe_rows = max_draft + 1;
        let gpu_verify = target.cuda_spec_verify_ready(
            probe_rows,
            target_kv.max_seq().saturating_sub(probe_rows),
            &target_kv,
        );
        if !gpu_verify {
            target_kv.use_cpu();
        }
        let gpu_draft = greedy
            && draft.backend.cuda().is_some()
            && draft.gpu_res.as_ref().is_some_and(|res| res.output_w != 0);
        if std::env::var_os("SILIEX_SPEC_DEBUG").is_some() {
            eprintln!(
                "[spec-probe] gpu_verify={gpu_verify} gpu_draft={gpu_draft} max_seq={} rope_max={} capacity={}",
                target_kv.max_seq(),
                target.rope.max_pos,
                target
                    .gpu_res
                    .as_ref()
                    .and_then(|res| res.prefill.as_ref())
                    .map_or(0, |work| work.decode_capacity()),
            );
        }
        let mut draft_kv = if draft.backend.cuda().is_some() {
            draft.new_kv_cache(context, dtype)
        } else {
            draft.new_cpu_kv_cache(context, dtype)
        };
        let target_next = target.prefill(prompt, &mut target_kv)?.to_vec();
        let draft_next = draft.prefill(prompt, &mut draft_kv)?.to_vec();
        let max_draft = max_draft.min(target_kv.max_seq()).min(draft_kv.max_seq());
        Ok(Self {
            target,
            draft,
            target_kv,
            draft_kv,
            max_draft,
            history: prompt.to_vec(),
            output: Vec::new(),
            target_next,
            draft_next,
            verified_logits: Vec::new(),
            draft_probs: Vec::new(),
            target_probs: Vec::new(),
            sampler: SpeculativeSampler::new(params),
            pending: None,
            finished: false,
            drafted: 0,
            accepted: 0,
            gpu_verify,
            gpu_draft,
            greedy,
            penalty,
        })
    }

    pub fn drafted(&self) -> usize {
        self.drafted
    }

    pub fn accepted(&self) -> usize {
        self.accepted
    }

    pub fn acceptance_rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }

    /// Whether verification runs as a batched device pass.
    pub fn device_verify(&self) -> bool {
        self.gpu_verify
    }

    /// Return up to `remaining` tokens. The final correction or bonus token
    /// is forwarded at the start of the next step if generation continues.
    pub fn step(&mut self, remaining: usize, is_stop: impl Fn(u32) -> bool) -> Result<&[u32]> {
        self.output.clear();
        if self.finished || remaining == 0 {
            return Ok(&self.output);
        }
        if self.gpu_verify {
            return self.step_gpu(remaining, &is_stop);
        }
        if let Some(token) = self.pending {
            let pos = self.history.len() - 1;
            self.target_next.copy_from_slice(
                self.target
                    .forward(token, pos, &mut self.target_kv)
                    .inspect_err(|_| self.finished = true)?,
            );
            if pos < self.draft_kv.max_seq() && self.draft_kv.len() == pos {
                self.draft_next.copy_from_slice(
                    self.draft
                        .forward(token, pos, &mut self.draft_kv)
                        .inspect_err(|_| self.finished = true)?,
                );
            }
            self.pending = None;
        }

        let pos = self.history.len();
        // A tentative write cannot evict an earlier, committed token.
        let room = self
            .target_kv
            .max_seq()
            .min(self.draft_kv.max_seq())
            .saturating_sub(pos);
        let count = self.max_draft.min(room).min(remaining - 1);
        let mut accepted = 0;
        let next = if count == 0 {
            Some(
                self.sampler
                    .sample(&mut self.target_next, &self.history, &mut self.target_probs),
            )
        } else {
            self.target
                .prepare_recurrent_cache(&mut self.target_kv, pos)?;
            self.draft
                .prepare_recurrent_cache(&mut self.draft_kv, pos)?;
            self.target_kv.begin_speculation(count);
            self.draft_kv.begin_speculation(count);
            let result = self.verify(pos, count, &is_stop);
            if let Ok((n, _)) = result {
                accepted = n;
            }
            self.target_kv.finish_speculation(accepted);
            self.draft_kv.finish_speculation(accepted);
            let (_, next) = result.inspect_err(|_| self.finished = true)?;
            next
        };
        self.output.truncate(accepted);
        self.history.extend_from_slice(&self.output);
        if let Some(token) = next {
            self.output.push(token);
            self.history.push(token);
            self.pending = Some(token);
        }
        self.finished = self.output.last().is_some_and(|&token| is_stop(token));
        Ok(&self.output)
    }

    /// Device-resident step: drafting and verification stay in VRAM; the only
    /// PCIe payloads are token ids (greedy) or one logits row per proposal
    /// (stochastic rejection sampling).
    fn step_gpu(&mut self, remaining: usize, is_stop: &impl Fn(u32) -> bool) -> Result<&[u32]> {
        let pos = self.history.len();
        let pending = self.pending;
        let room = self
            .target_kv
            .max_seq()
            .min(self.draft_kv.max_seq())
            .saturating_sub(pos);
        let capacity = self
            .target
            .gpu_res
            .as_ref()
            .and_then(|res| res.prefill.as_ref())
            .map_or(1, |work| {
                if self.target.config.specialized_cpu() {
                    work.capacity
                } else {
                    work.decode_capacity()
                }
                // The dp4a verify kernels only accept 4- or 8-row batches.
                .min(8)
            });
        let count = self
            .max_draft
            .min(room)
            .min(remaining - 1)
            .min(capacity.saturating_sub(1));
        let (accepted, next) = if count == 0 {
            let next = match pending {
                Some(token) => Some(self.target_choice_single(token, pos - 1)?),
                None => Some(self.sampler.sample(
                    &mut self.target_next,
                    &self.history,
                    &mut self.target_probs,
                )),
            };
            (0, next)
        } else {
            self.verify_gpu(pos, count, pending, is_stop)?
        };
        self.output.truncate(accepted);
        // verify_gpu already extended the history with accepted proposals.
        if let Some(token) = next {
            self.output.push(token);
            self.history.push(token);
            self.pending = Some(token);
        } else {
            self.pending = None;
        }
        self.finished = self.output.last().is_some_and(|&token| is_stop(token));
        Ok(&self.output)
    }

    /// Greedy choice for one unforwarded token; the device path reduces to a
    /// 4-byte readback, the CPU fallback keeps a plain forward.
    fn target_choice_single(&mut self, token: u32, pos: usize) -> Result<u32> {
        if let Some(choice) = self.target.forward_gpu_resident_argmax_penalized(
            token,
            pos,
            &mut self.target_kv,
            self.penalty.as_ref(),
            &self.history,
        )? {
            return Ok(choice);
        }
        let mut logits = self
            .target
            .forward(token, pos, &mut self.target_kv)
            .inspect_err(|_| self.finished = true)?
            .to_vec();
        Ok(self.sampler.penalties.sample(&mut logits, &self.history))
    }

    /// One draft proposal from the token at position `at`.
    fn draft_choice(&mut self, feed: u32, at: usize, stochastic: bool, slot: usize) -> Result<u32> {
        if stochastic {
            let logits = self
                .draft
                .forward(feed, at, &mut self.draft_kv)
                .inspect_err(|_| self.finished = true)?;
            self.draft_next.copy_from_slice(logits);
            let probs = &mut self.draft_probs[slot];
            return Ok(self
                .sampler
                .sample(&mut self.draft_next, &self.history, probs));
        }
        if self.gpu_draft {
            if let Some(choice) = self.draft.forward_gpu_resident_argmax_penalized(
                feed,
                at,
                &mut self.draft_kv,
                self.penalty.as_ref(),
                &self.history,
            )? {
                return Ok(choice);
            }
        }
        let mut logits = self
            .draft
            .forward(feed, at, &mut self.draft_kv)
            .inspect_err(|_| self.finished = true)?
            .to_vec();
        Ok(self.sampler.penalties.sample(&mut logits, &self.history))
    }

    /// SILIEX_SPEC_DEBUG=2 differential: the exact sequential single-path
    /// verification (the kernels a standard greedy run would use) against the
    /// batched verify pass, printing per-row argmax, top-2 margins, and the
    /// maximum raw-logit deviation. Device state is rolled back afterwards so
    /// the real verification is unaffected.
    fn spec_debug_differential(
        &mut self,
        batch: &[u32],
        start: usize,
        windows: &[&[u32]],
    ) -> Result<()> {
        let rows = batch.len();
        let hybrid = self.target.config.specialized_cpu();
        if hybrid && !self.target.snapshot_hybrid_delta() {
            self.finished = true;
            return Err(SiliexError("CUDA target recurrent snapshot failed".into()));
        }
        let top2 = |logits: &[f32]| -> (u32, f32, f32) {
            let mut top = (0u32, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for (i, &v) in logits.iter().enumerate() {
                if v > top.1 {
                    top.2 = top.1;
                    top.1 = v;
                    top.0 = i as u32;
                } else if v > top.2 {
                    top.2 = v;
                }
            }
            (top.0, top.1, top.1 - top.2)
        };
        // Read the hybrid recurrent state so the single-path and batch
        // kernels' state writes can be compared bit-for-bit.
        let read_state = |target: &Transformer| -> Option<Vec<Vec<f32>>> {
            let res = target.gpu_res.as_ref()?;
            let cuda = target.backend.cuda()?;
            let cfg = &target.config;
            let mut deltas = Vec::new();
            for gl in res.layers.iter() {
                if let Some(delta) = gl.delta.as_ref() {
                    let heads = cfg.ssm_time_step_rank;
                    let dk = cfg.ssm_state_size;
                    let channels = 2 * cfg.ssm_group_count * dk + cfg.ssm_inner_size;
                    let mut state = vec![0.0f32; heads * dk * dk];
                    let mut conv = vec![0.0f32; channels * (cfg.ssm_conv_kernel - 1)];
                    if !cuda.finish_logits(&mut state, delta.state)
                        || !cuda.finish_logits(&mut conv, delta.conv_state)
                    {
                        return None;
                    }
                    deltas.push(state);
                    deltas.push(conv);
                }
            }
            Some(deltas)
        };
        let mut single = Vec::with_capacity(rows);
        let mut probs: Vec<f64> = Vec::new();
        for j in 0..rows {
            let raw = self
                .target
                .forward(batch[j], start + j, &mut self.target_kv)
                .inspect_err(|_| self.finished = true)?
                .to_vec();
            let mut logits = raw.clone();
            let window: Vec<u32> = windows[j].to_vec();
            let choice = self.sampler.sample(&mut logits, &window, &mut probs);
            let (id, value, margin) = top2(&logits);
            single.push((choice, id, value, margin, raw));
        }
        let single_state = read_state(self.target);
        if hybrid && !self.target.restore_hybrid_delta() {
            self.finished = true;
            return Err(SiliexError("CUDA target recurrent rollback failed".into()));
        }
        self.target_kv.truncate(start);
        // The greedy device path: sequential single-step verification with
        // device-side penalties. Its ids must equal the CPU ground truth
        // bit-for-bit.
        let gpu_pen = self.penalty.as_ref().filter(|_| self.greedy);
        match self.target.cuda_spec_verify_sequential(
            batch,
            start,
            &mut self.target_kv,
            gpu_pen,
            windows,
        )? {
            Some(SpecVerify::Ids(ids)) => {
                for (j, id) in ids.iter().enumerate() {
                    let (s_choice, s_id, s_value, s_margin, _) = &single[j];
                    eprintln!(
                        "[spec2] row {j}: sequential={id} single=({s_choice}, {s_id}, \
                         {s_value:.4}, m={s_margin:.4}){}",
                        if id == s_choice { "" } else { " MISMATCH" }
                    );
                }
            }
            _ => eprintln!("[spec2] sequential verification unavailable"),
        }
        if hybrid && !self.target.restore_hybrid_delta() {
            self.finished = true;
            return Err(SiliexError("CUDA target recurrent rollback failed".into()));
        }
        self.target_kv.truncate(start);
        let batched = match self.target.cuda_spec_verify(
            batch,
            start,
            &mut self.target_kv,
            false,
            None,
            windows,
        )? {
            Some(SpecVerify::Logits(logits)) => logits,
            _ => {
                eprintln!("[spec2] batched verification unavailable");
                if hybrid && !self.target.restore_hybrid_delta() {
                    self.finished = true;
                    return Err(SiliexError("CUDA target recurrent rollback failed".into()));
                }
                self.target_kv.truncate(start);
                return Ok(());
            }
        };
        let vocab = self.target.config.vocab_size;
        for j in 0..rows {
            let raw = &batched[j * vocab..(j + 1) * vocab];
            let mut logits = raw.to_vec();
            let window: Vec<u32> = windows[j].to_vec();
            let choice = self.sampler.sample(&mut logits, &window, &mut probs);
            let (id, value, margin) = top2(&logits);
            let (s_choice, s_id, s_value, s_margin, s_raw) = &single[j];
            let max_delta = s_raw
                .iter()
                .zip(raw)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[spec2] row {j}: batch=({choice}, {id}, {value:.4}, m={margin:.4}) \
                 single=({s_choice}, {s_id}, {s_value:.4}, m={s_margin:.4}) maxΔ={max_delta:.5}\
                 {}",
                if choice == *s_choice { "" } else { " MISMATCH" }
            );
        }
        if let (Some(single_state), Some(batch_state)) = (&single_state, read_state(self.target)) {
            let mut differing = 0usize;
            let mut max_state = 0.0f32;
            for (a, b) in single_state.iter().zip(batch_state.iter()) {
                for (x, y) in a.iter().zip(b.iter()) {
                    if x.to_bits() != y.to_bits() {
                        differing += 1;
                        max_state = max_state.max((x - y).abs());
                    }
                }
            }
            eprintln!(
                "[spec2] recurrent state: {} words differ (max |Δ| = {max_state:e})",
                if differing == 0 {
                    "BIT-EXACT".to_string()
                } else {
                    differing.to_string()
                }
            );
        }
        if hybrid && !self.target.restore_hybrid_delta() {
            self.finished = true;
            return Err(SiliexError("CUDA target recurrent rollback failed".into()));
        }
        self.target_kv.truncate(start);
        Ok(())
    }

    fn verify_gpu(
        &mut self,
        pos: usize,
        count: usize,
        pending: Option<u32>,
        is_stop: &impl Fn(u32) -> bool,
    ) -> Result<(usize, Option<u32>)> {
        let stochastic = !self.greedy;
        let timing = std::env::var_os("SILIEX_SPEC_DEBUG").is_some();
        let t_draft_start = timing.then(std::time::Instant::now);
        if stochastic {
            self.draft_probs.resize_with(count, Vec::new);
        }
        self.output.clear();
        // A hybrid draft advances recurrent state with every chain step;
        // snapshot it so a partial rejection can roll the draft back.
        let draft_hybrid = self.draft.config.specialized_cpu() && self.gpu_draft;
        if draft_hybrid && !self.draft.snapshot_hybrid_delta() {
            self.finished = true;
            return Err(SiliexError("CUDA draft recurrent snapshot failed".into()));
        }
        // Draft the proposal chain. Each proposal feeds the next draft
        // forward; a final forward keeps the draft cache complete when the
        // whole block is accepted.
        let mut i = 0;
        while i < count {
            let token = if i == 0 && pending.is_none() {
                let probs = if stochastic {
                    &mut self.draft_probs[0]
                } else {
                    &mut self.target_probs
                };
                self.sampler
                    .sample(&mut self.draft_next, &self.history, probs)
            } else {
                let (feed, at) = if i == 0 {
                    (pending.expect("pending token in the draft chain"), pos - 1)
                } else {
                    (self.output[i - 1], pos + i - 1)
                };
                self.draft_choice(feed, at, stochastic, i)?
            };
            self.output.push(token);
            self.history.push(token);
            i += 1;
            if is_stop(token) {
                break;
            }
            if i == count {
                let feed = self.output[i - 1];
                let at = pos + i - 1;
                if stochastic {
                    let logits = self
                        .draft
                        .forward(feed, at, &mut self.draft_kv)
                        .inspect_err(|_| self.finished = true)?;
                    self.draft_next.copy_from_slice(logits);
                } else if self.gpu_draft {
                    if !self
                        .draft
                        .forward_gpu_resident(feed, at, &mut self.draft_kv, false)?
                    {
                        self.finished = true;
                        return Err(SiliexError("CUDA draft forward failed".into()));
                    }
                } else {
                    self.draft
                        .forward(feed, at, &mut self.draft_kv)
                        .inspect_err(|_| self.finished = true)?;
                }
            }
        }
        let proposals = self.output.len();
        self.history.truncate(pos);
        let t_verify_start = timing.then(std::time::Instant::now);
        let t_draft_ms = t_draft_start
            .zip(t_verify_start)
            .map(|(start, now)| now.duration_since(start).as_secs_f64() * 1e3);

        // Verify [pending?, d_0..d_{n-1}] in one batched device pass.
        let mut batch = Vec::with_capacity(proposals + 1);
        if let Some(token) = pending {
            batch.push(token);
        }
        batch.extend_from_slice(&self.output);
        let start = if pending.is_some() { pos - 1 } else { pos };
        let rows = batch.len();
        // Row j predicts the token at position start + j + 1; its penalty
        // window is the committed prefix plus the first j proposals.
        let base = if pending.is_some() { pos } else { pos + 1 };
        let mut full = self.history.clone();
        full.extend_from_slice(&self.output);
        let windows: Vec<&[u32]> = (0..rows)
            .map(|j| &full[..(base + j).min(full.len())])
            .collect();
        if std::env::var("SILIEX_SPEC_DEBUG").as_deref() == Ok("2") {
            self.spec_debug_differential(&batch, start, &windows)?;
        }
        let gpu_pen = self.penalty.as_ref().filter(|_| self.greedy);
        // Greedy verification runs every row through the exact single-token
        // kernel sequence so the committed tokens are bit-for-bit identical to
        // standard greedy generation; stochastic verification keeps the one
        // batched pass with per-row CPU rejection sampling.
        let verify = if self.greedy {
            self.target.cuda_spec_verify_sequential(
                &batch,
                start,
                &mut self.target_kv,
                gpu_pen,
                &windows,
            )
        } else {
            self.target
                .cuda_spec_verify(&batch, start, &mut self.target_kv, false, None, &windows)
        }
        .inspect_err(|_| self.finished = true)?
        .ok_or_else(|| {
            self.finished = true;
            SiliexError("CUDA speculative verification unavailable".into())
        })?;

        let (mut accepted, mut next) = (0, None);
        let t_rollback_start = timing.then(std::time::Instant::now);
        let t_verify_ms = t_verify_start
            .zip(t_rollback_start)
            .map(|(start, now)| now.duration_since(start).as_secs_f64() * 1e3);
        let mut stop = false;
        match verify {
            SpecVerify::Ids(ids) => {
                let choices: Vec<u32> = if pending.is_some() {
                    ids
                } else {
                    let mut choices = Vec::with_capacity(proposals + 1);
                    choices.push(
                        self.sampler
                            .penalties
                            .sample(&mut self.target_next, &self.history),
                    );
                    choices.extend_from_slice(&ids);
                    choices
                };
                for i in 0..proposals {
                    let choice = choices[i];
                    let token = self.output[i];
                    if choice != token {
                        next = Some(choice);
                        break;
                    }
                    accepted += 1;
                    self.history.push(token);
                    if is_stop(token) {
                        stop = true;
                        break;
                    }
                }
                if next.is_none() && !stop {
                    next = Some(choices[proposals]);
                }
            }
            SpecVerify::Logits(mut logits) => {
                let vocab = self.target.config.vocab_size;
                for i in 0..proposals {
                    let target = if pending.is_none() && i == 0 {
                        self.target_next.as_mut_slice()
                    } else {
                        let j = if pending.is_some() { i } else { i - 1 };
                        &mut logits[j * vocab..(j + 1) * vocab]
                    };
                    self.sampler
                        .distribution(target, &self.history, &mut self.target_probs);
                    next = self.sampler.correction(
                        self.output[i],
                        &self.target_probs,
                        &self.draft_probs[i],
                    );
                    if next.is_some() {
                        break;
                    }
                    accepted += 1;
                    self.history.push(self.output[i]);
                    if is_stop(self.output[i]) {
                        stop = true;
                        break;
                    }
                }
                if next.is_none() && !stop {
                    let j = if pending.is_some() {
                        proposals
                    } else {
                        proposals - 1
                    };
                    let bonus = &mut logits[j * vocab..(j + 1) * vocab];
                    next = Some(
                        self.sampler
                            .sample(bonus, &self.history, &mut self.target_probs),
                    );
                }
            }
        }
        self.drafted += proposals;
        self.accepted += accepted;
        // Roll both caches back to the committed prefix; the device rows are
        // position addressed, so only the logical cursor moves.
        self.target_kv.truncate(pos + accepted);
        self.draft_kv.truncate(pos + accepted);
        let committed = accepted + usize::from(pending.is_some());
        if accepted < proposals {
            // A rejected block leaves recurrent state past the committed
            // prefix. The greedy path restores the per-row snapshot taken
            // before row `committed` (the exact single-step state); without
            // snapshots it replays the committed rows through the same
            // single-step kernels. The stochastic path replays through the
            // batched dp4a kernels.
            if self.target.config.specialized_cpu() {
                let mut restored = self.greedy
                    && self
                        .target
                        .restore_hybrid_delta_row(committed, start + committed);
                if !restored {
                    if !self.target.restore_hybrid_delta() {
                        self.finished = true;
                        return Err(SiliexError("CUDA recurrent state rollback failed".into()));
                    }
                    if self.greedy {
                        self.target_kv.truncate(start);
                        for (r, &token) in batch.iter().enumerate().take(committed) {
                            if !self.target.forward_cuda_step(
                                token,
                                start + r,
                                &mut self.target_kv,
                                false,
                                false,
                                usize::MAX,
                            )? {
                                self.finished = true;
                                return Err(SiliexError("CUDA recurrent replay failed".into()));
                            }
                        }
                        restored = true;
                    }
                }
                if !restored {
                    // A fully rejected first block has nothing to replay; the
                    // snapshot restore plus the caller's KV truncation
                    // already leave the exact block-start state.
                    if committed > 0
                        && !self
                            .target
                            // The stochastic replay rebuilds recurrent state
                            // the CPU rejection sampler builds on, so it must
                            // use the exact dp4a kernels just like the
                            // verification.
                            .prefill_cuda_batch(
                                &batch[..committed],
                                start,
                                &mut self.target_kv,
                                false,
                                true,
                            )?
                    {
                        self.finished = true;
                        return Err(SiliexError("CUDA recurrent replay failed".into()));
                    }
                }
            }
            if draft_hybrid {
                if !self.draft.restore_hybrid_delta() {
                    self.finished = true;
                    return Err(SiliexError("CUDA draft recurrent rollback failed".into()));
                }
                if let Some(token) = pending {
                    if !self.draft.forward_gpu_resident(
                        token,
                        pos - 1,
                        &mut self.draft_kv,
                        false,
                    )? {
                        self.finished = true;
                        return Err(SiliexError("CUDA draft replay failed".into()));
                    }
                }
                for i in 0..accepted {
                    if !self.draft.forward_gpu_resident(
                        self.output[i],
                        pos + i,
                        &mut self.draft_kv,
                        false,
                    )? {
                        self.finished = true;
                        return Err(SiliexError("CUDA draft replay failed".into()));
                    }
                }
            }
        }
        if std::env::var_os("SILIEX_SPEC_DEBUG").is_some() {
            eprintln!(
                "[spec] pos={pos} proposals={proposals} accepted={accepted} drafts={:?} next={next:?}",
                &self.output[..proposals]
            );
            if let (Some(draft), Some(verify), Some(rollback), Some(t0)) = (
                t_draft_ms,
                t_verify_ms,
                timing.then(std::time::Instant::now),
                t_draft_start,
            ) {
                let _ = t0;
                eprintln!(
                    "[spec] timing ms: draft={draft:.2} verify={verify:.2} rollback={:.2}",
                    rollback.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        Ok((accepted, next))
    }

    fn verify(
        &mut self,
        pos: usize,
        count: usize,
        is_stop: &impl Fn(u32) -> bool,
    ) -> Result<(usize, Option<u32>)> {
        let vocab = self.target.config.vocab_size;
        let stochastic = !self.sampler.is_greedy();
        if stochastic {
            self.draft_probs.resize_with(count, Vec::new);
        }
        for i in 0..count {
            let probs = if stochastic {
                &mut self.draft_probs[i]
            } else {
                &mut self.target_probs
            };
            let token = self
                .sampler
                .sample(&mut self.draft_next, &self.history, probs);
            self.output.push(token);
            self.history.push(token);
            let result = self.draft.forward(token, pos + i, &mut self.draft_kv);
            let logits = match result {
                Ok(logits) => logits,
                Err(error) => {
                    self.history.truncate(pos);
                    return Err(error);
                }
            };
            self.draft_next.copy_from_slice(logits);
            if is_stop(token) {
                break;
            }
        }
        self.history.truncate(pos);

        let proposals = self.output.len();
        self.verified_logits.resize(proposals * vocab, 0.0);
        self.target.reserve_causal_batch(proposals);
        self.target.forward_causal_batch(
            &self.output,
            pos,
            &mut self.target_kv,
            Some(&mut self.verified_logits),
        )?;

        let mut logits = std::iter::once(self.target_next.as_mut_slice())
            .chain(self.verified_logits.chunks_exact_mut(vocab));
        let mut accepted = 0;
        let mut next = None;
        for &token in &self.output {
            let target = logits.next().expect("target logits for each proposal");
            next = if stochastic {
                self.sampler
                    .distribution(target, &self.history, &mut self.target_probs);
                self.sampler
                    .correction(token, &self.target_probs, &self.draft_probs[accepted])
            } else {
                let greedy = self.sampler.penalties.sample(target, &self.history);
                (greedy != token).then_some(greedy)
            };
            if next.is_some() {
                break;
            }
            accepted += 1;
            self.history.push(token);
            if is_stop(token) {
                break;
            }
        }

        if accepted == proposals && !is_stop(self.output[accepted - 1]) {
            next = Some(self.sampler.sample(
                logits.next().expect("target logits for the bonus token"),
                &self.history,
                &mut self.target_probs,
            ));
        }
        self.history.truncate(pos);
        self.drafted += proposals;
        self.accepted += accepted;
        Ok((accepted, next))
    }
}

struct SpeculativeSampler {
    params: SampleParams,
    penalties: Sampler,
    candidates: Vec<(f32, u32)>,
    rng: u64,
}

impl SpeculativeSampler {
    fn new(params: SampleParams) -> Self {
        let rng = if params.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            params.seed
        };
        let penalties = Sampler::new(SampleParams {
            temperature: 0.0,
            ..params.clone()
        });
        Self {
            params,
            penalties,
            candidates: Vec::new(),
            rng,
        }
    }

    fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0
    }

    fn sample(&mut self, logits: &mut [f32], history: &[u32], probs: &mut Vec<f64>) -> u32 {
        if self.is_greedy() {
            return self.penalties.sample(logits, history);
        }
        self.distribution(logits, history, probs);
        self.sample_weights(probs.iter().copied())
    }

    fn distribution(&mut self, logits: &mut [f32], history: &[u32], probs: &mut Vec<f64>) {
        // The greedy sampler entry point applies the usual history penalties
        // in place. The remaining filters mirror Sampler's stochastic path.
        let top_token = self.penalties.sample(logits, history) as usize;
        probs.resize(logits.len(), 0.0);
        probs.fill(0.0);
        if logits.is_empty() {
            return;
        }
        let inv_temp = self.params.temperature.recip();
        if !inv_temp.is_finite() || inv_temp == 0.0 || !(logits[top_token] * inv_temp).is_finite() {
            probs[top_token] = 1.0;
            return;
        }
        self.candidates.clear();
        self.candidates
            .extend(logits.iter().enumerate().filter_map(|(id, &value)| {
                let value = value * inv_temp;
                value.is_finite().then_some((value, id as u32))
            }));
        let candidates = &mut self.candidates;
        if candidates.is_empty() {
            probs[top_token] = 1.0;
            return;
        }
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        let top_k = self.params.top_k;
        if top_k > 0 && (top_k as usize) < candidates.len() {
            candidates.select_nth_unstable_by(top_k as usize - 1, order);
            candidates.truncate(top_k as usize);
        }
        let peak = candidates
            .iter()
            .map(|c| c.0)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = candidates.iter().map(|c| (c.0 - peak).exp()).sum();
        if self.params.min_p > 0.0 && candidates.len() > 1 {
            let threshold = peak + self.params.min_p.ln();
            candidates.retain(|c| c.0 >= threshold);
        }
        candidates.sort_unstable_by(order);
        for candidate in candidates.iter_mut() {
            candidate.0 = (candidate.0 - peak).exp() / sum;
        }
        let top_p = self.params.top_p;
        if top_p > 0.0 && top_p < 1.0 {
            let mut mass = 0.0;
            let keep = candidates.iter().position(|c| {
                mass += c.0;
                mass >= top_p
            });
            if let Some(last) = keep {
                candidates.truncate(last + 1);
            }
        }
        let mass: f64 = candidates.iter().map(|c| f64::from(c.0)).sum();
        if mass > 0.0 {
            for &(weight, id) in candidates.iter() {
                probs[id as usize] = f64::from(weight) / mass;
            }
        } else {
            probs[top_token] = 1.0;
        }
    }

    fn correction(&mut self, token: u32, target: &[f64], draft: &[f64]) -> Option<u32> {
        let id = token as usize;
        if self.uniform() * draft[id] < target[id] {
            return None;
        }
        let residual = target.iter().zip(draft).map(|(&p, &q)| (p - q).max(0.0));
        Some(self.sample_weights(residual))
    }

    fn sample_weights(&mut self, weights: impl Iterator<Item = f64> + Clone) -> u32 {
        let mass: f64 = weights.clone().sum();
        let mut draw = self.uniform() * mass;
        let mut last = 0;
        for (id, weight) in weights.enumerate() {
            if weight > 0.0 {
                last = id as u32;
                if draw < weight {
                    return last;
                }
                draw -= weight;
            }
        }
        last
    }

    fn uniform(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// LayerSkip shared-hidden self-speculative decoder.
///
/// Draft tokens are proposed with an early-exit forward through the first
/// `draft_layers` transformer layers. Verification resumes from the saved
/// hidden states and evaluates only the remaining layers, so every accepted
/// token is exactly the token chosen by the full-depth model. The draft length
/// adapts with an EWMA acceptance estimate in the inclusive range 1..=6.
pub struct SelfSpeculativeDecoder {
    draft_layers: usize,
    k_draft: usize,
    ewma_accept: f32,
    total_drafted: usize,
    total_accepted: usize,
}

impl SelfSpeculativeDecoder {
    pub fn new(draft_layers: usize, initial_k: usize) -> Self {
        Self {
            draft_layers: draft_layers.max(1),
            k_draft: initial_k.clamp(1, 6),
            ewma_accept: 0.5,
            total_drafted: 0,
            total_accepted: 0,
        }
    }

    /// Draft and verify one speculative block. `last_token` is the most recent
    /// emitted token at `start_pos`; it must not have been forwarded yet. The
    /// returned tokens are full-depth-verified continuations. The final token
    /// in the returned batch has intentionally not been forwarded yet and is
    /// the caller's next `last_token`.
    pub fn step(
        &mut self,
        model: &mut Transformer,
        kv: &mut KvCache,
        sampler: &mut Sampler,
        last_token: u32,
        start_pos: usize,
        history: &[u32],
    ) -> Result<Vec<u32>> {
        // One extra row over the CPU path: the verify batch also carries the
        // bonus token of a fully accepted block.
        let k_gpu = self.k_draft.min(kv.max_seq().saturating_sub(start_pos + 1));
        if k_gpu > 0
            && !model.config.specialized_cpu()
            && model.cuda_spec_verify_ready(k_gpu + 1, start_pos, kv)
        {
            return self.step_gpu(model, kv, sampler, last_token, start_pos, history, k_gpu);
        }
        let k_draft = self.k_draft.min(kv.max_seq().saturating_sub(start_pos));
        if k_draft == 0 {
            // Eviction is safe for a committed token evaluated at full depth.
            let mut logits = model.forward(last_token, start_pos, kv)?.to_vec();
            return Ok(vec![sampler.sample(&mut logits, history)]);
        }
        let mut drafts = Vec::with_capacity(k_draft);
        let mut hiddens = Vec::with_capacity(k_draft);
        let mut cur = last_token;
        for pos in start_pos..start_pos + k_draft {
            let d_tok = {
                let d_logits = model.forward_layers(cur, pos, kv, self.draft_layers)?;
                Sampler::argmax(d_logits)
            };
            hiddens.push(model.snapshot_hidden());
            drafts.push(d_tok);
            cur = d_tok;
        }

        let mut accepted = Vec::with_capacity(drafts.len());
        let mut local_history = history.to_vec();
        let mut n_acc = 0usize;
        for (i, (&draft, hidden)) in drafts.iter().zip(&hiddens).enumerate() {
            let in_tok = if i == 0 { last_token } else { drafts[i - 1] };
            let full_logits =
                model.forward_from_layer(hidden, in_tok, start_pos + i, kv, self.draft_layers)?;
            let mut sampled_logits = full_logits.to_vec();
            let target_tok = sampler.sample(&mut sampled_logits, &local_history);
            accepted.push(target_tok);
            local_history.push(target_tok);
            if target_tok == draft {
                n_acc += 1;
            } else {
                kv.truncate(start_pos + i + 1);
                break;
            }
        }

        self.update_acceptance(n_acc, drafts.len());

        self.total_drafted += drafts.len();
        self.total_accepted += n_acc;
        Ok(accepted)
    }

    /// Device-resident LayerSkip block: the draft chain early-exits after
    /// `draft_layers` layers, and [last_token, d_0..d_{k-1}] is verified
    /// through the full depth in one batched pass. A fully accepted block
    /// also carries the bonus token from the last verified row.
    #[allow(clippy::too_many_arguments)]
    fn step_gpu(
        &mut self,
        model: &mut Transformer,
        kv: &mut KvCache,
        sampler: &mut Sampler,
        last_token: u32,
        start_pos: usize,
        history: &[u32],
        k: usize,
    ) -> Result<Vec<u32>> {
        let mut drafts = Vec::with_capacity(k);
        let mut cur = last_token;
        for i in 0..k {
            let draft = model
                .forward_gpu_resident_layers_argmax(cur, start_pos + i, kv, self.draft_layers)?
                .ok_or_else(|| SiliexError("CUDA LayerSkip draft step failed".into()))?;
            drafts.push(draft);
            cur = draft;
        }
        let mut batch = Vec::with_capacity(k + 1);
        batch.push(last_token);
        batch.extend_from_slice(&drafts);
        let greedy_ids = sampler.plain_greedy();
        let penalty = SpecPenalty::none_if_identity(sampler.params());
        let gpu_pen = penalty.as_ref().filter(|_| greedy_ids);
        let mut full = history.to_vec();
        full.extend_from_slice(&drafts);
        // Row j predicts the token at start_pos + j + 1; its penalty window
        // is the committed prefix plus the first j drafts.
        let windows: Vec<&[u32]> = (0..=k)
            .map(|j| &full[..(start_pos + 1 + j).min(full.len())])
            .collect();
        let verify = if greedy_ids {
            // Greedy verification runs every row through the exact
            // single-token kernel sequence so the committed tokens are
            // bit-for-bit identical to standard greedy generation.
            model.cuda_spec_verify_sequential(&batch, start_pos, kv, gpu_pen, &windows)?
        } else {
            model.cuda_spec_verify(&batch, start_pos, kv, greedy_ids, gpu_pen, &windows)?
        }
        .ok_or_else(|| SiliexError("CUDA LayerSkip verify failed".into()))?;
        let mut accepted = Vec::with_capacity(k + 1);
        let mut n_acc = 0;
        match verify {
            SpecVerify::Ids(ids) => {
                for i in 0..k {
                    accepted.push(ids[i]);
                    if ids[i] == drafts[i] {
                        n_acc += 1;
                    } else {
                        kv.truncate(start_pos + i + 1);
                        break;
                    }
                }
                if n_acc == k {
                    accepted.push(ids[k]);
                }
            }
            SpecVerify::Logits(mut logits) => {
                let vocab = model.config.vocab_size;
                let mut local_history = history.to_vec();
                for i in 0..k {
                    let row = &mut logits[i * vocab..(i + 1) * vocab];
                    let target_tok = sampler.sample(row, &local_history);
                    accepted.push(target_tok);
                    local_history.push(target_tok);
                    if target_tok == drafts[i] {
                        n_acc += 1;
                    } else {
                        kv.truncate(start_pos + i + 1);
                        break;
                    }
                }
                if n_acc == k {
                    let row = &mut logits[k * vocab..(k + 1) * vocab];
                    let bonus = sampler.sample(row, &local_history);
                    accepted.push(bonus);
                }
            }
        }
        self.update_acceptance(n_acc, k);
        self.total_drafted += k;
        self.total_accepted += n_acc;
        Ok(accepted)
    }

    pub(crate) fn update_acceptance(&mut self, n_acc: usize, n_drafted: usize) {
        let rate = n_acc as f32 / n_drafted.max(1) as f32;
        self.ewma_accept = 0.7 * self.ewma_accept + 0.3 * rate;
        if self.ewma_accept > 0.75 && self.k_draft < 6 {
            self.k_draft += 1;
        } else if self.ewma_accept < 0.35 && self.k_draft > 1 {
            self.k_draft -= 1;
        }
    }

    pub fn draft_len(&self) -> usize {
        self.k_draft
    }
    pub fn draft_layers(&self) -> usize {
        self.draft_layers
    }
    pub fn total_drafted(&self) -> usize {
        self.total_drafted
    }
    pub fn total_accepted(&self) -> usize {
        self.total_accepted
    }
}

fn moe_expert_matmul(
    backend: &mut ComputeBackend,
    hot: bool,
    out: &mut [f32],
    w: &TensorView,
    x: &[f32],
) -> Result<()> {
    if hot {
        backend.matmul_vec(out, w, x, None)
    } else {
        backend.cpu.matmul_vec(out, w, x, None)
    }
}

struct MoeScratch {
    router_logits: Vec<f32>,
    selected: Vec<usize>,
    expert_out: Vec<f32>,
    q8_0: Vec<ActQ8_0>,
    q8_k: Vec<BlockQ8_K>,
    q8_0_ready: bool,
    q8_k_ready: bool,
}

impl MoeScratch {
    fn new(experts: usize, width: usize) -> Self {
        let width = if experts == 0 { 0 } else { width };
        Self {
            router_logits: vec![0.0; experts],
            selected: Vec::with_capacity(experts),
            expert_out: vec![0.0; width],
            q8_0: vec![
                ActQ8_0 {
                    d: 0.0,
                    bsum: 0,
                    qs: [0; 32]
                };
                width / 32
            ],
            q8_k: vec![
                BlockQ8_K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16]
                };
                width / 256
            ],
            q8_0_ready: false,
            q8_k_ready: false,
        }
    }

    fn route(&mut self, count: usize, topk: usize) {
        let logits = &mut self.router_logits[..count];
        self.selected.clear();
        self.selected.extend(0..count);
        self.selected.sort_unstable_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or_else(|| logits[b].total_cmp(&logits[a]))
                .then_with(|| a.cmp(&b))
        });
        self.selected.truncate(topk);
        if let Some(&first) = self.selected.first() {
            let max = logits[first];
            let mut sum = 0.0;
            for &idx in &self.selected {
                logits[idx] = (logits[idx] - max).exp();
                sum += logits[idx];
            }
            if sum > 0.0 {
                for &idx in &self.selected {
                    logits[idx] /= sum;
                }
            }
        }
        self.q8_0_ready = false;
        self.q8_k_ready = false;
    }

    fn project(
        &mut self,
        backend: &mut ComputeBackend,
        hot: bool,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
    ) -> Result<()> {
        if hot && !backend.cpu_only() {
            return backend.matmul_vec(out, w, x, None);
        }
        let cols = w.cols();
        let dtype = w.dtype();
        if cols != x.len()
            || out.len() < w.rows()
            || cols == 0
            || !cols.is_multiple_of(dtype.block_size())
        {
            return backend.cpu.matmul_vec(out, w, x, None);
        }

        let rb = w.row_bytes();
        let data = w.data();
        match dtype {
            DType::Q8_0 | DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 => {
                let n = cols / 32;
                let act = &mut self.q8_0[..n];
                if !self.q8_0_ready {
                    quantize_act_q8_0_into(x, act);
                    self.q8_0_ready = true;
                }
                backend
                    .cpu
                    .pool
                    .parallel_rows(w.rows(), out, |first, end, dst| {
                        let weights = &data[first * rb..end * rb];
                        match dtype {
                            DType::Q8_0 => expert_quantized_rows(
                                weights,
                                rb,
                                dst,
                                act,
                                vec_dot_q8_0_q8_0,
                                vec_dot_q8_0_q8_0_2rows,
                            ),
                            DType::Q4_0 => expert_quantized_rows(
                                weights,
                                rb,
                                dst,
                                act,
                                vec_dot_q4_0_q8_0,
                                vec_dot_q4_0_q8_0_2rows,
                            ),
                            _ => {
                                for (row, value) in weights.chunks_exact(rb).zip(dst) {
                                    *value = vec_dot_q32_extra(dtype, row, act);
                                }
                            }
                        }
                    });
            }
            DType::Q2_K | DType::Q3_K | DType::Q4_K | DType::Q5_K | DType::Q6_K => {
                let n = cols / 256;
                let act = &mut self.q8_k[..n];
                if !self.q8_k_ready {
                    quantize_act_q8_k_into(x, act);
                    self.q8_k_ready = true;
                }
                backend.cpu.matmul_expert_k(out, w, act)?;
            }
            _ => return backend.cpu.matmul_vec(out, w, x, None),
        }
        Ok(())
    }
}

fn expert_quantized_rows<T>(
    weights: &[u8],
    row_bytes: usize,
    out: &mut [f32],
    act: &[T],
    single: impl Fn(&[u8], &[T], usize) -> f32,
    pair: impl Fn(&[u8], &[u8], &[T], usize) -> (f32, f32),
) {
    let (pairs, tail) = out.as_chunks_mut::<2>();
    for (rows, dst) in weights.chunks_exact(2 * row_bytes).zip(pairs) {
        let (left, right) = rows.split_at(row_bytes);
        (dst[0], dst[1]) = pair(left, right, act, act.len());
    }
    if let [last] = tail {
        *last = single(&weights[weights.len() - row_bytes..], act, act.len());
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_ffn_one(
    backend: &mut ComputeBackend,
    cache: &mut MoeExpertCache,
    scratch: &mut MoeScratch,
    layer: usize,
    moe: &MoeLayerWeights,
    xin: &[f32],
    out: &mut [f32],
    hb: &mut [f32],
    hb2: &mut [f32],
    arch: ModelArch,
    topk: usize,
) -> Result<()> {
    out.fill(0.0);
    let n_expert = moe.experts.len();
    backend.matmul_vec(
        &mut scratch.router_logits[..n_expert],
        &moe.router,
        xin,
        None,
    )?;
    scratch.route(n_expert, topk);
    for i in 0..scratch.selected.len() {
        let expert_idx = scratch.selected[i];
        let weight = scratch.router_logits[expert_idx];
        let expert = &moe.experts[expert_idx];
        let access = cache.access(ExpertKey::new(layer, expert_idx), expert.bytes());
        for victim in &access.evicted[..access.evicted_len] {
            if victim.layer == layer {
                if let Some(cold) = moe.experts.get(victim.expert) {
                    backend.evict_weight(&cold.gate);
                    backend.evict_weight(&cold.up);
                    backend.evict_weight(&cold.down);
                }
            }
        }
        scratch.project(backend, access.hot, hb, &expert.gate, xin)?;
        scratch.project(backend, access.hot, hb2, &expert.up, xin)?;
        let eff = expert.up.rows();
        if arch.is_gemma() {
            gelu_tanh(&mut hb[..eff]);
            for i in 0..eff {
                hb[i] *= hb2[i];
            }
        } else {
            silu_mul(&mut hb[..eff], &hb2[..eff]);
        }
        moe_expert_matmul(
            backend,
            access.hot,
            &mut scratch.expert_out,
            &expert.down,
            &hb[..eff],
        )?;
        for (dst, src) in out.iter_mut().zip(&scratch.expert_out) {
            *dst += weight * *src;
        }
    }
    if let (Some(gate), Some(up), Some(down)) = (&moe.shared_gate, &moe.shared_up, &moe.shared_down)
    {
        scratch.project(backend, true, hb, gate, xin)?;
        scratch.project(backend, true, hb2, up, xin)?;
        let eff = up.rows();
        silu_mul(&mut hb[..eff], &hb2[..eff]);
        backend.matmul_vec(&mut scratch.expert_out, down, &hb[..eff], None)?;
        vec_add(out, &scratch.expert_out);
    }
    Ok(())
}

fn opt(v: &[f32]) -> Option<&[f32]> {
    if v.is_empty() {
        None
    } else {
        Some(v)
    }
}

fn lookup_row(w: &TensorView, idx: usize, dst: &mut [f32]) -> Result<()> {
    if idx >= w.rows() {
        return Err(SiliexError("embedding index out of bounds".into()));
    }
    let rb = w.row_bytes();
    let start = idx * rb;
    dequantize_row(w.dtype(), &w.data()[start..start + rb], dst)
}

fn matmul_vec(
    backend: &mut ComputeBackend,
    out: &mut [f32],
    w: &TensorView,
    x: &[f32],
    bias: Option<&[f32]>,
) -> Result<()> {
    backend.matmul_vec(out, w, x, bias)
}
#[allow(clippy::too_many_arguments)]
fn embed_token_impl(
    tok_embd: &TensorView,
    pos_embd: Option<&TensorView>,
    arch: ModelArch,
    n_embd: usize,
    token: u32,
    pos: usize,
    dst: &mut [f32],
    tmp: &mut [f32],
) -> Result<()> {
    lookup_row(tok_embd, token as usize, dst)?;
    if arch.is_gemma() {
        let scale = (n_embd as f32).sqrt();
        for v in dst.iter_mut() {
            *v *= scale;
        }
    }
    if let Some(pe) = pos_embd {
        lookup_row(pe, pos, &mut tmp[..n_embd])?;
        vec_add(&mut dst[..n_embd], &tmp[..n_embd]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn project_qkv_batch(
    backend: &mut ComputeBackend,
    lw: &LayerWeights,
    xmat: &[f32],
    qkvmat: &mut [f32],
    qmat: &mut [f32],
    kmat: &mut [f32],
    vmat: &mut [f32],
    batch: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<()> {
    if let Some(wqkv) = lw.wqkv.as_ref() {
        backend.matmul_batch(qkvmat, wqkv, xmat, batch, opt(&lw.wqkv_bias))?;
        let qkv_len = q_dim + 2 * kv_dim;
        for t in 0..batch {
            let src = &qkvmat[t * qkv_len..(t + 1) * qkv_len];
            qmat[t * q_dim..(t + 1) * q_dim].copy_from_slice(&src[..q_dim]);
            kmat[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&src[q_dim..q_dim + kv_dim]);
            vmat[t * kv_dim..(t + 1) * kv_dim]
                .copy_from_slice(&src[q_dim + kv_dim..q_dim + 2 * kv_dim]);
        }
    } else {
        let [wq, wk, wv] = lw
            .split_qkv()
            .ok_or_else(|| SiliexError("missing QKV projection weights".into()))?;
        project_batch_multi(
            backend,
            xmat,
            batch,
            &mut [
                MatmulOut {
                    w: wq,
                    out: qmat,
                    bias: opt(&lw.bq),
                },
                MatmulOut {
                    w: wk,
                    out: kmat,
                    bias: opt(&lw.bk),
                },
                MatmulOut {
                    w: wv,
                    out: vmat,
                    bias: opt(&lw.bv),
                },
            ],
        )?;
    }
    Ok(())
}

fn project_batch_multi(
    backend: &mut ComputeBackend,
    xmat: &[f32],
    batch: usize,
    specs: &mut [MatmulOut<'_>],
) -> Result<()> {
    if batch == 1 {
        backend.matmul_vec_multi(xmat, specs)
    } else {
        backend.matmul_batch_multi(xmat, batch, specs)
    }
}

fn ffn_forward_batch(
    backend: &mut ComputeBackend,
    lw: &LayerWeights,
    xmat: &[f32],
    hb: &mut [f32],
    hb2: &mut [f32],
    batch: usize,
    arch: ModelArch,
) -> Result<()> {
    if let Some(gate) = lw.ffn_gate.as_ref() {
        project_batch_multi(
            backend,
            xmat,
            batch,
            &mut [
                MatmulOut {
                    w: gate,
                    out: hb,
                    bias: None,
                },
                MatmulOut {
                    w: &lw.ffn_up,
                    out: hb2,
                    bias: None,
                },
            ],
        )?;
        let _profile = crate::cpu_profile::Timer::new("Activation");
        if arch.is_gemma() {
            gelu_tanh(hb);
            for i in 0..hb.len() {
                hb[i] *= hb2[i];
            }
        } else {
            backend
                .cpu
                .pool
                .parallel_rows(hb.len(), hb, |start, end, part| {
                    silu_mul(part, &hb2[start..end]);
                });
        }
    } else if lw.specialized.as_ref().is_some_and(|cpu| cpu.fused_gate_up) {
        backend.matmul_batch(hb2, &lw.ffn_up, xmat, batch, opt(&lw.ffn_up_bias))?;
        let width = lw.ffn_down.cols();
        let _profile = crate::cpu_profile::Timer::new("Activation");
        let merged_addr = hb2.as_mut_ptr() as usize;
        let out_addr = hb.as_mut_ptr() as usize;
        backend.cpu.pool.parallel_for(batch, |first, end| {
            for t in first..end {
                // The task owns both the merged projection and output at t.
                let (gate, up, output) = unsafe {
                    let merged = std::slice::from_raw_parts_mut(
                        (merged_addr as *mut f32).add(t * 2 * width),
                        2 * width,
                    );
                    let (gate, up) = merged.split_at_mut(width);
                    let output = std::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(t * width),
                        width,
                    );
                    (gate, up, output)
                };
                silu_mul(gate, up);
                output.copy_from_slice(gate);
            }
        });
    } else {
        backend.matmul_batch(hb, &lw.ffn_up, xmat, batch, opt(&lw.ffn_up_bias))?;
        let _profile = crate::cpu_profile::Timer::new("Activation");
        gelu_tanh(hb);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn project_qkv(
    backend: &mut ComputeBackend,
    lw: &LayerWeights,
    xb: &[f32],
    qkv: &mut [f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    q_dim: usize,
    kv_dim: usize,
) -> Result<()> {
    if let Some(wqkv) = lw.wqkv.as_ref() {
        matmul_vec(backend, qkv, wqkv, xb, opt(&lw.wqkv_bias))?;
        q.copy_from_slice(&qkv[..q_dim]);
        k.copy_from_slice(&qkv[q_dim..q_dim + kv_dim]);
        v.copy_from_slice(&qkv[q_dim + kv_dim..q_dim + 2 * kv_dim]);
    } else {
        let [wq, wk, wv] = lw
            .split_qkv()
            .ok_or_else(|| SiliexError("missing QKV projection weights".into()))?;
        backend.matmul_vec_multi(
            xb,
            &mut [
                MatmulOut {
                    w: wq,
                    out: q,
                    bias: opt(&lw.bq),
                },
                MatmulOut {
                    w: wk,
                    out: k,
                    bias: opt(&lw.bk),
                },
                MatmulOut {
                    w: wv,
                    out: v,
                    bias: opt(&lw.bv),
                },
            ],
        )?;
    }
    Ok(())
}

fn ffn_forward(
    backend: &mut ComputeBackend,
    lw: &LayerWeights,
    xb: &[f32],
    hb: &mut [f32],
    hb2: &mut [f32],
    arch: ModelArch,
) -> Result<()> {
    if let Some(gate) = lw.ffn_gate.as_ref() {
        backend.matmul_vec_multi(
            xb,
            &mut [
                MatmulOut {
                    w: gate,
                    out: hb,
                    bias: None,
                },
                MatmulOut {
                    w: &lw.ffn_up,
                    out: hb2,
                    bias: None,
                },
            ],
        )?;
        let _profile = crate::cpu_profile::Timer::new("Activation");
        if arch.is_gemma() {
            gelu_tanh(hb);
            for i in 0..hb.len() {
                hb[i] *= hb2[i];
            }
        } else {
            silu_mul(hb, hb2);
        }
    } else {
        matmul_vec(backend, hb, &lw.ffn_up, xb, opt(&lw.ffn_up_bias))?;
        let _profile = crate::cpu_profile::Timer::new("Activation");
        gelu_tanh(hb);
    }
    Ok(())
}

fn norm_cpu(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], cfg: &ModelConfig) {
    match cfg.norm_kind {
        NormKind::RmsNorm if w.is_empty() => out.copy_from_slice(x),
        NormKind::RmsNorm => rms_norm(out, x, w, cfg.norm_eps),
        kind => {
            let mean = x.iter().sum::<f32>() / x.len() as f32;
            let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32;
            let inv_std = (variance + cfg.norm_eps).sqrt().recip();
            for (i, (o, v)) in out.iter_mut().zip(x).enumerate() {
                let scale = if kind == NormKind::LayerNormNonParametric {
                    1.0
                } else {
                    w.get(i).copied().unwrap_or(1.0)
                };
                let bias = if kind == NormKind::LayerNorm {
                    b.get(i).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                *o = (v - mean) * inv_std * scale + bias;
            }
        }
    }
}

fn add_residual(x: &mut [f32], branch: &[f32], scale: f32) {
    if scale == 1.0 {
        return vec_add(x, branch);
    }
    for (x, delta) in x.iter_mut().zip(branch) {
        *x += scale * delta;
    }
}

fn project_cpu(
    backend: &mut ComputeBackend,
    w: &TensorView,
    x: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>> {
    if (!bias.is_empty() && bias.len() != w.rows()) || w.cols() != x.len() {
        return Err(SiliexError(format!(
            "invalid projection dimensions for {}",
            w.meta.name
        )));
    }
    let mut out = vec![0.0; w.rows()];
    matmul_vec(backend, &mut out, w, x, opt(bias))?;
    Ok(out)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn activate_ffn(kind: FfnActivation, gate: &mut [f32], up: Option<&[f32]>) {
    match kind {
        FfnActivation::GeGlu | FfnActivation::Gelu => gelu_tanh(gate),
        FfnActivation::Relu2 => gate.iter_mut().for_each(|x| *x = x.max(0.0).powi(2)),
        FfnActivation::SwiGlu => gate.iter_mut().for_each(|x| *x = silu(*x)),
        FfnActivation::ClampedSwiGlu => gate.iter_mut().for_each(|x| {
            let g = x.min(7.0);
            *x = g * sigmoid(g * 1.702);
        }),
    }
    if let Some(up) = up {
        for (g, &u) in gate.iter_mut().zip(up) {
            *g *= if kind == FfnActivation::ClampedSwiGlu {
                1.0 + u.clamp(-7.0, 7.0)
            } else {
                u
            };
        }
    }
}

fn expert_bias(bias: &[f32], expert: usize, width: usize) -> &[f32] {
    bias.get(expert * width..(expert + 1) * width)
        .unwrap_or(&[])
}

fn route_experts(
    cfg: &ModelConfig,
    logits: &mut [f32],
    selection_bias: &[f32],
) -> Vec<(usize, f32)> {
    match cfg.moe_routing {
        MoeRouting::Softmax => {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            logits.iter_mut().for_each(|x| *x = (*x - max).exp());
            let normalizer = logits.iter().sum::<f32>().recip();
            logits.iter_mut().for_each(|x| *x *= normalizer);
        }
        MoeRouting::Sigmoid => logits.iter_mut().for_each(|x| *x = sigmoid(*x)),
    }
    let score = |i: usize| logits[i] + selection_bias.get(i).copied().unwrap_or(0.0);
    let groups = cfg.expert_group_count;
    let mut experts: Vec<_> = if groups > 1 && logits.len().is_multiple_of(groups) {
        let width = logits.len() / groups;
        let mut top_groups: Vec<_> = (0..groups)
            .map(|g| {
                let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for e in g * width..(g + 1) * width {
                    let value = score(e);
                    if value >= first {
                        second = first;
                        first = value;
                    } else {
                        second = second.max(value);
                    }
                }
                (g, if width == 1 { first } else { first + second })
            })
            .collect();
        top_groups.sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then_with(|| a.cmp(b)));
        top_groups.truncate(cfg.expert_group_used_count);
        top_groups
            .into_iter()
            .flat_map(|(g, _)| g * width..(g + 1) * width)
            .collect()
    } else {
        (0..logits.len()).collect()
    };
    experts.sort_unstable_by(|&left, &right| {
        score(right)
            .total_cmp(&score(left))
            .then_with(|| left.cmp(&right))
    });
    experts.truncate(cfg.n_expert_used);
    let denom = if cfg.norm_top_k_prob {
        experts.iter().map(|&e| logits[e]).sum::<f32>().max(1e-20)
    } else {
        1.0
    };
    experts
        .into_iter()
        .map(|e| (e, logits[e] * cfg.expert_weights_scale / denom))
        .collect()
}

fn cpu_moe(
    backend: &mut ComputeBackend,
    cfg: &ModelConfig,
    moe: &MoeLayerWeights,
    w: &CpuMoe,
    x: &[f32],
    router_input: &[f32],
) -> Result<Vec<f32>> {
    let mut logits = project_cpu(backend, &moe.router, router_input, &w.router_bias)?;
    if cfg.router_logit_softcapping > 0.0 {
        sanitize_logits(&mut logits, cfg.router_logit_softcapping);
    }
    if logits.len() != moe.experts.len() {
        return Err(SiliexError(
            "MoE router width differs from expert count".into(),
        ));
    }
    let mut result = vec![0.0; cfg.n_embd];
    for (e, prob) in route_experts(cfg, &mut logits, &w.selection_bias) {
        let expert = &moe.experts[e];
        let width = expert.down.cols();
        let before_ffn = cfg.arch == ModelArch::Llama4;
        let scaled = if before_ffn {
            Some(x.iter().map(|x| x * prob).collect::<Vec<_>>())
        } else {
            None
        };
        let x = scaled.as_deref().unwrap_or(x);
        let gate = if w.fused_gate_up {
            let mut merged = project_cpu(backend, &expert.gate, x, &[])?;
            if merged.len() != 2 * width {
                return Err(SiliexError("invalid fused expert projection".into()));
            }
            let up = merged.split_off(width);
            activate_ffn(cfg.ffn_activation, &mut merged, Some(&up));
            merged
        } else {
            let mut gate = project_cpu(
                backend,
                &expert.gate,
                x,
                expert_bias(&w.gate_bias, e, width),
            )?;
            let up = project_cpu(backend, &expert.up, x, expert_bias(&w.up_bias, e, width))?;
            activate_ffn(cfg.ffn_activation, &mut gate, Some(&up));
            gate
        };
        let output = project_cpu(
            backend,
            &expert.down,
            &gate,
            expert_bias(&w.down_bias, e, cfg.n_embd),
        )?;
        let prob = if before_ffn { 1.0 } else { prob };
        add_residual(
            &mut result,
            &output,
            prob * w.down_scale.get(e).copied().unwrap_or(1.0),
        );
    }
    if let (Some(up), Some(down)) = (&moe.shared_up, &moe.shared_down) {
        let mut hidden = project_cpu(backend, up, x, &[])?;
        if let Some(gate) = &moe.shared_gate {
            let mut g = project_cpu(backend, gate, x, &[])?;
            activate_ffn(cfg.ffn_activation, &mut g, Some(&hidden));
            hidden = g;
        } else {
            activate_ffn(cfg.ffn_activation, &mut hidden, None);
        }
        let output = project_cpu(backend, down, &hidden, &[])?;
        let weight = w
            .shared_router
            .as_ref()
            .map(|gate| project_cpu(backend, gate, x, &[]).map(|v| sigmoid(v[0])))
            .transpose()?
            .unwrap_or(1.0);
        add_residual(&mut result, &output, weight);
    }
    Ok(result)
}

fn cpu_ffn(
    backend: &mut ComputeBackend,
    kind: FfnActivation,
    layer: &LayerWeights,
    x: &[f32],
) -> Result<Vec<f32>> {
    let mut up = project_cpu(backend, &layer.ffn_up, x, &layer.ffn_up_bias)?;
    if let Some(gate) = &layer.ffn_gate {
        let bias = &layer
            .specialized
            .as_ref()
            .expect("CPU layer weights")
            .ffn_gate_bias;
        let mut hidden = project_cpu(backend, gate, x, bias)?;
        if hidden.len() != up.len() {
            return Err(SiliexError(format!(
                "mismatched gate and up projections for {}",
                gate.meta.name
            )));
        }
        activate_ffn(kind, &mut hidden, Some(&up));
        up = hidden;
    } else if layer
        .specialized
        .as_ref()
        .is_some_and(|cpu| cpu.fused_gate_up)
    {
        let width = up.len() / 2;
        let (gate, values) = up.split_at_mut(width);
        activate_ffn(kind, gate, Some(values));
        up.truncate(width);
    } else {
        activate_ffn(kind, &mut up, None);
    }
    project_cpu(backend, &layer.ffn_down, &up, &layer.ffn_down_bias)
}

fn l2_norm(x: &mut [f32], eps: f32) {
    let scale = (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt().recip();
    x.iter_mut().for_each(|v| *v *= scale);
}

fn alibi_slope(bias: f32, heads: usize, head: usize) -> f32 {
    let power = 1 << heads.ilog2();
    let exponent = if head < power {
        (head + 1) as f32
    } else {
        (2 * (head - power) + 1) as f32 / 2.0
    };
    (-bias * exponent / power as f32).exp2()
}

fn pad_heads(values: &[f32], width: usize, heads: usize, stride: usize) -> Vec<f32> {
    let mut padded = vec![0.0; stride * heads];
    for (src, dst) in values
        .chunks_exact(width)
        .zip(padded.chunks_exact_mut(stride))
    {
        dst[..width].copy_from_slice(src);
    }
    padded
}

#[allow(clippy::too_many_arguments)]
fn cpu_attention(
    backend: &mut ComputeBackend,
    cfg: &ModelConfig,
    layer: &LayerWeights,
    rope: &RopeTable,
    index: usize,
    pos: usize,
    x: &[f32],
    kv: &mut KvCache,
) -> Result<Vec<f32>> {
    let cpu = layer.specialized.as_ref().expect("CPU layer weights");
    let window = cfg.layer_sliding_window(index);
    let heads = cfg.heads(index);
    let split_mla = cpu.mla.as_ref().is_some_and(|m| m.kv_b.is_none());
    let key_heads = if split_mla {
        1
    } else if cpu.mla.is_some() {
        heads
    } else {
        cfg.kv_heads(cfg.kv_source(index))
    };
    let (key_width, value_width) = if window > 0 {
        (cfg.head_dim_local, cfg.v_head_dim_local)
    } else {
        (cfg.head_dim, cfg.v_head_dim)
    };
    let (kd, vd) = if split_mla {
        (cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.kv_lora_rank)
    } else {
        (key_width, value_width)
    };
    if heads == 0
        || key_heads == 0
        || !heads.is_multiple_of(key_heads)
        || kd == 0
        || vd == 0
        || kd.max(vd) > kv.head_dim()
        || key_heads > kv.n_head_kv()
        || cpu.cache_layer >= kv.n_layer()
    {
        return Err(SiliexError(format!(
            "invalid attention or cache dimensions at layer {index}"
        )));
    }
    let (mut q, mut k, mut v) = if cpu.shares_kv {
        let q = if let Some(w) = &layer.wq {
            project_cpu(backend, w, x, &layer.bq)?
        } else {
            let w = layer
                .wqkv
                .as_ref()
                .ok_or_else(|| SiliexError("missing shared-KV query projection".into()))?;
            let mut q = project_cpu(backend, w, x, &layer.wqkv_bias)?;
            q.truncate(heads * kd);
            q
        };
        (q, Vec::new(), Vec::new())
    } else if let Some(mla) = &cpu.mla {
        project_mla(backend, cfg, mla, x, heads, key_width, value_width)?
    } else if let Some(w) = &layer.wqkv {
        let mut qkv = project_cpu(backend, w, x, &layer.wqkv_bias)?;
        let q_size = heads * kd * if cfg.arch == ModelArch::Qwen35 { 2 } else { 1 };
        if qkv.len() != q_size + key_heads * (kd + vd) {
            return Err(SiliexError(format!(
                "invalid fused QKV dimensions at layer {index}"
            )));
        }
        let v = qkv.split_off(q_size + key_heads * kd);
        let k = qkv.split_off(q_size);
        (qkv, k, v)
    } else {
        let project = |backend: &mut ComputeBackend, w: &Option<TensorView>, bias: &[f32]| {
            project_cpu(
                backend,
                w.as_ref()
                    .ok_or_else(|| SiliexError(format!("missing QKV at layer {index}")))?,
                x,
                bias,
            )
        };
        let k = project(backend, &layer.wk, &layer.bk)?;
        let v = if cfg.arch == ModelArch::Gemma4 && layer.wv.is_none() {
            k.clone()
        } else {
            project(backend, &layer.wv, &layer.bv)?
        };
        (project(backend, &layer.wq, &layer.bq)?, k, v)
    };
    if cfg.qkv_clamp > 0.0 {
        for values in [&mut q, &mut k, &mut v] {
            for x in values {
                *x = x.clamp(-cfg.qkv_clamp, cfg.qkv_clamp);
            }
        }
    }
    let mut gate = Vec::new();
    if cfg.arch == ModelArch::Qwen35 && q.len() == 2 * heads * kd {
        gate.reserve(heads * kd);
        for h in 0..heads {
            let i = 2 * h * kd;
            gate.extend_from_slice(&q[i + kd..i + 2 * kd]);
            q.copy_within(i..i + kd, h * kd);
        }
        q.truncate(heads * kd);
    }
    if q.len() != heads * kd
        || (!cpu.shares_kv && (k.len() != key_heads * kd || v.len() != key_heads * vd))
        || (!gate.is_empty() && kd != vd)
    {
        return Err(SiliexError(format!(
            "invalid Q/K/V dimensions at layer {index}"
        )));
    }
    let uses_rope = rope.half > 0
        && !(cfg.arch_str == "cohere2" && window == 0)
        && !(cfg.nope_interval != 0 && (index + 1).is_multiple_of(cfg.nope_interval));
    let rope_position = uses_rope.then(|| rope.position(pos));
    for (values, weights, biases) in [
        (&mut q, &layer.q_norm, &cpu.q_norm_bias),
        (&mut k, &layer.k_norm, &cpu.k_norm_bias),
    ] {
        let full_norm = cfg.qk_full_norm && weights.len() == values.len();
        if full_norm {
            if cfg.qk_layer_norm {
                let mut normalized = vec![0.0; values.len()];
                layer_norm(&mut normalized, values, weights, opt(biases), cfg.norm_eps);
                *values = normalized;
            } else {
                rms_norm_in_place(values, weights, cfg.norm_eps);
            }
        }
        let mut scratch = vec![0.0; kd];
        for (h, head) in values.chunks_exact_mut(kd).enumerate() {
            let weights = if weights.len() > kd {
                weights.get(h * kd..(h + 1) * kd).unwrap_or(&[])
            } else {
                weights
            };
            if !full_norm && weights.len() == kd {
                if cfg.qk_layer_norm {
                    let b = if biases.len() == kd {
                        opt(biases)
                    } else {
                        biases.get(h * kd..(h + 1) * kd)
                    };
                    layer_norm(&mut scratch, head, weights, b, cfg.norm_eps);
                    head.copy_from_slice(&scratch);
                } else {
                    rms_norm_in_place(head, weights, cfg.norm_eps);
                }
            }
            if let Some((cos, sin)) = &rope_position {
                let offset = if split_mla {
                    cfg.kv_lora_rank
                } else if cpu.mla.is_some() {
                    cfg.qk_nope_head_dim
                } else {
                    0
                };
                let dim = kd - offset;
                rope_inplace_cached(
                    &mut head[offset..],
                    1,
                    dim,
                    rope.half.min(dim / 2),
                    cos,
                    sin,
                    cfg.pos_emb_kind == PosEmbKind::RopeNeoX,
                );
            }
            if cfg.qk_l2_norm && uses_rope {
                let scale = rms_scale(head, cfg.norm_eps);
                head.iter_mut().for_each(|v| *v *= scale);
            }
        }
    }
    let width = kv.head_dim();
    if !cpu.shares_kv {
        if cfg.arch == ModelArch::Gemma4 {
            for value in v.chunks_exact_mut(vd) {
                let scale = rms_scale(value, cfg.norm_eps);
                value.iter_mut().for_each(|v| *v *= scale);
            }
        }
        if kd == width && vd == width && key_heads == kv.n_head_kv() {
            kv.append(cpu.cache_layer, pos, &k, &v);
        } else {
            let k = pad_heads(&k, kd, kv.n_head_kv(), width);
            let v = pad_heads(&v, vd, kv.n_head_kv(), width);
            kv.append(cpu.cache_layer, pos, &k, &v);
        }
    }
    let scale = if cfg.attention_scale == 0.0 {
        (key_width as f32).sqrt().recip()
    } else {
        cfg.attention_scale
    };
    let temp = if !uses_rope && cfg.attn_temp_floor_scale > 0.0 {
        1.0 + cfg.attn_temp_scale
            * (((pos as f32 + cfg.attn_temp_offset) / cfg.attn_temp_floor_scale).floor()).ln_1p()
    } else {
        1.0
    };
    let first = match (window, cfg.arch) {
        (0, _) => 0,
        (window, ModelArch::Llama4) => pos / window * window,
        (window, _) => (pos + 1).saturating_sub(window),
    };
    let mut out = vec![0.0; heads * vd];
    let mut query = vec![0.0; width];
    let mut value = vec![0.0; width];
    for (h, (qh, o)) in q.chunks_exact(kd).zip(out.chunks_exact_mut(vd)).enumerate() {
        query[..kd].copy_from_slice(qh);
        let bias = AttentionBias {
            alibi_slope: if cfg.pos_emb_kind == PosEmbKind::Alibi {
                alibi_slope(cfg.alibi_bias, heads, h)
            } else {
                0.0
            },
            sink: cpu.sinks.get(h).copied(),
        };
        kv.attend_biased(
            cpu.cache_layer,
            h / (heads / key_heads),
            pos + 1,
            first,
            &query,
            scale * temp,
            cfg.attn_logit_softcapping,
            &mut value,
            bias,
        );
        o.copy_from_slice(&value[..vd]);
    }
    for (o, g) in out.iter_mut().zip(gate) {
        *o *= sigmoid(g);
    }
    if split_mla {
        let wv = cpu
            .mla
            .as_ref()
            .and_then(|m| m.v_b.as_ref())
            .ok_or_else(|| SiliexError("missing split MLA value projection".into()))?;
        let mut projected = Vec::with_capacity(heads * value_width);
        for (h, value) in out.chunks_exact(vd).enumerate() {
            let w = wv.expert_slice(h, value_width)?;
            projected.extend(project_cpu(backend, &w, value, &[])?);
        }
        out = projected;
    }
    project_cpu(backend, &layer.wo, &out, &layer.bo)
}

#[allow(clippy::too_many_arguments)]
fn project_mla(
    backend: &mut ComputeBackend,
    cfg: &ModelConfig,
    w: &MlaWeights,
    x: &[f32],
    heads: usize,
    kd: usize,
    vd: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let mut q_in = Vec::new();
    if let Some(q_a) = &w.q_a {
        q_in = project_cpu(backend, q_a, x, &[])?;
        if q_in.len() != w.q_a_norm.len() {
            return Err(SiliexError("invalid MLA query rank".into()));
        }
        rms_norm_in_place(&mut q_in, &w.q_a_norm, cfg.norm_eps);
    }
    let q = project_cpu(
        backend,
        &w.q_b,
        if w.q_a.is_some() { &q_in } else { x },
        &[],
    )?;
    let mut kv = project_cpu(backend, &w.kv_a, x, &[])?;
    let rank = cfg.kv_lora_rank;
    let nope = cfg.qk_nope_head_dim;
    let rot = cfg.qk_rope_head_dim;
    if kv.len() != rank + rot || w.kv_a_norm.len() != rank || nope + rot != kd {
        return Err(SiliexError("invalid MLA KV rank or RoPE dimensions".into()));
    }
    let (kv, rope_key) = kv.split_at_mut(rank);
    rms_norm_in_place(kv, &w.kv_a_norm, cfg.norm_eps);
    let Some(kv_b) = &w.kv_b else {
        let k_b = w
            .k_b
            .as_ref()
            .ok_or_else(|| SiliexError("missing split MLA key projection".into()))?;
        if q.len() != heads * kd {
            return Err(SiliexError(
                "invalid MLA query projection dimensions".into(),
            ));
        }
        let mut absorbed = Vec::with_capacity(heads * (rank + rot));
        for (h, query) in q.chunks_exact(kd).enumerate() {
            let w = k_b.expert_slice(h, rank)?;
            absorbed.extend(project_cpu(backend, &w, &query[..nope], &[])?);
            absorbed.extend_from_slice(&query[nope..]);
        }
        let mut key = kv.to_vec();
        key.extend_from_slice(rope_key);
        return Ok((absorbed, key, kv.to_vec()));
    };
    let expanded = project_cpu(backend, kv_b, kv, &[])?;
    if expanded.len() != heads * (nope + vd) {
        return Err(SiliexError("invalid MLA KV expansion dimensions".into()));
    }
    let mut k = Vec::with_capacity(heads * kd);
    let mut v = Vec::with_capacity(heads * vd);
    for head in expanded.chunks_exact(nope + vd) {
        k.extend_from_slice(&head[..nope]);
        k.extend_from_slice(rope_key);
        v.extend_from_slice(&head[nope..]);
    }
    Ok((q, k, v))
}

fn supports_specialized_batch(
    cfg: &ModelConfig,
    layers: &[LayerWeights],
    input_norm: &[f32],
    has_layer_embedding: bool,
) -> bool {
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    matches!(cfg.arch_str.as_str(), "plamo3" | "qwen35")
        && cfg.norm_kind == NormKind::RmsNorm
        && cfg.ffn_activation == FfnActivation::SwiGlu
        && cfg.pos_emb_kind == PosEmbKind::RopeNeoX
        && !cfg.parallel_residual
        && !cfg.qk_full_norm
        && !cfg.qk_layer_norm
        && !cfg.qk_l2_norm
        && !cfg.has_attn_sinks
        && cfg.nope_interval == 0
        && cfg.embedding_scale == 1.0
        && cfg.residual_scale == 1.0
        && cfg.attn_output_scale == 1.0
        && cfg.logit_scale == 1.0
        && cfg.qkv_clamp == 0.0
        && cfg.head_dim == cfg.v_head_dim
        && cfg.head_dim == cfg.head_dim_local
        && cfg.head_dim == cfg.v_head_dim_local
        && input_norm.is_empty()
        && !has_layer_embedding
        && layers.iter().enumerate().all(|(l, layer)| {
            let Some(cpu) = &layer.specialized else {
                return false;
            };
            let ffn_width = layer.ffn_down.cols();
            cfg.heads(l) == cfg.n_head
                && cfg.kv_heads(l) == cfg.n_head_kv
                && !cpu.shares_kv
                && cpu.mla.is_none()
                && cpu.sinks.is_empty()
                && cpu.attn_norm_alt.is_empty()
                && cpu.output_scale == 1.0
                && layer.moe.is_none()
                && layer.ffn_up_bias.is_empty()
                && cpu.ffn_gate_bias.is_empty()
                && ffn_width <= cfg.n_ff
                && (cpu.fused_gate_up
                    || layer.ffn_up.rows() == ffn_width
                        && layer
                            .ffn_gate
                            .as_ref()
                            .is_some_and(|gate| gate.rows() == ffn_width))
                && (cfg.post_norm
                    || (layer.post_attention_norm.is_empty() && layer.post_ffw_norm.is_empty()))
                && if let Some(weights) = &cpu.recurrent {
                    cfg.arch == ModelArch::Qwen35 && weights.scan.is_none()
                } else {
                    let valid_q = |width| {
                        width == q_dim || cfg.arch == ModelArch::Qwen35 && width == 2 * q_dim
                    };
                    layer.wo.cols() == q_dim
                        && [
                            (&layer.q_norm, &cpu.q_norm_bias),
                            (&layer.k_norm, &cpu.k_norm_bias),
                        ]
                        .into_iter()
                        .all(|(norm, bias)| {
                            bias.is_empty() && (norm.is_empty() || norm.len() == cfg.head_dim)
                        })
                        && if let Some(w) = &layer.wqkv {
                            w.rows().checked_sub(2 * kv_dim).is_some_and(valid_q)
                        } else {
                            layer.split_qkv().is_some_and(|[q, k, v]| {
                                valid_q(q.rows()) && k.rows() == kv_dim && v.rows() == kv_dim
                            })
                        }
                }
        })
}

#[derive(Default)]
struct DeltaBatchScratch {
    qkvg: Vec<f32>,
    gate: Vec<f32>,
    beta_alpha: Vec<f32>,
    y: Vec<f32>,
}

impl DeltaBatchScratch {
    fn new(cfg: &ModelConfig, layers: &[LayerWeights]) -> Self {
        let max_proj = layers
            .iter()
            .filter_map(|layer| layer.specialized.as_ref()?.recurrent.as_ref())
            .map(|w| w.in_proj.rows())
            .max()
            .unwrap_or(0);
        Self {
            qkvg: vec![0.0; 64 * max_proj],
            gate: vec![0.0; 64 * cfg.ssm_inner_size],
            beta_alpha: vec![0.0; 128 * cfg.ssm_time_step_rank],
            y: vec![0.0; 64 * cfg.ssm_inner_size],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        &mut self,
        backend: &mut ComputeBackend,
        cfg: &ModelConfig,
        w: &RecurrentWeights,
        x: &[f32],
        output: &mut [f32],
        batch: usize,
        pos: usize,
        state: &mut RecurrentState,
    ) -> Result<()> {
        if state.next_pos != pos {
            return Err(SiliexError(format!(
                "recurrent layer expected position {}, got {pos}",
                state.next_pos
            )));
        }
        let (dk, groups, heads, inner) = (
            cfg.ssm_state_size,
            cfg.ssm_group_count,
            cfg.ssm_time_step_rank,
            cfg.ssm_inner_size,
        );
        let qk = groups * dk;
        let channels = 2 * qk + inner;
        let width = w.in_proj.rows();
        let merged_gate = width == channels + inner;
        if dk == 0
            || groups == 0
            || heads == 0
            || !heads.is_multiple_of(groups)
            || inner != heads * dk
            || w.a.len() != heads
            || w.dt.len() != heads
            || w.norm.len() != dk
            || cfg.ssm_conv_kernel == 0
            || w.conv_by_tap.len() != channels * cfg.ssm_conv_kernel
            || !(merged_gate
                || width == channels && w.gate.as_ref().is_some_and(|g| g.rows() == inner))
        {
            return Err(SiliexError("invalid Gated DeltaNet dimensions".into()));
        }
        let qkvg = &mut self.qkvg[..batch * width];
        let ba = &mut self.beta_alpha[..batch * 2 * heads];
        if let Some(ba_weights) = w.beta_alpha.as_ref().filter(|weights| {
            merged_gate
                && weights.rows() == 2 * heads
                && (batch == 1 || weights.dtype() == w.in_proj.dtype())
        }) {
            project_batch_multi(
                backend,
                x,
                batch,
                &mut [
                    MatmulOut {
                        w: &w.in_proj,
                        out: qkvg,
                        bias: None,
                    },
                    MatmulOut {
                        w: ba_weights,
                        out: ba,
                        bias: None,
                    },
                ],
            )?;
        } else {
            backend.matmul_batch(qkvg, &w.in_proj, x, batch, None)?;
            if !merged_gate {
                backend.matmul_batch(
                    &mut self.gate[..batch * inner],
                    w.gate.as_ref().unwrap(),
                    x,
                    batch,
                    None,
                )?;
            }
            if let Some(weights) = &w.beta_alpha {
                if weights.rows() != 2 * heads {
                    return Err(SiliexError(
                        "invalid Gated DeltaNet beta/alpha dimensions".into(),
                    ));
                }
                backend.matmul_batch(ba, weights, x, batch, None)?;
            } else {
                let (beta, alpha) = w
                    .beta
                    .as_ref()
                    .zip(w.alpha.as_ref())
                    .filter(|(b, a)| b.rows() == heads && a.rows() == heads)
                    .ok_or_else(|| {
                        SiliexError("missing Gated DeltaNet beta/alpha projections".into())
                    })?;
                let (betas, alphas) = ba.split_at_mut(batch * heads);
                project_batch_multi(
                    backend,
                    x,
                    batch,
                    &mut [
                        MatmulOut {
                            w: beta,
                            out: betas,
                            bias: None,
                        },
                        MatmulOut {
                            w: alpha,
                            out: alphas,
                            bias: None,
                        },
                    ],
                )?;
            }
        }

        let mut profile = crate::cpu_profile::Stamp::new();
        state.conv.resize(channels * (cfg.ssm_conv_kernel - 1), 0.0);
        for row in qkvg.chunks_exact_mut(width) {
            delta_conv(
                w,
                &mut row[..channels],
                &mut state.conv,
                cfg.ssm_conv_kernel,
            );
            for head in row[..2 * qk].chunks_exact_mut(dk) {
                l2_norm(head, cfg.norm_eps);
            }
        }
        profile.mark("DeltaNet convolution");
        let y = &mut self.y[..batch * inner];
        state.values.resize(heads * dk * dk, 0.0);
        let scale = (dk as f32).sqrt().recip();
        let y_addr = y.as_mut_ptr() as usize;
        let state_addr = state.values.as_mut_ptr() as usize;
        let gate = &self.gate;
        backend.cpu.pool.parallel_for(heads, |start, end| {
            for head in start..end {
                // Each worker exclusively owns the matrix for this head.
                let matrix = unsafe {
                    std::slice::from_raw_parts_mut(
                        (state_addr as *mut f32).add(head * dk * dk),
                        dk * dk,
                    )
                };
                let group = head % groups * dk;
                let from = head * dk;
                for (t, row) in qkvg.chunks_exact(width).enumerate() {
                    let q = &row[group..group + dk];
                    let k = &row[qk + group..qk + group + dk];
                    let v = &row[2 * qk + from..2 * qk + from + dk];
                    let (beta, alpha) = if w.beta_alpha.is_some() {
                        (ba[t * 2 * heads + head], ba[t * 2 * heads + heads + head])
                    } else {
                        (ba[t * heads + head], ba[(batch + t) * heads + head])
                    };
                    let decay = (w.a[head] * softplus(alpha + w.dt[head])).exp();
                    // Each worker owns disjoint head slices at every token.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(
                            (y_addr as *mut f32).add(t * inner + from),
                            dk,
                        )
                    };
                    delta_update(matrix, q, k, v, decay, sigmoid(beta), scale, out);
                    rms_norm_in_place(out, &w.norm, cfg.norm_eps);
                    let z = if merged_gate {
                        &row[channels + from..channels + from + dk]
                    } else {
                        &gate[t * inner + from..t * inner + from + dk]
                    };
                    delta_silu_gate(out, z);
                }
            }
        });
        profile.mark("DeltaNet state");
        backend.matmul_batch(output, &w.out, y, batch, None)?;
        profile.mark("DeltaNet output");
        state.next_pos = pos + batch;
        Ok(())
    }
}

fn delta_silu_gate(values: &mut [f32], gate: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if values.len().is_multiple_of(8) && has_avx2_fma_f16c() {
        unsafe { delta_silu_gate_avx2(values, gate) };
        return;
    }
    for (value, &gate) in values.iter_mut().zip(gate) {
        *value *= silu(gate);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn delta_silu_gate_avx2(values: &mut [f32], gate: &[f32]) {
    for i in (0..values.len()).step_by(8) {
        let value = values.as_mut_ptr().add(i);
        let gate = _mm256_loadu_ps(gate.as_ptr().add(i));
        let denom = _mm256_add_ps(
            _mm256_set1_ps(1.0),
            exp_ps(_mm256_xor_ps(gate, _mm256_set1_ps(-0.0))),
        );
        _mm256_storeu_ps(
            value,
            _mm256_mul_ps(_mm256_loadu_ps(value), _mm256_div_ps(gate, denom)),
        );
    }
}

fn delta_conv(w: &RecurrentWeights, input: &mut [f32], history: &mut [f32], taps: usize) {
    let channels = input.len();
    #[cfg(target_arch = "x86_64")]
    if channels.is_multiple_of(8)
        && (w.conv_bias.is_empty() || w.conv_bias.len() == channels)
        && has_avx2_fma_f16c()
    {
        // History and weights are tap-major, with a full vector of channels per tap.
        unsafe { delta_conv_avx2(&w.conv_by_tap, &w.conv_bias, input, history, taps) };
        return;
    }
    for (c, x) in input.iter_mut().enumerate() {
        let mut sum = 0.0;
        for i in 0..taps - 1 {
            let offset = i * channels + c;
            sum += history[offset] * w.conv_by_tap[offset];
            history[offset] = if i + 1 == taps - 1 {
                *x
            } else {
                history[offset + channels]
            };
        }
        *x = silu(
            w.conv_bias.get(c).copied().unwrap_or(0.0)
                + sum
                + *x * w.conv_by_tap[(taps - 1) * channels + c],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn delta_conv_avx2(
    weights: &[f32],
    bias: &[f32],
    input: &mut [f32],
    history: &mut [f32],
    taps: usize,
) {
    let channels = input.len();
    for c in (0..channels).step_by(8) {
        let x = _mm256_loadu_ps(input.as_ptr().add(c));
        let mut sum = _mm256_setzero_ps();
        for i in 0..taps - 1 {
            let offset = i * channels + c;
            let h = _mm256_loadu_ps(history.as_ptr().add(offset));
            sum = _mm256_fmadd_ps(h, _mm256_loadu_ps(weights.as_ptr().add(offset)), sum);
            let next = if i + 1 == taps - 1 {
                x
            } else {
                _mm256_loadu_ps(history.as_ptr().add(offset + channels))
            };
            _mm256_storeu_ps(history.as_mut_ptr().add(offset), next);
        }
        if !bias.is_empty() {
            sum = _mm256_add_ps(sum, _mm256_loadu_ps(bias.as_ptr().add(c)));
        }
        sum = _mm256_fmadd_ps(
            x,
            _mm256_loadu_ps(weights.as_ptr().add((taps - 1) * channels + c)),
            sum,
        );
        let sigmoid_denominator = _mm256_add_ps(
            _mm256_set1_ps(1.0),
            exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), sum)),
        );
        _mm256_storeu_ps(
            input.as_mut_ptr().add(c),
            _mm256_div_ps(sum, sigmoid_denominator),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn delta_update(
    matrix: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    scale: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if q.len().is_multiple_of(8)
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
    {
        unsafe { delta_update_avx2(matrix, q, k, v, decay, beta, scale, out) };
        return;
    }
    delta_update_scalar(matrix, q, k, v, decay, beta, scale, out);
}

#[allow(clippy::too_many_arguments)]
fn delta_update_scalar(
    matrix: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    scale: f32,
    out: &mut [f32],
) {
    for ((row, &value), output) in matrix.chunks_exact_mut(q.len()).zip(v).zip(out) {
        row.iter_mut().for_each(|s| *s *= decay);
        let prediction = row.iter().zip(k).map(|(s, k)| s * k).sum::<f32>();
        let delta = beta * (value - prediction);
        let mut result = 0.0;
        for ((s, &k), &q) in row.iter_mut().zip(k).zip(q) {
            *s += delta * k;
            result += *s * q;
        }
        *output = result * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn delta_update_avx2(
    matrix: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    scale: f32,
    out: &mut [f32],
) {
    let decay = _mm256_set1_ps(decay);
    for ((row, &value), output) in matrix.chunks_exact_mut(q.len()).zip(v).zip(out) {
        let mut pred = _mm256_setzero_ps();
        for i in (0..q.len()).step_by(8) {
            let s = _mm256_mul_ps(_mm256_loadu_ps(row.as_ptr().add(i)), decay);
            pred = _mm256_fmadd_ps(s, _mm256_loadu_ps(k.as_ptr().add(i)), pred);
        }
        let delta = _mm256_set1_ps(beta * (value - delta_sum_avx(pred)));
        let mut result = _mm256_setzero_ps();
        for i in (0..q.len()).step_by(8) {
            let dst = row.as_mut_ptr().add(i);
            let s = _mm256_mul_ps(_mm256_loadu_ps(dst), decay);
            let s = _mm256_fmadd_ps(delta, _mm256_loadu_ps(k.as_ptr().add(i)), s);
            result = _mm256_fmadd_ps(s, _mm256_loadu_ps(q.as_ptr().add(i)), result);
            _mm256_storeu_ps(dst, s);
        }
        *output = delta_sum_avx(result) * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn delta_sum_avx(x: __m256) -> f32 {
    let sum = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
    let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps::<0x55>(sum, sum)))
}

fn depthwise_conv(
    weights: &RecurrentWeights,
    input: &mut [f32],
    history: &mut Vec<f32>,
    kernel: usize,
) -> Result<()> {
    if kernel == 0 || weights.conv.len() != input.len() * kernel {
        return Err(SiliexError(
            "invalid recurrent convolution dimensions".into(),
        ));
    }
    history.resize(input.len() * (kernel - 1), 0.0);
    for (i, x) in input.iter_mut().enumerate() {
        let h = &mut history[i * (kernel - 1)..(i + 1) * (kernel - 1)];
        let w = &weights.conv[i * kernel..(i + 1) * kernel];
        let bias = weights.conv_bias.get(i).copied().unwrap_or(0.0);
        let y = bias + h.iter().zip(w).map(|(x, w)| x * w).sum::<f32>() + *x * w[kernel - 1];
        if !h.is_empty() {
            h.copy_within(1.., 0);
            h[kernel - 2] = *x;
        }
        *x = silu(y);
    }
    Ok(())
}

fn recurrent_step(
    backend: &mut ComputeBackend,
    cfg: &ModelConfig,
    w: &RecurrentWeights,
    x: &[f32],
    pos: usize,
    state: &mut RecurrentState,
) -> Result<Vec<f32>> {
    if state.next_pos != pos {
        return Err(SiliexError(format!(
            "recurrent layer expected position {}, got {pos}",
            state.next_pos
        )));
    }
    let y = if let Some(scan) = &w.scan {
        mamba_step(backend, cfg, w, scan, x, state)?
    } else {
        delta_net_step(backend, cfg, w, x, state)?
    };
    let out = project_cpu(backend, &w.out, &y, &[])?;
    state.next_pos = pos + 1;
    Ok(out)
}

fn delta_net_step(
    backend: &mut ComputeBackend,
    cfg: &ModelConfig,
    w: &RecurrentWeights,
    x: &[f32],
    state: &mut RecurrentState,
) -> Result<Vec<f32>> {
    let (dk, groups, heads, inner) = (
        cfg.ssm_state_size,
        cfg.ssm_group_count,
        cfg.ssm_time_step_rank,
        cfg.ssm_inner_size,
    );
    if dk == 0
        || groups == 0
        || heads == 0
        || !heads.is_multiple_of(groups)
        || inner != heads * dk
        || w.a.len() != heads
        || w.dt.len() != heads
        || w.norm.len() != dk
    {
        return Err(SiliexError("invalid Gated DeltaNet dimensions".into()));
    }
    let qk = groups * dk;
    let channels = 2 * qk + inner;
    let mut conv = project_cpu(backend, &w.in_proj, x, &[])?;
    let qwen_next = cfg.arch_str == "qwen3next";
    let z = if qwen_next
        && w.in_proj.meta.name.ends_with(".ssm_in.weight")
        && conv.len() == channels + inner
    {
        let value_group = inner / groups;
        let mut z = vec![0.0; inner];
        let mut qkv = vec![0.0; channels];
        for (i, group) in conv.chunks_exact(2 * (dk + value_group)).enumerate() {
            qkv[i * dk..(i + 1) * dk].copy_from_slice(&group[..dk]);
            qkv[qk + i * dk..qk + (i + 1) * dk].copy_from_slice(&group[dk..2 * dk]);
            qkv[2 * qk + i * value_group..2 * qk + (i + 1) * value_group]
                .copy_from_slice(&group[2 * dk..2 * dk + value_group]);
            z[i * value_group..(i + 1) * value_group]
                .copy_from_slice(&group[2 * dk + value_group..]);
        }
        conv = qkv;
        z
    } else if conv.len() == channels + inner {
        conv.split_off(channels)
    } else if let Some(gate) = &w.gate {
        project_cpu(backend, gate, x, &[])?
    } else {
        return Err(SiliexError("missing Gated DeltaNet output gate".into()));
    };
    let (beta, alpha) = if let Some(ba) = &w.beta_alpha {
        let mut beta = project_cpu(backend, ba, x, &[])?;
        if beta.len() != 2 * heads {
            return Err(SiliexError(
                "invalid Gated DeltaNet beta/alpha projection dimensions".into(),
            ));
        }
        if qwen_next {
            let band = heads / groups;
            let mut beta_out = Vec::with_capacity(heads);
            let mut alpha_out = Vec::with_capacity(heads);
            for group in beta.chunks_exact(2 * band) {
                beta_out.extend_from_slice(&group[..band]);
                alpha_out.extend_from_slice(&group[band..]);
            }
            (beta_out, alpha_out)
        } else {
            let alpha = beta.split_off(heads);
            (beta, alpha)
        }
    } else {
        let Some((beta, alpha)) = w.beta.as_ref().zip(w.alpha.as_ref()) else {
            return Err(SiliexError(
                "missing Gated DeltaNet beta/alpha projections".into(),
            ));
        };
        (
            project_cpu(backend, beta, x, &[])?,
            project_cpu(backend, alpha, x, &[])?,
        )
    };
    if conv.len() != channels || z.len() != inner || beta.len() != heads || alpha.len() != heads {
        return Err(SiliexError(
            "invalid Gated DeltaNet projection dimensions".into(),
        ));
    }
    let taps = cfg.ssm_conv_kernel;
    if taps > 0 && w.conv_by_tap.len() == conv.len() * taps {
        state.conv.resize(conv.len() * (taps - 1), 0.0);
        delta_conv(w, &mut conv, &mut state.conv, taps);
    } else {
        depthwise_conv(w, &mut conv, &mut state.conv, taps)?;
    }
    let (qk_values, v) = conv.split_at_mut(2 * qk);
    for row in qk_values.chunks_exact_mut(dk) {
        l2_norm(row, cfg.norm_eps);
    }
    let (q, k) = qk_values.split_at(qk);
    let mut out = vec![0.0; inner];
    state.values.resize(heads * dk * dk, 0.0);
    for (h, out_head) in out.chunks_exact_mut(dk).enumerate() {
        let group = if qwen_next {
            h / (heads / groups)
        } else {
            h % groups
        };
        let q = &q[group * dk..(group + 1) * dk];
        let k = &k[group * dk..(group + 1) * dk];
        let v = &v[h * dk..(h + 1) * dk];
        let decay = (w.a[h] * softplus(alpha[h] + w.dt[h])).exp();
        let beta = sigmoid(beta[h]);
        let scale = (dk as f32).sqrt().recip();
        let matrix = &mut state.values[h * dk * dk..(h + 1) * dk * dk];
        delta_update_scalar(matrix, q, k, v, decay, beta, scale, out_head);
        rms_norm_in_place(out_head, &w.norm, cfg.norm_eps);
        for (value, &gate) in out_head.iter_mut().zip(&z[h * dk..(h + 1) * dk]) {
            *value *= silu(gate);
        }
    }
    Ok(out)
}

fn mamba_step(
    backend: &mut ComputeBackend,
    cfg: &ModelConfig,
    w: &RecurrentWeights,
    scan: &MambaWeights,
    x: &[f32],
    state: &mut RecurrentState,
) -> Result<Vec<f32>> {
    let (inner, size, rank, groups) = (
        cfg.ssm_inner_size,
        cfg.ssm_state_size,
        cfg.ssm_time_step_rank,
        cfg.ssm_group_count,
    );
    let mut projected = project_cpu(backend, &w.in_proj, x, &[])?;
    let mamba1 = scan.x_proj.is_some();
    let heads = if mamba1 && cfg.arch_str != "plamo2" {
        inner
    } else {
        rank
    };
    let groups = if mamba1 { 1 } else { groups };
    if inner == 0
        || size == 0
        || heads == 0
        || groups == 0
        || !inner.is_multiple_of(heads)
        || !heads.is_multiple_of(groups)
        || w.dt.len() != heads
    {
        return Err(SiliexError("invalid Mamba state dimensions".into()));
    }
    let b_size = groups * size;
    let (z, mut conv, dt_in) = if let Some(x_proj) = &scan.x_proj {
        if projected.len() != 2 * inner {
            return Err(SiliexError("invalid Mamba input projection".into()));
        }
        let z = projected.split_off(inner);
        depthwise_conv(w, &mut projected, &mut state.conv, cfg.ssm_conv_kernel)?;
        let mut dt_bc = project_cpu(backend, x_proj, &projected, &[])?;
        let dt_proj = scan
            .dt_proj
            .as_ref()
            .ok_or_else(|| SiliexError("missing Mamba timestep weights".into()))?;
        let dt_rank = dt_proj.cols();
        if dt_bc.len() != dt_rank + 2 * b_size {
            return Err(SiliexError("invalid Mamba timestep projection".into()));
        }
        let mut bc = dt_bc.split_off(dt_rank);
        let (b, c) = bc.split_at_mut(b_size);
        for (values, norm) in [
            (&mut dt_bc[..], &scan.dt_norm),
            (b, &scan.b_norm),
            (c, &scan.c_norm),
        ] {
            if !norm.is_empty() {
                rms_norm_in_place(values, norm, cfg.norm_eps);
            } else if cfg.ssm_dt_b_c_rms {
                let scale = rms_scale(values, cfg.norm_eps);
                values.iter_mut().for_each(|x| *x *= scale);
            }
        }
        let dt = project_cpu(backend, dt_proj, &dt_bc, &[])?;
        projected.extend(bc);
        (z, projected, dt)
    } else {
        if projected.len() != 2 * inner + 2 * b_size + heads {
            return Err(SiliexError("invalid Mamba-2 input projection".into()));
        }
        let dt = projected.split_off(2 * inner + 2 * b_size);
        let mut conv = projected.split_off(inner);
        depthwise_conv(w, &mut conv, &mut state.conv, cfg.ssm_conv_kernel)?;
        (projected, conv, dt)
    };
    if dt_in.len() != heads
        || (w.a.len() != heads && w.a.len() != heads * size)
        || (scan.skip.len() != inner && scan.skip.len() != heads)
    {
        return Err(SiliexError("invalid Mamba recurrent weights".into()));
    }
    let (u, bc) = conv.split_at_mut(inner);
    let (b, c) = bc.split_at(b_size);
    let dims = inner / heads;
    let head_group = heads / groups;
    state.values.resize(inner * size, 0.0);
    for (i, (value, slot)) in u
        .iter_mut()
        .zip(state.values.chunks_exact_mut(size))
        .enumerate()
    {
        let head = i / dims;
        let group_offset = head / head_group * size;
        let dt = softplus(dt_in[head] + w.dt[head]);
        let mut y = *value * scan.skip[if scan.skip.len() == inner { i } else { head }];
        for (j, s) in slot.iter_mut().enumerate() {
            let a = w.a[if w.a.len() == heads {
                head
            } else {
                head * size + j
            }];
            *s = (a * dt).exp() * *s + dt * *value * b[group_offset + j];
            y += *s * c[group_offset + j];
        }
        *value = y * silu(z[i]);
    }
    if !w.norm.is_empty() {
        if w.norm.len() != inner {
            return Err(SiliexError("invalid Mamba output normalization".into()));
        }
        let group_size = inner / groups;
        for (u, w) in u
            .chunks_exact_mut(group_size)
            .zip(w.norm.chunks_exact(group_size))
        {
            rms_norm_in_place(u, w, cfg.ssm_norm_eps);
        }
    }
    conv.truncate(inner);
    Ok(conv)
}

fn sanitize_logits(logits: &mut [f32], cap: f32) {
    for value in logits {
        if !value.is_finite() {
            *value = -1e9;
        } else if cap > 0.0 {
            *value = cap * (*value / cap).tanh();
        }
    }
}

fn rms_norm_heads(values: &mut [f32], w: &[f32], head_dim: usize, eps: f32, scratch: &mut [f32]) {
    if !w.is_empty() {
        for head in values.chunks_exact_mut(head_dim) {
            rms_norm(scratch, head, w, eps);
            head.copy_from_slice(&scratch[..head_dim]);
        }
    }
}

fn layer_norm(out: &mut [f32], x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32) {
    let n = x.len();
    let mean: f32 = x.iter().sum::<f32>() / n as f32;
    let var: f32 = x
        .iter()
        .map(|v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / n as f32;
    let scale = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * scale * w[i] + b.map_or(0.0, |bb| bb[i]);
    }
}

fn gelu_tanh(x: &mut [f32]) {
    const SQRT2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044715;
    for v in x.iter_mut() {
        let x0 = *v;
        *v = 0.5 * x0 * (1.0 + (SQRT2_OVER_PI * (x0 + COEFF * x0 * x0 * x0)).tanh());
    }
}

fn rope_inplace_cached(
    v: &mut [f32],
    n_head: usize,
    head_dim: usize,
    half: usize,
    cos_row: &[f32],
    sin_row: &[f32],
    neox: bool,
) {
    for h in 0..n_head {
        let vh = &mut v[h * head_dim..(h + 1) * head_dim];
        if !neox {
            for i in 0..half {
                let c = cos_row[i];
                let s = sin_row[i];
                let x0 = vh[2 * i];
                let x1 = vh[2 * i + 1];
                vh[2 * i] = x0 * c - x1 * s;
                vh[2 * i + 1] = x0 * s + x1 * c;
            }
        } else {
            for i in 0..half {
                let c = cos_row[i];
                let s = sin_row[i];
                let x0 = vh[i];
                let x1 = vh[i + half];
                vh[i] = x0 * c - x1 * s;
                vh[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(test)]
mod wave2b_tests {
    use super::*;

    const WIDTH: usize = 4;
    const VOCAB: usize = 6;

    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn tiny_gguf(arch: &str, draft: bool, pattern: Option<&[bool]>) -> GgufFile {
        let gemma = arch == "gemma3";
        let layers = if gemma { 6 } else { 1 };
        let identity: Vec<f32> = (0..WIDTH * WIDTH)
            .map(|i| f32::from(i / WIDTH == i % WIDTH))
            .collect();
        let square_zero = vec![0.0; WIDTH * WIDTH];
        let ones = vec![1.0; WIDTH];
        let mut embedding = vec![0.0; WIDTH * VOCAB];
        for (id, column) in [3, 0, 3, 1, 2, 0].into_iter().enumerate() {
            embedding[id * WIDTH + column] = 1.0;
        }
        let mut output = vec![0.0; WIDTH * VOCAB];
        output[3 * WIDTH] = 2.0;
        output[4 * WIDTH + 1] = 2.0;
        output[if draft { 3 } else { 5 } * WIDTH + 2] = 2.0;

        let mut tensors = vec![
            (
                "token_embd.weight".to_owned(),
                vec![WIDTH, VOCAB],
                embedding,
            ),
            ("output_norm.weight".to_owned(), vec![WIDTH], ones.clone()),
            ("output.weight".to_owned(), vec![WIDTH, VOCAB], output),
        ];
        for layer in 0..layers {
            let attention_out = if gemma { &identity } else { &square_zero };
            for (name, values) in [
                ("attn_norm", &ones),
                ("attn_q", &identity),
                ("attn_k", &identity),
                ("attn_v", &identity),
                ("attn_output", attention_out),
                ("ffn_norm", &ones),
                ("ffn_gate", &identity),
                ("ffn_up", &identity),
                ("ffn_down", attention_out),
            ] {
                let dims = if values.len() == WIDTH {
                    vec![WIDTH]
                } else {
                    vec![WIDTH, WIDTH]
                };
                tensors.push((format!("blk.{layer}.{name}.weight"), dims, values.clone()));
            }
            if gemma {
                for (name, values) in [
                    ("attn_q_norm", [0.5, 0.75, 1.0, 1.25]),
                    ("attn_k_norm", [0.5, 0.75, 1.0, 1.25]),
                    ("post_attention_norm", [0.4, 0.5, 0.6, 0.7]),
                    ("post_ffw_norm", [0.7, 0.6, 0.5, 0.4]),
                ] {
                    tensors.push((
                        format!("blk.{layer}.{name}.weight"),
                        vec![WIDTH],
                        values.to_vec(),
                    ));
                }
            }
        }

        let mut metadata = Vec::new();
        string(&mut metadata, "general.architecture");
        metadata.extend_from_slice(&8u32.to_le_bytes());
        string(&mut metadata, arch);
        string(&mut metadata, "tokenizer.ggml.tokens");
        metadata.extend_from_slice(&9u32.to_le_bytes());
        metadata.extend_from_slice(&8u32.to_le_bytes());
        metadata.extend_from_slice(&(VOCAB as u64).to_le_bytes());
        for piece in ["<pad>", "<s>", "</s>", "A", "B", "C"] {
            string(&mut metadata, piece);
        }
        for (name, value) in [
            ("context_length", 32),
            ("embedding_length", WIDTH as u32),
            ("block_count", layers as u32),
            ("attention.head_count", 1),
            ("feed_forward_length", WIDTH as u32),
            ("attention.sliding_window", if gemma { 2 } else { 0 }),
        ] {
            string(&mut metadata, &format!("{arch}.{name}"));
            metadata.extend_from_slice(&4u32.to_le_bytes());
            metadata.extend_from_slice(&value.to_le_bytes());
        }
        if gemma {
            for (name, value) in [
                ("gemma3.rope.freq_base_local", 10_000.0f32),
                ("gemma3.rope.freq_base", 1_000_000.0),
            ] {
                string(&mut metadata, name);
                metadata.extend_from_slice(&6u32.to_le_bytes());
                metadata.extend_from_slice(&value.to_le_bytes());
            }
        }

        if let Some(pattern) = pattern {
            string(&mut metadata, "gemma3.attention.sliding_window_pattern");
            metadata.extend_from_slice(&9u32.to_le_bytes());
            metadata.extend_from_slice(&7u32.to_le_bytes());
            metadata.extend_from_slice(&(pattern.len() as u64).to_le_bytes());
            metadata.extend(pattern.iter().copied().map(u8::from));
        }
        let entries = 8 + if gemma { 2 } else { 0 } + u64::from(pattern.is_some());
        test_gguf(metadata, entries, tensors)
    }

    type TestTensor = (String, Vec<usize>, Vec<f32>);

    fn test_gguf(metadata: Vec<u8>, entries: u64, tensors: Vec<TestTensor>) -> GgufFile {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&entries.to_le_bytes());
        bytes.extend(metadata);
        let mut data = Vec::new();
        for (name, dims, values) in tensors {
            assert_eq!(values.len(), dims.iter().product());
            string(&mut bytes, &name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                bytes.extend_from_slice(&(dim as u64).to_le_bytes());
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

    struct CpuFixture<'a> {
        arch: &'a str,
        meta: Vec<u8>,
        entries: u64,
        tensors: Vec<TestTensor>,
    }

    impl<'a> CpuFixture<'a> {
        fn new(arch: &'a str, layers: usize) -> Self {
            let mut f = Self {
                arch,
                meta: Vec::new(),
                entries: 1,
                tensors: Vec::new(),
            };
            string(&mut f.meta, "general.architecture");
            f.meta.extend(8u32.to_le_bytes());
            string(&mut f.meta, arch);
            for (key, value) in [
                ("context_length", 32),
                ("embedding_length", 4),
                ("block_count", layers as u32),
                ("attention.head_count", 1),
                ("feed_forward_length", 4),
            ] {
                f.u32(key, value);
            }
            f.set("token_embd.weight", &[4, 4], identity(4));
            f.set("output_norm.weight", &[4], vec![1.0; 4]);
            for layer in 0..layers {
                for suffix in ["attn_norm", "ffn_norm"] {
                    f.layer(layer, suffix, &[4], vec![1.0; 4]);
                }
                for suffix in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_up"] {
                    f.layer(layer, suffix, &[4, 4], identity(4));
                }
                f.layer(layer, "ffn_down", &[4, 4], vec![0.0; 16]);
            }
            f
        }

        fn u32(&mut self, key: &str, value: u32) {
            string(&mut self.meta, &format!("{}.{key}", self.arch));
            self.meta.extend(4u32.to_le_bytes());
            self.meta.extend(value.to_le_bytes());
            self.entries += 1;
        }

        fn float(&mut self, key: &str, value: f32) {
            string(&mut self.meta, &format!("{}.{key}", self.arch));
            self.meta.extend(6u32.to_le_bytes());
            self.meta.extend(value.to_le_bytes());
            self.entries += 1;
        }

        fn set(&mut self, key: &str, dims: &[usize], values: Vec<f32>) {
            self.tensors.retain(|(name, _, _)| name != key);
            self.tensors.push((key.into(), dims.to_vec(), values));
        }

        fn remove(&mut self, key: &str) {
            self.tensors.retain(|(name, _, _)| name != key);
        }

        fn layer(&mut self, layer: usize, name: &str, dims: &[usize], values: Vec<f32>) {
            self.set(&format!("blk.{layer}.{name}.weight"), dims, values);
        }

        fn model(self) -> Transformer {
            Transformer::new(&test_gguf(self.meta, self.entries, self.tensors), 1).unwrap()
        }
    }

    fn identity(n: usize) -> Vec<f32> {
        (0..n * n).map(|i| f32::from(i / n == i % n)).collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 2e-5, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn deepseek_mla_combined_and_split_weights_match_with_sigmoid_experts() {
        fn model(split: bool) -> Transformer {
            let mut f = CpuFixture::new("deepseek2", 2);
            for (key, value) in [
                ("rope.dimension_count", 2),
                ("attention.q_lora_rank", 2),
                ("attention.kv_lora_rank", 2),
                ("attention.value_length", 2),
                ("expert_count", 2),
                ("expert_used_count", 1),
                ("expert_feed_forward_length", 4),
                ("expert_gating_func", 2),
                ("leading_dense_block_count", 1),
                ("expert_weights_norm", 1),
            ] {
                f.u32(key, value);
            }
            f.float("expert_weights_scale", 0.75);
            let eye = identity(4);
            for layer in 0..2 {
                f.layer(layer, "attn_q_a", &[4, 2], eye[..8].to_vec());
                f.layer(layer, "attn_q_a_norm", &[2], vec![1.0; 2]);
                f.layer(
                    layer,
                    "attn_q_b",
                    &[2, 4],
                    vec![1., 0., 0., 1., 0.3, 0., 0., -0.5],
                );
                f.layer(layer, "attn_kv_a_mqa", &[4, 4], eye.clone());
                f.layer(layer, "attn_kv_a_norm", &[2], vec![1.0; 2]);
                f.layer(
                    layer,
                    "attn_output",
                    &[2, 4],
                    vec![1., 0., 0., 1., 1., 0., 0., -1.],
                );
                if split {
                    f.layer(layer, "attn_k_b", &[2, 2, 1], identity(2));
                    f.layer(layer, "attn_v_b", &[2, 2, 1], identity(2));
                } else {
                    f.layer(
                        layer,
                        "attn_kv_b",
                        &[2, 4],
                        [identity(2), identity(2)].concat(),
                    );
                }
            }
            f.layer(
                1,
                "ffn_gate_inp",
                &[4, 2],
                vec![0.5, 0., 0., 0., -0.5, 0., 0., 0.],
            );
            f.set("blk.1.exp_probs_b.bias", &[2], vec![0.0, 1.0]);
            f.layer(
                1,
                "ffn_gate_exps",
                &[4, 4, 2],
                [eye.clone(), eye.clone()].concat(),
            );
            f.layer(
                1,
                "ffn_up_exps",
                &[4, 4, 2],
                [eye.clone(), eye.clone()].concat(),
            );
            f.layer(
                1,
                "ffn_down_exps",
                &[4, 4, 2],
                [vec![0.0; 16], eye].concat(),
            );
            f.model()
        }
        let mut combined = model(false);
        let mut split = model(true);
        let cfg = split.config();
        assert_eq!(cfg.moe_routing, MoeRouting::Sigmoid);
        assert_eq!(
            route_experts(cfg, &mut [0.9, -0.9], &[0.0, 1.0]),
            [(1, 0.75)]
        );
        let mut a = combined.new_kv_cache(12, KvDtype::F32);
        let mut b = split.new_kv_cache(12, KvDtype::F32);
        assert_eq!(b.n_head_kv(), 1);
        for (pos, token) in [0, 1, 2, 3, 1].into_iter().enumerate() {
            assert_close(
                combined.forward(token, pos, &mut a).unwrap(),
                split.forward(token, pos, &mut b).unwrap(),
            );
        }
        assert!(split.snapshot_hidden().iter().any(|v| v.abs() > 1.0));
    }

    #[test]
    fn gpt_oss_uses_attention_sink_and_clamped_experts() {
        let mut f = CpuFixture::new("openai-moe", 1);
        f.u32("expert_count", 1);
        f.u32("expert_feed_forward_length", 4);
        f.layer(0, "attn_sinks", &[1], vec![2.0]);
        f.layer(0, "attn_q", &[4, 4], vec![0.0; 16]);
        f.layer(0, "ffn_gate_inp", &[4, 1], vec![0.0; 4]);
        f.layer(0, "ffn_gate_exps", &[4, 4, 1], vec![0.0; 16]);
        f.layer(0, "ffn_up_exps", &[4, 4, 1], vec![0.0; 16]);
        f.layer(0, "ffn_down_exps", &[4, 4, 1], identity(4));
        f.set("blk.0.ffn_gate_exps.bias", &[4, 1], vec![12.0, 0., 0., 0.]);
        f.set("blk.0.ffn_up_exps.bias", &[4, 1], vec![20.0, 0., 0., 0.]);
        let mut model = f.model();
        let eps = model.config().norm_eps;
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        model.forward(0, 0, &mut kv).unwrap();
        let attention = (0.25 + eps).sqrt().recip() / (1.0 + 2.0f32.exp());
        let ffn = 7.0 * sigmoid(7.0 * 1.702) * 8.0;
        assert_close(
            &model.snapshot_hidden(),
            &[1.0 + attention + ffn, 0., 0., 0.],
        );
    }

    #[test]
    fn bloom_and_mpt_alibi_weights_distances_in_attention() {
        for arch in ["bloom", "mpt"] {
            let mut f = CpuFixture::new(arch, 1);
            f.layer(
                0,
                "attn_qkv",
                &[4, 12],
                [vec![0.0; 32], identity(4)].concat(),
            );
            let mut model = f.model();
            assert_eq!(model.config().pos_emb_kind, PosEmbKind::Alibi);
            let eps = model.config().norm_eps;
            let mut kv = model.new_kv_cache(8, KvDtype::F32);
            model.prefill(&[0, 1], &mut kv).unwrap();
            let old_weight = (-1.0f32 / 256.0).exp();
            let normalizer = (0.1875 + eps).sqrt().recip() / (1.0 + old_weight);
            let old = [0.75, -0.25, -0.25, -0.25];
            let new = [-0.25, 0.75, -0.25, -0.25];
            assert_close(
                &model.snapshot_hidden(),
                &std::array::from_fn::<_, 4, _>(|i| {
                    f32::from(i == 1) + normalizer * (old[i] * old_weight + new[i])
                }),
            );
        }
    }

    #[test]
    fn command_r_and_phi2_use_the_input_of_the_attention_branch_for_ffn() {
        for arch in ["command-r", "phi2"] {
            let mut f = CpuFixture::new(arch, 1);
            f.remove("blk.0.ffn_norm.weight");
            f.layer(0, "ffn_down", &[4, 4], identity(4));
            if arch == "command-r" {
                f.layer(0, "ffn_gate", &[4, 4], identity(4));
            }
            let mut model = f.model();
            let cfg = model.config().clone();
            assert!(cfg.parallel_residual);
            let mut kv = model.new_kv_cache(8, KvDtype::F32);
            model.forward(0, 0, &mut kv).unwrap();
            let x = [1., 0., 0., 0.];
            let inv = (0.1875 + cfg.norm_eps).sqrt().recip();
            let norm = [0.75 * inv, -0.25 * inv, -0.25 * inv, -0.25 * inv];
            let mut ffn = norm;
            activate_ffn(
                cfg.ffn_activation,
                &mut ffn,
                (arch == "command-r").then_some(norm.as_slice()),
            );
            assert_close(
                &model.snapshot_hidden(),
                &std::array::from_fn::<_, 4, _>(|i| x[i] + norm[i] + ffn[i]),
            );
        }
    }

    #[test]
    fn nemotron_squares_only_positive_ffn_activations() {
        let mut f = CpuFixture::new("nemotron", 1);
        f.layer(0, "attn_output", &[4, 4], vec![0.0; 16]);
        f.layer(0, "ffn_down", &[4, 4], identity(4));
        let mut model = f.model();
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        model.forward(0, 0, &mut kv).unwrap();
        let positive = 0.75 / (0.1875 + model.config().norm_eps).sqrt();
        assert_close(
            &model.snapshot_hidden(),
            &[1.0 + positive * positive, 0., 0., 0.],
        );
    }

    #[test]
    fn llama4_irope_applies_qk_norm_only_on_rope_layers() {
        fn model(interval: u32) -> Transformer {
            let mut f = CpuFixture::new("llama4", 2);
            f.u32("attention.sliding_window", 4);
            f.u32("rope.nope_layer_interval", interval);
            f.float("attention.log_scale_floor", 1.0);
            f.float("attention.log_scale_alpha", 0.3);
            f.layer(0, "attn_output", &[4, 4], vec![0.0; 16]);
            f.model()
        }
        let mut no_rope = model(2);
        let mut rope = model(3);
        assert!(rope.config().qk_l2_norm);
        assert_eq!(no_rope.config().nope_interval, 2);
        let mut k0 = no_rope.new_kv_cache(8, KvDtype::F32);
        let mut k1 = rope.new_kv_cache(8, KvDtype::F32);
        let a = no_rope.prefill(&[0, 0], &mut k0).unwrap();
        let b = rope.prefill(&[0, 0], &mut k1).unwrap();
        assert_close(a, b);
        let a = no_rope.forward(1, 2, &mut k0).unwrap();
        let b = rope.forward(1, 2, &mut k1).unwrap();
        assert!(a.iter().zip(b).any(|(x, y)| (x - y).abs() > 0.01));
    }

    #[test]
    fn granite_scales_embeddings_residual_attention_and_logits() {
        let mut f = CpuFixture::new("granite", 1);
        f.float("embedding_scale", 3.0);
        f.float("residual_scale", 0.25);
        f.float("attention_scale", 0.75);
        f.float("logit_scale", 2.0);
        let mut model = f.model();
        let eps = model.config().norm_eps;
        assert_eq!(model.config().attention_scale, 0.75);
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        let logits = model.forward(0, 0, &mut kv).unwrap().to_vec();
        let h = 3.0 + 0.25 * 3.0 / (2.25 + eps).sqrt();
        assert_close(&model.snapshot_hidden(), &[h, 0., 0., 0.]);
        assert_close(&logits, &[0.5 * h / (h * h / 4.0 + eps).sqrt(), 0., 0., 0.]);
    }

    #[test]
    fn granite_scaling_defaults_are_identity() {
        let model = CpuFixture::new("granite", 1).model();
        let cfg = model.config();
        assert_eq!(cfg.embedding_scale, 1.0);
        assert_eq!(cfg.residual_scale, 1.0);
        assert_eq!(cfg.logit_scale, 1.0);
        assert_eq!(cfg.attention_scale, 0.0);
    }

    #[test]
    fn qwen3moe_and_mixtral_route_and_execute_experts() {
        for (arch, expected) in [
            ("qwen3moe", ModelArch::Qwen3Moe),
            ("mixtral", ModelArch::Mixtral),
        ] {
            let mut f = CpuFixture::new(arch, 1);
            f.u32("expert_count", 2);
            f.u32("expert_used_count", 1);
            f.u32("expert_feed_forward_length", 4);
            f.layer(0, "attn_output", &[4, 4], vec![0.0; 16]);
            f.layer(
                0,
                "ffn_gate_inp",
                &[4, 2],
                vec![1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            );
            let eye = identity(4);
            let zeros = vec![0.0; 16];
            for name in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                f.layer(0, name, &[4, 4, 2], [eye.clone(), zeros.clone()].concat());
            }
            let mut model = f.model();
            assert_eq!(model.config().arch, expected);
            assert!(model.config().norm_top_k_prob);
            let mut kv = model.new_kv_cache(8, KvDtype::F32);
            model.forward(0, 0, &mut kv).unwrap();
            let eps = model.config().norm_eps;
            let n = (0.25 + eps).sqrt().recip();
            let expert = n * sigmoid(n) * n;
            assert_close(&model.snapshot_hidden(), &[1.0 + expert, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn olmo2_uses_post_attention_and_post_ffn_rmsnorm() {
        let mut f = CpuFixture::new("olmo2", 1);
        f.remove("blk.0.attn_norm.weight");
        f.remove("blk.0.ffn_norm.weight");
        f.layer(0, "attn_q_norm", &[4], vec![1.0; 4]);
        f.layer(0, "attn_k_norm", &[4], vec![1.0; 4]);
        f.layer(0, "post_attention_norm", &[4], vec![1.0; 4]);
        f.layer(0, "post_ffw_norm", &[4], vec![0.5, 1.0, 1.0, 1.0]);
        f.layer(0, "ffn_gate", &[4, 4], identity(4));
        f.layer(0, "ffn_down", &[4, 4], identity(4));
        let mut model = f.model();
        let cfg = model.config().clone();
        assert_eq!(cfg.arch, ModelArch::Olmo2);
        assert_eq!(cfg.norm_kind, NormKind::RmsNorm);
        assert_eq!(cfg.ffn_activation, FfnActivation::SwiGlu);
        assert_eq!(cfg.embedding_scale, 1.0);
        assert!(cfg.post_norm);
        assert!(cfg.qk_full_norm);
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        model.forward(0, 0, &mut kv).unwrap();
        let attn = (0.25 + cfg.norm_eps).sqrt().recip();
        let width = 1.0 + attn;
        let act = width * sigmoid(width) * width;
        let post_ffw = 0.5 * act * (act * act / 4.0 + cfg.norm_eps).sqrt().recip();
        assert_close(
            &model.snapshot_hidden(),
            &[1.0 + attn + post_ffw, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn starcoder2_loads_layer_norm_gelu_biases_and_sliding_window() {
        let mut f = CpuFixture::new("starcoder2", 1);
        f.u32("attention.sliding_window", 3);
        for name in [
            "attn_q.bias",
            "attn_k.bias",
            "attn_v.bias",
            "attn_output.bias",
        ] {
            f.set(&format!("blk.0.{name}"), &[4], vec![0.01; 4]);
        }
        for name in [
            "attn_norm.bias",
            "ffn_norm.bias",
            "ffn_up.bias",
            "ffn_down.bias",
        ] {
            f.set(&format!("blk.0.{name}"), &[4], vec![0.01; 4]);
        }
        f.set("output_norm.bias", &[4], vec![0.01; 4]);
        let mut model = f.model();
        assert_eq!(model.config().arch, ModelArch::Starcoder2);
        assert_eq!(model.config().norm_kind, NormKind::LayerNorm);
        assert_eq!(model.config().ffn_activation, FfnActivation::Gelu);
        assert_eq!(model.config().layer_sliding_window(0), 3);
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        model.forward(0, 0, &mut kv).unwrap();
        assert!(model.snapshot_hidden().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn unknown_qwen_moe_is_detected_from_structure_and_runs() {
        let mut f = CpuFixture::new("custom-qwen-moe", 1);
        for name in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
            f.remove(&format!("blk.0.{name}"));
        }
        f.layer(0, "attn_output", &[4, 4], vec![0.0; 16]);
        f.layer(
            0,
            "attn_qkv",
            &[4, 12],
            [identity(4), identity(4), identity(4)].concat(),
        );
        f.layer(0, "attn_q_norm", &[4], vec![1.0; 4]);
        f.layer(0, "attn_k_norm", &[4], vec![1.0; 4]);
        f.layer(
            0,
            "ffn_gate_inp",
            &[4, 2],
            vec![1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        );
        let eye = identity(4);
        let zeros = vec![0.0; 16];
        for name in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            f.layer(0, name, &[4, 4, 2], [eye.clone(), zeros.clone()].concat());
        }
        let mut model = f.model();
        assert_eq!(model.config().arch, ModelArch::Qwen3Moe);
        assert_eq!(model.config().arch_str, "custom-qwen-moe");
        assert_eq!(model.config().n_expert, 2);
        assert_eq!(model.config().expert_ff_dim, 4);
        assert!(model.config().tie_embeddings);
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        model.forward(0, 0, &mut kv).unwrap();
        assert!(model.snapshot_hidden()[0] > 1.0);
    }

    #[test]
    fn unknown_layer_norm_glu_less_model_is_detected_as_starcoder2() {
        let mut f = CpuFixture::new("custom-starcoder", 1);
        f.u32("attention.sliding_window", 3);
        f.set("blk.0.attn_norm.bias", &[4], vec![0.0; 4]);
        f.set("blk.0.ffn_norm.bias", &[4], vec![0.0; 4]);
        f.set("output_norm.bias", &[4], vec![0.0; 4]);
        let mut model = f.model();
        assert_eq!(model.config().arch, ModelArch::Starcoder2);
        assert_eq!(model.config().norm_kind, NormKind::LayerNorm);
        assert_eq!(model.config().ffn_activation, FfnActivation::Gelu);
        assert_eq!(model.config().layer_sliding_window(0), 3);
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        model.forward(0, 0, &mut kv).unwrap();
    }

    fn check_recurrent_rewind(model: &mut Transformer) {
        let mut kv = model.new_kv_cache(8, KvDtype::F32);
        let mut fresh = model.new_kv_cache(8, KvDtype::F32);
        let first = model.forward(0, 0, &mut kv).unwrap().to_vec();
        let second = model.forward(1, 1, &mut kv).unwrap().to_vec();
        assert_ne!(first, second);
        assert!(!kv.recurrent_state(0).values.is_empty());
        assert!(kv.recurrent_state(0).values.iter().any(|v| v.abs() > 1e-5));
        model.forward(2, 2, &mut kv).unwrap();
        kv.truncate(1);
        let replay = model.forward(3, 1, &mut kv).unwrap().to_vec();
        assert_close(&replay, model.prefill(&[0, 3], &mut fresh).unwrap());
        kv.clear();
        assert_close(&first, model.forward(0, 0, &mut kv).unwrap());
    }

    #[test]
    fn mamba_and_mamba2_scan_store_state_and_replay_after_truncation() {
        for arch in ["mamba", "mamba2"] {
            let mut f = CpuFixture::new(arch, 1);
            let first = arch == "mamba";
            for (key, value) in [
                ("ssm.conv_kernel", 2),
                ("ssm.state_size", 1),
                ("ssm.inner_size", 4),
                ("ssm.group_count", 1),
                ("ssm.time_step_rank", 1),
            ] {
                f.u32(key, value);
            }
            let nheads = if first { 4 } else { 1 };
            f.set("blk.0.ssm_a", &[nheads], vec![-0.5; nheads]);
            f.set("blk.0.ssm_d", &[nheads], vec![1.0; nheads]);
            f.set("blk.0.ssm_dt.bias", &[nheads], vec![0.0; nheads]);
            let mut input = [identity(4), identity(4)].concat();
            if !first {
                input.extend(vec![0.25; 12]);
            }
            f.layer(0, "ssm_in", &[4, if first { 8 } else { 11 }], input);
            f.layer(
                0,
                "ssm_conv1d",
                &[2, if first { 4 } else { 6 }],
                [0.25, 1.0].repeat(if first { 4 } else { 6 }),
            );
            f.layer(0, "ssm_out", &[4, 4], identity(4));
            if first {
                f.layer(0, "ssm_x", &[4, 3], vec![0.5; 12]);
                f.layer(0, "ssm_dt", &[1, 4], vec![1.0; 4]);
            }
            check_recurrent_rewind(&mut f.model());
        }
    }

    fn check_specialized_batch_against_sequential(model: &mut Transformer) {
        assert!(model.batch_specialized_cpu);
        let mut batched = model.new_kv_cache(32, KvDtype::F32);
        let mut sequential = model.new_kv_cache(32, KvDtype::F32);
        let prompt = [0, 1, 2, 3, 1, 2, 0, 2, 3, 2, 1, 0];
        let logits = model.prefill(&prompt, &mut batched).unwrap().to_vec();
        model.batch_specialized_cpu = false;
        assert_close(&logits, model.prefill(&prompt, &mut sequential).unwrap());

        let expected = model
            .forward(3, prompt.len(), &mut sequential)
            .unwrap()
            .to_vec();
        model.batch_specialized_cpu = true;
        assert_close(
            &expected,
            model.forward(3, prompt.len(), &mut batched).unwrap(),
        );

        let mut edited = prompt;
        edited[4] = 3;
        let logits = model.prefill(&edited, &mut batched).unwrap().to_vec();
        model.batch_specialized_cpu = false;
        assert_close(&logits, model.prefill(&edited, &mut sequential).unwrap());
        model.batch_specialized_cpu = true;
    }

    #[test]
    fn delta_simd_matches_the_scalar_state_update() {
        for width in [7, 16, 128] {
            let values = |n: usize, seed| {
                (0..n)
                    .map(|i| ((i * seed % 71) as f32 - 35.0) / 82.0)
                    .collect::<Vec<_>>()
            };
            let mut expected_state = values(width * width, 29);
            let mut state = expected_state.clone();
            let q = values(width, 13);
            let k = values(width, 17);
            let v = values(width, 23);
            let mut expected = vec![0.0; width];
            let mut output = vec![0.0; width];
            for _ in 0..3 {
                delta_update_scalar(
                    &mut expected_state,
                    &q,
                    &k,
                    &v,
                    0.97,
                    0.27,
                    0.1,
                    &mut expected,
                );
                delta_update(&mut state, &q, &k, &v, 0.97, 0.27, 0.1, &mut output);
                assert_close(&output, &expected);
                assert_close(&state, &expected_state);
            }
        }
    }

    #[test]
    fn plamo3_batches_fused_ffn_with_local_and_global_attention() {
        let mut f = CpuFixture::new("plamo3", 2);
        f.u32("attention.sliding_window", 4);
        f.u32("attention.sliding_window_pattern", 2);
        f.float("rope.freq_base_swa", 12.0);
        f.float("rope.freq_base", 35.0);
        f.float("rope.scaling.factor", 4.0);
        f.u32("rope.scaling.original_context_length", 16);
        string(&mut f.meta, "plamo3.rope.scaling.type");
        f.meta.extend(8u32.to_le_bytes());
        string(&mut f.meta, "yarn");
        f.entries += 1;
        for layer in 0..2 {
            f.layer(layer, "attn_q_norm", &[4], vec![0.9, 0.7, 0.8, 0.5]);
            f.layer(layer, "attn_k_norm", &[4], vec![1.1, 1.2, 0.9, 0.6]);
            f.layer(
                layer,
                "ffn_up",
                &[4, 8],
                [identity(4), vec![0.2; 16]].concat(),
            );
            f.layer(layer, "ffn_down", &[4, 4], identity(4));
            f.set(
                &format!("blk.{layer}.post_attention_norm"),
                &[4],
                vec![0.15; 4],
            );
            f.set(&format!("blk.{layer}.post_ffw_norm"), &[4], vec![0.25; 4]);
        }
        let mut model = f.model();
        assert_eq!(model.config.layer_sliding_window(0), 4);
        assert_eq!(model.config.layer_sliding_window(1), 0);
        assert_eq!(model.config.rope_scaling_type, RopeScalingType::Yarn);
        check_specialized_batch_against_sequential(&mut model);
    }

    #[test]
    fn qwen35_hybrid_routes_delta_and_gated_attention_and_rewinds() {
        let mut f = CpuFixture::new("qwen35", 2);
        for (key, value) in [
            ("full_attention_interval", 2),
            ("ssm.conv_kernel", 2),
            ("ssm.state_size", 2),
            ("ssm.group_count", 1),
            ("ssm.time_step_rank", 1),
            ("ssm.inner_size", 2),
        ] {
            f.u32(key, value);
        }
        f.layer(
            0,
            "attn_qkv_gate",
            &[4, 8],
            [identity(2).repeat(2), vec![0.4; 24]].concat(),
        );
        f.layer(0, "ssm_conv1d", &[2, 6], [0.5, 1.0].repeat(6));
        f.layer(0, "ssm_beta_alpha", &[4, 2], vec![0.5; 8]);
        f.set("blk.0.ssm_a", &[1], vec![-0.5]);
        f.set("blk.0.ssm_dt.bias", &[1], vec![0.0]);
        f.layer(0, "ssm_norm", &[2], vec![1.0; 2]);
        f.layer(0, "ssm_out", &[2, 4], vec![1., 0., 0., 1., 0., 0., 0., 0.]);
        f.layer(1, "attn_q", &[4, 8], [identity(4), vec![0.1; 16]].concat());
        f.layer(1, "attn_q_norm", &[4], vec![1.0; 4]);
        f.layer(1, "attn_k_norm", &[4], vec![1.0; 4]);
        for layer in 0..2 {
            f.layer(layer, "ffn_gate", &[4, 4], identity(4));
            f.layer(layer, "ffn_down", &[4, 4], vec![0.1; 16]);
            f.layer(layer, "post_attention_norm", &[4], vec![0.8; 4]);
        }
        let mut model = f.model();
        assert_eq!(model.config().recurrent_layers, [true, false]);
        let kv = model.new_kv_cache(8, KvDtype::F32);
        assert_eq!(kv.n_layer(), 1);
        check_recurrent_rewind(&mut model);
        check_specialized_batch_against_sequential(&mut model);
    }

    #[test]
    fn cuda_gpt2_learned_positions_biases_and_graph_match_cpu() {
        const N: usize = 64;
        let mut f = CpuFixture::new("gpt2", 1);
        f.u32("embedding_length", N as u32);
        f.u32("feed_forward_length", (2 * N) as u32);
        f.u32("attention.head_count", 2);
        let weights = |n, seed: u32| {
            (0..n)
                .map(|i| {
                    let bits = (i as u32 + 1).wrapping_mul(seed).wrapping_mul(0x9e37_79b9);
                    ((bits >> 24) as f32 - 128.0) * 0.0005
                })
                .collect::<Vec<_>>()
        };
        f.set("token_embd.weight", &[N, 4], weights(N * 4, 11));
        f.set("position_embd.weight", &[N, 32], weights(N * 32, 17));
        f.set("output_norm.weight", &[N], vec![1.0; N]);
        f.set("output_norm.bias", &[N], weights(N, 3));
        for (name, seed) in [("attn_norm", 7), ("ffn_norm", 13)] {
            f.layer(0, name, &[N], vec![0.9; N]);
            f.set(&format!("blk.0.{name}.bias"), &[N], weights(N, seed));
        }
        for (name, cols, rows, seed) in [
            ("attn_qkv", N, 3 * N, 19),
            ("attn_output", N, N, 23),
            ("ffn_up", N, 2 * N, 29),
            ("ffn_down", 2 * N, N, 31),
        ] {
            f.layer(0, name, &[cols, rows], weights(cols * rows, seed));
            f.set(
                &format!("blk.0.{name}.bias"),
                &[rows],
                weights(rows, seed + 2),
            );
        }
        let file = test_gguf(f.meta, f.entries, f.tensors);
        let mut cpu = Transformer::new(&file, 1).unwrap();
        assert!(cpu.supports_resident_arch(false));
        assert!(cpu.supports_resident_arch(true));
        let mut gpu = Transformer::with_backend(&file, 1, BackendKind::Cuda).unwrap();
        if gpu.backend.cuda().is_none() {
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "CUDA device unavailable"
            );
            return;
        }
        let res = gpu.gpu_res.as_ref().expect("GPT-2 CUDA residency");
        assert_ne!(res.pos_embd, 0);
        assert_eq!(res.rope_cos, 0);
        assert!(res.prefill.is_some());
        let mut a = cpu.new_kv_cache(32, KvDtype::F16);
        let mut b = gpu.new_kv_cache(32, KvDtype::F16);
        let prompt = [0, 1, 2, 3, 2, 0, 1, 1];
        let compare = |expected: &[f32], actual: &[f32]| {
            for (x, y) in expected.iter().zip(actual) {
                assert!((x - y).abs() < 0.001, "CPU {x} vs CUDA {y}");
            }
        };
        compare(
            cpu.prefill(&prompt, &mut a).unwrap(),
            gpu.prefill(&prompt, &mut b).unwrap(),
        );
        compare(
            cpu.forward(3, 8, &mut a).unwrap(),
            gpu.forward(3, 8, &mut b).unwrap(),
        );
        for (pos, token) in (9..).zip([0, 3, 1, 2, 0]) {
            let expected = cpu.forward_greedy(token, pos, &mut a).unwrap();
            assert_eq!(
                gpu.forward_gpu_resident_argmax(token, pos, &mut b).unwrap(),
                Some(expected)
            );
        }
        compare(
            cpu.forward(1, 14, &mut a).unwrap(),
            gpu.forward(1, 14, &mut b).unwrap(),
        );
    }

    #[test]
    fn cuda_plamo3_resident_matches_cpu() {
        check_cuda_hybrid_against_cpu(false, false);
    }

    #[test]
    fn cuda_qwen35_resident_matches_cpu_and_rewinds() {
        check_cuda_hybrid_against_cpu(true, false);
    }

    #[test]
    fn cuda_qwen35_split_delta_matches_cpu_and_rewinds() {
        check_cuda_hybrid_against_cpu(true, true);
    }

    fn check_cuda_hybrid_against_cpu(qwen: bool, split_delta: bool) {
        let hd = if qwen { 256 } else { 128 };
        let width = 32;
        let q_dim = 2 * hd;
        let mut f = CpuFixture::new(if qwen { "qwen35" } else { "plamo3" }, 2);
        for (key, value) in [
            ("embedding_length", width),
            ("feed_forward_length", width),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", hd),
            ("attention.value_length", hd),
            ("rope.dimension_count", if qwen { 64 } else { hd }),
        ] {
            f.u32(key, value as u32);
        }
        let weight = |n, seed| {
            (0..n)
                .map(|i| {
                    let v = (i as u32).wrapping_mul(seed).wrapping_mul(0x9e37_79b9);
                    ((v >> 24) as f32 - 128.0) * 0.0004
                })
                .collect::<Vec<_>>()
        };
        f.set("token_embd.weight", &[width, 4], weight(width * 4, 5));
        f.set("output_norm.weight", &[width], vec![1.0; width]);
        for layer in 0..2 {
            f.layer(layer, "attn_norm", &[width], vec![1.0; width]);
            f.layer(layer, "ffn_norm", &[width], vec![0.9; width]);
            f.layer(
                layer,
                "ffn_down",
                &[width, width],
                weight(width * width, 11),
            );
            if qwen {
                f.layer(layer, "ffn_gate", &[width, width], weight(width * width, 7));
                f.layer(layer, "ffn_up", &[width, width], weight(width * width, 13));
                f.layer(layer, "post_attention_norm", &[width], vec![0.8; width]);
            } else {
                f.layer(
                    layer,
                    "ffn_up",
                    &[width, 2 * width],
                    weight(2 * width * width, 13),
                );
                f.set(
                    &format!("blk.{layer}.post_attention_norm"),
                    &[width],
                    vec![0.2; width],
                );
                f.set(
                    &format!("blk.{layer}.post_ffw_norm"),
                    &[width],
                    vec![0.15; width],
                );
            }
            if qwen && layer == 0 {
                let dk = 128;
                let heads = 2;
                let channels = 2 * dk + heads * dk;
                for (key, value) in [
                    ("full_attention_interval", 2),
                    ("ssm.conv_kernel", 4),
                    ("ssm.state_size", dk),
                    ("ssm.group_count", 1),
                    ("ssm.time_step_rank", heads),
                    ("ssm.inner_size", heads * dk),
                ] {
                    f.u32(key, value as u32);
                }
                if split_delta {
                    f.layer(
                        layer,
                        "attn_qkv",
                        &[width, channels],
                        weight(width * channels, 17),
                    );
                    f.layer(
                        layer,
                        "attn_gate",
                        &[width, heads * dk],
                        weight(width * heads * dk, 43),
                    );
                    f.layer(
                        layer,
                        "ssm_beta",
                        &[width, heads],
                        weight(width * heads, 19),
                    );
                    f.layer(
                        layer,
                        "ssm_alpha",
                        &[width, heads],
                        weight(width * heads, 47),
                    );
                } else {
                    let mixed = channels + heads * dk;
                    f.layer(
                        layer,
                        "attn_qkv_gate",
                        &[width, mixed],
                        weight(width * mixed, 17),
                    );
                    f.layer(
                        layer,
                        "ssm_beta_alpha",
                        &[width, 2 * heads],
                        weight(2 * heads * width, 19),
                    );
                }
                f.layer(
                    layer,
                    "ssm_conv1d",
                    &[4, channels],
                    [0.1, -0.3, 0.4, 1.0].repeat(channels),
                );
                f.set("blk.0.ssm_a", &[heads], vec![-0.5, -0.9]);
                f.set("blk.0.ssm_dt.bias", &[heads], vec![-0.2, 0.3]);
                f.layer(layer, "ssm_norm", &[dk], vec![0.9; dk]);
                f.layer(
                    layer,
                    "ssm_out",
                    &[heads * dk, width],
                    weight(heads * dk * width, 23),
                );
            } else {
                f.layer(layer, "attn_q_norm", &[hd], vec![0.7; hd]);
                f.layer(layer, "attn_k_norm", &[hd], vec![1.1; hd]);
                f.layer(
                    layer,
                    "attn_output",
                    &[q_dim, width],
                    weight(q_dim * width, 29),
                );
                if qwen {
                    f.layer(
                        layer,
                        "attn_q",
                        &[width, 2 * q_dim],
                        weight(width * 2 * q_dim, 31),
                    );
                    f.layer(layer, "attn_k", &[width, hd], weight(width * hd, 37));
                    f.layer(layer, "attn_v", &[width, hd], weight(width * hd, 41));
                } else {
                    f.layer(
                        layer,
                        "attn_qkv",
                        &[width, q_dim + 2 * hd],
                        weight(width * (q_dim + 2 * hd), 31),
                    );
                }
            }
        }
        if !qwen {
            f.u32("attention.sliding_window", 4);
            f.u32("attention.sliding_window_pattern", 2);
            f.float("rope.freq_base_swa", 12.0);
            f.float("rope.scaling.factor", 4.0);
            f.u32("rope.scaling.original_context_length", 16);
            string(&mut f.meta, "plamo3.rope.scaling.type");
            f.meta.extend(8u32.to_le_bytes());
            string(&mut f.meta, "yarn");
            f.entries += 1;
        }
        let gguf = test_gguf(f.meta, f.entries, f.tensors);
        let mut cpu = Transformer::new(&gguf, 1).unwrap();
        let mut gpu =
            Transformer::with_options(&gguf, 1, BackendKind::Cuda, TransformerOptions::default())
                .unwrap();
        if gpu.backend.cuda().is_none() {
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "CUDA device unavailable"
            );
            return;
        }
        let res = gpu.gpu_res.as_ref().expect("CUDA resident state");
        assert_eq!(res.layers.len(), 2);
        assert!(res.prefill.as_ref().is_some_and(|work| work.capacity >= 8));
        let mut a = cpu.new_kv_cache(32, KvDtype::F32);
        let mut b = gpu.new_kv_cache(32, KvDtype::F16);
        let mut max_error = 0.0f32;
        let mut compare = |actual: &[f32], expected: &[f32]| {
            assert_eq!(actual.len(), expected.len());
            let error = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            max_error = max_error.max(error);
            assert!(
                error < 5e-3,
                "prefill/decode logits differ by {error}: {actual:?} vs {expected:?}"
            );
        };
        let prompt = [0, 2, 1, 3, 0, 1, 1, 2];
        compare(
            gpu.prefill(&prompt, &mut b).unwrap(),
            cpu.prefill(&prompt, &mut a).unwrap(),
        );
        for (i, token) in [3, 2, 3, 1].into_iter().enumerate() {
            let pos = prompt.len() + i;
            compare(
                gpu.forward(token, pos, &mut b).unwrap(),
                cpu.forward(token, pos, &mut a).unwrap(),
            );
        }
        a.truncate(5);
        b.truncate(5);
        compare(
            gpu.forward(3, 5, &mut b).unwrap(),
            cpu.forward(3, 5, &mut a).unwrap(),
        );
        let alternate = [1, 3, 2, 2, 3, 0, 1, 0];
        if qwen {
            let mut other_cpu = cpu.new_kv_cache(32, KvDtype::F32);
            let mut other_gpu = gpu.new_kv_cache(32, KvDtype::F16);
            compare(
                gpu.prefill(&alternate, &mut other_gpu).unwrap(),
                cpu.prefill(&alternate, &mut other_cpu).unwrap(),
            );
            compare(
                gpu.forward(1, 6, &mut b).unwrap(),
                cpu.forward(1, 6, &mut a).unwrap(),
            );
        }
        a.clear();
        b.clear();
        compare(
            gpu.prefill(&alternate, &mut b).unwrap(),
            cpu.prefill(&alternate, &mut a).unwrap(),
        );
        let expected = cpu.forward_greedy(2, alternate.len(), &mut a).unwrap();
        assert_eq!(
            gpu.forward_greedy(2, alternate.len(), &mut b).unwrap(),
            expected
        );
        eprintln!(
            "CUDA {:?} versus CPU max absolute logit error: {max_error:.8}",
            gpu.config.arch
        );
    }

    #[test]
    fn moe_reuses_quantized_input_with_the_same_projection_results() {
        let mut backend = ComputeBackend::new(1, BackendKind::Cpu);
        let mut scratch = MoeScratch::new(2, 256);
        let mut x = [0.0; 256];
        for (i, value) in x.iter_mut().enumerate() {
            *value = (i % 13) as f32 * 0.05 - 0.3;
        }
        for dtype in [DType::Q8_0, DType::Q4_K, DType::Q6_K] {
            for expert in 0..2 {
                let mut bytes = vec![0; 3 * dtype.row_bytes(x.len())];
                for block in bytes.chunks_exact_mut(dtype.row_bytes(dtype.block_size())) {
                    for (i, value) in block.iter_mut().enumerate() {
                        *value = ((i + expert) % 19) as u8;
                    }
                    block[..2].copy_from_slice(&f32_to_f16_scalar(0.01).to_le_bytes());
                    if dtype == DType::Q4_K {
                        block[2..4].copy_from_slice(&f32_to_f16_scalar(0.02).to_le_bytes());
                    } else if dtype == DType::Q6_K {
                        block[208..210].copy_from_slice(&f32_to_f16_scalar(-0.01).to_le_bytes());
                    }
                }
                let size = bytes.len();
                let w = TensorView::new(
                    TensorMeta {
                        name: format!("expert.{expert}"),
                        dims: vec![256, 3],
                        dtype,
                        offset: 0,
                    },
                    Arc::new(bytes),
                    0,
                    size,
                );
                let mut expected = [0.0; 3];
                let mut actual = [0.0; 3];
                scratch
                    .project(&mut backend, false, &mut actual, &w, &x)
                    .unwrap();
                backend.cpu.matmul_vec(&mut expected, &w, &x, None).unwrap();
                assert_eq!(actual, expected);
            }
        }
        assert!(scratch.q8_0_ready && scratch.q8_k_ready);
        scratch.route(2, 2);
        assert!(!scratch.q8_0_ready && !scratch.q8_k_ready);
    }

    #[test]
    fn speculative_greedy_matches_autoregressive_after_acceptance_and_rewind() {
        let gguf = tiny_gguf("llama", false, None);
        let draft_gguf = tiny_gguf("llama", true, None);
        let prompt = [1];
        let capacity = 17;
        let count = 24;
        let mut standard = Transformer::new(&gguf, 1).unwrap();
        let mut target = Transformer::new(&gguf, 1).unwrap();
        let mut draft = Transformer::new(&draft_gguf, 1).unwrap();

        for temperature in [0.0, 0.8] {
            let params = SampleParams {
                temperature,
                top_k: 1,
                ..SampleParams::default()
            };
            let mut sampler = Sampler::new(params.clone());
            let mut history = prompt.to_vec();
            let mut kv = standard.new_cpu_kv_cache(capacity, KvDtype::F32);
            let mut logits = standard.prefill(&prompt, &mut kv).unwrap().to_vec();
            for _ in 0..count {
                let token = sampler.sample(&mut logits, &history);
                logits.copy_from_slice(standard.forward(token, history.len(), &mut kv).unwrap());
                history.push(token);
            }

            let mut decoder = SpeculativeDecoder::new(
                &mut target,
                &mut draft,
                &prompt,
                params,
                4,
                capacity,
                KvDtype::F32,
            )
            .unwrap();
            let mut actual = Vec::new();
            while actual.len() < count {
                let block = decoder.step(count - actual.len(), |_| false).unwrap();
                assert!(!block.is_empty());
                actual.extend_from_slice(block);
                if actual.len() <= capacity {
                    let cached = decoder.history.len() - 1;
                    assert_eq!(decoder.target_kv.len(), cached);
                    assert_eq!(decoder.draft_kv.len(), cached);
                    assert_eq!(decoder.target_kv.prefix_match_len(&decoder.history), cached);
                    assert_eq!(decoder.draft_kv.prefix_match_len(&decoder.history), cached);
                }
            }
            assert_eq!(actual, history[prompt.len()..]);
            assert!(decoder.accepted() > 0);
            assert!(decoder.accepted() < decoder.drafted());
            eprintln!(
                "temperature={temperature} tokens={} drafted={} accepted={}",
                actual.len(),
                decoder.drafted(),
                decoder.accepted()
            );
        }
    }

    #[test]
    fn speculative_sampling_falls_back_to_top_one() {
        for (temperature, min_p) in [(1.0, 1.5), (f32::MIN_POSITIVE, 0.0)] {
            let mut sampler = SpeculativeSampler::new(SampleParams {
                temperature,
                min_p,
                ..SampleParams::default()
            });
            let mut probabilities = Vec::new();
            sampler.distribution(&mut [1.0, 5.0, 3.0], &[], &mut probabilities);
            assert_eq!(probabilities, [0.0, 1.0, 0.0]);
        }
    }

    #[test]
    fn speculative_stochastic_rejection_preserves_target_distribution() {
        let mut sampler = SpeculativeSampler::new(SampleParams::default());
        let target = [0.25, 0.75, 0.0];
        let draft = [0.5, 0.25, 0.25];
        let mut accepted = 0;
        let mut output = [0; 3];
        let draws = 20_000;
        for _ in 0..draws {
            let proposal = sampler.sample_weights(draft.into_iter());
            let correction = sampler.correction(proposal, &target, &draft);
            accepted += usize::from(correction.is_none());
            output[correction.unwrap_or(proposal) as usize] += 1;
        }
        assert_eq!(output[2], 0);
        assert!((4_750..=5_250).contains(&output[0]), "{output:?}");
        assert!((9_700..=10_300).contains(&accepted), "{accepted}");
    }

    #[test]
    fn gemma3_uses_local_window_and_rope_in_five_of_six_layers() {
        let gguf = tiny_gguf("gemma3", false, None);
        let mut model = Transformer::new(&gguf, 1).unwrap();
        assert_eq!(model.config.arch, ModelArch::Gemma3);
        assert_eq!(model.config.sliding_window_pattern, 6);
        assert!(!gpu_resident_arch_supported(model.config.arch));

        let explicit_pattern = tiny_gguf(
            "gemma3",
            false,
            Some(&[false, true, false, true, false, true]),
        )
        .extract_config();
        assert_eq!(explicit_pattern.layer_sliding_window(0), 0);
        assert_eq!(explicit_pattern.layer_sliding_window(5), 2);

        let prompt = [5, 3, 5, 3, 3];
        for layer in 0..6 {
            let mut kv = model.new_cpu_kv_cache(16, KvDtype::F32);
            let pos = prompt.len() - 1;
            for (p, &token) in prompt.iter().enumerate() {
                if p == pos {
                    kv.set_importance(0, 0);
                }
                model.embed_token_into_hidden(token, p).unwrap();
                let scale = (WIDTH as f32).sqrt();
                assert_eq!(
                    model.x,
                    if token == 3 {
                        [0.0, scale, 0.0, 0.0]
                    } else {
                        [scale, 0.0, 0.0, 0.0]
                    }
                );
                model
                    .run_layer_range(token, p, &mut kv, layer, layer + 1)
                    .unwrap();
            }
            let (window, base): (usize, f32) = if layer < 5 {
                (2, 10_000.0)
            } else {
                (0, 1_000_000.0)
            };
            assert_eq!(model.config.layer_sliding_window(layer), window);
            let angle = pos as f32 * base.powf(-0.5);
            let normalized = 2.0 / (1.0 + model.config.norm_eps).sqrt();
            let key =
                0.75 * normalized / (normalized * normalized / 4.0 + model.config.norm_eps).sqrt();
            assert!((model.k[1] - key * angle.cos()).abs() < 1e-6);
            assert!((model.k[3] - key * angle.sin()).abs() < 1e-6);
            assert!((model.q[3] - model.k[3]).abs() < 1e-6);
            if layer < 5 {
                assert_eq!(kv.importance(0), 0);
                assert_eq!(model.xb2[0], 0.0);
            } else {
                assert!(kv.importance(0) > 0);
                assert!(model.xb2[0] > 0.0);
            }
        }

        let mut sequential = model.new_cpu_kv_cache(16, KvDtype::F32);
        for (pos, &token) in prompt.iter().enumerate() {
            model.forward(token, pos, &mut sequential).unwrap();
        }
        let expected = model.logits().to_vec();
        let mut batched = model.new_cpu_kv_cache(16, KvDtype::F32);
        let actual = model.prefill(&prompt, &mut batched).unwrap();
        for (&a, &b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        let mut another = model.new_cpu_kv_cache(16, KvDtype::F32);
        model
            .prefill(&prompt[..prompt.len() - 1], &mut another)
            .unwrap();
        let actual = model
            .forward_batch_decode(&[3, 3], &[4, 4], &mut [&mut batched, &mut another])
            .unwrap();
        for (&a, &b) in actual.iter().zip(expected.iter().cycle()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
