//! Zero-dependency GPU co-residency budgeting and general-purpose image generation.
//!
//! This module intentionally uses only `std`.  It does not drive a GPU itself;
//! it provides the strict accounting, model-selection, process isolation, and
//! response formatting needed by the server while LLM inference owns the GPU.

use crate::photon::PhotonStats;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_SAFETY_HEADROOM_MB: usize = 512;
const DEFAULT_IMAGE_DIMENSION: u32 = 512;
const DEFAULT_IMAGE_STEPS: u32 = 20;
const MAX_IMAGE_DIMENSION: u32 = 4096;
const MAX_IMAGE_PIXELS: u64 = 16_777_216;
const MAX_IMAGE_STEPS: u32 = 250;
const MAX_OUTPUT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PROMPT_CHARS: usize = 16_384;
const MAX_MODEL_ID_CHARS: usize = 128;
const MAX_MODEL_PATH_CHARS: usize = 4096;
const MAX_JSON_DEPTH: usize = 32;
const MAX_JSON_VALUES: usize = 65_536;
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const ZLIB_CMFFLG: [u8; 2] = [0x78, 0x01];
static TEMP_FILE_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Error category for mapping orchestration failures to HTTP statuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuErrorKind {
    InvalidInput,
    UnknownModel,
    VramExhausted,
    QueueFull,
    RunnerFailed,
    Shutdown,
    Internal,
}

/// Panic-free error type used by every public operation in this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuOrchestratorError {
    pub kind: GpuErrorKind,
    pub message: String,
}

impl GpuOrchestratorError {
    pub fn new(kind: GpuErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(GpuErrorKind::InvalidInput, message)
    }

    fn vram(message: impl Into<String>) -> Self {
        Self::new(GpuErrorKind::VramExhausted, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(GpuErrorKind::Internal, message)
    }
}

impl fmt::Display for GpuOrchestratorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GpuOrchestratorError {}

impl From<io::Error> for GpuOrchestratorError {
    fn from(error: io::Error) -> Self {
        Self::internal(error.to_string())
    }
}

pub type GpuResult<T> = std::result::Result<T, GpuOrchestratorError>;

fn lock_state<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_state<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match condvar.wait(guard) {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Co-residency strategy for the LLM allocation and resident image models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoResidencyPolicy {
    /// Keep pinned allocations resident; fail rather than evicting a cold image model.
    ParallelPinned,
    /// Evict least-recently-used cold image models when a hot swap needs VRAM.
    DynamicSwap,
}

impl CoResidencyPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ParallelPinned => "parallel-pinned",
            Self::DynamicSwap => "dynamic-swap",
        }
    }

    pub fn parse(value: &str) -> GpuResult<Self> {
        match value {
            "parallel-pinned" | "parallel_pinned" | "pinned" => Ok(Self::ParallelPinned),
            "dynamic-swap" | "dynamic_swap" | "swap" => Ok(Self::DynamicSwap),
            _ => Err(GpuOrchestratorError::invalid(format!(
                "unknown co-residency policy '{value}'"
            ))),
        }
    }
}

/// Point-in-time VRAM accounting.  `free_mb` is global unreserved memory after
/// the safety headroom; `image_free_mb` remains the strict image partition cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramSnapshot {
    pub total_vram_mb: usize,
    pub llm_reserved_mb: usize,
    pub image_reserved_mb: usize,
    pub safety_headroom_mb: usize,
    pub llm_used_mb: usize,
    pub image_used_mb: usize,
    pub llm_free_mb: usize,
    pub image_free_mb: usize,
    pub free_mb: usize,
    pub policy: CoResidencyPolicy,
}

impl VramSnapshot {
    fn to_json(self) -> String {
        format!(
            "{{\"total_mb\":{},\"llm_reserved_mb\":{},\"image_reserved_mb\":{},\"safety_headroom_mb\":{},\"llm_used_mb\":{},\"image_used_mb\":{},\"llm_free_mb\":{},\"image_free_mb\":{},\"free_mb\":{},\"policy\":\"{}\"}}",
            self.total_vram_mb,
            self.llm_reserved_mb,
            self.image_reserved_mb,
            self.safety_headroom_mb,
            self.llm_used_mb,
            self.image_used_mb,
            self.llm_free_mb,
            self.image_free_mb,
            self.free_mb,
            self.policy.as_str()
        )
    }
}

#[derive(Debug)]
struct PartitionState {
    total_vram_mb: usize,
    llm_reserved_mb: usize,
    image_reserved_mb: usize,
    safety_headroom_mb: usize,
    llm_used_mb: usize,
    image_used_mb: usize,
    policy: CoResidencyPolicy,
}

impl PartitionState {
    fn snapshot(&self) -> VramSnapshot {
        let occupied = self
            .safety_headroom_mb
            .saturating_add(self.llm_used_mb)
            .saturating_add(self.image_used_mb);
        VramSnapshot {
            total_vram_mb: self.total_vram_mb,
            llm_reserved_mb: self.llm_reserved_mb,
            image_reserved_mb: self.image_reserved_mb,
            safety_headroom_mb: self.safety_headroom_mb,
            llm_used_mb: self.llm_used_mb,
            image_used_mb: self.image_used_mb,
            llm_free_mb: self.llm_reserved_mb.saturating_sub(self.llm_used_mb),
            image_free_mb: self.image_reserved_mb.saturating_sub(self.image_used_mb),
            free_mb: self.total_vram_mb.saturating_sub(occupied),
            policy: self.policy,
        }
    }

    fn validate_llm_use(&self, used_mb: usize) -> GpuResult<()> {
        if used_mb > self.llm_reserved_mb {
            return Err(GpuOrchestratorError::vram(format!(
                "LLM VRAM use {used_mb} MiB exceeds reserved partition {} MiB",
                self.llm_reserved_mb
            )));
        }
        let occupied = self
            .safety_headroom_mb
            .saturating_add(used_mb)
            .saturating_add(self.image_used_mb);
        if occupied > self.total_vram_mb {
            return Err(GpuOrchestratorError::vram(
                "LLM VRAM request would violate the total-device safety budget",
            ));
        }
        Ok(())
    }

    fn validate_image_use(&self, used_mb: usize) -> GpuResult<()> {
        if used_mb > self.image_reserved_mb {
            return Err(GpuOrchestratorError::vram(format!(
                "image VRAM use {used_mb} MiB exceeds reserved partition {} MiB",
                self.image_reserved_mb
            )));
        }
        let occupied = self
            .safety_headroom_mb
            .saturating_add(self.llm_used_mb)
            .saturating_add(used_mb);
        if occupied > self.total_vram_mb {
            return Err(GpuOrchestratorError::vram(
                "image VRAM request would violate the total-device safety budget",
            ));
        }
        Ok(())
    }
}

/// Thread-safe strict VRAM partition manager.
///
/// The image and LLM pools are intentionally hard partitions: unused LLM memory
/// is not borrowed by image jobs, and vice versa.  This conservative rule is
/// what makes concurrent operation predictable on a memory-constrained GPU.
pub struct GpuVramPartitioner {
    state: Arc<Mutex<PartitionState>>,
}

impl Clone for GpuVramPartitioner {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl GpuVramPartitioner {
    pub fn new(
        total_vram_mb: usize,
        llm_reserved_mb: usize,
        image_reserved_mb: usize,
        policy: CoResidencyPolicy,
    ) -> GpuResult<Self> {
        Self::with_safety_headroom(
            total_vram_mb,
            llm_reserved_mb,
            image_reserved_mb,
            DEFAULT_SAFETY_HEADROOM_MB,
            policy,
        )
    }

    pub fn with_safety_headroom(
        total_vram_mb: usize,
        llm_reserved_mb: usize,
        image_reserved_mb: usize,
        safety_headroom_mb: usize,
        policy: CoResidencyPolicy,
    ) -> GpuResult<Self> {
        if total_vram_mb == 0 {
            return Err(GpuOrchestratorError::invalid(
                "total VRAM limit must be greater than zero",
            ));
        }
        let reserved = llm_reserved_mb
            .checked_add(image_reserved_mb)
            .and_then(|value| value.checked_add(safety_headroom_mb))
            .ok_or_else(|| GpuOrchestratorError::invalid("VRAM partition sizes overflow"))?;
        if reserved > total_vram_mb {
            return Err(GpuOrchestratorError::invalid(format!(
                "LLM ({llm_reserved_mb} MiB) + image ({image_reserved_mb} MiB) + headroom ({safety_headroom_mb} MiB) exceeds total VRAM ({total_vram_mb} MiB)"
            )));
        }
        Ok(Self {
            state: Arc::new(Mutex::new(PartitionState {
                total_vram_mb,
                llm_reserved_mb,
                image_reserved_mb,
                safety_headroom_mb,
                llm_used_mb: 0,
                image_used_mb: 0,
                policy,
            })),
        })
    }

    pub fn policy(&self) -> CoResidencyPolicy {
        lock_state(&self.state).policy
    }

    pub fn snapshot(&self) -> VramSnapshot {
        lock_state(&self.state).snapshot()
    }

    /// Reserve additional LLM memory, returning an error instead of crossing
    /// the LLM partition boundary.
    pub fn try_reserve_llm(&self, additional_mb: usize) -> GpuResult<()> {
        let mut state = lock_state(&self.state);
        let used = state
            .llm_used_mb
            .checked_add(additional_mb)
            .ok_or_else(|| GpuOrchestratorError::vram("LLM VRAM accounting overflow"))?;
        state.validate_llm_use(used)?;
        state.llm_used_mb = used;
        Ok(())
    }

    pub fn release_llm(&self, released_mb: usize) {
        let mut state = lock_state(&self.state);
        state.llm_used_mb = state.llm_used_mb.saturating_sub(released_mb);
    }

    /// Set the currently observed LLM footprint.  This is useful when the LLM
    /// backend knows its exact allocation rather than incremental deltas.
    pub fn set_llm_used(&self, used_mb: usize) -> GpuResult<()> {
        let mut state = lock_state(&self.state);
        state.validate_llm_use(used_mb)?;
        state.llm_used_mb = used_mb;
        Ok(())
    }

    /// Allocate image memory inside the strict image partition.  The pipeline
    /// serializes eviction decisions before calling this method.
    pub fn try_allocate_image(&self, additional_mb: usize) -> GpuResult<()> {
        let mut state = lock_state(&self.state);
        let used = state
            .image_used_mb
            .checked_add(additional_mb)
            .ok_or_else(|| GpuOrchestratorError::vram("image VRAM accounting overflow"))?;
        state.validate_image_use(used)?;
        state.image_used_mb = used;
        Ok(())
    }

    pub fn release_image(&self, released_mb: usize) {
        let mut state = lock_state(&self.state);
        state.image_used_mb = state.image_used_mb.saturating_sub(released_mb);
    }
}

/// Supported general-purpose image model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageModelFamily {
    Sd15,
    Sdxl,
    Flux,
    CustomCli,
    BuiltinPreview,
}

impl ImageModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sd15 => "sd15",
            Self::Sdxl => "sdxl",
            Self::Flux => "flux",
            Self::CustomCli => "custom-cli",
            Self::BuiltinPreview => "builtin-preview",
        }
    }

    pub fn parse(value: &str) -> GpuResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "sd15" | "sd1.5" | "stable-diffusion-1.5" => Ok(Self::Sd15),
            "sdxl" | "stable-diffusion-xl" => Ok(Self::Sdxl),
            "flux" | "flux.1" => Ok(Self::Flux),
            "custom" | "custom-cli" | "cli" => Ok(Self::CustomCli),
            "builtin" | "builtin-preview" | "preview" => Ok(Self::BuiltinPreview),
            _ => Err(GpuOrchestratorError::invalid(format!(
                "unknown image model family '{value}'"
            ))),
        }
    }

    fn quality_rank(self) -> i32 {
        match self {
            Self::BuiltinPreview => 4,
            Self::CustomCli => 12,
            Self::Sd15 => 20,
            Self::Sdxl => 32,
            Self::Flux => 40,
        }
    }

    fn default_vram_mb(self) -> usize {
        match self {
            Self::BuiltinPreview => 128,
            Self::Sd15 => 2048,
            Self::Sdxl => 6144,
            Self::Flux => 12_288,
            Self::CustomCli => 4096,
        }
    }
}

/// One registered general-purpose image generation model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageModelSpec {
    pub id: String,
    pub path: String,
    pub estimated_vram_mb: usize,
    pub family: ImageModelFamily,
    pub runner_cmd: Option<String>,
    pub tags: Vec<String>,
}

impl ImageModelSpec {
    pub fn new(
        id: impl Into<String>,
        path: impl Into<String>,
        estimated_vram_mb: usize,
        family: ImageModelFamily,
    ) -> Self {
        Self {
            id: id.into(),
            path: path.into(),
            estimated_vram_mb,
            family,
            runner_cmd: None,
            tags: Vec::new(),
        }
    }

    pub fn builtin_preview() -> Self {
        Self {
            id: "builtin-preview".to_string(),
            path: "builtin://preview".to_string(),
            estimated_vram_mb: ImageModelFamily::BuiltinPreview.default_vram_mb(),
            family: ImageModelFamily::BuiltinPreview,
            runner_cmd: None,
            tags: vec![
                "fast".to_string(),
                "preview".to_string(),
                "fallback".to_string(),
                "zero-dependency".to_string(),
            ],
        }
    }

    pub fn with_runner_cmd(mut self, command: impl Into<String>) -> Self {
        self.runner_cmd = Some(command.into());
        self
    }

    pub fn with_tags(mut self, tags: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tags = tags.into_iter().map(Into::into).collect();
        self
    }

    pub fn validate(&self) -> GpuResult<()> {
        if self.id.is_empty() || self.id.chars().count() > MAX_MODEL_ID_CHARS {
            return Err(GpuOrchestratorError::invalid(
                "image model id must be 1..=128 characters",
            ));
        }
        if self.id.bytes().any(|byte| byte < 32 || byte == 127) {
            return Err(GpuOrchestratorError::invalid(
                "image model id must not contain control characters",
            ));
        }
        if self.path.is_empty() || self.path.chars().count() > MAX_MODEL_PATH_CHARS {
            return Err(GpuOrchestratorError::invalid(
                "image model path must be 1..=4096 characters",
            ));
        }
        if self.estimated_vram_mb == 0 {
            return Err(GpuOrchestratorError::invalid(
                "image model estimated VRAM must be greater than zero",
            ));
        }
        Ok(())
    }

    fn to_json_with_residency(&self, resident: bool, active: bool, active_jobs: usize) -> String {
        let tags = json_string_array(&self.tags);
        format!(
            "{{\"id\":\"{}\",\"estimated_vram_mb\":{},\"family\":\"{}\",\"tags\":{},\"resident\":{},\"active\":{},\"active_jobs\":{}}}",
            json_escape(&self.id),
            self.estimated_vram_mb,
            self.family.as_str(),
            tags,
            resident,
            active,
            active_jobs
        )
    }

    fn from_json(value: &JsonValue) -> GpuResult<Self> {
        let id = required_string(value, "id")?;
        let path = required_string(value, "path")?;
        let family = match value.get("family").and_then(JsonValue::as_str) {
            Some(family) => ImageModelFamily::parse(family)?,
            None => infer_family(&path),
        };
        let estimated_vram_mb = match value.get("estimated_vram_mb") {
            Some(number) => {
                let value = number.as_u64().ok_or_else(|| {
                    GpuOrchestratorError::invalid("estimated_vram_mb must be a nonnegative integer")
                })?;
                usize::try_from(value).map_err(|_| {
                    GpuOrchestratorError::invalid("estimated_vram_mb does not fit in usize")
                })?
            }
            None => family.default_vram_mb(),
        };
        let runner_cmd = value
            .get("runner_cmd")
            .and_then(JsonValue::as_str)
            .filter(|command| !command.is_empty())
            .map(str::to_string);
        let mut tags = Vec::new();
        if let Some(tag_value) = value.get("tags") {
            match tag_value {
                JsonValue::Array(values) => {
                    for item in values {
                        if let Some(tag) = item.as_str() {
                            tags.push(tag.to_string());
                        }
                    }
                }
                JsonValue::String(csv) => {
                    tags.extend(
                        csv.split(',')
                            .map(str::trim)
                            .filter(|tag| !tag.is_empty())
                            .map(str::to_string),
                    );
                }
                _ => {}
            }
        }
        let spec = Self {
            id,
            path,
            estimated_vram_mb,
            family,
            runner_cmd,
            tags,
        };
        spec.validate()?;
        Ok(spec)
    }
}

fn infer_family(path: &str) -> ImageModelFamily {
    let lower = path.to_ascii_lowercase();
    let has_token = |token: &str| {
        lower
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .any(|part| part == token)
    };
    if lower == "builtin" || lower.starts_with("builtin://") {
        ImageModelFamily::BuiltinPreview
    } else if has_token("flux") {
        ImageModelFamily::Flux
    } else if lower.contains("sdxl") || has_token("xl") {
        ImageModelFamily::Sdxl
    } else if lower.contains("sd15") || has_token("sd1") || lower.contains("1-5") {
        ImageModelFamily::Sd15
    } else {
        ImageModelFamily::CustomCli
    }
}

/// Parse the CLI model format `id=path[:vram_mb]`.
pub fn parse_image_model_spec(input: &str) -> GpuResult<ImageModelSpec> {
    let Some((id, mut path)) = input.split_once('=') else {
        return Err(GpuOrchestratorError::invalid(
            "image model must use id=path[:vram_mb]",
        ));
    };
    let mut estimated_vram_mb = None;
    if let Some((before_colon, suffix)) = path.rsplit_once(':') {
        if !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit()) {
            estimated_vram_mb =
                Some(suffix.parse::<usize>().map_err(|_| {
                    GpuOrchestratorError::invalid("invalid image model VRAM suffix")
                })?);
            path = before_colon;
        }
    }
    let family = infer_family(path);
    let estimated_vram_mb = match estimated_vram_mb {
        Some(value) => value,
        None => family.default_vram_mb(),
    };
    let id = id.trim();
    let mut spec = ImageModelSpec::new(id, path.trim(), estimated_vram_mb, family);
    for tag in ["fast", "quality"] {
        if id
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .any(|token| token.eq_ignore_ascii_case(tag))
        {
            spec.tags.push(tag.into());
        }
    }
    spec.validate()?;
    Ok(spec)
}

#[derive(Debug, Default)]
struct RegistryState {
    models: HashMap<String, ImageModelSpec>,
    insertion_order: Vec<String>,
}

/// Thread-safe registry of all known image models.  Residency is owned by
/// `ImagePipelineOrchestrator`; this registry is the catalog of loadable specs.
pub struct ImageModelRegistry {
    state: Arc<Mutex<RegistryState>>,
}

impl Clone for ImageModelRegistry {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl Default for ImageModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageModelRegistry {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(RegistryState::default())),
        }
    }

    pub fn register(&self, spec: ImageModelSpec) -> GpuResult<()> {
        spec.validate()?;
        let mut state = lock_state(&self.state);
        if !state.models.contains_key(&spec.id) {
            state.insertion_order.push(spec.id.clone());
        }
        state.models.insert(spec.id.clone(), spec);
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<ImageModelSpec> {
        lock_state(&self.state).models.get(id).cloned()
    }

    pub fn list(&self) -> Vec<ImageModelSpec> {
        let state = lock_state(&self.state);
        let mut specs = Vec::with_capacity(state.insertion_order.len());
        for id in &state.insertion_order {
            if let Some(spec) = state.models.get(id) {
                specs.push(spec.clone());
            }
        }
        specs
    }

    pub fn len(&self) -> usize {
        lock_state(&self.state).models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Pipeline configuration.  The default values are deliberately conservative
/// and should normally be overridden by `--vram-limit` and friends.
#[derive(Debug, Clone)]
pub struct ImagePipelineConfig {
    pub total_vram_mb: usize,
    pub llm_reserved_mb: usize,
    pub image_reserved_mb: usize,
    pub safety_headroom_mb: usize,
    pub policy: CoResidencyPolicy,
    pub max_concurrent_image_jobs: usize,
    pub max_queued_image_jobs: usize,
    pub image_runner_cmd: Option<String>,
    pub fallback_to_builtin: bool,
}

impl Default for ImagePipelineConfig {
    fn default() -> Self {
        Self {
            total_vram_mb: 8192,
            llm_reserved_mb: 4096,
            image_reserved_mb: 2048,
            safety_headroom_mb: DEFAULT_SAFETY_HEADROOM_MB,
            policy: CoResidencyPolicy::DynamicSwap,
            max_concurrent_image_jobs: 2,
            max_queued_image_jobs: 8,
            image_runner_cmd: None,
            fallback_to_builtin: true,
        }
    }
}

impl ImagePipelineConfig {
    pub fn validate(&self) -> GpuResult<()> {
        GpuVramPartitioner::with_safety_headroom(
            self.total_vram_mb,
            self.llm_reserved_mb,
            self.image_reserved_mb,
            self.safety_headroom_mb,
            self.policy,
        )?;
        if self.max_concurrent_image_jobs == 0 || self.max_concurrent_image_jobs > 16 {
            return Err(GpuOrchestratorError::invalid(
                "max_concurrent_image_jobs must be in 1..=16",
            ));
        }
        if self.max_queued_image_jobs == 0 || self.max_queued_image_jobs > 1024 {
            return Err(GpuOrchestratorError::invalid(
                "max_queued_image_jobs must be in 1..=1024",
            ));
        }
        Ok(())
    }
}

/// Parsed GPU orchestration CLI options.  Unknown arguments are ignored so the
/// main CLI can pass its complete argument vector.
#[derive(Debug, Clone)]
pub struct GpuOrchestratorCliOptions {
    pub config: ImagePipelineConfig,
    pub models: Vec<ImageModelSpec>,
}

pub fn parse_gpu_orchestrator_cli(args: &[String]) -> GpuResult<GpuOrchestratorCliOptions> {
    let mut config = ImagePipelineConfig::default();
    let mut models = Vec::new();
    let mut llm_reserved = None;
    let mut index = 0usize;
    while index < args.len() {
        let Some(arg) = args.get(index) else {
            break;
        };
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
            _ => (arg.as_str(), None),
        };
        let recognized = matches!(
            flag,
            "--vram-limit"
                | "--llm-vram-reserve"
                | "--image-vram-reserve"
                | "--safety-headroom"
                | "--image-vram-policy"
                | "--image-jobs"
                | "--image-queue"
                | "--image-runner"
                | "--image-model"
                | "--image-fallback"
        );
        if !recognized {
            index = index.saturating_add(1);
            continue;
        }
        let value = match inline_value {
            Some(value) => value.to_string(),
            None => {
                index = index.saturating_add(1);
                match args.get(index) {
                    Some(value) => value.clone(),
                    None => {
                        return Err(GpuOrchestratorError::invalid(format!(
                            "missing value for {flag}"
                        )))
                    }
                }
            }
        };
        match flag {
            "--vram-limit" => config.total_vram_mb = parse_usize_flag(flag, &value)?,
            "--llm-vram-reserve" => llm_reserved = Some(parse_usize_flag(flag, &value)?),
            "--image-vram-reserve" => config.image_reserved_mb = parse_usize_flag(flag, &value)?,
            "--safety-headroom" => config.safety_headroom_mb = parse_usize_flag(flag, &value)?,
            "--image-vram-policy" => config.policy = CoResidencyPolicy::parse(&value)?,
            "--image-jobs" => config.max_concurrent_image_jobs = parse_usize_flag(flag, &value)?,
            "--image-queue" => config.max_queued_image_jobs = parse_usize_flag(flag, &value)?,
            "--image-runner" => config.image_runner_cmd = Some(value),
            "--image-model" => models.push(parse_image_model_spec(&value)?),
            "--image-fallback" => {
                config.fallback_to_builtin = !matches!(value.as_str(), "0" | "false" | "no" | "off")
            }
            _ => {}
        }
        index = index.saturating_add(1);
    }
    config.llm_reserved_mb = llm_reserved.unwrap_or_else(|| {
        config
            .total_vram_mb
            .saturating_sub(config.image_reserved_mb)
            .saturating_sub(config.safety_headroom_mb)
    });
    config.validate()?;
    Ok(GpuOrchestratorCliOptions { config, models })
}

fn parse_usize_flag(flag: &str, value: &str) -> GpuResult<usize> {
    value.parse::<usize>().map_err(|_| {
        GpuOrchestratorError::invalid(format!("invalid integer value '{value}' for {flag}"))
    })
}

/// OpenAI-compatible image generation request.  Empty `model` or `auto` asks
/// the switcher to select a model.  Zero `steps` and empty `size` use defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageGenRequest {
    pub prompt: String,
    pub model: String,
    pub size: String,
    pub steps: u32,
    pub seed: Option<u64>,
    pub response_format: String,
}

impl Default for ImageGenRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            model: "auto".to_string(),
            size: String::new(),
            steps: 0,
            seed: None,
            response_format: "b64_json".to_string(),
        }
    }
}

impl ImageGenRequest {
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Self::default()
        }
    }

    pub fn from_json(body: &str) -> GpuResult<Self> {
        let value = parse_json(body)?;
        let prompt = required_string(&value, "prompt")?;
        let mut request = Self::new(prompt);
        if let Some(model) = value.get("model").and_then(JsonValue::as_str) {
            request.model = model.to_string();
        }
        if let Some(size) = value.get("size").and_then(JsonValue::as_str) {
            request.size = size.to_string();
        }
        if let Some(number) = value.get("steps") {
            let steps = number.as_u64().ok_or_else(|| {
                GpuOrchestratorError::invalid("steps must be a nonnegative integer")
            })?;
            request.steps = u32::try_from(steps)
                .map_err(|_| GpuOrchestratorError::invalid("steps does not fit in u32"))?;
        }
        if let Some(number) = value.get("seed") {
            let seed = number.as_u64().ok_or_else(|| {
                GpuOrchestratorError::invalid("seed must be a nonnegative integer")
            })?;
            request.seed = Some(seed);
        }
        if let Some(response_format) = value.get("response_format").and_then(JsonValue::as_str) {
            request.response_format = response_format.to_string();
        }
        request.normalized()?;
        Ok(request)
    }

    fn normalized(&self) -> GpuResult<NormalizedImageRequest> {
        if self.prompt.is_empty() {
            return Err(GpuOrchestratorError::invalid("prompt must not be empty"));
        }
        if self.prompt.chars().count() > MAX_PROMPT_CHARS {
            return Err(GpuOrchestratorError::invalid(format!(
                "prompt exceeds {MAX_PROMPT_CHARS} characters"
            )));
        }
        let (width, height) = parse_image_size(&self.size)?;
        let steps = if self.steps == 0 {
            DEFAULT_IMAGE_STEPS
        } else {
            self.steps
        };
        if steps == 0 || steps > MAX_IMAGE_STEPS {
            return Err(GpuOrchestratorError::invalid(format!(
                "steps must be in 1..={MAX_IMAGE_STEPS}"
            )));
        }
        if !self.response_format.is_empty() && self.response_format != "b64_json" {
            return Err(GpuOrchestratorError::invalid(
                "only response_format 'b64_json' is supported",
            ));
        }
        let seed = match self.seed {
            Some(seed) => seed,
            None => fnv1a64(self.prompt.as_bytes()),
        };
        Ok(NormalizedImageRequest {
            prompt: self.prompt.clone(),
            width,
            height,
            steps,
            seed,
        })
    }
}

fn parse_image_size(size: &str) -> GpuResult<(u32, u32)> {
    if size.is_empty() || size == "auto" {
        return Ok((DEFAULT_IMAGE_DIMENSION, DEFAULT_IMAGE_DIMENSION));
    }
    let normalized = size.replace(['×', 'X'], "x");
    let Some((width, height)) = normalized.split_once('x') else {
        return Err(GpuOrchestratorError::invalid(
            "size must use WIDTHxHEIGHT, for example 1024x1024",
        ));
    };
    let width = width
        .parse::<u32>()
        .map_err(|_| GpuOrchestratorError::invalid("image width must be a positive integer"))?;
    let height = height
        .parse::<u32>()
        .map_err(|_| GpuOrchestratorError::invalid("image height must be a positive integer"))?;
    if width == 0 || height == 0 || width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(GpuOrchestratorError::invalid(format!(
            "image dimensions must be in 1..={MAX_IMAGE_DIMENSION}"
        )));
    }
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels > MAX_IMAGE_PIXELS {
        return Err(GpuOrchestratorError::invalid(format!(
            "image exceeds the {MAX_IMAGE_PIXELS}-pixel safety limit"
        )));
    }
    Ok((width, height))
}

#[derive(Debug, Clone)]
struct NormalizedImageRequest {
    prompt: String,
    width: u32,
    height: u32,
    steps: u32,
    seed: u64,
}

/// Detailed telemetry for every model activation or hot swap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchReport {
    pub previous_model: Option<String>,
    pub active_model: String,
    pub switched: bool,
    pub evicted_models: Vec<String>,
    pub reason: String,
    pub vram_llm_mb: usize,
    pub vram_image_mb: usize,
    pub vram_free_mb: usize,
    pub vram_total_mb: usize,
    pub switch_ms: u64,
}

impl SwitchReport {
    pub fn summary(&self) -> String {
        let activation = match (self.switched, &self.previous_model) {
            (true, Some(previous)) => format!("switched from {previous}"),
            (true, None) => "activated".to_string(),
            (false, _) => "already active".to_string(),
        };
        format!(
            "Model: {} ({}; evicted: [{}]; VRAM: LLM {} MiB + Image {} MiB / {} MiB)",
            self.active_model,
            activation,
            self.evicted_models.join(", "),
            self.vram_llm_mb,
            self.vram_image_mb,
            self.vram_total_mb
        )
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"previous_model\":{},\"active_model\":\"{}\",\"switched\":{},\"evicted_models\":{},\"reason\":\"{}\",\"summary\":\"{}\",\"vram_llm_mb\":{},\"vram_image_mb\":{},\"vram_free_mb\":{},\"switch_ms\":{}}}",
            json_optional_string(self.previous_model.as_deref()),
            json_escape(&self.active_model),
            self.switched,
            json_string_array(&self.evicted_models),
            json_escape(&self.reason),
            json_escape(&self.summary()),
            self.vram_llm_mb,
            self.vram_image_mb,
            self.vram_free_mb,
            self.switch_ms
        )
    }
}

/// Model chosen and made resident by `select_and_prepare_model`.
#[derive(Debug, Clone)]
pub struct PreparedModel {
    pub spec: ImageModelSpec,
    pub report: SwitchReport,
}

/// OpenAI-compatible response object plus Siliex telemetry.
#[derive(Debug, Clone)]
pub struct ImageGenResponse {
    pub created: u64,
    pub b64_json: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seed: u64,
    pub backend: String,
    pub warning: Option<String>,
    pub gen_ms: u64,
    pub queue_ms: u64,
    pub switch_report: SwitchReport,
    pub vram: VramSnapshot,
}

impl ImageGenResponse {
    pub fn to_json(&self) -> String {
        let warning = match self.warning.as_deref() {
            Some(warning) => format!("\"{}\"", json_escape(warning)),
            None => "null".to_string(),
        };
        format!(
            "{{\"created\":{},\"data\":[{{\"b64_json\":\"{}\"}}],\"siliex_report\":{{\"model\":\"{}\",\"previous_model\":{},\"active_model\":\"{}\",\"switched\":{},\"evicted\":{},\"switch_reason\":\"{}\",\"summary\":\"{}\",\"switch_ms\":{},\"gen_ms\":{},\"queue_ms\":{},\"backend\":\"{}\",\"width\":{},\"height\":{},\"steps\":{},\"seed\":{},\"warning\":{},\"vram\":{}}}}}",
            self.created,
            self.b64_json,
            json_escape(&self.switch_report.active_model),
            json_optional_string(self.switch_report.previous_model.as_deref()),
            json_escape(&self.switch_report.active_model),
            self.switch_report.switched,
            json_string_array(&self.switch_report.evicted_models),
            json_escape(&self.switch_report.reason),
            json_escape(&self.switch_report.summary()),
            self.switch_report.switch_ms,
            self.gen_ms,
            self.queue_ms,
            json_escape(&self.backend),
            self.width,
            self.height,
            self.steps,
            self.seed,
            warning,
            self.vram.to_json()
        )
    }
}

#[derive(Debug)]
struct ResidentModel {
    spec: ImageModelSpec,
    active_jobs: usize,
    last_used: u64,
}

#[derive(Debug, Default)]
struct PipelineState {
    active_model: Option<String>,
    resident: HashMap<String, ResidentModel>,
    clock: u64,
}

struct GeneratedImage {
    png_bytes: Vec<u8>,
    backend: String,
    warning: Option<String>,
    gen_ms: u64,
    queue_ms: u64,
}

struct JobCompletion {
    state: Mutex<Option<GpuResult<GeneratedImage>>>,
    ready: Condvar,
}

impl JobCompletion {
    fn new() -> Self {
        Self {
            state: Mutex::new(None),
            ready: Condvar::new(),
        }
    }
}

struct ImageJob {
    spec: ImageModelSpec,
    request: NormalizedImageRequest,
    completion: Arc<JobCompletion>,
    enqueued_at: Instant,
}

struct OrchestratorInner {
    config: ImagePipelineConfig,
    partitioner: GpuVramPartitioner,
    registry: ImageModelRegistry,
    state: Mutex<PipelineState>,
    queue: Mutex<VecDeque<ImageJob>>,
    queue_available: Condvar,
    shutdown: AtomicBool,
    running_jobs: AtomicUsize,
    llm_active_slots: AtomicUsize,
}

/// Multi-model image pipeline that runs independently of LLM token streaming.
///
/// Create one instance, wrap it in `Arc`, and share it with HTTP connection
/// workers.  Image jobs execute on dedicated bounded worker threads; callers of
/// `generate_image` wait only for their own completion object.
pub struct ImagePipelineOrchestrator {
    inner: Arc<OrchestratorInner>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl Drop for ImagePipelineOrchestrator {
    fn drop(&mut self) {
        self.shutdown();
        let mut workers = lock_state(&self.workers);
        while let Some(worker) = workers.pop() {
            let _ = worker.join();
        }
    }
}

impl ImagePipelineOrchestrator {
    pub fn new(config: ImagePipelineConfig) -> GpuResult<Self> {
        config.validate()?;
        let partitioner = GpuVramPartitioner::with_safety_headroom(
            config.total_vram_mb,
            config.llm_reserved_mb,
            config.image_reserved_mb,
            config.safety_headroom_mb,
            config.policy,
        )?;
        let registry = ImageModelRegistry::new();
        registry.register(ImageModelSpec::builtin_preview())?;
        let inner = Arc::new(OrchestratorInner {
            config,
            partitioner,
            registry,
            state: Mutex::new(PipelineState::default()),
            queue: Mutex::new(VecDeque::new()),
            queue_available: Condvar::new(),
            shutdown: AtomicBool::new(false),
            running_jobs: AtomicUsize::new(0),
            llm_active_slots: AtomicUsize::new(0),
        });
        let mut workers = Vec::new();
        for index in 0..inner.config.max_concurrent_image_jobs {
            let worker_inner = Arc::clone(&inner);
            let name = format!("siliex-image-{index}");
            match std::thread::Builder::new()
                .name(name)
                .spawn(move || image_worker_loop(worker_inner))
            {
                Ok(handle) => workers.push(handle),
                Err(error) => {
                    inner.shutdown.store(true, Ordering::SeqCst);
                    inner.queue_available.notify_all();
                    for handle in workers {
                        let _ = handle.join();
                    }
                    return Err(GpuOrchestratorError::internal(format!(
                        "failed to spawn image worker: {error}"
                    )));
                }
            }
        }
        Ok(Self {
            inner,
            workers: Mutex::new(workers),
        })
    }

    pub fn partitioner(&self) -> &GpuVramPartitioner {
        &self.inner.partitioner
    }

    pub(crate) fn set_llm_active_slots(&self, slots: usize) {
        self.inner.llm_active_slots.store(slots, Ordering::Relaxed);
    }

    pub fn registry(&self) -> &ImageModelRegistry {
        &self.inner.registry
    }

    pub fn shutdown(&self) {
        let _queue = lock_state(&self.inner.queue);
        self.inner.shutdown.store(true, Ordering::SeqCst);
        self.inner.queue_available.notify_all();
    }

    /// Register or replace a model.  Replacing a cold resident model evicts its
    /// old residency accounting; replacing a model with active jobs is rejected.
    pub fn register_model(&self, spec: ImageModelSpec) -> GpuResult<()> {
        spec.validate()?;
        if spec.estimated_vram_mb > self.inner.config.image_reserved_mb {
            return Err(GpuOrchestratorError::invalid(format!(
                "model '{}' needs {} MiB, exceeding the {} MiB image partition",
                spec.id, spec.estimated_vram_mb, self.inner.config.image_reserved_mb
            )));
        }
        let mut state = lock_state(&self.inner.state);
        let mut evicted_old = false;
        if let Some(resident) = state.resident.get(&spec.id) {
            if resident.spec != spec {
                if resident.active_jobs > 0 {
                    return Err(GpuOrchestratorError::invalid(format!(
                        "cannot replace model '{}' while jobs are using it",
                        spec.id
                    )));
                }
                evicted_old = true;
            }
        }
        if evicted_old {
            if let Some(old) = state.resident.remove(&spec.id) {
                self.inner
                    .partitioner
                    .release_image(old.spec.estimated_vram_mb);
            }
            if state.active_model.as_deref() == Some(spec.id.as_str()) {
                state.active_model = None;
            }
        }
        self.inner.registry.register(spec)?;
        Ok(())
    }

    /// Explicitly activate a model without enqueueing image work.
    pub fn switch_model(&self, model_id: &str, reason: &str) -> GpuResult<SwitchReport> {
        let mut state = lock_state(&self.inner.state);
        let spec = self.inner.registry.get(model_id).ok_or_else(|| {
            GpuOrchestratorError::new(
                GpuErrorKind::UnknownModel,
                format!("unknown image model '{model_id}'"),
            )
        })?;
        let prepared = prepare_model_locked(&self.inner, &mut state, &spec, reason, false)?;
        Ok(prepared.report)
    }

    /// Select the requested or best automatic model and make it resident.
    /// This inspection/preparation API does not pin the model against a future
    /// eviction; generation uses the internal job-holding variant below.
    pub fn select_and_prepare_model(&self, request: &ImageGenRequest) -> GpuResult<PreparedModel> {
        let normalized = request.normalized()?;
        let mut state = lock_state(&self.inner.state);
        self.select_and_prepare_model_locked(&mut state, request, &normalized, false)
    }

    fn select_and_prepare_model_locked(
        &self,
        state: &mut PipelineState,
        request: &ImageGenRequest,
        normalized: &NormalizedImageRequest,
        hold_job: bool,
    ) -> GpuResult<PreparedModel> {
        let specs = self.inner.registry.list();
        if specs.is_empty() {
            return Err(GpuOrchestratorError::internal(
                "image model registry is empty",
            ));
        }
        if !request.model.is_empty() && request.model != "auto" {
            let spec = specs
                .iter()
                .find(|spec| spec.id == request.model)
                .ok_or_else(|| {
                    GpuOrchestratorError::new(
                        GpuErrorKind::UnknownModel,
                        format!("unknown image model '{}'", request.model),
                    )
                })?;
            let reason = format!("explicit model request '{}'", spec.id);
            return prepare_model_locked(&self.inner, state, spec, &reason, hold_job);
        }

        let (spec, reason) =
            auto_select_model(&self.inner, state, &specs, normalized).ok_or_else(|| {
                GpuOrchestratorError::new(
                    GpuErrorKind::VramExhausted,
                    "no registered image model fits the available image partition",
                )
            })?;
        prepare_model_locked(&self.inner, state, spec, &reason, hold_job)
    }

    /// Generate one image.  The calling HTTP worker waits for this image, while
    /// the actual generation runs on the independent bounded image worker pool.
    pub fn generate_image(&self, request: &ImageGenRequest) -> GpuResult<ImageGenResponse> {
        let normalized = request.normalized()?;
        let completion = Arc::new(JobCompletion::new());
        let prepared = {
            let mut state = lock_state(&self.inner.state);
            let mut queue = lock_state(&self.inner.queue);
            if self.inner.shutdown.load(Ordering::SeqCst) {
                return Err(GpuOrchestratorError::new(
                    GpuErrorKind::Shutdown,
                    "image pipeline is shut down",
                ));
            }
            if queue.len() >= self.inner.config.max_queued_image_jobs {
                return Err(GpuOrchestratorError::new(
                    GpuErrorKind::QueueFull,
                    format!(
                        "image job queue is full ({} jobs)",
                        self.inner.config.max_queued_image_jobs
                    ),
                ));
            }
            let prepared =
                self.select_and_prepare_model_locked(&mut state, request, &normalized, true)?;
            queue.push_back(ImageJob {
                spec: prepared.spec.clone(),
                request: normalized.clone(),
                completion: Arc::clone(&completion),
                enqueued_at: Instant::now(),
            });
            prepared
        };
        self.inner.queue_available.notify_one();

        let mut completion_state = lock_state(&completion.state);
        loop {
            if completion_state.is_some() {
                break;
            }
            completion_state = wait_state(&completion.ready, completion_state);
        }
        let result = match completion_state.take() {
            Some(result) => result,
            None => Err(GpuOrchestratorError::internal(
                "image worker completed without a result",
            )),
        };
        let generated = result?;
        let vram = self.inner.partitioner.snapshot();
        Ok(ImageGenResponse {
            created: unix_time(),
            b64_json: base64_encode(&generated.png_bytes),
            width: normalized.width,
            height: normalized.height,
            steps: normalized.steps,
            seed: normalized.seed,
            backend: generated.backend,
            warning: generated.warning,
            gen_ms: generated.gen_ms,
            queue_ms: generated.queue_ms,
            switch_report: prepared.report,
            vram,
        })
    }

    /// Parse and generate from an OpenAI-compatible JSON body.
    /// Returns `(http_status, json_body)` so server integration stays trivial.
    pub fn generate_image_json(&self, body: &str) -> (u16, String) {
        let request = match ImageGenRequest::from_json(body) {
            Ok(request) => request,
            Err(error) => return (status_for_error(&error), error_json(&error)),
        };
        match self.generate_image(&request) {
            Ok(response) => (200, response.to_json()),
            Err(error) => (status_for_error(&error), error_json(&error)),
        }
    }

    /// Dynamic registration endpoint helper for `POST /v1/images/models`.
    pub fn register_model_json(&self, body: &str) -> (u16, String) {
        let parsed = parse_json(body)
            .and_then(|value| ImageModelSpec::from_json(&value))
            .and_then(|spec| {
                self.register_model(spec.clone())?;
                Ok(spec)
            });
        match parsed {
            Ok(spec) => (
                200,
                format!(
                    "{{\"registered\":true,\"model\":{}}}",
                    spec.to_json_with_residency(false, false, 0)
                ),
            ),
            Err(error) => (status_for_error(&error), error_json(&error)),
        }
    }

    /// Explicit model selection endpoint helper for
    /// `POST /v1/images/models/select`.
    pub fn select_model_json(&self, body: &str) -> (u16, String) {
        let result = parse_json(body).and_then(|value| {
            let model = value
                .get("model")
                .and_then(JsonValue::as_str)
                .or_else(|| value.get("model_id").and_then(JsonValue::as_str))
                .ok_or_else(|| GpuOrchestratorError::invalid("missing 'model' field"))?;
            let reason = match value.get("reason").and_then(JsonValue::as_str) {
                Some(reason) => reason.to_string(),
                None => "explicit API model selection".to_string(),
            };
            self.switch_model(model, &reason)
        });
        match result {
            Ok(report) => (200, report.to_json()),
            Err(error) => (status_for_error(&error), error_json(&error)),
        }
    }

    /// JSON for `GET /v1/images/models`.
    pub fn list_image_models_json(&self) -> String {
        let state = lock_state(&self.inner.state);
        let specs = self.inner.registry.list();
        let mut objects = Vec::with_capacity(specs.len());
        for spec in specs {
            let (resident, active, active_jobs) = match state.resident.get(&spec.id) {
                Some(resident) => (
                    true,
                    state.active_model.as_deref() == Some(spec.id.as_str()),
                    resident.active_jobs,
                ),
                None => (false, false, 0),
            };
            objects.push(spec.to_json_with_residency(resident, active, active_jobs));
        }
        format!("{{\"object\":\"list\",\"data\":[{}]}}", objects.join(","))
    }

    /// JSON for `GET /v1/gpu/status`, including LLM scheduler counters supplied
    /// by the caller and live image-pipeline state owned here.
    pub fn gpu_status_json(
        &self,
        llm_active_slots: usize,
        llm_queued: usize,
        moe_hit_rate: f64,
        photon: PhotonStats,
    ) -> String {
        let state = lock_state(&self.inner.state);
        let snapshot = self.inner.partitioner.snapshot();
        let active_model = json_optional_string(state.active_model.as_deref());
        let mut resident_ids = Vec::with_capacity(state.resident.len());
        for id in state.resident.keys() {
            resident_ids.push(id.clone());
        }
        resident_ids.sort();
        let mut residents = Vec::with_capacity(resident_ids.len());
        for id in resident_ids {
            if let Some(resident) = state.resident.get(&id) {
                residents.push(format!(
                    "{{\"id\":\"{}\",\"vram_mb\":{},\"active_jobs\":{},\"last_used\":{}}}",
                    json_escape(&id),
                    resident.spec.estimated_vram_mb,
                    resident.active_jobs,
                    resident.last_used
                ));
            }
        }
        let queued = lock_state(&self.inner.queue).len();
        let running = self.inner.running_jobs.load(Ordering::SeqCst);
        format!(
            "{{\"vram\":{},\"co_residency\":{{\"policy\":\"{}\",\"active_image_model\":{},\"resident_image_models\":[{}]}},\"llm\":{{\"active_slots\":{},\"queued\":{},\"moe_hit_rate\":{:.4},\"photon_ratio\":{:.4},\"photon_tokens\":{},\"photon_recgen_steps\":{},\"photon_hierarchical_entries\":{},\"photon_dense_tokens\":{},\"photon_active_kv_entries\":{},\"photon_live_kv_compression_ratio\":{:.4}}},\"image_jobs\":{{\"queued\":{},\"running\":{},\"max_concurrent\":{},\"max_queued\":{}}}}}",
            snapshot.to_json(),
            snapshot.policy.as_str(),
            active_model,
            residents.join(","),
            llm_active_slots,
            llm_queued,
            finite_json_number(moe_hit_rate),
            finite_json_number(f64::from(photon.kv_compression_ratio)),
            photon.tokens_processed,
            photon.recgen_steps,
            photon.coarse_kv_entries,
            photon.dense_tokens,
            photon.active_kv_entries,
            finite_json_number(f64::from(photon.live_kv_compression_ratio)),
            queued,
            running,
            self.inner.config.max_concurrent_image_jobs,
            self.inner.config.max_queued_image_jobs
        )
    }
}

fn prepare_model_locked(
    inner: &OrchestratorInner,
    state: &mut PipelineState,
    spec: &ImageModelSpec,
    reason: &str,
    hold_job: bool,
) -> GpuResult<PreparedModel> {
    let started = Instant::now();
    let previous_model = state.active_model.clone();
    let mut evicted_models = Vec::new();

    if state.resident.contains_key(&spec.id) {
        state.clock = state.clock.saturating_add(1);
        let clock = state.clock;
        if let Some(resident) = state.resident.get_mut(&spec.id) {
            if hold_job {
                resident.active_jobs = resident.active_jobs.checked_add(1).ok_or_else(|| {
                    GpuOrchestratorError::internal("image model active-job counter overflow")
                })?;
            }
            resident.last_used = clock;
        }
        state.active_model = Some(spec.id.clone());
    } else {
        if spec.estimated_vram_mb > inner.config.image_reserved_mb {
            return Err(GpuOrchestratorError::vram(format!(
                "model '{}' needs {} MiB but the image partition is {} MiB",
                spec.id, spec.estimated_vram_mb, inner.config.image_reserved_mb
            )));
        }
        let mut image_free = inner.partitioner.snapshot().image_free_mb;
        if image_free < spec.estimated_vram_mb
            && inner.config.policy == CoResidencyPolicy::DynamicSwap
        {
            let mut candidates = Vec::new();
            for (id, resident) in &state.resident {
                if resident.active_jobs == 0 && id != &spec.id {
                    candidates.push((
                        id.clone(),
                        resident.last_used,
                        resident.spec.estimated_vram_mb,
                    ));
                }
            }
            let reclaimable = candidates.iter().fold(image_free, |free, (_, _, bytes)| {
                free.saturating_add(*bytes)
            });
            if reclaimable < spec.estimated_vram_mb {
                return Err(GpuOrchestratorError::vram(format!(
                    "model '{}' needs {} MiB but only {} MiB can be reclaimed",
                    spec.id, spec.estimated_vram_mb, reclaimable,
                )));
            }
            candidates.sort_by_key(|(_, last_used, _)| *last_used);
            for (id, _, _) in candidates {
                if image_free >= spec.estimated_vram_mb {
                    break;
                }
                if let Some(resident) = state.resident.remove(&id) {
                    inner
                        .partitioner
                        .release_image(resident.spec.estimated_vram_mb);
                    image_free = image_free.saturating_add(resident.spec.estimated_vram_mb);
                    evicted_models.push(id.clone());
                    if state.active_model.as_deref() == Some(id.as_str()) {
                        state.active_model = None;
                    }
                }
            }
        }
        if image_free < spec.estimated_vram_mb {
            return Err(GpuOrchestratorError::vram(format!(
                "model '{}' needs {} MiB but only {} MiB is free in the image partition (policy: {})",
                spec.id,
                spec.estimated_vram_mb,
                image_free,
                inner.config.policy.as_str()
            )));
        }
        inner
            .partitioner
            .try_allocate_image(spec.estimated_vram_mb)?;
        state.clock = state.clock.saturating_add(1);
        state.resident.insert(
            spec.id.clone(),
            ResidentModel {
                spec: spec.clone(),
                active_jobs: usize::from(hold_job),
                last_used: state.clock,
            },
        );
        state.active_model = Some(spec.id.clone());
    }

    let snapshot = inner.partitioner.snapshot();
    let switched = previous_model.as_deref() != Some(spec.id.as_str());
    let report = SwitchReport {
        previous_model,
        active_model: spec.id.clone(),
        switched,
        evicted_models,
        reason: reason.to_string(),
        vram_llm_mb: snapshot.llm_used_mb,
        vram_image_mb: snapshot.image_used_mb,
        vram_free_mb: snapshot.free_mb,
        vram_total_mb: snapshot.total_vram_mb,
        switch_ms: elapsed_ms(started),
    };
    Ok(PreparedModel {
        spec: spec.clone(),
        report,
    })
}

fn auto_select_model<'a>(
    inner: &OrchestratorInner,
    state: &PipelineState,
    specs: &'a [ImageModelSpec],
    request: &NormalizedImageRequest,
) -> Option<(&'a ImageModelSpec, String)> {
    use std::cmp::Reverse;

    let snapshot = inner.partitioner.snapshot();
    let available = if inner.config.policy == CoResidencyPolicy::DynamicSwap {
        state
            .resident
            .values()
            .filter(|resident| resident.active_jobs == 0)
            .fold(snapshot.image_free_mb, |free, resident| {
                free.saturating_add(resident.spec.estimated_vram_mb)
            })
    } else {
        snapshot.image_free_mb
    };
    let fitting = specs.iter().filter(|spec| {
        state.resident.contains_key(&spec.id) || spec.estimated_vram_mb <= available
    });
    let has_hint = |words: &[&str]| {
        request
            .prompt
            .split(|ch: char| !ch.is_alphanumeric())
            .any(|word| words.iter().any(|hint| word.eq_ignore_ascii_case(hint)))
    };
    let active_slots = inner.llm_active_slots.load(Ordering::Relaxed);
    let llm_tight = snapshot.llm_used_mb > snapshot.llm_reserved_mb.saturating_mul(3) / 4;
    let image_tight = available < snapshot.image_reserved_mb / 2;
    let (prefer_speed, trigger) = if has_hint(&["fast", "quick", "draft", "preview"]) {
        (true, "prompt requests a fast preview")
    } else if active_slots >= 2 {
        (true, "high active LLM batch load")
    } else if llm_tight || image_tight {
        (true, "tight VRAM")
    } else if request.width.max(request.height) >= 1024 {
        (false, "large resolution")
    } else if has_hint(&["highres", "detailed", "4k", "quality"]) {
        (false, "prompt requests high quality")
    } else if request.steps <= 12 {
        (true, "low step count")
    } else {
        (false, "default quality preference")
    };
    let tagged = |spec: &ImageModelSpec, labels: &[&str]| {
        spec.tags
            .iter()
            .any(|tag| labels.iter().any(|label| tag.eq_ignore_ascii_case(label)))
    };
    let spec = if prefer_speed {
        fitting.min_by_key(|spec| {
            (
                !tagged(spec, &["fast", "quick", "preview", "turbo"]),
                spec.id == "builtin-preview",
                spec.estimated_vram_mb,
                &spec.id,
            )
        })
    } else {
        fitting.max_by_key(|spec| {
            (
                spec.family.quality_rank(),
                tagged(spec, &["hq", "quality", "1024", "large"]),
                spec.id != "builtin-preview",
                state.resident.contains_key(&spec.id),
                Reverse(&spec.id),
            )
        })
    }?;
    let preference = if prefer_speed {
        "fast fit"
    } else {
        "highest-quality fit"
    };
    let resolution = if trigger == "large resolution" {
        format!(" ({}x{})", request.width, request.height)
    } else {
        String::new()
    };
    Some((
        spec,
        format!(
            "auto-selected '{}' as the {preference}: {trigger}{resolution}",
            spec.id
        ),
    ))
}

fn image_worker_loop(inner: Arc<OrchestratorInner>) {
    loop {
        let job = {
            let mut queue = lock_state(&inner.queue);
            loop {
                if let Some(job) = queue.pop_front() {
                    inner.running_jobs.fetch_add(1, Ordering::SeqCst);
                    break Some(job);
                }
                if inner.shutdown.load(Ordering::SeqCst) {
                    break None;
                }
                queue = wait_state(&inner.queue_available, queue);
            }
        };
        let Some(job) = job else {
            return;
        };
        let queue_ms = elapsed_ms(job.enqueued_at);
        let completion = Arc::clone(&job.completion);
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            execute_image_job(&inner, &job.spec, &job.request, queue_ms)
        })) {
            Ok(result) => result,
            Err(payload) => Err(GpuOrchestratorError::internal(format!(
                "image worker panicked: {}",
                panic_payload_message(payload.as_ref())
            ))),
        };
        finish_model_job(&inner, &job.spec.id);
        inner.running_jobs.fetch_sub(1, Ordering::SeqCst);
        {
            let mut state = lock_state(&completion.state);
            *state = Some(result);
        }
        completion.ready.notify_all();
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn finish_model_job(inner: &OrchestratorInner, model_id: &str) {
    let mut state = lock_state(&inner.state);
    state.clock = state.clock.saturating_add(1);
    let clock = state.clock;
    if let Some(resident) = state.resident.get_mut(model_id) {
        resident.active_jobs = resident.active_jobs.saturating_sub(1);
        resident.last_used = clock;
    }
}

fn execute_image_job(
    inner: &OrchestratorInner,
    spec: &ImageModelSpec,
    request: &NormalizedImageRequest,
    queue_ms: u64,
) -> GpuResult<GeneratedImage> {
    let started = Instant::now();
    if spec.family == ImageModelFamily::BuiltinPreview {
        let png_bytes =
            render_builtin_png(&request.prompt, request.width, request.height, request.seed)?;
        return Ok(GeneratedImage {
            png_bytes,
            backend: "builtin-preview".to_string(),
            warning: None,
            gen_ms: elapsed_ms(started),
            queue_ms,
        });
    }

    let runner = spec
        .runner_cmd
        .clone()
        .or_else(|| inner.config.image_runner_cmd.clone());
    match runner {
        Some(command) => match run_external_runner(&command, spec, request) {
            Ok(png_bytes) => Ok(GeneratedImage {
                png_bytes,
                backend: "external-cli".to_string(),
                warning: None,
                gen_ms: elapsed_ms(started),
                queue_ms,
            }),
            Err(error) if inner.config.fallback_to_builtin => {
                let warning = format!(
                    "external runner failed for '{}'; builtin preview fallback used: {}",
                    spec.id, error.message
                );
                let png_bytes = render_builtin_png(
                    &request.prompt,
                    request.width,
                    request.height,
                    request.seed,
                )?;
                Ok(GeneratedImage {
                    png_bytes,
                    backend: "builtin-preview-fallback".to_string(),
                    warning: Some(warning),
                    gen_ms: elapsed_ms(started),
                    queue_ms,
                })
            }
            Err(error) => Err(error),
        },
        None if inner.config.fallback_to_builtin => {
            let png_bytes =
                render_builtin_png(&request.prompt, request.width, request.height, request.seed)?;
            Ok(GeneratedImage {
                png_bytes,
                backend: "builtin-preview".to_string(),
                warning: Some(format!(
                    "model '{}' has no runner command; builtin preview fallback used",
                    spec.id
                )),
                gen_ms: elapsed_ms(started),
                queue_ms,
            })
        }
        None => Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            format!("model '{}' has no image runner command", spec.id),
        )),
    }
}

fn run_external_runner(
    command_template: &str,
    spec: &ImageModelSpec,
    request: &NormalizedImageRequest,
) -> GpuResult<Vec<u8>> {
    if !command_template.contains("{output}") {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            "image runner command must contain the {output} placeholder",
        ));
    }
    let command = split_command_line(command_template)?;
    let Some((program, template_args)) = command.split_first() else {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            "image runner command is empty",
        ));
    };
    let directory = ImageOutputDirectory::create()?;
    let output_path = directory.0.join("output.png");
    let output = output_path.to_string_lossy();
    let width = request.width.to_string();
    let height = request.height.to_string();
    let steps = request.steps.to_string();
    let seed = request.seed.to_string();
    let fields = [
        ("model", spec.path.as_str()),
        ("prompt", request.prompt.as_str()),
        ("output", output.as_ref()),
        ("width", width.as_str()),
        ("height", height.as_str()),
        ("steps", steps.as_str()),
        ("seed", seed.as_str()),
    ];
    let args = template_args
        .iter()
        .map(|token| expand_runner_argument(token, &fields));
    let status = Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map_err(|error| {
            GpuOrchestratorError::new(
                GpuErrorKind::RunnerFailed,
                format!("failed to start image runner '{program}': {error}"),
            )
        })?;
    if !status.success() {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            format!("image runner exited with status {status}"),
        ));
    }
    read_png_limited(&output_path)
}

fn expand_runner_argument(mut rest: &str, fields: &[(&str, &str)]) -> String {
    let mut argument = String::new();
    while let Some((prefix, tail)) = rest.split_once('{') {
        argument.push_str(prefix);
        if let Some((key, suffix)) = tail.split_once('}') {
            if let Some((_, value)) = fields.iter().find(|(field, _)| *field == key) {
                argument.push_str(value);
                rest = suffix;
                continue;
            }
        }
        argument.push('{');
        rest = tail;
    }
    argument.push_str(rest);
    argument
}

fn split_command_line(input: &str) -> GpuResult<Vec<String>> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut started = false;
    for ch in input.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            started = true;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            started = true;
            continue;
        }
        if ch == '\\' && !in_double {
            escaped = true;
            started = true;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
            started = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = true;
            started = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            started = true;
            continue;
        }
        if ch.is_whitespace() && !in_single && !in_double {
            if started {
                args.push(std::mem::take(&mut current));
                started = false;
            }
            continue;
        }
        current.push(ch);
        started = true;
    }
    if escaped || in_single || in_double {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            "image runner command has unterminated quoting or escaping",
        ));
    }
    if started {
        args.push(current);
    }
    if args.is_empty() {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            "image runner command is empty",
        ));
    }
    Ok(args)
}

struct ImageOutputDirectory(PathBuf);

impl ImageOutputDirectory {
    fn create() -> GpuResult<Self> {
        let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "siliex-image-{}-{nanos}-{counter}",
            std::process::id()
        ));
        let builder = fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        builder.create(&path).map_err(|error| {
            GpuOrchestratorError::new(
                GpuErrorKind::RunnerFailed,
                format!("cannot create image workspace: {error}"),
            )
        })?;
        Ok(Self(path))
    }
}

impl Drop for ImageOutputDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("output.png"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn read_png_limited(path: &Path) -> GpuResult<Vec<u8>> {
    let metadata = fs::symlink_metadata(path).map_err(|error| {
        GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            format!("image runner did not create output PNG: {error}"),
        )
    })?;
    if !metadata.is_file() || metadata.len() > MAX_OUTPUT_BYTES {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            format!("image output must be a regular file of at most {MAX_OUTPUT_BYTES} bytes"),
        ));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|file| file.take(MAX_OUTPUT_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|error| {
            GpuOrchestratorError::new(
                GpuErrorKind::RunnerFailed,
                format!("failed to read image runner output: {error}"),
            )
        })?;
    if bytes.len() as u64 > MAX_OUTPUT_BYTES {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            format!("image output exceeds {MAX_OUTPUT_BYTES} bytes"),
        ));
    }
    if !bytes.starts_with(PNG_SIGNATURE) {
        return Err(GpuOrchestratorError::new(
            GpuErrorKind::RunnerFailed,
            "image runner output is not a PNG file",
        ));
    }
    Ok(bytes)
}

fn render_builtin_png(prompt: &str, width: u32, height: u32, seed: u64) -> GpuResult<Vec<u8>> {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if width == 0 || height == 0 || width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(GpuOrchestratorError::invalid(
            "invalid built-in image dimensions",
        ));
    }
    if pixels > MAX_IMAGE_PIXELS {
        return Err(GpuOrchestratorError::invalid(
            "built-in image exceeds pixel safety limit",
        ));
    }
    let row_bytes = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(3))
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| GpuOrchestratorError::invalid("image row size overflow"))?;
    let height_usize = usize::try_from(height)
        .map_err(|_| GpuOrchestratorError::invalid("image height does not fit in usize"))?;
    let raw_len = row_bytes
        .checked_mul(height_usize)
        .ok_or_else(|| GpuOrchestratorError::invalid("image buffer size overflow"))?;
    let mut raw = Vec::with_capacity(raw_len);
    let prompt_hash = fnv1a64(prompt.as_bytes());
    let mut noise_state = seed ^ prompt_hash ^ 0x9e37_79b9_7f4a_7c15;
    if noise_state == 0 {
        noise_state = 0x2f6e_2b1d_2135_79ab;
    }
    let red_shift = (prompt_hash & 0xff) as u32;
    let green_shift = ((prompt_hash >> 8) & 0xff) as u32;
    let blue_shift = ((prompt_hash >> 16) & 0xff) as u32;
    let stripe = 16_u32.saturating_add(((prompt_hash >> 24) & 31) as u32);
    let diagonal = (prompt_hash & 1) == 0;

    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            noise_state ^= noise_state << 13;
            noise_state ^= noise_state >> 7;
            noise_state ^= noise_state << 17;
            let noise = (noise_state & 31) as u32;
            let scaled_x = x.saturating_mul(255) / width.max(1);
            let scaled_y = y.saturating_mul(255) / height.max(1);
            let pattern_xy = if diagonal {
                x.saturating_add(y) / stripe
            } else {
                (x / stripe).saturating_add(y / stripe)
            };
            let pattern = (pattern_xy % 2).saturating_mul(36);
            let red = scaled_x
                .saturating_add(red_shift)
                .saturating_add(pattern)
                .saturating_add(noise)
                % 256;
            let green = scaled_y
                .saturating_add(green_shift)
                .saturating_add((255_u32.saturating_sub(scaled_x)) / 4)
                .saturating_add(noise / 2)
                % 256;
            let blue = scaled_x
                .saturating_add(scaled_y)
                .saturating_add(blue_shift)
                .saturating_add(pattern)
                / 2
                % 256;
            raw.push(red as u8);
            raw.push(green as u8);
            raw.push(blue as u8);
        }
    }
    encode_png_rgb(width, height, &raw)
}

fn encode_png_rgb(width: u32, height: u32, rgb_scanlines: &[u8]) -> GpuResult<Vec<u8>> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let compressed = zlib_store(rgb_scanlines);
    let mut png = Vec::with_capacity(
        8_usize
            .saturating_add(25)
            .saturating_add(compressed.len())
            .saturating_add(12),
    );
    png.extend_from_slice(PNG_SIGNATURE);
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(b"IDAT", &compressed));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    Ok(png)
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().saturating_add(12));
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(data.len().saturating_add(4));
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

fn zlib_store(data: &[u8]) -> Vec<u8> {
    let blocks = (data.len() / 65_535).saturating_add(1);
    let container_bytes = blocks.saturating_mul(5).saturating_add(6);
    let mut out = Vec::with_capacity(data.len().saturating_add(container_bytes));
    out.extend_from_slice(&ZLIB_CMFFLG);
    let mut offset = 0usize;
    loop {
        let remaining = data.len().saturating_sub(offset);
        let block_len = remaining.min(65_535);
        let final_block = offset.saturating_add(block_len) >= data.len();
        out.push(if final_block { 1 } else { 0 });
        let len = block_len as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        if let Some(block) = data.get(offset..offset.saturating_add(block_len)) {
            out.extend_from_slice(block);
        }
        offset = offset.saturating_add(block_len);
        if final_block {
            break;
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

const fn crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut index = 0usize;
    while index < 256 {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            if value & 1 != 0 {
                value = (value >> 1) ^ 0xedb8_8320;
            } else {
                value >>= 1;
            }
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = crc32_table();

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        let index = ((crc ^ u32::from(byte)) & 0xff) as usize;
        if let Some(&entry) = CRC32_TABLE.get(index) {
            crc = (crc >> 8) ^ entry;
        }
    }
    crc ^ 0xffff_ffff
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u64;
    let mut b = 0u64;
    for &byte in data {
        a = (a + u64::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    ((b as u32) << 16) | a as u32
}

/// Zero-dependency standard Base64 encoder (with padding).
pub fn base64_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let capacity = (data.len().saturating_add(2) / 3).saturating_mul(4);
    let mut out = String::with_capacity(capacity);
    let mut accumulator = 0u32;
    let mut bits = 0u32;
    for &byte in data {
        accumulator = (accumulator << 8) | u32::from(byte);
        bits = bits.saturating_add(8);
        while bits >= 6 {
            let shift = bits - 6;
            let index = ((accumulator >> shift) & 0x3f) as usize;
            if let Some(&encoded) = ALPHABET.get(index) {
                out.push(encoded as char);
            }
            bits -= 6;
            accumulator &= if bits == 0 { 0 } else { (1u32 << bits) - 1 };
        }
    }
    if bits > 0 {
        let index = ((accumulator << (6 - bits)) & 0x3f) as usize;
        if let Some(&encoded) = ALPHABET.get(index) {
            out.push(encoded as char);
        }
    }
    while !out.len().is_multiple_of(4) {
        out.push('=');
    }
    out
}

fn elapsed_ms(started: Instant) -> u64 {
    let millis = started.elapsed().as_millis();
    if millis > u128::from(u64::MAX) {
        u64::MAX
    } else {
        millis as u64
    }
}

fn unix_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn finite_json_number(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ch if ch < '\u{20}' => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch => out.push(ch),
        }
    }
    out
}

fn json_optional_string(value: Option<&str>) -> String {
    match value {
        Some(value) => format!("\"{}\"", json_escape(value)),
        None => "null".to_string(),
    }
}

fn json_string_array(values: &[String]) -> String {
    let mut out = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(value));
        out.push('"');
    }
    out.push(']');
    out
}

fn error_json(error: &GpuOrchestratorError) -> String {
    format!(
        "{{\"error\":{{\"message\":\"{}\",\"kind\":\"{}\"}}}}",
        json_escape(&error.message),
        error_kind_str(error.kind)
    )
}

fn error_kind_str(kind: GpuErrorKind) -> &'static str {
    match kind {
        GpuErrorKind::InvalidInput => "invalid_input",
        GpuErrorKind::UnknownModel => "unknown_model",
        GpuErrorKind::VramExhausted => "vram_exhausted",
        GpuErrorKind::QueueFull => "queue_full",
        GpuErrorKind::RunnerFailed => "runner_failed",
        GpuErrorKind::Shutdown => "shutdown",
        GpuErrorKind::Internal => "internal",
    }
}

fn status_for_error(error: &GpuOrchestratorError) -> u16 {
    match error.kind {
        GpuErrorKind::InvalidInput => 400,
        GpuErrorKind::UnknownModel => 404,
        GpuErrorKind::VramExhausted => 409,
        GpuErrorKind::QueueFull => 503,
        GpuErrorKind::RunnerFailed | GpuErrorKind::Internal => 500,
        GpuErrorKind::Shutdown => 503,
    }
}

#[derive(Debug, Clone)]
enum JsonValue {
    Object(Vec<(String, JsonValue)>),
    Array(Vec<JsonValue>),
    String(String),
    Number(String),
    Bool,
    Null,
}

impl JsonValue {
    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(fields) => fields
                .iter()
                .find_map(|(field, value)| (field == key).then_some(value)),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(value) => value.parse::<u64>().ok(),
            _ => None,
        }
    }
}

fn required_string(value: &JsonValue, key: &str) -> GpuResult<String> {
    value
        .get(key)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .ok_or_else(|| GpuOrchestratorError::invalid(format!("missing string field '{key}'")))
}

fn parse_json(input: &str) -> GpuResult<JsonValue> {
    let mut parser = JsonParser {
        rest: input,
        values_left: MAX_JSON_VALUES,
    };
    let value = parser
        .value(0)
        .ok_or_else(|| GpuOrchestratorError::invalid("invalid JSON request body"))?;
    parser.whitespace();
    if parser.rest.is_empty() {
        Ok(value)
    } else {
        Err(GpuOrchestratorError::invalid(
            "trailing data after JSON request body",
        ))
    }
}

struct JsonParser<'a> {
    rest: &'a str,
    values_left: usize,
}

impl<'a> JsonParser<'a> {
    fn whitespace(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\r', '\n']);
    }

    fn take(&mut self, text: &str) -> bool {
        if let Some(rest) = self.rest.strip_prefix(text) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Option<JsonValue> {
        if depth >= MAX_JSON_DEPTH {
            return None;
        }
        self.values_left = self.values_left.checked_sub(1)?;
        self.whitespace();
        match *self.rest.as_bytes().first()? {
            b'{' => self.object(depth.saturating_add(1)).map(JsonValue::Object),
            b'[' => self.array(depth.saturating_add(1)).map(JsonValue::Array),
            b'"' => self.string().map(JsonValue::String),
            b't' if self.take("true") => Some(JsonValue::Bool),
            b'f' if self.take("false") => Some(JsonValue::Bool),
            b'n' if self.take("null") => Some(JsonValue::Null),
            b'-' | b'0'..=b'9' => self
                .number()
                .map(|number| JsonValue::Number(number.to_string())),
            _ => None,
        }
    }

    fn object(&mut self, depth: usize) -> Option<Vec<(String, JsonValue)>> {
        self.take("{");
        self.whitespace();
        let mut fields = Vec::new();
        if self.take("}") {
            return Some(fields);
        }
        loop {
            let key = self.string()?;
            self.whitespace();
            if !self.take(":") {
                return None;
            }
            let value = self.value(depth)?;
            if fields.iter().any(|(existing, _)| existing == &key) {
                return None;
            }
            fields.push((key, value));
            self.whitespace();
            if self.take("}") {
                return Some(fields);
            }
            if !self.take(",") {
                return None;
            }
            self.whitespace();
        }
    }

    fn array(&mut self, depth: usize) -> Option<Vec<JsonValue>> {
        self.take("[");
        self.whitespace();
        let mut values = Vec::new();
        if self.take("]") {
            return Some(values);
        }
        loop {
            values.push(self.value(depth)?);
            self.whitespace();
            if self.take("]") {
                return Some(values);
            }
            if !self.take(",") {
                return None;
            }
        }
    }

    fn string(&mut self) -> Option<String> {
        if !self.take("\"") {
            return None;
        }
        let mut decoded = String::new();
        loop {
            let end = self
                .rest
                .bytes()
                .position(|byte| matches!(byte, b'"' | b'\\' | 0..=31))?;
            let literal = self.rest.get(..end)?;
            decoded.push_str(literal);
            let rest = self.rest.get(end..)?;
            match *rest.as_bytes().first()? {
                b'"' => {
                    self.rest = rest.get(1..)?;
                    return Some(decoded);
                }
                b'\\' => {
                    let escape = *rest.as_bytes().get(1)?;
                    self.rest = rest.get(2..)?;
                    let ch = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{08}',
                        b'f' => '\u{0c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.unicode_escape()?,
                        _ => return None,
                    };
                    decoded.push(ch);
                }
                _ => return None,
            }
        }
    }

    fn hex_quad(&mut self) -> Option<u32> {
        let hex = self.rest.get(..4)?;
        if !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        self.rest = self.rest.get(4..)?;
        u32::from_str_radix(hex, 16).ok()
    }

    fn unicode_escape(&mut self) -> Option<char> {
        let first = self.hex_quad()?;
        if (0xd800..=0xdbff).contains(&first) {
            if !self.take("\\u") {
                return None;
            }
            let second = self.hex_quad()?;
            if !(0xdc00..=0xdfff).contains(&second) {
                return None;
            }
            char::from_u32(0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00))
        } else {
            char::from_u32(first)
        }
    }

    fn digits(&mut self) -> bool {
        let count = self.rest.bytes().take_while(u8::is_ascii_digit).count();
        self.rest = self.rest.get(count..).map_or("", |rest| rest);
        count > 0
    }

    fn number(&mut self) -> Option<&'a str> {
        let start = self.rest;
        self.take("-");
        if !self.take("0") && !self.digits() {
            return None;
        }
        if self.take(".") && !self.digits() {
            return None;
        }
        if self.take("e") || self.take("E") {
            if !self.take("+") {
                self.take("-");
            }
            if !self.digits() {
                return None;
            }
        }
        start.get(..start.len().saturating_sub(self.rest.len()))
    }
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn test_config() -> ImagePipelineConfig {
        ImagePipelineConfig {
            total_vram_mb: 4096,
            llm_reserved_mb: 1536,
            image_reserved_mb: 1024,
            safety_headroom_mb: 512,
            policy: CoResidencyPolicy::DynamicSwap,
            max_concurrent_image_jobs: 2,
            max_queued_image_jobs: 8,
            image_runner_cmd: None,
            fallback_to_builtin: true,
        }
    }

    fn small_request(model: &str) -> ImageGenRequest {
        ImageGenRequest {
            prompt: "a fast preview of a lighthouse".to_string(),
            model: model.to_string(),
            size: "64x64".to_string(),
            steps: 4,
            seed: Some(42),
            response_format: "b64_json".to_string(),
        }
    }

    fn model(id: &str, vram: usize, family: ImageModelFamily) -> ImageModelSpec {
        ImageModelSpec::new(id, format!("models/{id}.bin"), vram, family)
    }

    #[test]
    fn vram_partition_is_strictly_enforced() {
        let partitioner =
            GpuVramPartitioner::new(2048, 768, 768, CoResidencyPolicy::DynamicSwap).unwrap();
        partitioner.try_reserve_llm(512).unwrap();
        assert!(partitioner.try_reserve_llm(512).is_err());
        assert!(partitioner.set_llm_used(769).is_err());
        partitioner.try_allocate_image(768).unwrap();
        assert!(partitioner.try_allocate_image(1).is_err());
        let snapshot = partitioner.snapshot();
        assert_eq!(snapshot.llm_used_mb, 512);
        assert_eq!(snapshot.image_used_mb, 768);
        assert_eq!(snapshot.image_free_mb, 0);
        partitioner.release_image(128);
        assert_eq!(partitioner.snapshot().image_free_mb, 128);
    }

    #[test]
    fn dynamic_swap_evicts_lru_cold_models_and_reports_switch() {
        let orchestrator = ImagePipelineOrchestrator::new(test_config()).unwrap();
        orchestrator
            .register_model(model("small", 512, ImageModelFamily::Sd15))
            .unwrap();
        orchestrator
            .register_model(model("large", 768, ImageModelFamily::Sdxl))
            .unwrap();

        let first = orchestrator.switch_model("small", "test").unwrap();
        assert_eq!(first.active_model, "small");
        assert_eq!(orchestrator.partitioner().snapshot().image_used_mb, 512);

        let second = orchestrator.switch_model("large", "test").unwrap();
        assert_eq!(second.active_model, "large");
        assert!(second.switched);
        assert_eq!(second.evicted_models, vec!["small".to_string()]);
        assert_eq!(second.vram_image_mb, 768);
    }

    #[test]
    fn parallel_pinned_never_evicts_cold_models() {
        let mut config = test_config();
        config.policy = CoResidencyPolicy::ParallelPinned;
        let orchestrator = ImagePipelineOrchestrator::new(config).unwrap();
        orchestrator
            .register_model(model("small", 512, ImageModelFamily::Sd15))
            .unwrap();
        orchestrator
            .register_model(model("large", 768, ImageModelFamily::Sdxl))
            .unwrap();
        orchestrator.switch_model("small", "test").unwrap();
        let error = orchestrator.switch_model("large", "test").unwrap_err();
        assert_eq!(error.kind, GpuErrorKind::VramExhausted);
    }

    #[test]
    fn auto_switch_selects_builtin_under_pressure_and_reports() {
        let orchestrator = ImagePipelineOrchestrator::new(test_config()).unwrap();
        orchestrator
            .register_model(model("quality", 896, ImageModelFamily::Flux))
            .unwrap();
        orchestrator.partitioner().try_reserve_llm(1200).unwrap();
        let prepared = orchestrator
            .select_and_prepare_model(&ImageGenRequest::new("detailed lighthouse"))
            .unwrap();
        assert_eq!(prepared.spec.id, "builtin-preview");
        assert!(prepared.report.switched);
        assert!(prepared.report.reason.contains("tight VRAM"));
    }

    #[test]
    fn auto_routing_uses_resolution_prompt_hints_and_batch_load() {
        let orchestrator = ImagePipelineOrchestrator::new(ImagePipelineConfig::default()).unwrap();
        for model in ["fast=builtin:512", "quality=builtin:1536"] {
            orchestrator
                .register_model(parse_image_model_spec(model).unwrap())
                .unwrap();
        }
        orchestrator.switch_model("fast", "test").unwrap();
        let mut request = ImageGenRequest::new("mountain landscape");
        request.size = "1024x1024".to_string();
        let large = orchestrator.select_and_prepare_model(&request).unwrap();
        assert_eq!(large.spec.id, "quality");
        assert!(large.report.reason.contains("large resolution (1024x1024)"));

        request.size = "64x64".to_string();
        request.prompt = "Detailed mountains".to_string();
        let detailed = orchestrator.select_and_prepare_model(&request).unwrap();
        assert_eq!(detailed.spec.id, "quality");
        assert!(detailed
            .report
            .reason
            .contains("prompt requests high quality"));

        orchestrator.set_llm_active_slots(3);
        let busy = orchestrator.select_and_prepare_model(&request).unwrap();
        assert_eq!(busy.spec.id, "fast");
        assert!(busy.report.reason.contains("high active LLM batch load"));
        orchestrator.set_llm_active_slots(0);
        orchestrator.switch_model("quality", "test").unwrap();

        request.prompt = "Fast draft sketch".to_string();
        request.size = "1024x1024".to_string();
        let draft = orchestrator.select_and_prepare_model(&request).unwrap();
        assert_eq!(draft.spec.id, "fast");
        assert!(draft
            .report
            .reason
            .contains("prompt requests a fast preview"));
        assert_eq!(draft.report.previous_model.as_deref(), Some("quality"));
        assert_eq!(
            draft.report.summary(),
            "Model: fast (switched from quality; evicted: []; VRAM: LLM 0 MiB + Image 2048 MiB / 8192 MiB)"
        );
    }

    #[test]
    fn cli_builtin_models_switch_with_overlapping_reservations() {
        let orchestrator = ImagePipelineOrchestrator::new(ImagePipelineConfig::default()).unwrap();
        orchestrator
            .register_model(parse_image_model_spec("fast=builtin:512").unwrap())
            .unwrap();
        orchestrator
            .register_model(parse_image_model_spec("quality=builtin:1536").unwrap())
            .unwrap();
        orchestrator.switch_model("quality", "test").unwrap();
        let preview = orchestrator.generate_image(&small_request("auto")).unwrap();
        assert_eq!(preview.switch_report.active_model, "fast");
        assert!(preview.switch_report.switched);
        assert!(preview.warning.is_none());
        assert_eq!(preview.vram.image_used_mb, 2048);
        let quality = orchestrator
            .generate_image(&small_request("quality"))
            .unwrap();
        assert_eq!(
            quality.switch_report.previous_model.as_deref(),
            Some("fast")
        );
        assert!(quality.switch_report.switched);
        assert!(quality.switch_report.evicted_models.is_empty());
    }

    #[test]
    fn runner_placeholders_expand_only_in_the_template() {
        let fields = [
            ("prompt", "A picture of {output}"),
            ("output", "preview.png"),
        ];
        assert_eq!(
            expand_runner_argument("--prompt={prompt} ({output})", &fields),
            "--prompt=A picture of {output} (preview.png)",
        );
    }

    #[test]
    fn explicit_generate_returns_openai_json_and_siliex_report() {
        let orchestrator = ImagePipelineOrchestrator::new(test_config()).unwrap();
        let response = orchestrator
            .generate_image(&small_request("builtin-preview"))
            .unwrap();
        assert!(!response.b64_json.is_empty());
        assert_eq!(response.switch_report.active_model, "builtin-preview");
        assert_eq!(response.width, 64);
        let json = response.to_json();
        assert!(json.contains("\"data\":[{\"b64_json\":"));
        let parsed = parse_json(&json).unwrap();
        let summary = parsed.get("siliex_report").unwrap().get("summary").unwrap();
        assert_eq!(
            summary.as_str(),
            Some(response.switch_report.summary().as_str())
        );
        assert!(response
            .switch_report
            .summary()
            .starts_with("Model: builtin-preview (activated;"));
        assert!(json.contains("\"model\":\"builtin-preview\""));
        assert!(json.contains("\"evicted\":[]"));
        assert!(json.contains("\"vram\""));
    }

    #[test]
    fn png_encoder_has_valid_signature_chunks_and_crc() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let png = render_builtin_png("test", 8, 8, 7).unwrap();
        assert!(png.starts_with(PNG_SIGNATURE));
        assert!(png.windows(4).any(|window| window == b"IHDR"));
        assert!(png.windows(4).any(|window| window == b"IDAT"));
        assert!(png.windows(4).any(|window| window == b"IEND"));

        let ihdr_pos = png.windows(4).position(|window| window == b"IHDR").unwrap();
        let len_start = ihdr_pos.checked_sub(4).unwrap();
        let len_bytes = png.get(len_start..ihdr_pos).unwrap();
        assert_eq!(len_bytes, &13_u32.to_be_bytes());
        let crc_start = ihdr_pos + 4 + 13;
        let crc_bytes = png.get(crc_start..crc_start + 4).unwrap();
        let mut crc_input = b"IHDR".to_vec();
        crc_input.extend_from_slice(png.get(ihdr_pos + 4..crc_start).unwrap());
        assert_eq!(crc_bytes, &crc32(&crc_input).to_be_bytes());
    }

    #[test]
    fn base64_encoder_roundtrips() {
        fn decode(input: &str) -> Vec<u8> {
            let mut table = [255u8; 256];
            for (index, byte) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
                .iter()
                .enumerate()
            {
                table[*byte as usize] = index as u8;
            }
            let mut out = Vec::new();
            let mut accumulator = 0u32;
            let mut bits = 0u32;
            for byte in input.bytes().filter(|byte| *byte != b'=') {
                let value = table[byte as usize];
                assert_ne!(value, 255);
                accumulator = (accumulator << 6) | u32::from(value);
                bits += 6;
                if bits >= 8 {
                    bits -= 8;
                    out.push(((accumulator >> bits) & 0xff) as u8);
                    accumulator &= if bits == 0 { 0 } else { (1u32 << bits) - 1 };
                }
            }
            out
        }
        for input in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"hello world",
            &[0, 1, 2, 250, 255],
        ] {
            assert_eq!(decode(&base64_encode(input)), input);
        }
        assert_eq!(base64_encode(b"hello"), "aGVsbG8=");
    }

    #[test]
    fn concurrent_image_jobs_run_alongside_llm_reservation() {
        let orchestrator = Arc::new(ImagePipelineOrchestrator::new(test_config()).unwrap());
        orchestrator.partitioner().try_reserve_llm(1024).unwrap();
        let mut handles = Vec::new();
        for index in 0..6 {
            let orchestrator = Arc::clone(&orchestrator);
            handles.push(std::thread::spawn(move || {
                let mut request = small_request("builtin-preview");
                request.prompt = format!("concurrent preview {index}");
                orchestrator.generate_image(&request)
            }));
        }
        for handle in handles {
            let response = handle.join().unwrap().unwrap();
            assert!(response.b64_json.len() > 32);
        }
        let status = orchestrator.gpu_status_json(
            1,
            2,
            0.5,
            PhotonStats {
                kv_compression_ratio: 0.25,
                dense_tokens: 48,
                active_kv_entries: 24,
                live_kv_compression_ratio: 2.0,
                ..PhotonStats::default()
            },
        );
        assert!(status.contains("\"llm\":{\"active_slots\":1,\"queued\":2"));
        assert!(status.contains("\"image_jobs\""));
        assert!(status.contains("\"photon_dense_tokens\":48,\"photon_active_kv_entries\":24,\"photon_live_kv_compression_ratio\":2.0000"));
    }

    #[test]
    fn json_request_and_model_endpoints_are_machine_readable() {
        let orchestrator = ImagePipelineOrchestrator::new(test_config()).unwrap();
        let (status, body) = orchestrator.register_model_json(
            r#"{"id":"api-model","path":"models/api.safetensors","estimated_vram_mb":512,"family":"sd15","tags":["fast"]}"#,
        );
        assert_eq!(status, 200);
        assert!(body.contains("\"registered\":true"));

        let (status, report) = orchestrator.select_model_json(r#"{"model":"api-model"}"#);
        assert_eq!(status, 200);
        assert!(report.contains("\"active_model\":\"api-model\""));

        let (status, generated) = orchestrator.generate_image_json(
            r#"{"prompt":"tiny test image","model":"builtin-preview","size":"32x32","steps":2,"seed":9}"#,
        );
        assert_eq!(status, 200);
        assert!(generated.contains("\"created\""));
        assert!(generated.contains("\"b64_json\""));
    }

    #[test]
    fn cli_parser_accepts_required_flags_and_model_lists() {
        let args = vec![
            "--vram-limit".to_string(),
            "8192".to_string(),
            "--image-vram-reserve".to_string(),
            "2048".to_string(),
            "--image-model=fast=models/sd15.bin:1536".to_string(),
            "--image-model".to_string(),
            "hq=models/flux.bin:4096".to_string(),
            "--image-runner".to_string(),
            "sd-cli -m {model} -p {prompt} -o {output}".to_string(),
        ];
        let parsed = parse_gpu_orchestrator_cli(&args).unwrap();
        assert_eq!(parsed.config.total_vram_mb, 8192);
        assert_eq!(parsed.models.len(), 2);
        assert_eq!(parsed.models[0].id, "fast");
        assert_eq!(parsed.models[0].estimated_vram_mb, 1536);
        assert!(parsed.config.image_runner_cmd.is_some());
    }

    #[test]
    fn command_splitter_preserves_quoted_prompt_arguments() {
        let args =
            split_command_line("sd-cli -m {model} -p \"{prompt}\" --out='{output}'").unwrap();
        assert_eq!(args.len(), 6);
        assert_eq!(args.get(1).map(String::as_str), Some("-m"));
        assert_eq!(args.get(2).map(String::as_str), Some("{model}"));
        assert_eq!(args.get(4).map(String::as_str), Some("{prompt}"));
        assert_eq!(args.get(5).map(String::as_str), Some("--out={output}"));
    }

    #[test]
    fn builtin_renderer_is_deterministic_and_prompt_seeded() {
        let first = render_builtin_png("same prompt", 16, 16, 77).unwrap();
        let second = render_builtin_png("same prompt", 16, 16, 77).unwrap();
        let other_prompt = render_builtin_png("different prompt", 16, 16, 77).unwrap();
        let other_seed = render_builtin_png("same prompt", 16, 16, 78).unwrap();
        assert_eq!(first, second);
        assert_ne!(first, other_prompt);
        assert_ne!(first, other_seed);
    }

    #[test]
    fn invalid_inputs_are_errors_not_panics() {
        assert!(parse_image_size("0x10").is_err());
        assert!(parse_image_size("99999x99999").is_err());
        assert!(ImageGenRequest::from_json(r#"{"prompt":""}"#).is_err());
        assert!(ImageGenRequest::from_json(r#"{"prompt":"x","response_format":"url"}"#).is_err());
        assert!(GpuVramPartitioner::new(100, 90, 20, CoResidencyPolicy::DynamicSwap).is_err());
    }
}
