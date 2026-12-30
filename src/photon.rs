use crate::gguf::{GgufFile, GgufValType};
use crate::quant::dequantize_row;
use crate::types::{DType, TensorMeta};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_RECORDED_NAME: u64 = 1024 * 1024;
const MAX_ARRAY_NESTING: usize = 32;
const MAX_HIDDEN_DIM: usize = 262_144;

/// Configuration for PHOTON hierarchical autoregressive generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotonConfig {
    pub chunk_size: usize,
    pub levels: usize,
    pub local_window: usize,
    pub recgen_enabled: bool,
}

impl Default for PhotonConfig {
    fn default() -> Self {
        let chunk_size = 4;
        Self {
            chunk_size,
            levels: 2,
            local_window: chunk_size * 4,
            recgen_enabled: true,
        }
    }
}

impl PhotonConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(2..=16).contains(&self.chunk_size) {
            return Err(format!(
                "photon chunk_size {} outside supported range 2..=16",
                self.chunk_size
            ));
        }
        if !(1..=4).contains(&self.levels) {
            return Err(format!(
                "photon levels {} outside supported range 1..=4",
                self.levels
            ));
        }
        if self.local_window == 0 {
            return Err("photon local_window must be non-zero".to_string());
        }
        Ok(())
    }

    pub fn theoretical_compression_ratio(&self) -> f32 {
        (self.chunk_size as f32).powi(self.levels as i32)
    }
}

fn kv_usize(gguf: &GgufFile, key: &str, default: usize) -> usize {
    let value = gguf
        .get_kv(key)
        .map_or(default as u64, |v| v.as_u64(default as u64));
    usize::try_from(value).unwrap_or(default)
}

/// Extracts PHOTON metadata from a GGUF file. Returns `None` when PHOTON is
/// absent, disabled, or configured outside the supported ranges.
pub fn extract_photon_config(gguf: &GgufFile) -> Option<PhotonConfig> {
    let enabled = gguf
        .get_kv("photon.enabled")
        .is_some_and(|v| v.as_bool(false));
    if !enabled {
        return None;
    }
    let default = PhotonConfig::default();
    let chunk_size = kv_usize(gguf, "photon.chunk_size", default.chunk_size);
    let levels = kv_usize(gguf, "photon.levels", default.levels);
    let fallback_window = chunk_size.saturating_mul(4);
    let local_window = kv_usize(gguf, "photon.local_window", fallback_window);
    let recgen_enabled = gguf
        .get_kv("photon.recgen")
        .map_or(default.recgen_enabled, |v| {
            v.as_bool(default.recgen_enabled)
        });
    let config = PhotonConfig {
        chunk_size,
        levels,
        local_window,
        recgen_enabled,
    };
    if config.validate().is_err() {
        return None;
    }
    let expected_ratio = config.theoretical_compression_ratio();
    let recorded_ratio = gguf
        .get_kv("photon.compression_ratio")
        .map_or(expected_ratio, |v| v.as_f32(expected_ratio));
    let tolerance = (expected_ratio * 1.0e-3).max(1.0e-6);
    if !recorded_ratio.is_finite() || (recorded_ratio - expected_ratio).abs() > tolerance {
        return None;
    }
    Some(config)
}

fn read_f32_tensor_exact(
    gguf: &GgufFile,
    name: &str,
    expected_dims: &[u64],
) -> Result<Vec<f32>, String> {
    let meta = gguf
        .tensor_meta(name)
        .ok_or_else(|| format!("missing PHOTON tensor: {name}"))?;
    if meta.dtype != DType::F32 {
        return Err(format!(
            "PHOTON tensor {name} has dtype {}, expected F32",
            meta.dtype.name()
        ));
    }
    if meta.dims.as_slice() != expected_dims {
        return Err(format!(
            "PHOTON tensor {name} dimensions {:?} do not match expected {:?}",
            meta.dims, expected_dims
        ));
    }
    let len = expected_dims.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(usize::try_from(*dim).ok()?)
    });
    let Some(len) = len else {
        return Err(format!("PHOTON tensor {name} element count overflow"));
    };
    let data = gguf
        .tensor_data(meta)
        .map_err(|e| format!("failed to read PHOTON tensor {name}: {e}"))?;
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| format!("PHOTON tensor {name} byte length overflow"))?;
    if data.len() < byte_len {
        return Err(format!("PHOTON tensor {name} is truncated"));
    }
    let mut values = vec![0.0; len];
    dequantize_row(meta.dtype, data, &mut values)
        .map_err(|e| format!("failed to decode PHOTON tensor {name}: {e}"))?;
    if !values.iter().all(|v| v.is_finite()) {
        return Err(format!("PHOTON tensor {name} contains non-finite values"));
    }
    Ok(values)
}

/// Loads converter-generated PHOTON architectural weights from a GGUF file.
/// GGUF tensor levels are one-based (`l1` is runtime level zero).
pub fn extract_photon_weights(
    gguf: &GgufFile,
    config: &PhotonConfig,
    hidden_dim: usize,
) -> Result<PhotonWeights, String> {
    config.validate()?;
    if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
        return Err(format!(
            "photon hidden_dim {hidden_dim} outside supported range 1..={MAX_HIDDEN_DIM}"
        ));
    }
    let hidden = u64::try_from(hidden_dim)
        .map_err(|_| "photon hidden dimension does not fit in u64".to_string())?;
    let chunk = config.chunk_size as u64;
    let mut bottom_up = Vec::new();
    let mut context_converter = Vec::new();
    let mut top_down = Vec::new();
    for level in 1..=config.levels {
        bottom_up.push(read_f32_tensor_exact(
            gguf,
            &format!("photon.bottom_up.l{level}.weight"),
            &[hidden, chunk],
        )?);
        context_converter.push(read_f32_tensor_exact(
            gguf,
            &format!("photon.context_converter.l{level}.weight"),
            &[hidden, 2],
        )?);
        top_down.push(read_f32_tensor_exact(
            gguf,
            &format!("photon.top_down.l{level}.weight"),
            &[hidden, chunk],
        )?);
    }
    let weights = PhotonWeights {
        bottom_up,
        context_converter,
        top_down,
    };
    weights.validate(config, hidden_dim)?;
    Ok(weights)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotonConvertOptions {
    pub chunk_size: usize,
    pub levels: usize,
    pub local_window: usize,
    pub recgen: bool,
}

impl Default for PhotonConvertOptions {
    fn default() -> Self {
        let config = PhotonConfig::default();
        Self {
            chunk_size: config.chunk_size,
            levels: config.levels,
            local_window: config.local_window,
            recgen: config.recgen_enabled,
        }
    }
}

impl PhotonConvertOptions {
    fn config(&self) -> PhotonConfig {
        PhotonConfig {
            chunk_size: self.chunk_size,
            levels: self.levels,
            local_window: self.local_window,
            recgen_enabled: self.recgen,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhotonConvertReport {
    pub input_tensors: usize,
    pub output_tensors: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub chunk_size: usize,
    pub levels: usize,
    pub theoretical_kv_reduction: f32,
}

/// Deterministic PHOTON projection weights used by the runtime. Tensor layout
/// matches the converter output: row-major rows of length `hidden_dim`.
#[derive(Debug, Clone, PartialEq)]
pub struct PhotonWeights {
    pub bottom_up: Vec<Vec<f32>>,
    pub context_converter: Vec<Vec<f32>>,
    pub top_down: Vec<Vec<f32>>,
}

impl PhotonWeights {
    pub fn deterministic(config: &PhotonConfig, hidden_dim: usize) -> Self {
        let spectral = vec![1.0; hidden_dim];
        build_photon_weights(config, hidden_dim, &spectral)
    }

    pub fn validate(&self, config: &PhotonConfig, hidden_dim: usize) -> Result<(), String> {
        config.validate()?;
        if self.bottom_up.len() != config.levels
            || self.context_converter.len() != config.levels
            || self.top_down.len() != config.levels
        {
            return Err("photon weight level count does not match config.levels".to_string());
        }
        let projection_len = config
            .chunk_size
            .checked_mul(hidden_dim)
            .ok_or_else(|| "photon projection size overflow".to_string())?;
        let converter_len = hidden_dim
            .checked_mul(2)
            .ok_or_else(|| "photon context converter size overflow".to_string())?;
        for level in 0..config.levels {
            let bottom = self
                .bottom_up
                .get(level)
                .ok_or_else(|| "missing bottom-up photon weights".to_string())?;
            let converter = self
                .context_converter
                .get(level)
                .ok_or_else(|| "missing context converter photon weights".to_string())?;
            let top = self
                .top_down
                .get(level)
                .ok_or_else(|| "missing top-down photon weights".to_string())?;
            if bottom.len() != projection_len
                || converter.len() != converter_len
                || top.len() != projection_len
            {
                return Err(format!("invalid photon weight shape at level {level}"));
            }
            if !bottom.iter().all(|v| v.is_finite())
                || !converter.iter().all(|v| v.is_finite())
                || !top.iter().all(|v| v.is_finite())
            {
                return Err(format!("non-finite photon weight at level {level}"));
            }
        }
        Ok(())
    }
}

/// Maps logical token positions to packed attention rows. Each row covers
/// one token, or a completed chunk whose K/V vectors have been averaged.
pub(crate) struct PhotonKvCompactor {
    pub(crate) ends: Vec<usize>,
    next_chunk: usize,
    sinks: usize,
    chunk_size: usize,
    local_window: usize,
}

impl PhotonKvCompactor {
    pub(crate) fn new(config: PhotonConfig, sinks: usize) -> Self {
        Self {
            ends: Vec::new(),
            next_chunk: sinks,
            sinks,
            chunk_size: config.chunk_size,
            local_window: config.local_window,
        }
    }

    pub(crate) fn entry(&self, pos: usize) -> usize {
        self.ends.partition_point(|&end| end <= pos)
    }

    pub(crate) fn range(&self, entry: usize) -> Range<usize> {
        let start = if entry == 0 { 0 } else { self.ends[entry - 1] };
        start..self.ends[entry]
    }

    pub(crate) fn add_position(&mut self, pos: usize) -> usize {
        let first_new_end = self.ends.last().copied().unwrap_or(0) + 1;
        self.ends.extend(first_new_end..=pos + 1);
        self.entry(pos)
    }

    pub(crate) fn until_compaction(&self, tokens: usize) -> usize {
        let chunk_end = if self.next_chunk == self.sinks {
            self.sinks
        } else {
            self.ends[self.next_chunk - 1]
        };
        chunk_end
            .saturating_add(self.chunk_size)
            .saturating_add(self.local_window)
            .saturating_sub(tokens)
            .max(1)
    }

    pub(crate) fn compact(&mut self, tokens: usize) -> Option<Range<usize>> {
        let start = self.next_chunk;
        let stop = start + self.chunk_size;
        if *self.ends.get(stop - 1)? > tokens.saturating_sub(self.local_window) {
            return None;
        }
        self.ends.drain(start..stop - 1);
        self.next_chunk += 1;
        Some(start..stop)
    }

    pub(crate) fn evict_oldest(&mut self) -> (usize, Range<usize>) {
        let entry = self.sinks;
        let tokens = self.range(entry);
        self.ends.remove(entry);
        for end in &mut self.ends[entry..] {
            *end -= tokens.len();
        }
        if entry < self.next_chunk {
            self.next_chunk -= 1;
        }
        (entry, tokens)
    }

    pub(crate) fn clear(&mut self) {
        self.ends.clear();
        self.next_chunk = self.sinks;
    }

    /// Rewinds into the recent window of an existing coarse row require
    /// replay so that the original individual K/V vectors are available.
    pub(crate) fn truncate(&mut self, tokens: usize) -> bool {
        if self.next_chunk > self.sinks
            && self.ends[self.next_chunk - 1] > tokens.saturating_sub(self.local_window)
        {
            self.clear();
            return true;
        }
        self.ends.truncate(self.entry(tokens));
        false
    }
}

/// Live counters for the persistent PHOTON generation cache. `coarse_kv_entries`
/// counts the coarsest latent stream plus the bounded local ring, which are the
/// only streams needed by RecGen generation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PhotonStats {
    pub tokens_processed: u64,
    pub coarse_kv_entries: usize,
    pub dense_kv_equivalent: u64,
    pub kv_compression_ratio: f32,
    pub recgen_steps: u64,
    /// Dense token positions represented by the current attention cache.
    pub dense_tokens: usize,
    /// Physical attention rows, including sinks, coarse rows, and recent tokens.
    pub active_kv_entries: usize,
    pub live_kv_compression_ratio: f32,
}

/// Hierarchical PHOTON runtime state. Level zero is the finest compressed
/// stream and the final level is the coarsest stream used by RecGen.
pub struct PhotonHierarchicalState {
    config: PhotonConfig,
    hidden_dim: usize,
    weights: Arc<PhotonWeights>,
    streams: Vec<Vec<Vec<f32>>>,
    pending: Vec<Vec<f32>>,
    local_ring: VecDeque<Vec<f32>>,
    recgen_partial: Vec<f32>,
    recgen_fill: usize,
    stats: PhotonStats,
}

impl PhotonHierarchicalState {
    pub fn new(config: PhotonConfig, hidden_dim: usize) -> Result<Self, String> {
        let weights = PhotonWeights::deterministic(&config, hidden_dim);
        Self::with_weights(config, hidden_dim, weights)
    }

    pub fn with_weights(
        config: PhotonConfig,
        hidden_dim: usize,
        weights: PhotonWeights,
    ) -> Result<Self, String> {
        Self::with_shared_weights(config, hidden_dim, Arc::new(weights))
    }

    pub(crate) fn with_shared_weights(
        config: PhotonConfig,
        hidden_dim: usize,
        weights: Arc<PhotonWeights>,
    ) -> Result<Self, String> {
        config.validate()?;
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
            return Err(format!(
                "photon hidden_dim {hidden_dim} outside supported range 1..={MAX_HIDDEN_DIM}"
            ));
        }
        weights.validate(&config, hidden_dim)?;
        let mut streams = Vec::new();
        streams
            .try_reserve_exact(config.levels)
            .map_err(|e| format!("cannot allocate photon streams: {e}"))?;
        let mut pending = Vec::new();
        pending
            .try_reserve_exact(config.levels)
            .map_err(|e| format!("cannot allocate photon pending chunks: {e}"))?;
        for _ in 0..config.levels {
            streams.push(Vec::new());
            pending.push(Vec::new());
        }
        Ok(Self {
            config,
            hidden_dim,
            weights,
            streams,
            pending,
            local_ring: VecDeque::new(),
            recgen_partial: vec![0.0; hidden_dim],
            recgen_fill: 0,
            stats: PhotonStats::default(),
        })
    }

    pub fn config(&self) -> PhotonConfig {
        self.config
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn stats(&self) -> PhotonStats {
        self.stats
    }

    pub fn level_latents(&self, level: usize) -> Option<&[Vec<f32>]> {
        self.streams.get(level).map(Vec::as_slice)
    }

    pub fn coarsest_latents(&self) -> &[Vec<f32>] {
        self.streams.last().map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn local_window_len(&self) -> usize {
        self.local_ring.len()
    }

    /// Compresses one row-major `[chunk_size, hidden_dim]` chunk into one
    /// `[hidden_dim]` latent vector at `level` (zero-based runtime indexing).
    pub fn compress_chunk(&self, level: usize, chunk: &[f32]) -> Result<Vec<f32>, String> {
        if level >= self.config.levels {
            return Err(format!(
                "photon level {level} outside configured level count {}",
                self.config.levels
            ));
        }
        let expected = self
            .config
            .chunk_size
            .checked_mul(self.hidden_dim)
            .ok_or_else(|| "photon chunk size overflow".to_string())?;
        if chunk.len() != expected {
            return Err(format!(
                "photon chunk length {} does not match expected {expected}",
                chunk.len()
            ));
        }
        if !chunk.iter().all(|v| v.is_finite()) {
            return Err("photon chunk contains non-finite values".to_string());
        }
        let weights = self
            .weights
            .bottom_up
            .get(level)
            .ok_or_else(|| "missing bottom-up photon weights".to_string())?;
        let mut out = vec![0.0; self.hidden_dim];
        for (input_row, weight_row) in chunk
            .chunks_exact(self.hidden_dim)
            .zip(weights.chunks_exact(self.hidden_dim))
        {
            for ((dst, input), weight) in
                out.iter_mut().zip(input_row.iter()).zip(weight_row.iter())
            {
                *dst += input * weight;
            }
        }
        Ok(out)
    }

    /// Ingests one hidden state through the streaming bottom-up hierarchy and
    /// returns its bounded top-down reconstruction fused with coarse context.
    pub fn ingest_hidden(&mut self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        self.validate_hidden(hidden)?;
        self.push_local(hidden);
        self.stats.tokens_processed = self.stats.tokens_processed.saturating_add(1);
        let first_pending = self
            .pending
            .get_mut(0)
            .ok_or_else(|| "missing photon level-zero pending chunk".to_string())?;
        first_pending.extend_from_slice(hidden);
        let expected = self
            .config
            .chunk_size
            .checked_mul(self.hidden_dim)
            .ok_or_else(|| "photon chunk size overflow".to_string())?;
        if first_pending.len() == expected {
            let input = std::mem::take(first_pending);
            let latent = self.compress_chunk(0, &input)?;
            self.propagate_latent(0, latent)?;
        }
        self.refresh_stats();
        let position = self.stats.tokens_processed.saturating_sub(1) as usize;
        let coarse = self.current_coarse_context();
        self.decode_top_down(&coarse, hidden, position)
    }

    /// Recursive Generation step: update only the bounded local ring and the
    /// coarsest latent stream. Lower-level streams and pending chunks are not
    /// re-encoded or otherwise modified.
    pub fn step_recgen(&mut self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        if !self.config.recgen_enabled {
            return Err("photon RecGen is disabled by configuration".to_string());
        }
        self.validate_hidden(hidden)?;
        self.push_local(hidden);
        self.stats.tokens_processed = self.stats.tokens_processed.saturating_add(1);
        self.stats.recgen_steps = self.stats.recgen_steps.saturating_add(1);

        let level = self.config.levels.saturating_sub(1);
        let weights = self
            .weights
            .bottom_up
            .get(level)
            .ok_or_else(|| "missing coarsest bottom-up photon weights".to_string())?;
        let row_position = self.recgen_fill % self.config.chunk_size;
        let row = weights
            .chunks_exact(self.hidden_dim)
            .nth(row_position)
            .ok_or_else(|| "photon RecGen position outside bottom-up weights".to_string())?;
        for ((partial, input), weight) in self
            .recgen_partial
            .iter_mut()
            .zip(hidden.iter())
            .zip(row.iter())
        {
            *partial += input * weight;
        }
        self.recgen_fill = self.recgen_fill.saturating_add(1);
        let recgen_span = self.config.chunk_size.pow(self.config.levels as u32);
        if self.recgen_fill == recgen_span {
            let groups = (recgen_span / self.config.chunk_size) as f32;
            let latent: Vec<f32> = self
                .recgen_partial
                .iter()
                .map(|value| value / groups)
                .collect();
            let stream = self
                .streams
                .get_mut(level)
                .ok_or_else(|| "missing coarsest photon stream".to_string())?;
            stream.push(latent);
            self.recgen_partial.fill(0.0);
            self.recgen_fill = 0;
        }
        self.refresh_stats();
        let position = self.stats.tokens_processed.saturating_sub(1) as usize;
        let coarse = self.current_recgen_context();
        self.decode_top_down(&coarse, hidden, position)
    }

    /// Reconstructs a fine-grained contextual hidden state inside the bounded
    /// local window by fusing local detail with a coarse latent context.
    pub fn decode_top_down(
        &self,
        coarse: &[f32],
        local: &[f32],
        position: usize,
    ) -> Result<Vec<f32>, String> {
        self.validate_hidden(coarse)?;
        self.validate_hidden(local)?;
        let level = self.config.levels.saturating_sub(1);
        let converter = self
            .weights
            .context_converter
            .get(level)
            .ok_or_else(|| "missing context converter photon weights".to_string())?;
        let top_down = self
            .weights
            .top_down
            .get(level)
            .ok_or_else(|| "missing top-down photon weights".to_string())?;
        let mut converter_rows = converter.chunks_exact(self.hidden_dim);
        let coarse_gate = converter_rows
            .next()
            .ok_or_else(|| "missing coarse context converter row".to_string())?;
        let local_gate = converter_rows
            .next()
            .ok_or_else(|| "missing local context converter row".to_string())?;
        let pos = position % self.config.chunk_size;
        let projection = top_down
            .chunks_exact(self.hidden_dim)
            .nth(pos)
            .ok_or_else(|| "missing top-down projection row".to_string())?;
        let mut out = vec![0.0; self.hidden_dim];
        for ((((dst, coarse_value), local_value), coarse_gain), local_gain) in out
            .iter_mut()
            .zip(coarse.iter())
            .zip(local.iter())
            .zip(coarse_gate.iter())
            .zip(local_gate.iter())
        {
            *dst = coarse_gain * coarse_value + local_gain * local_value;
        }
        for ((dst, coarse_value), projection_value) in
            out.iter_mut().zip(coarse.iter()).zip(projection.iter())
        {
            *dst += coarse_value * projection_value;
        }
        Ok(out)
    }

    fn validate_hidden(&self, hidden: &[f32]) -> Result<(), String> {
        if hidden.len() != self.hidden_dim {
            return Err(format!(
                "photon hidden state length {} does not match hidden_dim {}",
                hidden.len(),
                self.hidden_dim
            ));
        }
        if !hidden.iter().all(|v| v.is_finite()) {
            return Err("photon hidden state contains non-finite values".to_string());
        }
        Ok(())
    }

    fn push_local(&mut self, hidden: &[f32]) {
        self.local_ring.push_back(hidden.to_vec());
        while self.local_ring.len() > self.config.local_window {
            self.local_ring.pop_front();
        }
    }

    fn propagate_latent(&mut self, start_level: usize, latent: Vec<f32>) -> Result<(), String> {
        let mut level = start_level;
        let mut latent = latent;
        loop {
            let stream = self
                .streams
                .get_mut(level)
                .ok_or_else(|| "missing photon latent stream".to_string())?;
            stream.push(latent.clone());
            let next = level.saturating_add(1);
            if next >= self.config.levels {
                return Ok(());
            }
            let pending = self
                .pending
                .get_mut(next)
                .ok_or_else(|| "missing photon pending chunk".to_string())?;
            pending.extend_from_slice(&latent);
            let expected = self
                .config
                .chunk_size
                .checked_mul(self.hidden_dim)
                .ok_or_else(|| "photon chunk size overflow".to_string())?;
            if pending.len() != expected {
                return Ok(());
            }
            let input = std::mem::take(pending);
            latent = self.compress_chunk(next, &input)?;
            level = next;
        }
    }

    fn current_coarse_context(&self) -> Vec<f32> {
        self.streams
            .last()
            .and_then(|stream| stream.last())
            .cloned()
            .unwrap_or_else(|| vec![0.0; self.hidden_dim])
    }

    fn current_recgen_context(&self) -> Vec<f32> {
        if let Some(latent) = self
            .streams
            .last()
            .and_then(|stream| stream.last())
            .cloned()
        {
            return latent;
        }
        if self.recgen_fill == 0 {
            return vec![0.0; self.hidden_dim];
        }
        let scale = self.config.chunk_size as f32 / self.recgen_fill as f32;
        self.recgen_partial.iter().map(|v| v * scale).collect()
    }

    fn refresh_stats(&mut self) {
        let coarse_entries = self.streams.last().map_or(0, Vec::len);
        self.stats.coarse_kv_entries = coarse_entries.saturating_add(self.local_ring.len());
        self.stats.dense_kv_equivalent = self.stats.tokens_processed;
        self.stats.kv_compression_ratio = if self.stats.coarse_kv_entries == 0 {
            0.0
        } else {
            self.stats.dense_kv_equivalent as f32 / self.stats.coarse_kv_entries as f32
        };
    }
}

struct HeaderReader<R> {
    inner: R,
    pos: u64,
}

impl<R: Read> HeaderReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, pos: 0 }
    }

    fn read_exact(&mut self, buf: &mut [u8], record: Option<&mut Vec<u8>>) -> Result<(), String> {
        self.inner
            .read_exact(buf)
            .map_err(|e| format!("failed to read GGUF header: {e}"))?;
        self.pos = self
            .pos
            .checked_add(buf.len() as u64)
            .ok_or_else(|| "GGUF header offset overflow".to_string())?;
        if let Some(record) = record {
            record.extend_from_slice(buf);
        }
        Ok(())
    }
}

fn read_u32<R: Read>(
    reader: &mut HeaderReader<R>,
    record: Option<&mut Vec<u8>>,
) -> Result<u32, String> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes, record)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(
    reader: &mut HeaderReader<R>,
    record: Option<&mut Vec<u8>>,
) -> Result<u64, String> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes, record)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_recorded_name<R: Read>(
    reader: &mut HeaderReader<R>,
    record: &mut Vec<u8>,
) -> Result<Vec<u8>, String> {
    let len = read_u64(reader, Some(&mut *record))?;
    if len > MAX_RECORDED_NAME {
        return Err(format!("GGUF name length {len} exceeds safety limit"));
    }
    let len = usize::try_from(len).map_err(|_| "GGUF name length overflow".to_string())?;
    let mut bytes = vec![0u8; len];
    reader.read_exact(&mut bytes, Some(record))?;
    Ok(bytes)
}

fn skip_recorded_bytes<R: Read>(
    reader: &mut HeaderReader<R>,
    mut len: u64,
    record: &mut Vec<u8>,
) -> Result<(), String> {
    let mut buf = [0u8; 8192];
    while len > 0 {
        let take = len.min(buf.len() as u64) as usize;
        reader.read_exact(&mut buf[..take], Some(&mut *record))?;
        len = len.saturating_sub(take as u64);
    }
    Ok(())
}

fn skip_recorded_value<R: Read>(
    reader: &mut HeaderReader<R>,
    value_type: u32,
    record: &mut Vec<u8>,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_ARRAY_NESTING {
        return Err("GGUF metadata array nesting exceeds safety limit".to_string());
    }
    let scalar_width = match value_type {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => 0,
    };
    if scalar_width != 0 {
        return skip_recorded_bytes(reader, scalar_width, record);
    }
    match value_type {
        8 => {
            let len = read_u64(reader, Some(&mut *record))?;
            skip_recorded_bytes(reader, len, record)
        }
        9 => {
            let element_type = read_u32(reader, Some(&mut *record))?;
            if element_type > 12 {
                return Err(format!("invalid GGUF array element type {element_type}"));
            }
            let count = read_u64(reader, Some(&mut *record))?;
            for _ in 0..count {
                skip_recorded_value(reader, element_type, record, depth + 1)?;
            }
            Ok(())
        }
        _ => Err(format!("invalid GGUF metadata value type {value_type}")),
    }
}

struct RawKvEntry {
    key: String,
    raw: Vec<u8>,
}

struct RawGgufHeader {
    kv_entries: Vec<RawKvEntry>,
    tensor_entries: Vec<Vec<u8>>,
    header_end: u64,
}

fn parse_raw_header(input_path: &Path) -> Result<RawGgufHeader, String> {
    let file = File::open(input_path)
        .map_err(|e| format!("failed to open input GGUF {}: {e}", input_path.display()))?;
    let mut reader = HeaderReader::new(BufReader::new(file));
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic, None)?;
    if &magic != GGUF_MAGIC {
        return Err("input is not a GGUF file".to_string());
    }
    let version = read_u32(&mut reader, None)?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported input GGUF version {version}"));
    }
    let tensor_count = read_u64(&mut reader, None)?;
    let kv_count = read_u64(&mut reader, None)?;

    let mut kv_entries = Vec::new();
    for _ in 0..kv_count {
        let mut raw = Vec::new();
        let key_bytes = read_recorded_name(&mut reader, &mut raw)?;
        let key = String::from_utf8_lossy(&key_bytes).into_owned();
        let value_type = read_u32(&mut reader, Some(&mut raw))?;
        skip_recorded_value(&mut reader, value_type, &mut raw, 0)?;
        kv_entries.push(RawKvEntry { key, raw });
    }

    let mut tensor_entries = Vec::new();
    for _ in 0..tensor_count {
        let mut raw = Vec::new();
        let _name = read_recorded_name(&mut reader, &mut raw)?;
        let ndims = read_u32(&mut reader, Some(&mut raw))?;
        for _ in 0..ndims {
            let _dim = read_u64(&mut reader, Some(&mut raw))?;
        }
        let _dtype = read_u32(&mut reader, Some(&mut raw))?;
        let _offset = read_u64(&mut reader, Some(&mut raw))?;
        tensor_entries.push(raw);
    }

    Ok(RawGgufHeader {
        kv_entries,
        tensor_entries,
        header_end: reader.pos,
    })
}

struct CountingWriter<W: Write> {
    inner: W,
    pos: u64,
}

impl<W: Write> CountingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, pos: 0 }
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.inner
            .write_all(bytes)
            .map_err(|e| format!("failed to write output GGUF: {e}"))?;
        self.pos = self
            .pos
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| "output GGUF offset overflow".to_string())?;
        Ok(())
    }

    fn write_zeroes(&mut self, mut count: u64) -> Result<(), String> {
        const ZEROES: [u8; 8192] = [0; 8192];
        while count > 0 {
            let take = count.min(ZEROES.len() as u64) as usize;
            self.write_all(&ZEROES[..take])?;
            count = count.saturating_sub(take as u64);
        }
        Ok(())
    }

    fn pad_to(&mut self, alignment: u64) -> Result<(), String> {
        let aligned = align_up(self.pos, alignment)?;
        self.write_zeroes(aligned.saturating_sub(self.pos))
    }

    fn flush(&mut self) -> Result<(), String> {
        self.inner
            .flush()
            .map_err(|e| format!("failed to flush output GGUF: {e}"))
    }
}

fn align_up(value: u64, alignment: u64) -> Result<u64, String> {
    if alignment == 0 {
        return Err("GGUF alignment must be non-zero".to_string());
    }
    let rem = value % alignment;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - rem)
            .ok_or_else(|| "GGUF alignment overflow".to_string())
    }
}

fn write_u32<W: Write>(out: &mut CountingWriter<W>, value: u32) -> Result<(), String> {
    out.write_all(&value.to_le_bytes())
}

fn write_u64<W: Write>(out: &mut CountingWriter<W>, value: u64) -> Result<(), String> {
    out.write_all(&value.to_le_bytes())
}

fn write_key<W: Write>(out: &mut CountingWriter<W>, key: &str) -> Result<(), String> {
    let len = u64::try_from(key.len()).map_err(|_| "GGUF key length overflow".to_string())?;
    write_u64(out, len)?;
    out.write_all(key.as_bytes())
}

fn write_kv_u64<W: Write>(
    out: &mut CountingWriter<W>,
    key: &str,
    value: u64,
) -> Result<(), String> {
    write_key(out, key)?;
    write_u32(out, GgufValType::Uint64 as u32)?;
    write_u64(out, value)
}

fn write_kv_f64<W: Write>(
    out: &mut CountingWriter<W>,
    key: &str,
    value: f64,
) -> Result<(), String> {
    write_key(out, key)?;
    write_u32(out, GgufValType::Float64 as u32)?;
    write_u64(out, value.to_bits())
}

fn write_kv_bool<W: Write>(
    out: &mut CountingWriter<W>,
    key: &str,
    value: bool,
) -> Result<(), String> {
    write_key(out, key)?;
    write_u32(out, GgufValType::Bool as u32)?;
    out.write_all(&[u8::from(value)])
}

fn write_kv_string<W: Write>(
    out: &mut CountingWriter<W>,
    key: &str,
    value: &str,
) -> Result<(), String> {
    write_key(out, key)?;
    write_u32(out, GgufValType::String as u32)?;
    let len = u64::try_from(value.len()).map_err(|_| "GGUF string length overflow".to_string())?;
    write_u64(out, len)?;
    out.write_all(value.as_bytes())
}

struct DerivedTensor {
    name: String,
    dims: Vec<u64>,
    values: Vec<f32>,
    offset: u64,
}

fn write_tensor_info<W: Write>(
    out: &mut CountingWriter<W>,
    tensor: &DerivedTensor,
) -> Result<(), String> {
    let len = u64::try_from(tensor.name.len())
        .map_err(|_| "GGUF tensor name length overflow".to_string())?;
    write_u64(out, len)?;
    out.write_all(tensor.name.as_bytes())?;
    let ndims = u32::try_from(tensor.dims.len())
        .map_err(|_| "GGUF tensor dimension count overflow".to_string())?;
    write_u32(out, ndims)?;
    for dim in &tensor.dims {
        write_u64(out, *dim)?;
    }
    write_u32(out, DType::F32 as u32)?;
    write_u64(out, tensor.offset)
}

fn write_f32_values<W: Write>(out: &mut CountingWriter<W>, values: &[f32]) -> Result<(), String> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn tensor_rows(meta: &TensorMeta) -> usize {
    if meta.dims.len() < 2 {
        return 1;
    }
    meta.dims[1..]
        .iter()
        .try_fold(1usize, |rows, dim| {
            rows.checked_mul(usize::try_from(*dim).ok()?)
        })
        .unwrap_or(0)
}

fn dim0(meta: &TensorMeta) -> Option<usize> {
    meta.dims
        .first()
        .and_then(|dim| usize::try_from(*dim).ok())
        .filter(|dim| *dim > 0)
}

fn infer_hidden_dim(gguf: &GgufFile) -> usize {
    for name in [
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.attn_norm.weight",
    ] {
        if let Some(meta) = gguf.tensor_meta(name) {
            if let Some(hidden) = dim0(meta) {
                return hidden.min(MAX_HIDDEN_DIM);
            }
        }
    }
    let config = gguf.extract_config();
    if config.n_embd > 0 {
        config.n_embd.min(MAX_HIDDEN_DIM)
    } else {
        1
    }
}

fn sample_embedding_energy(gguf: &GgufFile, hidden_dim: usize) -> Vec<f32> {
    let mut energy = vec![1.0; hidden_dim];
    let Some(meta) = gguf.tensor_meta("token_embd.weight") else {
        return energy;
    };
    if dim0(meta) != Some(hidden_dim) {
        return energy;
    }
    let rows = tensor_rows(meta);
    if rows == 0 {
        return energy;
    }
    let row_bytes = meta.dtype.row_bytes(hidden_dim);
    if row_bytes == 0 {
        return energy;
    }
    let Ok(data) = gguf.tensor_data(meta) else {
        return energy;
    };
    let sample_count = rows.min(64);
    let mut accum = vec![0.0; hidden_dim];
    let mut used_rows = 0usize;
    for sample in 0..sample_count {
        let row = sample.saturating_mul(rows) / sample_count;
        let Some(start) = row.checked_mul(row_bytes) else {
            continue;
        };
        let Some(end) = start.checked_add(row_bytes) else {
            continue;
        };
        if end > data.len() {
            continue;
        }
        let mut values = vec![0.0; hidden_dim];
        if dequantize_row(meta.dtype, &data[start..end], &mut values).is_err() {
            continue;
        }
        for ((dst, value), base) in accum.iter_mut().zip(values.iter()).zip(energy.iter()) {
            let finite = if value.is_finite() { *value } else { 0.0 };
            *dst += finite * finite + base * 1.0e-12;
        }
        used_rows = used_rows.saturating_add(1);
    }
    if used_rows == 0 {
        return energy;
    }
    for (dst, acc) in energy.iter_mut().zip(accum.iter()) {
        *dst = acc / used_rows as f32;
    }

    for norm_name in ["output_norm.weight", "blk.0.attn_norm.weight"] {
        let Some(norm_meta) = gguf.tensor_meta(norm_name) else {
            continue;
        };
        if dim0(norm_meta) != Some(hidden_dim) {
            continue;
        }
        let norm_bytes = norm_meta.dtype.row_bytes(hidden_dim);
        let Ok(norm_data) = gguf.tensor_data(norm_meta) else {
            continue;
        };
        if norm_bytes == 0 || norm_data.len() < norm_bytes {
            continue;
        }
        let mut norm = vec![0.0; hidden_dim];
        if dequantize_row(norm_meta.dtype, &norm_data[..norm_bytes], &mut norm).is_err() {
            continue;
        }
        for (dst, gain) in energy.iter_mut().zip(norm.iter()) {
            let gain = if gain.is_finite() { *gain } else { 1.0 };
            *dst *= gain * gain;
        }
        break;
    }

    let mean = energy.iter().sum::<f32>() / hidden_dim.max(1) as f32;
    if mean.is_finite() && mean > 0.0 {
        for value in &mut energy {
            *value = (*value / mean).sqrt().clamp(0.5, 2.0);
        }
    } else {
        energy.fill(1.0);
    }
    energy
}

fn positional_weights(chunk_size: usize, level: usize) -> Vec<f32> {
    let recency = 0.10 + 0.03 * level as f32;
    let mut weights = Vec::with_capacity(chunk_size);
    for position in 0..chunk_size {
        weights.push(1.0 + recency * position as f32);
    }
    let sum: f32 = weights.iter().sum();
    if sum.is_finite() && sum > 0.0 {
        for weight in &mut weights {
            *weight /= sum;
        }
    }
    weights
}

fn build_bottom_up(
    chunk_size: usize,
    hidden_dim: usize,
    level: usize,
    spectral: &[f32],
) -> Vec<f32> {
    if chunk_size == 0 || hidden_dim == 0 {
        return Vec::new();
    }
    let positions = positional_weights(chunk_size, level);
    let mut out = vec![0.0; chunk_size.saturating_mul(hidden_dim)];
    for (position, row) in positions.iter().zip(out.chunks_exact_mut(hidden_dim)) {
        for (dst, gain) in row.iter_mut().zip(spectral.iter()) {
            *dst = position * gain;
        }
    }
    out
}

fn build_context_converter(hidden_dim: usize, level: usize, spectral: &[f32]) -> Vec<f32> {
    if hidden_dim == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0; hidden_dim.saturating_mul(2)];
    let coarse_base = 0.64 - 0.04 * level as f32;
    let local_base = 0.58;
    for (index, dst) in out.iter_mut().enumerate() {
        let gain = spectral.get(index % hidden_dim).copied().unwrap_or(1.0);
        if index < hidden_dim {
            *dst = coarse_base * (0.9 + 0.1 * gain);
        } else {
            *dst = local_base * (1.1 - 0.1 * gain);
        }
    }
    out
}

fn build_top_down(
    chunk_size: usize,
    hidden_dim: usize,
    level: usize,
    spectral: &[f32],
) -> Vec<f32> {
    if chunk_size == 0 || hidden_dim == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0; chunk_size.saturating_mul(hidden_dim)];
    for position in 0..chunk_size {
        let centered = (position as f32 + 1.0) / chunk_size as f32 - 0.5;
        let level_scale = 1.0 / (level as f32 + 1.0);
        if let Some(row) = out.chunks_exact_mut(hidden_dim).nth(position) {
            for (dst, gain) in row.iter_mut().zip(spectral.iter()) {
                *dst = centered * 0.08 * level_scale * (0.75 + 0.25 * gain);
            }
        }
    }
    out
}

fn build_photon_weights(
    config: &PhotonConfig,
    hidden_dim: usize,
    spectral: &[f32],
) -> PhotonWeights {
    let mut bottom_up = Vec::new();
    let mut context_converter = Vec::new();
    let mut top_down = Vec::new();
    for level in 0..config.levels {
        bottom_up.push(build_bottom_up(
            config.chunk_size,
            hidden_dim,
            level,
            spectral,
        ));
        context_converter.push(build_context_converter(hidden_dim, level, spectral));
        top_down.push(build_top_down(
            config.chunk_size,
            hidden_dim,
            level,
            spectral,
        ));
    }
    PhotonWeights {
        bottom_up,
        context_converter,
        top_down,
    }
}

fn usize_to_u64(value: usize, what: &str) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{what} does not fit in u64"))
}

fn derive_photon_tensors(
    gguf: &GgufFile,
    config: &PhotonConfig,
    alignment: u64,
    payload_len: u64,
) -> Result<Vec<DerivedTensor>, String> {
    let hidden_dim = infer_hidden_dim(gguf);
    if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
        return Err(format!(
            "photon hidden_dim {hidden_dim} outside supported range 1..={MAX_HIDDEN_DIM}"
        ));
    }
    let spectral = sample_embedding_energy(gguf, hidden_dim);
    let weights = build_photon_weights(config, hidden_dim, &spectral);
    let hidden_u64 = usize_to_u64(hidden_dim, "hidden dimension")?;
    let chunk_u64 = usize_to_u64(config.chunk_size, "chunk size")?;
    let mut tensors = Vec::new();
    for level in 1..=config.levels {
        let index = level.saturating_sub(1);
        tensors.push(DerivedTensor {
            name: format!("photon.bottom_up.l{level}.weight"),
            dims: vec![hidden_u64, chunk_u64],
            values: weights
                .bottom_up
                .get(index)
                .cloned()
                .ok_or_else(|| "missing derived bottom-up weights".to_string())?,
            offset: 0,
        });
        tensors.push(DerivedTensor {
            name: format!("photon.context_converter.l{level}.weight"),
            dims: vec![hidden_u64, 2],
            values: weights
                .context_converter
                .get(index)
                .cloned()
                .ok_or_else(|| "missing derived context converter weights".to_string())?,
            offset: 0,
        });
        tensors.push(DerivedTensor {
            name: format!("photon.top_down.l{level}.weight"),
            dims: vec![hidden_u64, chunk_u64],
            values: weights
                .top_down
                .get(index)
                .cloned()
                .ok_or_else(|| "missing derived top-down weights".to_string())?,
            offset: 0,
        });
    }

    let mut next_offset = align_up(payload_len, alignment)?;
    for tensor in &mut tensors {
        tensor.offset = next_offset;
        let byte_len = usize_to_u64(tensor.values.len(), "photon tensor element count")?
            .checked_mul(4)
            .ok_or_else(|| "photon tensor byte length overflow".to_string())?;
        next_offset = next_offset
            .checked_add(byte_len)
            .ok_or_else(|| "photon tensor offset overflow".to_string())?;
        next_offset = align_up(next_offset, alignment)?;
    }
    Ok(tensors)
}

fn paths_may_be_same(input: &Path, output: &Path) -> bool {
    if input == output {
        return true;
    }
    match (input.canonicalize(), output.canonicalize()) {
        (Ok(input), Ok(output)) => input == output,
        _ => false,
    }
}

/// Converts a GGUF v2/v3 model into a GGUF v3 model with PHOTON metadata and
/// deterministic architectural tensors. Original metadata entries and tensor
/// payload bytes are copied without requantization or mutation.
pub fn convert_gguf_to_photon(
    input_path: &Path,
    output_path: &Path,
    opts: PhotonConvertOptions,
) -> Result<PhotonConvertReport, String> {
    let config = opts.config();
    config.validate()?;
    if paths_may_be_same(input_path, output_path) {
        return Err("input and output GGUF paths must differ".to_string());
    }
    let input_path_str = input_path
        .to_str()
        .ok_or_else(|| "input GGUF path is not valid UTF-8".to_string())?;
    let gguf = GgufFile::open(input_path_str).map_err(|e| e.to_string())?;
    let input_bytes = std::fs::metadata(input_path)
        .map_err(|e| format!("failed to stat input GGUF {}: {e}", input_path.display()))?
        .len();
    let raw = parse_raw_header(input_path)?;
    let alignment = gguf
        .get_kv("general.alignment")
        .map_or(DEFAULT_ALIGNMENT, |v| v.as_u64(DEFAULT_ALIGNMENT));
    if alignment == 0 {
        return Err("GGUF alignment must be non-zero".to_string());
    }
    let data_offset = align_up(raw.header_end, alignment)?;
    if data_offset > input_bytes {
        return Err("GGUF data section is out of bounds".to_string());
    }
    let payload_len = input_bytes
        .checked_sub(data_offset)
        .ok_or_else(|| "GGUF payload length underflow".to_string())?;
    let derived = derive_photon_tensors(&gguf, &config, alignment, payload_len)?;

    let preserved_kv: Vec<&RawKvEntry> = raw
        .kv_entries
        .iter()
        .filter(|entry| !entry.key.starts_with("photon."))
        .collect();
    let kv_count = usize_to_u64(preserved_kv.len().saturating_add(7), "metadata count")?;
    let tensor_count = usize_to_u64(
        raw.tensor_entries.len().saturating_add(derived.len()),
        "tensor count",
    )?;

    let output_file = File::create(output_path).map_err(|e| {
        format!(
            "failed to create output GGUF {}: {e}",
            output_path.display()
        )
    })?;
    let mut out = CountingWriter::new(output_file);
    out.write_all(GGUF_MAGIC)?;
    write_u32(&mut out, GGUF_VERSION)?;
    write_u64(&mut out, tensor_count)?;
    write_u64(&mut out, kv_count)?;
    for entry in &preserved_kv {
        out.write_all(&entry.raw)?;
    }
    write_kv_bool(&mut out, "photon.enabled", true)?;
    write_kv_u64(&mut out, "photon.chunk_size", config.chunk_size as u64)?;
    write_kv_u64(&mut out, "photon.levels", config.levels as u64)?;
    write_kv_u64(&mut out, "photon.local_window", config.local_window as u64)?;
    write_kv_bool(&mut out, "photon.recgen", config.recgen_enabled)?;
    write_kv_f64(
        &mut out,
        "photon.compression_ratio",
        f64::from(config.theoretical_compression_ratio()),
    )?;
    write_kv_string(&mut out, "photon.paper", "arXiv:2512.20687")?;
    for tensor_entry in &raw.tensor_entries {
        out.write_all(tensor_entry)?;
    }
    for tensor in &derived {
        write_tensor_info(&mut out, tensor)?;
    }
    out.pad_to(alignment)?;

    let mut input_payload = File::open(input_path)
        .map_err(|e| format!("failed to reopen input GGUF {}: {e}", input_path.display()))?;
    input_payload
        .seek(SeekFrom::Start(data_offset))
        .map_err(|e| format!("failed to seek input GGUF tensor payload: {e}"))?;
    let mut remaining = payload_len;
    let mut buf = vec![0u8; 1024 * 1024];
    while remaining > 0 {
        let take = remaining.min(buf.len() as u64) as usize;
        input_payload
            .read_exact(&mut buf[..take])
            .map_err(|e| format!("failed to copy input GGUF tensor payload: {e}"))?;
        out.write_all(&buf[..take])?;
        remaining = remaining.saturating_sub(take as u64);
    }

    let mut data_written = payload_len;
    for tensor in &derived {
        let aligned = align_up(data_written, alignment)?;
        if aligned != tensor.offset {
            return Err("internal photon tensor offset mismatch".to_string());
        }
        out.write_zeroes(aligned.saturating_sub(data_written))?;
        data_written = aligned;
        write_f32_values(&mut out, &tensor.values)?;
        let byte_len = usize_to_u64(tensor.values.len(), "photon tensor element count")?
            .checked_mul(4)
            .ok_or_else(|| "photon tensor byte length overflow".to_string())?;
        data_written = data_written
            .checked_add(byte_len)
            .ok_or_else(|| "photon tensor data length overflow".to_string())?;
    }
    out.flush()?;

    let output_bytes = out.pos;
    let verify_path = output_path
        .to_str()
        .ok_or_else(|| "output GGUF path is not valid UTF-8".to_string())?;
    let verified = GgufFile::open(verify_path)
        .map_err(|e| format!("generated PHOTON GGUF failed to parse: {e}"))?;
    if verified.tensor_meta("photon.bottom_up.l1.weight").is_none() {
        return Err("generated PHOTON GGUF is missing bottom-up tensors".to_string());
    }

    Ok(PhotonConvertReport {
        input_tensors: gguf.tensors().len(),
        output_tensors: verified.tensors().len(),
        input_bytes,
        output_bytes,
        chunk_size: config.chunk_size,
        levels: config.levels,
        theoretical_kv_reduction: config.theoretical_compression_ratio(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "siliex-photon-{}-{nanos}-{name}",
            std::process::id()
        ))
    }

    fn append_u32(buf: &mut Vec<u8>, value: u32) {
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn append_u64(buf: &mut Vec<u8>, value: u64) {
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn append_key(buf: &mut Vec<u8>, key: &str) {
        append_u64(buf, key.len() as u64);
        buf.extend_from_slice(key.as_bytes());
    }

    fn append_kv_u64(buf: &mut Vec<u8>, key: &str, value: u64) {
        append_key(buf, key);
        append_u32(buf, GgufValType::Uint64 as u32);
        append_u64(buf, value);
    }

    fn append_kv_string(buf: &mut Vec<u8>, key: &str, value: &str) {
        append_key(buf, key);
        append_u32(buf, GgufValType::String as u32);
        append_u64(buf, value.len() as u64);
        buf.extend_from_slice(value.as_bytes());
    }

    fn append_kv_bool_array(buf: &mut Vec<u8>, key: &str, values: &[bool]) {
        append_key(buf, key);
        append_u32(buf, GgufValType::Array as u32);
        append_u32(buf, GgufValType::Bool as u32);
        append_u64(buf, values.len() as u64);
        for value in values {
            buf.push(u8::from(*value));
        }
    }

    fn append_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], offset: u64) {
        append_u64(buf, name.len() as u64);
        buf.extend_from_slice(name.as_bytes());
        append_u32(buf, dims.len() as u32);
        for dim in dims {
            append_u64(buf, *dim);
        }
        append_u32(buf, DType::F32 as u32);
        append_u64(buf, offset);
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn write_synthetic_gguf(path: &Path) -> (Vec<f32>, Vec<f32>) {
        let hidden = 8usize;
        let vocab = 4usize;
        let embedding: Vec<f32> = (0..hidden * vocab)
            .map(|i| (i as f32 + 1.0) / 32.0)
            .collect();
        let norm = vec![1.0; hidden];
        let emb_bytes = f32_bytes(&embedding);
        let norm_bytes = f32_bytes(&norm);
        let emb_len = emb_bytes.len() as u64;
        let norm_offset = align_up(emb_len, 32).unwrap();
        let offsets = [0u64, norm_offset];

        let build = |offsets: [u64; 2]| {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(GGUF_MAGIC);
            append_u32(&mut bytes, 3);
            append_u64(&mut bytes, 2);
            append_u64(&mut bytes, 4);
            append_kv_string(&mut bytes, "general.architecture", "llama");
            append_kv_string(&mut bytes, "general.name", "photon-fixture");
            append_kv_u64(&mut bytes, "llama.embedding_length", hidden as u64);
            append_kv_bool_array(&mut bytes, "test.bool_array", &[true, false, true]);
            append_tensor_info(
                &mut bytes,
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                offsets[0],
            );
            append_tensor_info(
                &mut bytes,
                "output_norm.weight",
                &[hidden as u64],
                offsets[1],
            );
            bytes
        };
        let header_len = build([0, 0]).len() as u64;
        let data_start = align_up(header_len, 32).unwrap();
        let mut bytes = build(offsets);
        bytes.resize(data_start as usize, 0);
        bytes.extend_from_slice(&emb_bytes);
        while !(bytes.len() as u64).is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&norm_bytes);
        std::fs::write(path, bytes).unwrap();
        (embedding, norm)
    }

    #[test]
    fn bottom_up_compression_is_normalized_chunk_average() {
        let config = PhotonConfig {
            chunk_size: 4,
            levels: 1,
            local_window: 16,
            recgen_enabled: true,
        };
        let state = PhotonHierarchicalState::new(config, 3).unwrap();
        let chunk = vec![1.0; 4 * 3];
        let latent = state.compress_chunk(0, &chunk).unwrap();
        assert_eq!(latent.len(), 3);
        for value in latent {
            assert!((value - 1.0).abs() < 1.0e-5);
        }
    }

    #[test]
    fn hierarchical_streams_and_bounded_window_update() {
        let config = PhotonConfig {
            chunk_size: 4,
            levels: 2,
            local_window: 5,
            recgen_enabled: true,
        };
        let mut state = PhotonHierarchicalState::new(config, 4).unwrap();
        for token in 0..16 {
            let hidden = vec![token as f32 / 16.0; 4];
            let reconstructed = state.ingest_hidden(&hidden).unwrap();
            assert_eq!(reconstructed.len(), 4);
        }
        assert_eq!(state.level_latents(0).map(|s| s.len()), Some(4));
        assert_eq!(state.level_latents(1).map(|s| s.len()), Some(1));
        assert_eq!(state.local_window_len(), 5);
        assert_eq!(state.stats().tokens_processed, 16);
    }

    #[test]
    fn recgen_updates_only_coarsest_stream_and_ring() {
        let config = PhotonConfig {
            chunk_size: 4,
            levels: 2,
            local_window: 8,
            recgen_enabled: true,
        };
        let mut state = PhotonHierarchicalState::new(config, 4).unwrap();
        for _ in 0..16 {
            state.ingest_hidden(&[0.25, 0.5, 0.75, 1.0]).unwrap();
        }
        let level0_before = state.level_latents(0).map(|s| s.len()).unwrap_or(0);
        let coarse_before = state.coarsest_latents().len();
        for _ in 0..4 {
            let out = state.step_recgen(&[1.0, 0.5, 0.25, 0.125]).unwrap();
            assert_eq!(out.len(), 4);
        }
        assert_eq!(state.coarsest_latents().len(), coarse_before);
        for _ in 0..12 {
            state.step_recgen(&[1.0, 0.5, 0.25, 0.125]).unwrap();
        }
        assert_eq!(state.level_latents(0).map(|s| s.len()), Some(level0_before));
        assert_eq!(state.coarsest_latents().len(), coarse_before + 1);
        assert_eq!(state.stats().recgen_steps, 16);
    }

    #[test]
    fn kv_compression_ratio_exceeds_three_point_five_for_chunk_four() {
        let config = PhotonConfig {
            chunk_size: 4,
            levels: 1,
            local_window: 16,
            recgen_enabled: true,
        };
        let mut state = PhotonHierarchicalState::new(config, 4).unwrap();
        for token in 0..512 {
            let x = token as f32 / 512.0;
            state.ingest_hidden(&[x, x * 0.5, x * 0.25, 1.0]).unwrap();
        }
        let stats = state.stats();
        assert_eq!(stats.dense_kv_equivalent, 512);
        assert!(
            stats.kv_compression_ratio >= 3.5,
            "ratio was {}",
            stats.kv_compression_ratio
        );
    }

    #[test]
    fn invalid_inputs_return_errors_instead_of_panicking() {
        let config = PhotonConfig {
            chunk_size: 4,
            levels: 1,
            local_window: 16,
            recgen_enabled: false,
        };
        assert!(PhotonHierarchicalState::new(config, 0).is_err());
        let mut state = PhotonHierarchicalState::new(config, 4).unwrap();
        assert!(state.compress_chunk(0, &[1.0, 2.0]).is_err());
        assert!(state.ingest_hidden(&[1.0, 2.0]).is_err());
        assert!(state.step_recgen(&[1.0, 2.0, 3.0, 4.0]).is_err());
    }

    #[test]
    fn converter_roundtrip_preserves_tensors_and_injects_photon() {
        let input = temp_path("input.gguf");
        let output = temp_path("output.gguf");
        write_synthetic_gguf(&input);
        let report = convert_gguf_to_photon(
            &input,
            &output,
            PhotonConvertOptions {
                chunk_size: 4,
                levels: 2,
                local_window: 16,
                recgen: true,
            },
        )
        .unwrap();
        assert_eq!(report.input_tensors, 2);
        assert_eq!(report.output_tensors, 8);
        assert!(report.theoretical_kv_reduction >= 16.0);

        let input_gguf = GgufFile::open(input.to_str().unwrap()).unwrap();
        let output_gguf = GgufFile::open(output.to_str().unwrap()).unwrap();
        assert_eq!(output_gguf.version(), 3);
        assert_eq!(
            output_gguf.get_kv("general.name").map(|v| v.as_str("")),
            Some("photon-fixture".to_string())
        );
        assert!(matches!(
            output_gguf.get_kv("test.bool_array"),
            Some(crate::gguf::GgufValue::OpaqueArray(3))
        ));
        let config = extract_photon_config(&output_gguf).unwrap();
        assert_eq!(config.chunk_size, 4);
        assert_eq!(config.levels, 2);
        assert_eq!(config.local_window, 16);
        assert!(config.recgen_enabled);
        let weights = extract_photon_weights(&output_gguf, &config, 8).unwrap();
        assert_eq!(weights.bottom_up.len(), 2);
        assert_eq!(weights.context_converter.len(), 2);
        assert_eq!(weights.top_down.len(), 2);
        let mut state = PhotonHierarchicalState::with_weights(config, 8, weights).unwrap();
        assert_eq!(state.ingest_hidden(&[0.5; 8]).unwrap().len(), 8);
        assert_eq!(
            output_gguf.get_kv("photon.paper").map(|v| v.as_str("")),
            Some("arXiv:2512.20687".to_string())
        );
        for level in 1..=2 {
            for prefix in ["bottom_up", "context_converter", "top_down"] {
                let name = format!("photon.{prefix}.l{level}.weight");
                let meta = output_gguf.tensor_meta(&name).unwrap();
                assert_eq!(meta.dtype, DType::F32);
                assert_eq!(meta.dims[0], 8);
            }
        }
        for name in ["token_embd.weight", "output_norm.weight"] {
            let before_meta = input_gguf.tensor_meta(name).unwrap();
            let after_meta = output_gguf.tensor_meta(name).unwrap();
            assert_eq!(before_meta.dims, after_meta.dims);
            assert_eq!(before_meta.dtype, after_meta.dtype);
            assert_eq!(
                input_gguf.tensor_data(before_meta).unwrap(),
                output_gguf.tensor_data(after_meta).unwrap()
            );
        }
        std::fs::remove_file(input).unwrap();
        std::fs::remove_file(output).unwrap();
    }
}
