use crate::grammar::JsonGrammar;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use crate::transformer::Transformer;
use crate::types::{KvDtype, Result, SampleParams, SiliexError};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

const DEFAULT_PREFILL_CHUNK_SIZE: usize = 128;
const PREFIX_CACHE_CAPACITY: usize = 4;

#[derive(Debug)]
pub enum SchedulerEvent {
    Token {
        token: u32,
        text: Vec<u8>,
    },
    Finished {
        reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        tail: Vec<u8>,
    },
    Error(String),
}

impl SchedulerEvent {
    pub fn token(&self) -> Option<u32> {
        match self {
            Self::Token { token, .. } => Some(*token),
            _ => None,
        }
    }
    pub fn is_finished(&self) -> bool {
        matches!(self, Self::Finished { .. })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheMetrics {
    pub hits: usize,
    pub saved_tokens: usize,
    pub entries: usize,
}

pub struct SchedulerRequest {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    sample_params: SampleParams,
    json_mode: bool,
    stop: Vec<String>,
    sender: Sender<SchedulerEvent>,
    cancel: Arc<AtomicBool>,
}

impl SchedulerRequest {
    pub fn greedy(
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        sender: Sender<SchedulerEvent>,
    ) -> Self {
        Self::with_params(
            prompt_tokens,
            max_tokens,
            SampleParams {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..SampleParams::default()
            },
            false,
            Vec::new(),
            sender,
        )
    }

    pub fn new(
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        temperature: f32,
        json_mode: bool,
        stop: Vec<String>,
        sender: Sender<SchedulerEvent>,
    ) -> Self {
        Self::with_params(
            prompt_tokens,
            max_tokens,
            SampleParams {
                temperature,
                ..SampleParams::default()
            },
            json_mode,
            stop,
            sender,
        )
    }

    pub fn with_params(
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        sample_params: SampleParams,
        json_mode: bool,
        stop: Vec<String>,
        sender: Sender<SchedulerEvent>,
    ) -> Self {
        Self {
            prompt_tokens,
            max_tokens,
            sample_params,
            json_mode,
            stop,
            sender,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancellation_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

struct Pending {
    bytes: Vec<u8>,
    stops: Vec<String>,
}

impl Pending {
    fn new(stops: Vec<String>) -> Self {
        Self {
            bytes: Vec::new(),
            stops,
        }
    }

    fn push(&mut self, piece: &[u8]) -> (Vec<u8>, bool) {
        let old_len = self.bytes.len();
        self.bytes.extend_from_slice(piece);
        let mut stop_at = None;
        for stop in &self.stops {
            let needle = stop.as_bytes();
            // Bytes already retained here were checked on earlier pushes. A
            // new match therefore has to end in the newly appended suffix, so
            // only the overlap window needs scanning.
            let overlap = needle.len().saturating_sub(1);
            let start = old_len.saturating_sub(overlap);
            if let Some(pos) = find_subslice(&self.bytes[start..], needle) {
                let pos = start + pos;
                stop_at = Some(stop_at.map_or(pos, |old: usize| old.min(pos)));
            }
        }
        if let Some(pos) = stop_at {
            let out = self.bytes[..pos].to_vec();
            self.bytes.clear();
            return (out, true);
        }

        let mut keep = 0usize;
        for stop in &self.stops {
            let sb = stop.as_bytes();
            for n in 1..=sb.len().min(self.bytes.len()) {
                if self.bytes.ends_with(&sb[..n]) {
                    keep = keep.max(n);
                }
            }
        }
        let mut emit_len = self.bytes.len() - keep;
        if let Some(chunk) = self.bytes[..emit_len].utf8_chunks().last() {
            let invalid = chunk.invalid();
            if std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none()) {
                emit_len -= invalid.len();
            }
        }
        (self.bytes.drain(..emit_len).collect(), false)
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[derive(Debug)]
enum SlotPhase {
    Prefilling { next_offset: usize },
    Decoding,
}

struct SlotState {
    kv: crate::kv_cache::KvCache,
    sender: Sender<SchedulerEvent>,
    prompt_tokens: Vec<u32>,
    prompt_len: usize,
    max_tokens: usize,
    json_mode: bool,
    sampler: Sampler,
    grammar: JsonGrammar,
    pending: Pending,
    history: Vec<u32>,
    fed_tokens: Vec<u32>,
    logits: Vec<f32>,
    pos: usize,
    generated: usize,
    input_token: Option<u32>,
    phase: SlotPhase,
    cancel: Arc<AtomicBool>,
    cache_evicted: bool,
}

struct PrefixCacheEntry {
    tokens: Vec<u32>,
    kv: crate::kv_cache::KvCache,
}

/// Multi-slot continuous batching engine. New work is admitted on each tick,
/// one bounded prefill chunk is advanced, and all ready slots decode together
/// through `forward_batch_decode`.
pub struct ContinuousBatchScheduler<'a> {
    max_batch: usize,
    kv_dtype: KvDtype,
    max_ctx: usize,
    tokenizer: &'a Tokenizer,
    queue: VecDeque<SchedulerRequest>,
    active: Vec<SlotState>,
    prefix_cache: VecDeque<PrefixCacheEntry>,
    prefix_hits: usize,
    prefix_saved_tokens: usize,
    prefill_chunk_size: usize,
}

impl<'a> ContinuousBatchScheduler<'a> {
    pub fn new(
        max_batch: usize,
        kv_dtype: KvDtype,
        max_ctx: usize,
        tokenizer: &'a Tokenizer,
    ) -> Self {
        Self {
            max_batch: max_batch.clamp(1, 16),
            kv_dtype,
            max_ctx,
            tokenizer,
            queue: VecDeque::new(),
            active: Vec::new(),
            prefix_cache: VecDeque::new(),
            prefix_hits: 0,
            prefix_saved_tokens: 0,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
        }
    }

    pub fn set_prefill_chunk_size(&mut self, tokens: usize) {
        self.prefill_chunk_size = tokens.max(1);
    }

    pub fn submit(&mut self, request: SchedulerRequest) {
        self.queue.push_back(request);
    }

    pub fn active_slots(&self) -> usize {
        self.active.len()
    }

    pub fn queued_requests(&self) -> usize {
        self.queue.len()
    }

    pub fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.active.is_empty()
    }

    pub fn prefix_cache_metrics(&self) -> PrefixCacheMetrics {
        PrefixCacheMetrics {
            hits: self.prefix_hits,
            saved_tokens: self.prefix_saved_tokens,
            entries: self.prefix_cache.len(),
        }
    }

    pub fn run_until_idle(&mut self, model: &mut Transformer) -> Result<()> {
        while !self.is_idle() {
            self.tick(model)?;
        }
        Ok(())
    }

    fn finish(&mut self, slot: SlotState, reason: &str, cacheable: bool) {
        let SlotState {
            kv,
            sender,
            prompt_len,
            generated,
            pending,
            fed_tokens,
            cache_evicted,
            ..
        } = slot;
        let _ = sender.send(SchedulerEvent::Finished {
            reason: reason.into(),
            prompt_tokens: prompt_len,
            completion_tokens: generated,
            tail: pending.finish(),
        });
        if cacheable {
            self.store_prefix_cache(fed_tokens, kv, cache_evicted);
        }
    }

    fn fail(slot: SlotState, message: impl Into<String>) {
        let _ = slot.sender.send(SchedulerEvent::Error(message.into()));
    }

    fn finish_sample(&mut self, index: usize, result: Result<Option<&'static str>>) {
        match result {
            Ok(None) => {}
            Ok(Some(reason)) => {
                let slot = self.active.remove(index);
                self.finish(slot, reason, true);
            }
            Err(error) => Self::fail(self.active.remove(index), error.to_string()),
        }
    }

    fn sample_slot(tokenizer: &Tokenizer, slot: &mut SlotState) -> Result<Option<&'static str>> {
        if slot.cancel.load(Ordering::Relaxed) {
            return Ok(Some("cancelled"));
        }
        if slot.generated >= slot.max_tokens {
            return Ok(Some("length"));
        }
        let mut logits = slot.logits.clone();
        if slot.json_mode {
            slot.grammar.mask_tokenizer_logits(&mut logits, tokenizer)?;
        }
        let token = slot.sampler.sample(&mut logits, &slot.history);
        if tokenizer.is_eos(token) {
            return Ok(Some("stop"));
        }
        let piece = tokenizer.decode_token_bytes(token);
        slot.history.push(token);
        slot.generated += 1;
        if slot.json_mode {
            slot.grammar.accept_piece(&piece);
        }
        let (text, matched_stop) = slot.pending.push(&piece);
        let _ = slot.sender.send(SchedulerEvent::Token { token, text });
        if matched_stop || (slot.json_mode && slot.grammar.is_done()) {
            Ok(Some("stop"))
        } else if slot.generated >= slot.max_tokens {
            Ok(Some("length"))
        } else {
            slot.input_token = Some(token);
            Ok(None)
        }
    }

    fn expected_cache_bytes(kv: &crate::kv_cache::KvCache) -> usize {
        let slots = kv.n_layer() * kv.n_head_kv() * kv.max_seq();
        let elems = slots * kv.head_dim();
        match kv.dtype() {
            KvDtype::F32 => elems * 2 * 4,
            KvDtype::F16 => elems * 2 * 2,
            KvDtype::Q8_0 => elems * 2 + slots * 2 * 4,
        }
    }

    fn reusable_cache(kv: &crate::kv_cache::KvCache) -> bool {
        // CUDA batch slots are leased device resources and are intentionally
        // dropped rather than pooled. Compact/PHOTON caches have token-major
        // compressed rows whose truncation semantics are not prefix-safe.
        kv.cuda_slot.is_none()
            && kv.photon.is_none()
            && !kv.is_empty()
            && kv.memory_bytes() == Self::expected_cache_bytes(kv)
    }

    fn store_prefix_cache(
        &mut self,
        mut tokens: Vec<u32>,
        mut kv: crate::kv_cache::KvCache,
        cache_evicted: bool,
    ) {
        if cache_evicted || !Self::reusable_cache(&kv) {
            return;
        }
        let len = tokens.len().min(kv.len());
        tokens.truncate(len);
        kv.truncate(len);
        if len < 2 {
            return;
        }
        if let Some(existing) = self
            .prefix_cache
            .iter()
            .position(|entry| entry.tokens == tokens)
        {
            self.prefix_cache.remove(existing);
        }
        while self.prefix_cache.len() >= PREFIX_CACHE_CAPACITY {
            self.prefix_cache.pop_front();
        }
        self.prefix_cache.push_back(PrefixCacheEntry { tokens, kv });
    }

    fn take_prefix_cache(&mut self, prompt: &[u32]) -> Option<(crate::kv_cache::KvCache, usize)> {
        if prompt.len() < 2 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (index, entry) in self.prefix_cache.iter().enumerate() {
            let limit = entry.tokens.len().min(prompt.len());
            let mut matched = 0usize;
            while matched < limit && entry.tokens[matched] == prompt[matched] {
                matched += 1;
            }
            let reuse = matched.min(prompt.len().saturating_sub(1));
            if reuse > 0 && best.is_none_or(|(_, best_reuse)| reuse > best_reuse) {
                best = Some((index, reuse));
            }
        }
        let (index, reuse) = best?;
        let mut entry = self.prefix_cache.remove(index)?;
        entry.kv.truncate(reuse);
        entry.tokens.truncate(reuse);
        self.prefix_hits += 1;
        self.prefix_saved_tokens += reuse;
        Some((entry.kv, reuse))
    }

    fn admit(&mut self, model: &mut Transformer, request: SchedulerRequest) {
        if request.cancel.load(Ordering::Relaxed) {
            let _ = request.sender.send(SchedulerEvent::Finished {
                reason: "cancelled".into(),
                prompt_tokens: request.prompt_tokens.len(),
                completion_tokens: 0,
                tail: Vec::new(),
            });
            return;
        }
        let prompt_len = request.prompt_tokens.len();
        if prompt_len == 0 {
            let _ = request
                .sender
                .send(SchedulerEvent::Error("prompt has no tokens".into()));
            return;
        }

        let (kv, reused) = match self.take_prefix_cache(&request.prompt_tokens) {
            Some((kv, reused)) => (kv, reused),
            None => (model.new_batch_kv_cache(self.max_ctx, self.kv_dtype), 0),
        };
        let history = request.prompt_tokens.clone();
        let fed_tokens = request.prompt_tokens[..reused].to_vec();
        self.active.push(SlotState {
            kv,
            sender: request.sender,
            prompt_tokens: request.prompt_tokens,
            prompt_len,
            max_tokens: request.max_tokens,
            json_mode: request.json_mode,
            sampler: Sampler::new(request.sample_params),
            grammar: JsonGrammar::new(),
            pending: Pending::new(request.stop),
            history,
            fed_tokens,
            logits: Vec::new(),
            pos: prompt_len,
            generated: 0,
            input_token: None,
            phase: SlotPhase::Prefilling {
                next_offset: reused,
            },
            cancel: request.cancel,
            cache_evicted: false,
        });
    }

    fn remove_cancelled(&mut self) {
        let mut index = 0usize;
        while index < self.active.len() {
            if self.active[index].cancel.load(Ordering::Relaxed) {
                let slot = self.active.remove(index);
                self.finish(slot, "cancelled", true);
            } else {
                index += 1;
            }
        }
    }

    fn advance_prefill(&mut self, model: &mut Transformer) {
        let Some(index) = self
            .active
            .iter()
            .position(|slot| matches!(slot.phase, SlotPhase::Prefilling { .. }))
        else {
            return;
        };
        let slot = &mut self.active[index];
        let SlotPhase::Prefilling { next_offset } = slot.phase else {
            return;
        };
        let end = next_offset
            .saturating_add(self.prefill_chunk_size)
            .min(slot.prompt_len);
        let chunk = &slot.prompt_tokens[next_offset..end];
        let logits = match model.prefill_chunk(chunk, next_offset, &mut slot.kv) {
            Ok(logits) => logits,
            Err(error) => return self.finish_sample(index, Err(error)),
        };
        slot.fed_tokens.extend_from_slice(chunk);
        slot.cache_evicted |= end > slot.kv.max_seq();
        if end == slot.prompt_len {
            slot.logits = logits.to_vec();
            slot.phase = SlotPhase::Decoding;
            let result = Self::sample_slot(self.tokenizer, slot);
            self.finish_sample(index, result);
        } else {
            slot.phase = SlotPhase::Prefilling { next_offset: end };
        }
    }

    pub fn tick(&mut self, model: &mut Transformer) -> Result<()> {
        self.tick_reporting(model, |_, _| {})
    }

    pub(crate) fn tick_reporting(
        &mut self,
        model: &mut Transformer,
        report: impl Fn(usize, usize),
    ) -> Result<()> {
        while self.active.len() < self.max_batch {
            let Some(request) = self.queue.pop_front() else {
                break;
            };
            report(self.active.len() + 1, self.queue.len());
            self.admit(model, request);
        }
        report(self.active.len(), self.queue.len());
        self.remove_cancelled();
        self.advance_prefill(model);
        self.remove_cancelled();
        if self.active.is_empty() {
            return Ok(());
        }

        // Prefilling slots are always a suffix of the active vector: requests
        // are admitted in order and the oldest prefill is advanced first.
        let decode_count = self
            .active
            .iter()
            .position(|slot| matches!(slot.phase, SlotPhase::Prefilling { .. }))
            .unwrap_or(self.active.len());
        if decode_count == 0 {
            return Ok(());
        }

        for index in (0..decode_count).rev() {
            if self.active[index].input_token.is_none() {
                let slot = self.active.remove(index);
                Self::fail(slot, "continuous batch slot missing input token");
            }
        }
        let decode_count = self
            .active
            .iter()
            .position(|slot| matches!(slot.phase, SlotPhase::Prefilling { .. }))
            .unwrap_or(self.active.len())
            .min(decode_count);
        if decode_count == 0 {
            return Ok(());
        }

        let mut tokens = Vec::with_capacity(decode_count);
        let mut positions = Vec::with_capacity(decode_count);
        let mut kv_refs = Vec::with_capacity(decode_count);
        for slot in &mut self.active[..decode_count] {
            let token = slot
                .input_token
                .take()
                .ok_or_else(|| SiliexError("continuous batch slot missing input token".into()))?;
            if slot.pos >= slot.kv.max_seq() {
                slot.cache_evicted = true;
            }
            tokens.push(token);
            positions.push(slot.pos);
        }
        for slot in &mut self.active[..decode_count] {
            kv_refs.push(&mut slot.kv);
        }
        let vocab = model.config().vocab_size;

        match model.forward_batch_decode(&tokens, &positions, &mut kv_refs) {
            Ok(flat) => {
                let flat = flat.to_vec();
                let mut results = Vec::with_capacity(decode_count);
                for (i, slot) in self.active[..decode_count].iter_mut().enumerate() {
                    slot.pos += 1;
                    slot.fed_tokens.push(tokens[i]);
                    slot.logits = flat[i * vocab..(i + 1) * vocab].to_vec();
                    results.push(Self::sample_slot(self.tokenizer, slot));
                }
                for (i, result) in results.into_iter().enumerate().rev() {
                    self.finish_sample(i, result);
                }
                Ok(())
            }
            Err(batch_error) => {
                // A single malformed or context-overflowing slot should not
                // poison independent sequences. Retry individually and keep
                // every slot that can still make progress.
                let mut results = Vec::with_capacity(decode_count);
                let mut successful_forward = false;
                for i in 0..decode_count {
                    let slot = &mut self.active[i];
                    let result = match model.forward(tokens[i], positions[i], &mut slot.kv) {
                        Ok(logits) => {
                            successful_forward = true;
                            slot.logits = logits.to_vec();
                            slot.pos += 1;
                            slot.fed_tokens.push(tokens[i]);
                            Self::sample_slot(self.tokenizer, slot)
                        }
                        Err(error) => Err(error),
                    };
                    results.push(result);
                }
                for (i, result) in results.into_iter().enumerate().rev() {
                    self.finish_sample(i, result);
                }
                if successful_forward {
                    Ok(())
                } else {
                    Err(batch_error)
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::BackendKind;
    use crate::gguf::GgufFile;
    use crate::transformer::TransformerOptions;
    use crate::types::DType;
    use std::io::Write;
    use std::sync::mpsc;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * (self.next() as f32 / u32::MAX as f32)
        }
    }
    fn w32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn w64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn wf(b: &mut Vec<u8>, v: f32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn ws(b: &mut Vec<u8>, s: &str) {
        w64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    fn write_synthetic_gguf(path: &str) {
        const VOCAB: u64 = 64;
        const EMBD: u64 = 64;
        const FF: u64 = 128;
        const LAYERS: u64 = 4;
        const HEADS: u64 = 4;
        const KV_HEADS: u64 = 2;
        let hd = EMBD / HEADS;
        let mut rng = Lcg(99);
        let mut tensors = Vec::new();
        let mut tensor = |name: String, dims: Vec<u64>, fill: Option<f32>| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let norm = name.ends_with("_norm.weight");
            let data = (0..n)
                .flat_map(|_| {
                    fill.unwrap_or_else(|| {
                        if norm {
                            rng.f32(0.8, 1.2)
                        } else {
                            rng.f32(-0.08, 0.08)
                        }
                    })
                    .to_le_bytes()
                })
                .collect::<Vec<u8>>();
            tensors.push((name, dims, data));
        };
        tensor("token_embd.weight".into(), vec![EMBD, VOCAB], None);
        tensor("output_norm.weight".into(), vec![EMBD], Some(1.0));
        tensor("output.weight".into(), vec![EMBD, VOCAB], None);
        for layer in 0..LAYERS {
            let p = format!("blk.{layer}.");
            tensor(p.clone() + "attn_norm.weight", vec![EMBD], Some(1.0));
            tensor(p.clone() + "attn_q.weight", vec![EMBD, HEADS * hd], None);
            tensor(p.clone() + "attn_k.weight", vec![EMBD, KV_HEADS * hd], None);
            tensor(p.clone() + "attn_v.weight", vec![EMBD, KV_HEADS * hd], None);
            tensor(
                p.clone() + "attn_output.weight",
                vec![HEADS * hd, EMBD],
                None,
            );
            tensor(p.clone() + "ffn_norm.weight", vec![EMBD], Some(1.0));
            tensor(p.clone() + "ffn_gate.weight", vec![EMBD, FF], None);
            tensor(p.clone() + "ffn_up.weight", vec![EMBD, FF], None);
            tensor(p.clone() + "ffn_down.weight", vec![FF, EMBD], None);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        w32(&mut out, 3);
        w64(&mut out, tensors.len() as u64);
        w64(&mut out, 10);
        let kvs = |out: &mut Vec<u8>, k: &str, v: &str| {
            ws(out, k);
            w32(out, 8);
            ws(out, v);
        };
        let kvu = |out: &mut Vec<u8>, k: &str, v: u32| {
            ws(out, k);
            w32(out, 4);
            w32(out, v);
        };
        let kvf = |out: &mut Vec<u8>, k: &str, v: f32| {
            ws(out, k);
            w32(out, 6);
            wf(out, v);
        };
        kvs(&mut out, "general.architecture", "llama");
        kvs(&mut out, "general.name", "scheduler-synth");
        kvu(&mut out, "llama.context_length", 64);
        kvu(&mut out, "llama.embedding_length", EMBD as u32);
        kvu(&mut out, "llama.block_count", LAYERS as u32);
        kvu(&mut out, "llama.attention.head_count", HEADS as u32);
        kvu(&mut out, "llama.attention.head_count_kv", KV_HEADS as u32);
        kvu(&mut out, "llama.feed_forward_length", FF as u32);
        kvf(&mut out, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        ws(&mut out, "tokenizer.ggml.tokens");
        w32(&mut out, 9);
        w32(&mut out, 8);
        w64(&mut out, VOCAB);
        for i in 0..VOCAB {
            ws(&mut out, &format!("t{i}"));
        }
        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            ws(&mut out, name);
            w32(&mut out, dims.len() as u32);
            for &d in dims {
                w64(&mut out, d);
            }
            w32(&mut out, DType::F32 as u32);
            w64(&mut out, offset);
            offset += data.len() as u64;
            offset += (32 - offset % 32) % 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, data) in &tensors {
            out.extend_from_slice(data);
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        std::fs::File::create(path)
            .unwrap()
            .write_all(&out)
            .unwrap();
    }

    pub(crate) fn fixture(name: &str) -> (GgufFile, Tokenizer, Transformer) {
        let path =
            std::env::temp_dir().join(format!("siliex_sched_{name}_{}.gguf", std::process::id()));
        let path_s = path.to_string_lossy().into_owned();
        write_synthetic_gguf(&path_s);
        let gguf = GgufFile::open(&path_s).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let model = Transformer::new(&gguf, 1).unwrap();
        let _ = std::fs::remove_file(path);
        (gguf, tokenizer, model)
    }

    fn events(rx: &mpsc::Receiver<SchedulerEvent>) -> Vec<SchedulerEvent> {
        rx.try_iter().collect()
    }

    #[test]
    fn prefix_cache_hit_reuses_kv_and_matches_cold_logits() {
        let (_gguf, tokenizer, mut model) = fixture("prefix");
        let prompt = vec![1, 5, 9, 13, 17, 21, 25, 29];
        let mut scheduler = ContinuousBatchScheduler::new(2, KvDtype::F32, 64, &tokenizer);
        scheduler.set_prefill_chunk_size(3);
        for _ in 0..2 {
            let (tx, rx) = mpsc::channel();
            scheduler.submit(SchedulerRequest::greedy(prompt.clone(), 1, tx));
            scheduler.run_until_idle(&mut model).unwrap();
            assert!(events(&rx).iter().any(SchedulerEvent::is_finished));
        }
        let metrics = scheduler.prefix_cache_metrics();
        assert_eq!(metrics.hits, 1);
        assert_eq!(metrics.saved_tokens, prompt.len() - 1);
        assert_eq!(metrics.entries, 1);

        let entry = scheduler.prefix_cache.pop_front().unwrap();
        let reuse = prompt.len() - 1;
        let mut warm_kv = entry.kv;
        warm_kv.truncate(reuse);
        let warm = model.prefill(&prompt, &mut warm_kv).unwrap().to_vec();
        let mut cold_kv = model.new_cpu_kv_cache(64, KvDtype::F32);
        let cold = model.prefill(&prompt, &mut cold_kv).unwrap().to_vec();
        assert_eq!(warm.len(), cold.len());
        for (i, (&a, &b)) in warm.iter().zip(&cold).enumerate() {
            assert!((a - b).abs() < 2e-4, "logit {i}: warm={a} cold={b}");
        }
    }

    #[test]
    fn chunked_prefill_interleaves_with_decode() {
        let (_gguf, tokenizer, mut model) = fixture("chunked");
        let mut scheduler = ContinuousBatchScheduler::new(2, KvDtype::F32, 64, &tokenizer);
        scheduler.set_prefill_chunk_size(2);
        let (tx_a, _rx_a) = mpsc::channel();
        scheduler.submit(SchedulerRequest::greedy(vec![1, 2], 5, tx_a));
        scheduler.tick(&mut model).unwrap();
        assert_eq!(scheduler.active.len(), 1);

        let (tx_b, _rx_b) = mpsc::channel();
        scheduler.submit(SchedulerRequest::greedy(
            vec![3, 4, 5, 6, 7, 8, 9, 10],
            2,
            tx_b,
        ));
        scheduler.tick(&mut model).unwrap();
        assert_eq!(scheduler.active.len(), 2);
        assert_eq!(scheduler.active[0].generated, 3);
        assert!(matches!(
            scheduler.active[1].phase,
            SlotPhase::Prefilling { next_offset: 2 }
        ));
        scheduler.run_until_idle(&mut model).unwrap();
        assert!(scheduler.is_idle());
    }

    #[test]
    fn chunked_prefill_resumes_after_kv_eviction() {
        let (_gguf, tokenizer, mut model) = fixture("prefill-eviction");
        let capacity = 8;
        let prompt: Vec<u32> = (3..15).collect();
        let mut scheduler = ContinuousBatchScheduler::new(2, KvDtype::F32, capacity, &tokenizer);
        let (tx, rx) = mpsc::channel();
        scheduler.set_prefill_chunk_size(1);
        scheduler.submit(SchedulerRequest::greedy(prompt.clone(), 0, tx));
        for _ in 0..=capacity {
            scheduler.tick(&mut model).unwrap();
        }
        let kv = &mut scheduler.active[0].kv;
        assert!(kv.prefix_match_len(&prompt) < capacity);
        // One new token must shift this cached entry by exactly one slot.
        // Replaying the prompt prefix would cause additional evictions.
        let marker = 100_000;
        kv.set_importance(capacity - 1, marker);
        scheduler.tick(&mut model).unwrap();
        assert!(scheduler.active[0].kv.importance(capacity - 2) >= marker);
        scheduler.run_until_idle(&mut model).unwrap();
        assert!(matches!(
            events(&rx).as_slice(),
            [SchedulerEvent::Finished {
                prompt_tokens: 12,
                completion_tokens: 0,
                ..
            }]
        ));
        assert_eq!(scheduler.prefix_cache_metrics().entries, 0);
    }

    #[test]
    fn photon_chunked_prefill_builds_the_hierarchy_without_recgen() {
        let (gguf, tokenizer, _) = fixture("photon-prefill");
        let mut model = Transformer::with_options(
            &gguf,
            1,
            BackendKind::Cpu,
            TransformerOptions {
                photon: true,
                ..TransformerOptions::default()
            },
        )
        .unwrap();
        assert!(model.photon_config().unwrap().recgen_enabled);
        let mut scheduler = ContinuousBatchScheduler::new(2, KvDtype::F32, 8, &tokenizer);
        scheduler.set_prefill_chunk_size(3);
        let (tx, rx) = mpsc::channel();
        scheduler.submit(SchedulerRequest::greedy((3..15).collect(), 0, tx));
        for processed in [3, 6, 9, 12] {
            scheduler.tick(&mut model).unwrap();
            let stats = model.photon_stats();
            assert_eq!(stats.tokens_processed, processed);
            assert_eq!(stats.recgen_steps, 0);
        }
        assert!(matches!(
            events(&rx).as_slice(),
            [SchedulerEvent::Finished { .. }]
        ));
    }

    #[test]
    fn stop_on_the_last_token_discards_the_marker_and_suffix() {
        let (_gguf, tokenizer, mut model) = fixture("stop-length");
        let prompt = vec![1, 2, 3];
        let mut kv = model.new_cpu_kv_cache(64, KvDtype::F32);
        let first = Sampler::argmax(model.prefill(&prompt, &mut kv).unwrap());
        assert!(!tokenizer.is_eos(first));
        assert!(tokenizer.decode_token_bytes(first).starts_with(b"t"));
        let mut scheduler = ContinuousBatchScheduler::new(2, KvDtype::F32, 64, &tokenizer);
        let (tx, rx) = mpsc::channel();
        let mut request = SchedulerRequest::greedy(prompt, 1, tx);
        request.stop.push("t".into());
        scheduler.submit(request);
        scheduler.run_until_idle(&mut model).unwrap();
        let observed = events(&rx);
        assert!(
            matches!(observed.as_slice(), [
            SchedulerEvent::Token { token, text },
            SchedulerEvent::Finished { reason, completion_tokens: 1, tail, .. },
        ] if *token == first && text.is_empty() && reason == "stop" && tail.is_empty()),
            "{observed:?}"
        );
    }

    #[test]
    fn pending_output_only_holds_back_incomplete_utf8_and_stop_prefixes() {
        let mut pending = Pending::new(vec!["END".into()]);
        assert_eq!(pending.push(b"\xffa\xe6\x97"), (b"\xffa".to_vec(), false));
        assert_eq!(pending.push(b"\xa5 EN"), ("日 ".as_bytes().to_vec(), false));
        assert_eq!(pending.push(b"D extra text"), (Vec::new(), true));
        assert!(pending.finish().is_empty());
    }

    #[test]
    fn json_mode_fails_without_emitting_a_token_when_no_candidate_is_valid() {
        let (_gguf, tokenizer, mut model) = fixture("json-no-candidate");
        let mut scheduler = ContinuousBatchScheduler::new(2, KvDtype::F32, 64, &tokenizer);
        let (tx, rx) = mpsc::channel();
        scheduler.submit(SchedulerRequest::new(
            vec![1, 2, 3],
            1,
            0.0,
            true,
            Vec::new(),
            tx,
        ));
        scheduler.run_until_idle(&mut model).unwrap();
        assert!(
            matches!(events(&rx).as_slice(), [SchedulerEvent::Error(error)]
            if error.contains("no valid token"))
        );
    }

    #[test]
    fn cancellation_frees_slot_and_reports_cancelled() {
        let (_gguf, tokenizer, mut model) = fixture("cancel");
        let mut scheduler = ContinuousBatchScheduler::new(1, KvDtype::F32, 64, &tokenizer);
        let (tx, rx) = mpsc::channel();
        let request = SchedulerRequest::greedy(vec![1, 2, 3], 10, tx);
        let cancel = request.cancellation_token();
        scheduler.submit(request);
        scheduler.tick(&mut model).unwrap();
        assert_eq!(scheduler.active_slots(), 1);
        cancel.store(true, Ordering::Relaxed);
        scheduler.tick(&mut model).unwrap();
        assert_eq!(scheduler.active_slots(), 0);
        let finished = events(&rx).into_iter().find_map(|event| match event {
            SchedulerEvent::Finished { reason, .. } => Some(reason),
            _ => None,
        });
        assert_eq!(finished.as_deref(), Some("cancelled"));
    }

    #[test]
    fn max_tokens_one_finishes_with_length_reason() {
        let (_gguf, tokenizer, mut model) = fixture("length");
        let mut scheduler = ContinuousBatchScheduler::new(1, KvDtype::F32, 64, &tokenizer);
        let (tx, rx) = mpsc::channel();
        scheduler.submit(SchedulerRequest::greedy(vec![1, 2, 3], 1, tx));
        scheduler.run_until_idle(&mut model).unwrap();
        let finished = events(&rx)
            .into_iter()
            .find_map(|event| match event {
                SchedulerEvent::Finished {
                    reason,
                    completion_tokens,
                    ..
                } => Some((reason, completion_tokens)),
                _ => None,
            })
            .unwrap();
        assert_eq!(finished, ("length".to_string(), 1));
    }
}
