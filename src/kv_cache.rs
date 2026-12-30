use crate::photon::{PhotonConfig, PhotonHierarchicalState, PhotonKvCompactor};
use crate::quant::{f16_to_f32_scalar, f32_to_f16_scalar};
use crate::thread_pool::ThreadPool;
use crate::types::KvDtype;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

static NEXT_CACHE_ID: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
pub(crate) struct RecurrentState {
    pub(crate) next_pos: usize,
    pub(crate) conv: Vec<f32>,
    pub(crate) values: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct AttentionBias {
    pub(crate) alibi_slope: f32,
    pub(crate) sink: Option<f32>,
}

/// F32/F16/Q8_0 key-value cache with grouped-query attention layout.
/// Slots are indexed as `(layer * n_head_kv + head) * max_seq + position`.
///
/// The cache keeps token ids for prefix reuse and accumulates fixed-point
/// attention mass for H2O (Heavy-Hitter Oracle) eviction. When the context is
/// full, eviction protects attention-sink tokens and the recent tail, removes
/// the coldest middle token, and compacts every layer/head lane by one slot.
pub struct KvCache {
    id: usize,
    pub(crate) photon: Option<PhotonHierarchicalState>,
    pub(crate) photon_prefill: bool,
    compact: Option<PhotonKvCompactor>,
    replay_compacted: bool,
    cpu_only: bool,
    pub(crate) cuda_slot: Option<(usize, Arc<()>)>,
    n_layer: usize,
    n_head_kv: usize,
    head_dim: usize,
    max_seq: usize,
    dtype: KvDtype,
    sink_tokens: usize,
    k_f32: Vec<f32>,
    v_f32: Vec<f32>,
    k_f16: Vec<u16>,
    v_f16: Vec<u16>,
    k_q8: Vec<i8>,
    v_q8: Vec<i8>,
    k_scale: Vec<f32>,
    v_scale: Vec<f32>,
    tokens: Vec<u32>,
    importance: Vec<AtomicU32>,
    attention_counts: Vec<u32>,
    speculative_start: Option<usize>,
    speculative_counts: Vec<AtomicU32>,
    recurrent: Vec<RecurrentState>,
    replay_recurrent: bool,
}

impl KvCache {
    pub fn new(
        n_layer: usize,
        n_head_kv: usize,
        head_dim: usize,
        max_seq: usize,
        dtype: KvDtype,
    ) -> Self {
        Self::with_compaction(n_layer, n_head_kv, head_dim, max_seq, dtype, None)
    }

    pub(crate) fn with_compaction(
        n_layer: usize,
        n_head_kv: usize,
        head_dim: usize,
        max_seq: usize,
        dtype: KvDtype,
        compact: Option<PhotonConfig>,
    ) -> Self {
        let sink_tokens = 4usize.min(max_seq / 4);
        let total_slots = if compact.is_some() {
            0
        } else {
            n_layer * n_head_kv * max_seq
        };
        let total_elems = total_slots * head_dim;
        let mut k_f32 = Vec::new();
        let mut v_f32 = Vec::new();
        let mut k_f16 = Vec::new();
        let mut v_f16 = Vec::new();
        let mut k_q8 = Vec::new();
        let mut v_q8 = Vec::new();
        let mut k_scale = Vec::new();
        let mut v_scale = Vec::new();
        match dtype {
            KvDtype::F32 => {
                k_f32 = vec![0.0; total_elems];
                v_f32 = vec![0.0; total_elems];
            }
            KvDtype::F16 => {
                k_f16 = vec![0; total_elems];
                v_f16 = vec![0; total_elems];
            }
            KvDtype::Q8_0 => {
                k_q8 = vec![0; total_elems];
                v_q8 = vec![0; total_elems];
                k_scale = vec![0.0; total_slots];
                v_scale = vec![0.0; total_slots];
            }
        }
        Self {
            id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            cpu_only: false,
            cuda_slot: None,
            photon: None,
            photon_prefill: false,
            compact: compact.map(|config| PhotonKvCompactor::new(config, sink_tokens)),
            replay_compacted: false,
            n_layer,
            n_head_kv,
            head_dim,
            max_seq,
            dtype,
            sink_tokens,
            k_f32,
            v_f32,
            k_f16,
            v_f16,
            k_q8,
            v_q8,
            k_scale,
            v_scale,
            tokens: Vec::with_capacity(max_seq),
            importance: (0..max_seq).map(|_| AtomicU32::new(0)).collect(),
            attention_counts: Vec::new(),
            speculative_start: None,
            speculative_counts: Vec::new(),
            recurrent: Vec::new(),
            replay_recurrent: false,
        }
    }

    pub fn n_layer(&self) -> usize {
        self.n_layer
    }
    pub fn n_head_kv(&self) -> usize {
        self.n_head_kv
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }
    pub fn dtype(&self) -> KvDtype {
        self.dtype
    }
    pub fn sink_tokens(&self) -> usize {
        self.sink_tokens
    }
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub(crate) fn id(&self) -> usize {
        self.id
    }

    pub(crate) fn cpu_only(&self) -> bool {
        self.cpu_only
    }

    pub(crate) fn use_cpu(&mut self) {
        self.cpu_only = true;
        self.cuda_slot = None;
    }

    pub(crate) fn take_tokens(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.tokens)
    }

    pub fn memory_bytes(&self) -> usize {
        self.k_f32.len() * 4
            + self.v_f32.len() * 4
            + self.k_f16.len() * 2
            + self.v_f16.len() * 2
            + self.k_q8.len()
            + self.v_q8.len()
            + self.k_scale.len() * 4
            + self.v_scale.len() * 4
            + self
                .recurrent
                .iter()
                .map(|s| (s.conv.capacity() + s.values.capacity()) * 4)
                .sum::<usize>()
    }

    pub fn active_kv_entries(&self) -> usize {
        self.compact
            .as_ref()
            .map_or(self.len(), |compact| compact.ends.len())
    }

    pub(crate) fn tokens_until_compaction(&self, pos: usize) -> usize {
        self.compact
            .as_ref()
            .map_or(usize::MAX, |compact| compact.until_compaction(pos))
    }

    pub(crate) fn prepare_compact_write(&mut self, pos: usize) -> bool {
        if self.compact.is_some() {
            self.truncate(pos);
        }
        self.replay_compacted
    }

    pub fn clear(&mut self) {
        self.photon = None;
        self.tokens.clear();
        self.recurrent.clear();
        self.replay_recurrent = false;
        self.speculative_start = None;
        self.replay_compacted = false;
        if let Some(compact) = &mut self.compact {
            compact.clear();
            self.resize_compact(0);
        }
        for imp in &self.importance {
            imp.store(0, Ordering::Relaxed);
        }
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.tokens.len() {
            self.tokens.truncate(new_len);
            self.replay_recurrent |= self.recurrent.iter().any(|s| s.next_pos > new_len);
            if let Some(compact) = &mut self.compact {
                self.replay_compacted |= compact.truncate(new_len);
                let entries = compact.ends.len();
                self.resize_compact(entries);
            }
        }
    }

    pub(crate) fn recurrent_state(&mut self, layer: usize) -> &mut RecurrentState {
        if layer >= self.recurrent.len() {
            self.recurrent
                .resize_with(layer + 1, RecurrentState::default);
        }
        &mut self.recurrent[layer]
    }

    pub(crate) fn recurrent_needs_replay(&self) -> bool {
        self.replay_recurrent
    }

    pub(crate) fn invalidate_recurrent(&mut self) {
        self.replay_recurrent = true;
    }

    /// Defer the eviction statistics of each speculative query until the
    /// decoder knows which writes are part of the accepted prefix.
    pub(crate) fn begin_speculation(&mut self, count: usize) {
        debug_assert!(self.speculative_start.is_none() && self.compact.is_none());
        debug_assert!(self.len() + count <= self.max_seq);
        let len = count * self.max_seq;
        self.speculative_counts
            .resize_with(len, || AtomicU32::new(0));
        for count in &mut self.speculative_counts {
            *count.get_mut() = 0;
        }
        self.speculative_start = Some(self.len());
    }

    pub(crate) fn finish_speculation(&mut self, accepted: usize) {
        let Some(start) = self.speculative_start.take() else {
            return;
        };
        debug_assert!(start + accepted <= self.len());
        let counts = &mut self.speculative_counts[..accepted * self.max_seq];
        for query in counts.chunks_exact_mut(self.max_seq) {
            for (total, count) in self.importance.iter_mut().zip(query) {
                let total = total.get_mut();
                *total = total.wrapping_add(*count.get_mut());
            }
        }
        self.truncate(start + accepted);
    }

    pub fn prefix_match_len(&self, prompt: &[u32]) -> usize {
        let lim = self.tokens.len().min(prompt.len());
        let mut i = 0;
        while i < lim && self.tokens[i] == prompt[i] {
            i += 1;
        }
        i
    }

    pub fn record_token(&mut self, pos: usize, token: u32) {
        if pos < self.tokens.len() {
            self.tokens[pos] = token;
        } else if pos == self.tokens.len() {
            self.tokens.push(token);
        } else {
            self.tokens.resize(pos + 1, 0);
            self.tokens[pos] = token;
        }
        if let Some(compact) = &mut self.compact {
            if let Some(chunk) = compact.compact(self.tokens.len()) {
                let entries = compact.ends.len();
                self.compact_chunk(chunk, entries);
            }
        }
    }

    // Compact storage is token-major, so rotation of a chunk moves a
    // contiguous range and releases all its retired rows from the live cache.
    fn resize_compact(&mut self, entries: usize) {
        let slots = entries * self.n_layer * self.n_head_kv;
        let elems = slots * self.head_dim;
        match self.dtype {
            KvDtype::F32 => {
                self.k_f32.resize(elems, 0.0);
                self.v_f32.resize(elems, 0.0);
            }
            KvDtype::F16 => {
                self.k_f16.resize(elems, 0);
                self.v_f16.resize(elems, 0);
            }
            KvDtype::Q8_0 => {
                self.k_q8.resize(elems, 0);
                self.v_q8.resize(elems, 0);
                self.k_scale.resize(slots, 0.0);
                self.v_scale.resize(slots, 0.0);
            }
        }
    }

    fn remove_compact_rows(&mut self, rows: Range<usize>, entries: usize) {
        let lanes = self.n_layer * self.n_head_kv;
        let stride = lanes * self.head_dim;
        let old_entries = entries + rows.len();
        let src = rows.end * stride..old_entries * stride;
        let dst = rows.start * stride;
        match self.dtype {
            KvDtype::F32 => {
                self.k_f32.copy_within(src.clone(), dst);
                self.v_f32.copy_within(src, dst);
            }
            KvDtype::F16 => {
                self.k_f16.copy_within(src.clone(), dst);
                self.v_f16.copy_within(src, dst);
            }
            KvDtype::Q8_0 => {
                self.k_q8.copy_within(src.clone(), dst);
                self.v_q8.copy_within(src, dst);
                let scales = rows.end * lanes..old_entries * lanes;
                self.k_scale.copy_within(scales.clone(), rows.start * lanes);
                self.v_scale.copy_within(scales, rows.start * lanes);
            }
        }
        self.resize_compact(entries);
    }

    fn compact_chunk(&mut self, chunk: Range<usize>, entries: usize) {
        let lanes = self.n_layer * self.n_head_kv;
        let mut k = vec![0.0; self.head_dim];
        let mut v = vec![0.0; self.head_dim];
        let norm = 1.0 / chunk.len() as f32;
        for lane in 0..lanes {
            k.fill(0.0);
            v.fill(0.0);
            for row in chunk.clone() {
                let slot = row * lanes + lane;
                for d in 0..self.head_dim {
                    let (key, value) = self.read_element(slot, d);
                    k[d] += key;
                    v[d] += value;
                }
            }
            for (key, value) in k.iter_mut().zip(&mut v) {
                *key *= norm;
                *value *= norm;
            }
            self.write_slot(chunk.start * lanes + lane, &k, &v);
        }
        self.remove_compact_rows(chunk.start + 1..chunk.end, entries);
    }

    fn read_element(&self, slot: usize, d: usize) -> (f32, f32) {
        let off = slot * self.head_dim + d;
        match self.dtype {
            KvDtype::F32 => (self.k_f32[off], self.v_f32[off]),
            KvDtype::F16 => (
                f16_to_f32_scalar(self.k_f16[off]),
                f16_to_f32_scalar(self.v_f16[off]),
            ),
            KvDtype::Q8_0 => (
                self.k_q8[off] as f32 * self.k_scale[slot],
                self.v_q8[off] as f32 * self.v_scale[slot],
            ),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_importance(&mut self, pos: usize, value: u32) {
        if pos < self.importance.len() {
            self.importance[pos].store(value, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub(crate) fn importance(&self, pos: usize) -> u32 {
        self.importance
            .get(pos)
            .map_or(0, |v| v.load(Ordering::Relaxed))
    }

    /// Ensure slot `pos` is available. If `pos >= max_seq`, evict the lowest
    /// importance non-sink, non-recent token and compact the cache by one slot.
    pub fn ensure_slot(&mut self, pos: usize) -> usize {
        self.ensure_slot_with_eviction(pos).0
    }

    pub(crate) fn ensure_slot_with_eviction(&mut self, pos: usize) -> (usize, Option<usize>) {
        if let Some(compact) = &mut self.compact {
            let pos = pos.min(self.tokens.len());
            if pos < self.max_seq || self.max_seq == 0 {
                return (pos, None);
            }
            let (entry, tokens) = compact.evict_oldest();
            let entries = compact.ends.len();
            self.tokens.drain(tokens);
            self.remove_compact_rows(entry..entry + 1, entries);
            return (self.tokens.len(), None);
        }
        if pos < self.max_seq {
            return (pos, None);
        }
        if self.max_seq == 0 {
            return (0, None);
        }
        if self.max_seq <= self.sink_tokens + 2 {
            return (self.max_seq - 1, None);
        }

        let recent_keep = 4usize.max((self.max_seq - self.sink_tokens) / 2);
        let mut evict_end = if self.max_seq > recent_keep {
            self.max_seq - recent_keep
        } else {
            self.sink_tokens + 1
        };
        if evict_end <= self.sink_tokens {
            evict_end = self.sink_tokens + 1;
        }
        let evict_end = evict_end.min(self.max_seq);

        let mut victim = self.sink_tokens;
        let mut min_imp = self.importance[victim].load(Ordering::Relaxed);
        for (p, importance) in self
            .importance
            .iter()
            .enumerate()
            .take(evict_end)
            .skip(self.sink_tokens + 1)
        {
            let imp = importance.load(Ordering::Relaxed);
            if imp < min_imp {
                min_imp = imp;
                victim = p;
            }
        }

        for layer in 0..self.n_layer {
            for head in 0..self.n_head_kv {
                let base_slot = (layer * self.n_head_kv + head) * self.max_seq;
                let count = self.max_seq - 1 - victim;
                let src_start = (base_slot + victim + 1) * self.head_dim;
                let src_end = (base_slot + self.max_seq) * self.head_dim;
                let dst_start = (base_slot + victim) * self.head_dim;
                match self.dtype {
                    KvDtype::F32 => {
                        self.k_f32.copy_within(src_start..src_end, dst_start);
                        self.v_f32.copy_within(src_start..src_end, dst_start);
                    }
                    KvDtype::F16 => {
                        self.k_f16.copy_within(src_start..src_end, dst_start);
                        self.v_f16.copy_within(src_start..src_end, dst_start);
                    }
                    KvDtype::Q8_0 => {
                        self.k_q8.copy_within(src_start..src_end, dst_start);
                        self.v_q8.copy_within(src_start..src_end, dst_start);
                        self.k_scale.copy_within(
                            base_slot + victim + 1..base_slot + self.max_seq,
                            base_slot + victim,
                        );
                        self.v_scale.copy_within(
                            base_slot + victim + 1..base_slot + self.max_seq,
                            base_slot + victim,
                        );
                    }
                }
                debug_assert_eq!(src_end - src_start, count * self.head_dim);
            }
        }
        for p in victim..self.max_seq - 1 {
            let next = self.importance[p + 1].load(Ordering::Relaxed);
            self.importance[p].store(next, Ordering::Relaxed);
        }
        self.importance[self.max_seq - 1].store(0, Ordering::Relaxed);
        if victim < self.tokens.len() {
            self.tokens.remove(victim);
        }
        (self.max_seq - 1, Some(victim))
    }

    pub fn append(&mut self, layer: usize, pos: usize, k_in: &[f32], v_in: &[f32]) {
        if layer >= self.n_layer || pos >= self.max_seq {
            return;
        }
        let compact_entry = if let Some(compact) = &mut self.compact {
            let before = compact.ends.len();
            let entry = compact.add_position(pos);
            let after = compact.ends.len();
            if after != before {
                self.resize_compact(after);
            }
            Some(entry)
        } else {
            None
        };
        for h in 0..self.n_head_kv {
            let lane = layer * self.n_head_kv + h;
            let slot = compact_entry.map_or(lane * self.max_seq + pos, |entry| {
                entry * self.n_layer * self.n_head_kv + lane
            });
            let kh = &k_in[h * self.head_dim..(h + 1) * self.head_dim];
            let vh = &v_in[h * self.head_dim..(h + 1) * self.head_dim];
            self.write_slot(slot, kh, vh);
        }
    }

    fn write_slot(&mut self, slot: usize, k: &[f32], v: &[f32]) {
        let off = slot * self.head_dim;
        let row = off..off + self.head_dim;
        match self.dtype {
            KvDtype::F32 => {
                self.k_f32[row.clone()].copy_from_slice(k);
                self.v_f32[row].copy_from_slice(v);
            }
            KvDtype::F16 => {
                store_f16(k, &mut self.k_f16[row.clone()]);
                store_f16(v, &mut self.v_f16[row]);
            }
            KvDtype::Q8_0 => {
                self.k_scale[slot] = quantize_vec_q8(k, &mut self.k_q8[row.clone()]);
                self.v_scale[slot] = quantize_vec_q8(v, &mut self.v_q8[row]);
            }
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_batch(
        &mut self,
        pool: &ThreadPool,
        layer: usize,
        base_pos: usize,
        n_heads: usize,
        window: usize,
        queries: &[f32],
        out: &mut [f32],
        softcap: f32,
    ) {
        self.attend_batch_scaled(
            pool, layer, base_pos, n_heads, window, queries, out, softcap, 0.0,
        );
    }

    /// Each query reads only its causal prefix, even though all of the batch's
    /// keys and values have already been appended. Head-major work assignment
    /// spreads early and late queries across the pool.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_batch_scaled(
        &mut self,
        pool: &ThreadPool,
        layer: usize,
        base_pos: usize,
        n_heads: usize,
        window: usize,
        queries: &[f32],
        out: &mut [f32],
        softcap: f32,
        scale: f32,
    ) {
        let hd = self.head_dim;
        let q_dim = n_heads * hd;
        let batch = queries.len() / q_dim;
        let kv_mul = n_heads / self.n_head_kv;
        let scale = if scale > 0.0 {
            scale
        } else {
            1.0 / (hd as f32).sqrt()
        };
        assert_eq!(queries.len(), batch * q_dim);
        assert_eq!(queries.len(), out.len());
        let addr = out.as_mut_ptr() as usize;
        let jobs = n_heads * batch;
        let tasks = if batch == 1 && base_pos < 32 {
            1
        } else {
            jobs.min(pool.num_threads())
        };
        let first_pos = if window > 0 {
            (base_pos + 1).saturating_sub(window)
        } else {
            0
        };
        let positions = (base_pos + batch)
            .min(self.max_seq)
            .saturating_sub(first_pos);
        if jobs == 0 || positions == 0 {
            out.fill(0.0);
            return;
        }
        // Keep each partition's eviction counts on its own cache lines.
        let track_importance = self.compact.is_none() && self.speculative_start.is_none();
        let stride = if track_importance { positions + 16 } else { 0 };
        let mut counts = std::mem::take(&mut self.attention_counts);
        counts.resize(tasks * stride, 0);
        counts.fill(0);
        let counts_addr = counts.as_mut_ptr() as usize;
        pool.parallel_for(tasks, |first, end| {
            for task in first..end {
                let count = unsafe {
                    std::slice::from_raw_parts_mut(
                        (counts_addr as *mut u32).add(task * stride),
                        if track_importance { positions } else { 0 },
                    )
                };
                let size = jobs / tasks;
                let extra = jobs % tasks;
                let start = task * size + task.min(extra);
                for i in start..start + size + usize::from(task < extra) {
                    let h = i / batch;
                    let t = i % batch;
                    let seq_len = base_pos + t + 1;
                    let first = if window > 0 {
                        seq_len.saturating_sub(window)
                    } else {
                        0
                    };
                    let off = t * q_dim + h * hd;
                    // Each (head, token) pair owns a disjoint output slice.
                    let dst =
                        unsafe { std::slice::from_raw_parts_mut((addr as *mut f32).add(off), hd) };
                    self.attend_head(
                        layer,
                        h / kv_mul,
                        seq_len,
                        first,
                        &queries[off..off + hd],
                        scale,
                        softcap,
                        dst,
                        AttentionBias::default(),
                        |pos, inc| {
                            if let Some(start) = self.speculative_start {
                                let query = base_pos + t - start;
                                self.speculative_counts[query * self.max_seq + pos]
                                    .fetch_add(inc, Ordering::Relaxed);
                            } else if track_importance {
                                let count = &mut count[pos - first_pos];
                                *count = count.wrapping_add(inc);
                            }
                        },
                    );
                }
            }
        });
        for part in counts.chunks_exact(stride.max(1)) {
            for (global, local) in self.importance[first_pos..]
                .iter_mut()
                .zip(&part[..positions])
            {
                let count = global.get_mut();
                *count = count.wrapping_add(*local);
            }
        }
        self.attention_counts = counts;
    }

    /// Single-pass online-softmax attention for one query head. Attention
    /// weights above a small threshold are accumulated as H2O importance in
    /// fixed-point form without taking a mutable cache borrow.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attend_head(
        &self,
        layer: usize,
        kv_head: usize,
        seq_len: usize,
        start_pos: usize,
        q_head: &[f32],
        scale: f32,
        out_head: &mut [f32],
    ) {
        self.attend_head(
            layer,
            kv_head,
            seq_len,
            start_pos,
            q_head,
            scale,
            0.0,
            out_head,
            AttentionBias::default(),
            |pos, inc| {
                self.importance[pos].fetch_add(inc, Ordering::Relaxed);
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_biased(
        &self,
        layer: usize,
        kv_head: usize,
        seq_len: usize,
        start_pos: usize,
        query: &[f32],
        scale: f32,
        softcap: f32,
        out: &mut [f32],
        bias: AttentionBias,
    ) {
        self.attend_head(
            layer,
            kv_head,
            seq_len,
            start_pos,
            query,
            scale,
            softcap,
            out,
            bias,
            |pos, inc| {
                if let Some(start) = self.speculative_start {
                    let query = seq_len - 1 - start;
                    self.speculative_counts[query * self.max_seq + pos]
                        .fetch_add(inc, Ordering::Relaxed);
                } else {
                    self.importance[pos].fetch_add(inc, Ordering::Relaxed);
                }
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_head(
        &self,
        layer: usize,
        kv_head: usize,
        seq_len: usize,
        start_pos: usize,
        q_head: &[f32],
        scale: f32,
        softcap: f32,
        out_head: &mut [f32],
        bias: AttentionBias,
        mut add_importance: impl FnMut(usize, u32),
    ) {
        for v in out_head.iter_mut() {
            *v = 0.0;
        }
        if seq_len <= start_pos || layer >= self.n_layer || kv_head >= self.n_head_kv {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.compact.is_none()
            && softcap == 0.0
            && bias.alibi_slope == 0.0
            && bias.sink.is_none()
            && self.head_dim.is_multiple_of(32)
            && self.head_dim > 0
            && q_head.len() >= self.head_dim
            && out_head.len() >= self.head_dim
            && crate::quant::has_avx2_fma_f16c()
        {
            let args = (layer, kv_head, seq_len, start_pos);
            macro_rules! attend {
                ($dtype:literal) => {
                    if self.head_dim == 128 {
                        self.attend_head_avx2::<$dtype, 128>(
                            args,
                            q_head,
                            scale,
                            out_head,
                            add_importance,
                        )
                    } else if self.head_dim == 64 {
                        self.attend_head_avx2::<$dtype, 64>(
                            args,
                            q_head,
                            scale,
                            out_head,
                            add_importance,
                        )
                    } else {
                        self.attend_head_avx2::<$dtype, 0>(
                            args,
                            q_head,
                            scale,
                            out_head,
                            add_importance,
                        )
                    }
                };
            }
            unsafe {
                match self.dtype {
                    KvDtype::F32 => attend!(0),
                    KvDtype::F16 => attend!(1),
                    KvDtype::Q8_0 => attend!(2),
                }
            }
            return;
        }
        let lane = layer * self.n_head_kv + kv_head;
        let base_slot = lane * self.max_seq;
        let mut m = bias.sink.unwrap_or(-1e30);
        let mut l = f32::from(bias.sink.is_some());
        let end = seq_len.min(self.max_seq);
        if start_pos >= end {
            return;
        }
        let entries = self.compact.as_ref().map_or(start_pos..end, |compact| {
            compact.entry(start_pos)..(compact.entry(end - 1) + 1).min(compact.ends.len())
        });
        for entry in entries {
            let (slot, p, mass) =
                self.compact
                    .as_ref()
                    .map_or((base_slot + entry, entry, 1), |compact| {
                        let range = compact.range(entry);
                        let first = range.start.max(start_pos);
                        (
                            entry * self.n_layer * self.n_head_kv + lane,
                            first,
                            range.end.min(end) - first,
                        )
                    });
            let off = slot * self.head_dim;
            let mut dot = 0.0f32;
            match self.dtype {
                KvDtype::F32 => {
                    for d in 0..self.head_dim {
                        dot += q_head[d] * self.k_f32[off + d];
                    }
                }
                KvDtype::F16 => {
                    for d in 0..self.head_dim {
                        dot += q_head[d] * f16_to_f32_scalar(self.k_f16[off + d]);
                    }
                }
                KvDtype::Q8_0 => {
                    for d in 0..self.head_dim {
                        dot += q_head[d] * self.k_q8[off + d] as f32;
                    }
                    dot *= self.k_scale[slot];
                }
            }
            let raw_score = dot * scale;
            let score = if softcap > 0.0 {
                softcap * (raw_score / softcap).tanh()
            } else {
                raw_score
            };
            let score = score + bias.alibi_slope * (p as f32 - (seq_len - 1) as f32);
            // A centroid represents the summed softmax mass of its tokens.
            let score = if mass > 1 {
                score + (mass as f32).ln()
            } else {
                score
            };
            let new_m = score.max(m);
            let alpha = (m - new_m).exp();
            let w = (score - new_m).exp();
            l = l * alpha + w;
            m = new_m;

            if w > 0.01 && p < self.importance.len() {
                let inc = (w * 256.0).min(65535.0) as u32;
                add_importance(p, inc);
            }

            match self.dtype {
                KvDtype::F32 => {
                    for d in 0..self.head_dim {
                        out_head[d] = out_head[d] * alpha + w * self.v_f32[off + d];
                    }
                }
                KvDtype::F16 => {
                    for d in 0..self.head_dim {
                        out_head[d] =
                            out_head[d] * alpha + w * f16_to_f32_scalar(self.v_f16[off + d]);
                    }
                }
                KvDtype::Q8_0 => {
                    let ws = w * self.v_scale[slot];
                    for d in 0..self.head_dim {
                        out_head[d] = out_head[d] * alpha + ws * self.v_q8[off + d] as f32;
                    }
                }
            }
        }
        if l > 0.0 {
            let inv_l = 1.0 / l;
            for value in &mut out_head[..self.head_dim] {
                *value *= inv_l;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn attend_head_avx2<const DTYPE: u8, const HD: usize>(
        &self,
        (layer, kv_head, seq_len, start_pos): (usize, usize, usize, usize),
        q: &[f32],
        scale: f32,
        out: &mut [f32],
        mut add_importance: impl FnMut(usize, u32),
    ) {
        let hd = if HD == 0 { self.head_dim } else { HD };
        let base = (layer * self.n_head_kv + kv_head) * self.max_seq;
        let end = seq_len.min(self.max_seq);
        let mut peak = -1e30f32;
        let mut mass = 0.0;
        let q = q.as_ptr();
        let out = out.as_mut_ptr();
        for start in (start_pos..end).step_by(8) {
            let count = (end - start).min(8);
            let mut scores = [f32::NEG_INFINITY; 8];
            for (i, score_out) in scores.iter_mut().enumerate().take(count) {
                let slot = base + start + i;
                let off = slot * hd;
                let mut dot0 = _mm256_setzero_ps();
                let mut dot1 = _mm256_setzero_ps();
                let mut dot2 = _mm256_setzero_ps();
                let mut dot3 = _mm256_setzero_ps();
                for d in (0..hd).step_by(32) {
                    let k0 = load_kv::<DTYPE>(&self.k_f32, &self.k_f16, &self.k_q8, off + d);
                    let k1 = load_kv::<DTYPE>(&self.k_f32, &self.k_f16, &self.k_q8, off + d + 8);
                    let k2 = load_kv::<DTYPE>(&self.k_f32, &self.k_f16, &self.k_q8, off + d + 16);
                    let k3 = load_kv::<DTYPE>(&self.k_f32, &self.k_f16, &self.k_q8, off + d + 24);
                    dot0 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(q.add(d)), dot0);
                    dot1 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(q.add(d + 8)), dot1);
                    dot2 = _mm256_fmadd_ps(k2, _mm256_loadu_ps(q.add(d + 16)), dot2);
                    dot3 = _mm256_fmadd_ps(k3, _mm256_loadu_ps(q.add(d + 24)), dot3);
                }
                let dot = _mm256_add_ps(_mm256_add_ps(dot0, dot1), _mm256_add_ps(dot2, dot3));
                let mut score = crate::quant::hsum256_ps(dot);
                if DTYPE == 2 {
                    score *= *self.k_scale.get_unchecked(slot);
                }
                *score_out = score * scale;
            }

            let finite = scores[..count].iter().all(|score| score.is_finite()) && peak.is_finite();
            let stationary = finite && scores[..count].iter().copied().fold(peak, f32::max) <= peak;
            if stationary {
                // Once the running maximum cannot increase, every alpha is
                // exactly one. Keep the same per-lane FMA order as the scalar
                // recurrence in registers, so this fast path is bitwise
                // identical while touching the output cache lines once per
                // block instead of once per key.
                let weights_v = crate::quant::exp_ps(_mm256_sub_ps(
                    _mm256_loadu_ps(scores.as_ptr()),
                    _mm256_set1_ps(peak),
                ));
                let mut weights = [0.0; 8];
                _mm256_storeu_ps(weights.as_mut_ptr(), weights_v);

                let mut slots = [0usize; 8];
                let mut value_weights = [0.0f32; 8];
                for i in 0..count {
                    let pos = start + i;
                    let w = weights[i];
                    mass += w;
                    if w > 0.01 {
                        add_importance(pos, (w * 256.0).min(65535.0) as u32);
                    }
                    let slot = base + pos;
                    slots[i] = slot;
                    value_weights[i] = if DTYPE == 2 {
                        w * *self.v_scale.get_unchecked(slot)
                    } else {
                        w
                    };
                }

                for dc in (0..hd).step_by(64) {
                    let lanes = (hd - dc).min(64) / 8;
                    let mut acc = [_mm256_setzero_ps(); 8];
                    for lane in 0..lanes {
                        acc[lane] = _mm256_loadu_ps(out.add(dc + lane * 8));
                    }
                    for i in 0..count {
                        let base_v = slots[i] * hd + dc;
                        let w = _mm256_set1_ps(value_weights[i]);
                        for lane in 0..lanes {
                            let v = load_kv::<DTYPE>(
                                &self.v_f32,
                                &self.v_f16,
                                &self.v_q8,
                                base_v + lane * 8,
                            );
                            acc[lane] = _mm256_fmadd_ps(w, v, acc[lane]);
                        }
                    }
                    for lane in 0..lanes {
                        _mm256_storeu_ps(out.add(dc + lane * 8), acc[lane]);
                    }
                }
            } else {
                // A new maximum (or a non-finite edge case) is rare after the
                // first keys. Replay the original online recurrence exactly for
                // those blocks, including its vectorized alpha/weight choices.
                let one = _mm256_set1_ps(1.0);
                let mut deltas = [0.0; 8];
                let mut old_peaks = [0.0; 8];
                let mut block_peak = peak;
                for (i, &score) in scores.iter().enumerate().take(count) {
                    old_peaks[i] = block_peak;
                    deltas[i] = if score > block_peak {
                        block_peak - score
                    } else {
                        score - block_peak
                    };
                    block_peak = block_peak.max(score);
                }
                peak = block_peak;
                let exps = crate::quant::exp_ps(_mm256_loadu_ps(deltas.as_ptr()));
                let increases = _mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_loadu_ps(scores.as_ptr()),
                    _mm256_loadu_ps(old_peaks.as_ptr()),
                );
                let mut alphas = [0.0; 8];
                let mut weights = [0.0; 8];
                _mm256_storeu_ps(alphas.as_mut_ptr(), _mm256_blendv_ps(one, exps, increases));
                _mm256_storeu_ps(weights.as_mut_ptr(), _mm256_blendv_ps(exps, one, increases));

                for (i, &score) in scores.iter().enumerate().take(count) {
                    if score == f32::NEG_INFINITY {
                        continue;
                    }
                    let pos = start + i;
                    let (mut alpha, mut w) = (alphas[i], weights[i]);
                    if score == f32::INFINITY || old_peaks[i] == f32::INFINITY {
                        let m = score.max(old_peaks[i]);
                        alpha = (old_peaks[i] - m).exp();
                        w = (score - m).exp();
                    }
                    mass = mass * alpha + w;
                    if w > 0.01 {
                        add_importance(pos, (w * 256.0).min(65535.0) as u32);
                    }
                    let slot = base + pos;
                    let w = _mm256_set1_ps(if DTYPE == 2 {
                        w * *self.v_scale.get_unchecked(slot)
                    } else {
                        w
                    });
                    let alpha = _mm256_set1_ps(alpha);
                    for d in (0..hd).step_by(8) {
                        let v =
                            load_kv::<DTYPE>(&self.v_f32, &self.v_f16, &self.v_q8, slot * hd + d);
                        let dst = out.add(d);
                        let prior = _mm256_mul_ps(_mm256_loadu_ps(dst), alpha);
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(w, v, prior));
                    }
                }
            }
        }
        if mass > 0.0 {
            let inv = _mm256_set1_ps(1.0 / mass);
            for d in (0..hd).step_by(8) {
                let dst = out.add(d);
                _mm256_storeu_ps(dst, _mm256_mul_ps(_mm256_loadu_ps(dst), inv));
            }
        }
    }
}

fn store_f16(src: &[f32], dst: &mut [u16]) {
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    let n = if crate::quant::has_avx2_fma_f16c() {
        let simd = n / 8 * 8;
        unsafe { store_f16_avx2(&src[..simd], &mut dst[..simd]) };
        n - simd
    } else {
        n
    };
    let start = dst.len() - n;
    for (&x, dst) in src[start..].iter().zip(&mut dst[start..]) {
        *dst = f32_to_f16_scalar(x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn store_f16_avx2(src: &[f32], dst: &mut [u16]) {
    let magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    for i in (0..src.len()).step_by(8) {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        // Preserve the scalar converter's infinity and NaN handling.
        let ordinary =
            _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_and_ps(x, magnitude), _mm256_set1_ps(65536.0));
        if _mm256_movemask_ps(ordinary) == 255 {
            let half = _mm256_cvtps_ph::<_MM_FROUND_TO_ZERO>(x);
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), half);
        } else {
            for (dst, &x) in dst[i..i + 8].iter_mut().zip(&src[i..i + 8]) {
                *dst = f32_to_f16_scalar(x);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_kv<const DTYPE: u8>(
    f32s: &[f32],
    halves: &[u16],
    ints: &[i8],
    off: usize,
) -> __m256 {
    match DTYPE {
        0 => _mm256_loadu_ps(f32s.as_ptr().add(off)),
        1 => _mm256_cvtph_ps(_mm_loadu_si128(halves.as_ptr().add(off).cast())),
        _ => _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            ints.as_ptr().add(off).cast(),
        ))),
    }
}

fn quantize_vec_q8(src: &[f32], out: &mut [i8]) -> f32 {
    let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = amax / 127.0;
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    for (&x, dst) in src.iter().zip(out) {
        let q = (x * inv).round() as i32;
        *dst = q.clamp(-127, 127) as i8;
    }
    scale
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32(&mut self) -> f32 {
            (self.next() as f32 / u32::MAX as f32) * 1.0 - 0.5
        }
    }

    fn scalar_attention_reference(
        cache: &KvCache,
        layer: usize,
        kv_head: usize,
        seq_len: usize,
        start_pos: usize,
        q: &[f32],
        scale: f32,
    ) -> Vec<f32> {
        let hd = cache.head_dim;
        let slot0 = (layer * cache.n_head_kv + kv_head) * cache.max_seq;
        let mut scores = Vec::with_capacity(seq_len - start_pos);
        for pos in start_pos..seq_len {
            let slot = slot0 + pos;
            let mut dot = 0.0f32;
            for (d, &q) in q.iter().enumerate() {
                dot += q * cache.read_element(slot, d).0;
            }
            scores.push(dot * scale);
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
        let norm = weights.iter().sum::<f32>();
        let mut out = vec![0.0f32; hd];
        for (i, pos) in (start_pos..seq_len).enumerate() {
            if weights[i] == 0.0 {
                continue;
            }
            let slot = slot0 + pos;
            for (d, value) in out.iter_mut().enumerate() {
                *value += weights[i] * cache.read_element(slot, d).1 / norm;
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_attention_ignores_negative_infinity_scores() {
        if !crate::quant::has_avx2_fma_f16c() {
            return;
        }

        const HD: usize = 64;
        let mut cache = KvCache::new(1, 1, HD, 3, KvDtype::F32);
        let q = [1.0; HD];
        let mut masked_key = [0.0; HD];
        masked_key[0] = f32::NEG_INFINITY;
        cache.append(0, 0, &[0.0; HD], &[2.0; HD]);
        // An infinite value exposes any arithmetic on the zero-weight row.
        cache.append(0, 1, &masked_key, &[f32::INFINITY; HD]);
        cache.append(0, 2, &[0.0; HD], &[4.0; HD]);

        let expected = scalar_attention_reference(&cache, 0, 0, 3, 0, &q, 1.0);
        let mut out = [0.0; HD];
        let mut importance = Vec::new();
        unsafe {
            cache.attend_head_avx2::<0, HD>((0, 0, 3, 0), &q, 1.0, &mut out, |pos, inc| {
                importance.push((pos, inc));
            });
        }
        assert_eq!(out.as_slice(), expected);
        assert_eq!(importance, [(0, 256), (2, 256)]);
    }

    #[test]
    fn avx2_attention_matches_scalar_reference_for_all_cpu_kv_dtypes() {
        let hd = 128usize;
        let seq_len = 80usize;
        let start_pos = 5usize;
        let scale = 1.0 / (hd as f32).sqrt();
        for dtype in [KvDtype::F32, KvDtype::F16, KvDtype::Q8_0] {
            let mut rng = Lcg(0x5eed + dtype as u64);
            let mut cache = KvCache::new(1, 1, hd, 96, dtype);
            for pos in 0..seq_len {
                let k: Vec<f32> = (0..hd).map(|_| rng.f32()).collect();
                let v: Vec<f32> = (0..hd).map(|_| rng.f32()).collect();
                cache.append(0, pos, &k, &v);
            }
            let q: Vec<f32> = (0..hd).map(|_| rng.f32()).collect();
            let expected = scalar_attention_reference(&cache, 0, 0, seq_len, start_pos, &q, scale);
            let mut out = vec![f32::NAN; hd];
            cache.flash_attend_head(0, 0, seq_len, start_pos, &q, scale, &mut out);
            for (d, (&got, &expected)) in out.iter().zip(&expected).enumerate() {
                assert!(
                    (got - expected).abs() <= 1e-4,
                    "{dtype:?} dim {d}: {got} vs {expected}"
                );
            }
        }
    }
}
