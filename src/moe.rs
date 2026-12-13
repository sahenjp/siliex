use crate::types::TensorView;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert: usize,
}

impl ExpertKey {
    pub fn new(layer: usize, expert: usize) -> Self {
        Self { layer, expert }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MoeCacheTelemetry {
    pub hits: usize,
    pub misses: usize,
    pub evictions: usize,
    pub resident: usize,
    pub resident_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct CacheAccess {
    pub hot: bool,
    pub evicted: [ExpertKey; 8],
    pub evicted_len: usize,
}

struct CacheEntry {
    bytes: usize,
    frequency: u64,
    last_access: u64,
}

/// Adaptive hot-expert residency policy. Frequency is the primary eviction
/// key and recency breaks ties, combining LFU robustness with LRU behavior for
/// shifting expert-working sets. The cache itself is policy-only; the
/// transformer performs the matching device pin/evict operations.
pub struct MoeExpertCache {
    budget_bytes: usize,
    resident_bytes: usize,
    entries: HashMap<ExpertKey, CacheEntry>,
    hits: usize,
    misses: usize,
    evictions: usize,
    clock: u64,
}

impl MoeExpertCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            resident_bytes: 0,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
            clock: 0,
        }
    }

    pub fn access(&mut self, key: ExpertKey, bytes: usize) -> CacheAccess {
        self.clock = self.clock.wrapping_add(1);
        let mut out = CacheAccess {
            hot: false,
            evicted: [ExpertKey::new(0, 0); 8],
            evicted_len: 0,
        };
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.frequency = entry.frequency.saturating_add(1);
            entry.last_access = self.clock;
            self.hits += 1;
            out.hot = true;
            return out;
        }
        self.misses += 1;
        if bytes == 0 || bytes > self.budget_bytes {
            return out;
        }
        while self.resident_bytes.saturating_add(bytes) > self.budget_bytes {
            let Some((&victim, _)) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| (entry.frequency, entry.last_access))
            else {
                break;
            };
            if out.evicted_len < out.evicted.len() {
                out.evicted[out.evicted_len] = victim;
                out.evicted_len += 1;
            }
            if let Some(entry) = self.entries.remove(&victim) {
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
                self.evictions += 1;
            }
        }
        self.entries.insert(
            key,
            CacheEntry {
                bytes,
                frequency: 1,
                last_access: self.clock,
            },
        );
        self.resident_bytes = self.resident_bytes.saturating_add(bytes);
        // A miss is serviced from mmap/CPU on this access. Residency is
        // installed for subsequent accesses, so this access itself is cold.
        out.hot = false;
        out
    }

    pub fn telemetry(&self) -> MoeCacheTelemetry {
        MoeCacheTelemetry {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            resident: self.entries.len(),
            resident_bytes: self.resident_bytes,
        }
    }
}

/// Renormalized softmax over the largest `k` router logits. The result is
/// sorted by descending router weight and sums to one within roundoff.
pub fn topk_softmax(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(k.min(logits.len()));
    let Some((&first, _)) = order.split_first() else {
        return Vec::new();
    };
    let max = logits[first];
    let mut sum = 0.0f32;
    let mut out = Vec::with_capacity(order.len());
    for idx in order {
        let w = (logits[idx] - max).exp();
        sum += w;
        out.push((idx, w));
    }
    if sum > 0.0 {
        for (_, w) in &mut out {
            *w /= sum;
        }
    }
    out
}

pub struct MoeExpertWeights {
    pub gate: TensorView,
    pub up: TensorView,
    pub down: TensorView,
}

pub struct MoeLayerWeights {
    pub router: TensorView,
    pub experts: Vec<MoeExpertWeights>,
    pub shared_gate: Option<TensorView>,
    pub shared_up: Option<TensorView>,
    pub shared_down: Option<TensorView>,
}

impl MoeExpertWeights {
    pub fn bytes(&self) -> usize {
        self.gate
            .n_bytes()
            .saturating_add(self.up.n_bytes())
            .saturating_add(self.down.n_bytes())
    }
}
