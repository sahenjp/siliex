use std::cmp::Ordering;
use std::f64::consts::{LN_2, LOG2_E};

use crate::types::SampleParams;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mirostat {
    #[default]
    Disabled,
    V1,
    V2,
}

#[derive(Clone, Copy, Debug)]
pub struct SamplerConfig {
    /// Probability mass retained by local typicality. A value of 1 disables it.
    pub typical_p: f32,
    pub mirostat: Mirostat,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            typical_p: 1.0,
            mirostat: Mirostat::Disabled,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
        }
    }
}

pub struct Sampler {
    params: SampleParams,
    config: SamplerConfig,
    mirostat_mu: f64,
    rng_state: u64,
    candidates: Vec<(f32, u32)>,
    penalty_counts: Vec<u32>,
    penalty_touched: Vec<u32>,
}

impl Sampler {
    pub fn new(params: SampleParams) -> Self {
        Self::with_config(params, SamplerConfig::default())
    }

    pub fn with_config(params: SampleParams, config: SamplerConfig) -> Self {
        let seed = if params.seed != 0 {
            params.seed
        } else {
            0x9e37_79b9_7f4a_7c15
        };
        Self {
            params,
            config,
            mirostat_mu: 2.0 * f64::from(config.mirostat_tau),
            rng_state: seed,
            candidates: Vec::new(),
            penalty_counts: Vec::new(),
            penalty_touched: Vec::new(),
        }
    }

    pub fn params(&self) -> &SampleParams {
        &self.params
    }
    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0
    }
    /// Greedy without local typicality or Mirostat, i.e. `sample` reduces to
    /// penalities plus argmax and can run as a device-side id reduction.
    pub fn plain_greedy(&self) -> bool {
        self.is_greedy()
            && !(self.config.mirostat == Mirostat::Disabled
                && (0.0..1.0).contains(&self.config.typical_p))
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        let n = logits.len();
        if n == 0 {
            return 0;
        }

        if !history.is_empty()
            && (self.params.repeat_penalty != 1.0
                || self.params.frequency_penalty != 0.0
                || self.params.presence_penalty != 0.0)
        {
            let window = if self.params.repeat_last_n > 0 {
                self.params.repeat_last_n as usize
            } else {
                history.len()
            };
            let start = history.len().saturating_sub(window);
            if self.penalty_counts.len() < n {
                self.penalty_counts.resize(n, 0);
            }
            self.penalty_touched.clear();
            for &tok in &history[start..] {
                let idx = tok as usize;
                if idx < n {
                    if self.penalty_counts[idx] == 0 {
                        self.penalty_touched.push(tok);
                    }
                    self.penalty_counts[idx] += 1;
                }
            }
            for i in 0..self.penalty_touched.len() {
                let tok = self.penalty_touched[i];
                let idx = tok as usize;
                let cnt = self.penalty_counts[idx];
                self.penalty_counts[idx] = 0;
                let l = &mut logits[idx];
                if !l.is_finite() {
                    continue;
                }
                let original = *l;
                if self.params.repeat_penalty != 1.0 {
                    *l = if *l > 0.0 {
                        *l / self.params.repeat_penalty
                    } else {
                        *l * self.params.repeat_penalty
                    };
                }
                *l -= self.params.frequency_penalty * cnt as f32 + self.params.presence_penalty;
                if !l.is_finite() {
                    *l = if l.is_nan() {
                        original
                    } else {
                        l.clamp(f32::MIN, f32::MAX)
                    };
                }
            }
        }

        let top_token = Self::argmax(logits);
        if self.config.mirostat == Mirostat::Disabled && (0.0..1.0).contains(&self.config.typical_p)
        {
            return self.sample_typical(logits, top_token);
        }
        if self.is_greedy() {
            return top_token;
        }

        let inv_temp = 1.0 / self.params.temperature;
        if !inv_temp.is_finite()
            || inv_temp == 0.0
            || !(logits[top_token as usize] * inv_temp).is_finite()
        {
            return top_token;
        }
        for l in logits.iter_mut() {
            *l *= inv_temp;
        }

        self.collect_candidates(logits);
        if self.candidates.is_empty() {
            return top_token;
        }
        if self.config.mirostat != Mirostat::Disabled {
            return self.sample_mirostat(logits.len());
        }
        self.limit_top_k();

        let mut top_logit = self.candidates[0].0;
        for &(v, _) in &self.candidates[1..] {
            top_logit = top_logit.max(v);
        }
        let mut softmax_sum = 0.0f32;
        for &(v, _) in &self.candidates {
            softmax_sum += (v - top_logit).exp();
        }
        if softmax_sum <= 0.0 || !softmax_sum.is_finite() {
            return top_token;
        }

        if self.params.min_p > 0.0 && self.candidates.len() > 1 {
            // Since exp(top_logit - top_logit) == 1, the normalized min_p
            // threshold is a single-pass logit cutoff before sorting.
            let min_logit = top_logit + self.params.min_p.ln();
            self.candidates.retain(|&(v, _)| v >= min_logit);
        }

        self.candidates.sort_unstable_by(Self::compare_candidates);
        for c in self.candidates.iter_mut() {
            c.0 = (c.0 - top_logit).exp() / softmax_sum;
        }

        if self.params.top_p > 0.0 && self.params.top_p < 1.0 && self.candidates.len() > 1 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            while keep < self.candidates.len() {
                cum += self.candidates[keep].0;
                keep += 1;
                if cum >= self.params.top_p {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
        }

        let sum = self.candidates.iter().map(|c| c.0).sum();
        self.draw_candidate(sum).map_or(top_token, |(_, id)| id)
    }

    fn collect_candidates(&mut self, logits: &[f32]) {
        self.candidates.clear();
        self.candidates.extend(
            logits
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .map(|(i, &v)| (v, i as u32)),
        );
    }

    fn compare_candidates(a: &(f32, u32), b: &(f32, u32)) -> Ordering {
        b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
    }

    fn limit_top_k(&mut self) {
        if self.params.top_k > 0 && (self.params.top_k as usize) < self.candidates.len() {
            let top_k = self.params.top_k as usize;
            self.candidates
                .select_nth_unstable_by(top_k - 1, Self::compare_candidates);
            self.candidates.truncate(top_k);
        }
    }

    fn draw_candidate(&mut self, sum: f32) -> Option<(f32, u32)> {
        let r = self.next_f32() * sum;
        let mut acc = 0.0f32;
        for &(weight, id) in &self.candidates {
            acc += weight;
            if weight > 0.0 && acc >= r {
                return Some((weight, id));
            }
        }
        self.candidates.last().copied()
    }

    fn log_normalizer(&self, peak: f64) -> f64 {
        self.candidates
            .iter()
            .map(|&(l, _)| (f64::from(l) - peak).exp())
            .sum::<f64>()
            .ln()
    }

    fn sample_typical(&mut self, logits: &[f32], top_token: u32) -> u32 {
        let peak = f64::from(logits[top_token as usize]);
        if !peak.is_finite() {
            return top_token;
        }
        self.collect_candidates(logits);
        self.limit_top_k();

        // Typicality, top-p, and min-p use the untempered distribution.
        let log_sum = self.log_normalizer(peak);
        let log_prob = |l: f32| f64::from(l) - peak - log_sum;
        let entropy: f64 = self
            .candidates
            .iter()
            .map(|&(l, _)| {
                let log_p = log_prob(l);
                -log_p.exp() * log_p
            })
            .sum();
        self.candidates.sort_unstable_by(|a, b| {
            (log_prob(a.0) + entropy)
                .abs()
                .total_cmp(&(log_prob(b.0) + entropy).abs())
                .then_with(|| Self::compare_candidates(a, b))
        });
        let mut mass = 0.0;
        let keep = self.candidates.iter().position(|&(l, _)| {
            mass += log_prob(l).exp();
            mass > f64::from(self.config.typical_p)
        });
        if let Some(i) = keep {
            self.candidates.truncate(i + 1);
        }
        self.candidates.sort_unstable_by(Self::compare_candidates);

        let peak = f64::from(self.candidates[0].0);
        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let threshold = self.log_normalizer(peak).exp() * f64::from(self.params.top_p);
            let mut mass = 0.0;
            let keep = self.candidates.iter().position(|&(l, _)| {
                mass += (f64::from(l) - peak).exp();
                mass >= threshold
            });
            if let Some(i) = keep {
                self.candidates.truncate(i + 1);
            }
        }
        if self.params.min_p > 0.0 {
            let min_logit = peak + f64::from(self.params.min_p).ln();
            let keep = self
                .candidates
                .partition_point(|&(l, _)| f64::from(l) >= min_logit);
            self.candidates.truncate(keep.max(1));
        }
        let greedy = self.candidates[0].1;
        let temperature = f64::from(self.params.temperature);
        if temperature <= 0.0 || !temperature.is_finite() {
            return greedy;
        }
        let sum = self.exponentiate_candidates(peak, temperature);
        self.draw_candidate(sum).map_or(greedy, |(_, id)| id)
    }

    fn sample_mirostat(&mut self, vocab_size: usize) -> u32 {
        self.candidates.sort_unstable_by(Self::compare_candidates);
        let peak = f64::from(self.candidates[0].0);
        let keep = match self.config.mirostat {
            Mirostat::V1 => {
                // Estimate the Zipf exponent from the top 100 logits. Logit differences
                // are log-probability ratios and avoid softmax underflow.
                let mut sum_tb = 0.0;
                let mut sum_tt = 0.0;
                for (i, pair) in self.candidates.windows(2).take(99).enumerate() {
                    let t = (1.0 / (i + 1) as f64).ln_1p();
                    sum_tb += t * (f64::from(pair[0].0) - f64::from(pair[1].0));
                    sum_tt += t * t;
                }
                if sum_tb > 0.0 {
                    let slope = sum_tb / sum_tt;
                    let epsilon = slope - 1.0;
                    let log_vocab = (vocab_size as f64).ln();
                    let ratio = if epsilon == 0.0 {
                        1.0 / log_vocab
                    } else {
                        epsilon / -(-epsilon * log_vocab).exp_m1()
                    };
                    ((ratio.ln() + self.mirostat_mu * LN_2) / slope).exp() as usize
                } else {
                    1
                }
            }
            Mirostat::V2 => {
                let log_sum = self.log_normalizer(peak);
                self.candidates.partition_point(|&(l, _)| {
                    (peak - f64::from(l) + log_sum) * LOG2_E <= self.mirostat_mu
                })
            }
            Mirostat::Disabled => unreachable!(),
        };
        self.candidates.truncate(keep.max(1));
        let sum = self.exponentiate_candidates(peak, 1.0);
        let (weight, token) = self
            .draw_candidate(sum)
            .expect("retained Mirostat candidate");
        let surprise = f64::from(sum).log2() - f64::from(weight).log2();
        self.mirostat_mu -=
            f64::from(self.config.mirostat_eta) * (surprise - f64::from(self.config.mirostat_tau));
        token
    }

    fn exponentiate_candidates(&mut self, peak: f64, temperature: f64) -> f32 {
        self.candidates
            .iter_mut()
            .map(|(l, _)| {
                *l = ((f64::from(*l) - peak) / temperature).exp() as f32;
                *l
            })
            .sum()
    }

    pub fn argmax(logits: &[f32]) -> u32 {
        #[cfg(target_arch = "x86_64")]
        if logits.len() >= 128 && crate::quant::has_avx2_fma_f16c() {
            return unsafe { argmax_avx2(logits) };
        }
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        best_id
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let hi = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as u32;
        hi as f32 * (1.0 / 16_777_216.0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn argmax_avx2(logits: &[f32]) -> u32 {
    use std::arch::x86_64::*;

    let floor = f32::NEG_INFINITY;
    let mut max = [_mm256_set1_ps(floor); 4];
    let (batches, tail) = logits.as_chunks::<32>();
    for batch in batches {
        for (i, best) in max.iter_mut().enumerate() {
            // MAXPS selects the second operand for NaNs, so ignore any NaN logit.
            *best = _mm256_max_ps(_mm256_loadu_ps(batch.as_ptr().add(i * 8)), *best);
        }
    }
    let max = _mm256_max_ps(_mm256_max_ps(max[0], max[1]), _mm256_max_ps(max[2], max[3]));
    let mut lanes = [0.0; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), max);
    let peak = lanes
        .into_iter()
        .chain(tail.iter().copied())
        .fold(floor, f32::max);
    if peak == floor {
        return 0;
    }

    // Return the first index at the maximum, as the scalar loop does.
    let peak8 = _mm256_set1_ps(peak);
    let (chunks, tail) = logits.as_chunks::<8>();
    for (base, chunk) in chunks.iter().enumerate() {
        let equal = _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(chunk.as_ptr()), peak8);
        let mask = _mm256_movemask_ps(equal) as u32;
        if mask != 0 {
            return (base * 8 + mask.trailing_zeros() as usize) as u32;
        }
    }
    tail.iter()
        .position(|&x| x == peak)
        .map_or(0, |i| (logits.len() - tail.len() + i) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SampleParams;
    use std::collections::HashMap;

    fn reference_sample(
        params: SampleParams,
        logits: &mut [f32],
        history: &[u32],
        rng_state: &mut u64,
    ) -> u32 {
        let n = logits.len();
        if !history.is_empty()
            && (params.repeat_penalty != 1.0
                || params.frequency_penalty != 0.0
                || params.presence_penalty != 0.0)
        {
            let window = if params.repeat_last_n > 0 {
                params.repeat_last_n as usize
            } else {
                history.len()
            };
            let start = history.len().saturating_sub(window);
            let mut counts = HashMap::<u32, usize>::new();
            for &tok in &history[start..] {
                *counts.entry(tok).or_insert(0) += 1;
            }
            for (tok, cnt) in counts {
                if tok as usize >= n {
                    continue;
                }
                let l = &mut logits[tok as usize];
                if params.repeat_penalty != 1.0 {
                    *l = if *l > 0.0 {
                        *l / params.repeat_penalty
                    } else {
                        *l * params.repeat_penalty
                    };
                }
                *l -= params.frequency_penalty * cnt as f32 + params.presence_penalty;
            }
        }
        if params.temperature <= 0.0 {
            return Sampler::argmax(logits);
        }
        let inv_temp = 1.0 / params.temperature;
        for l in logits.iter_mut() {
            *l *= inv_temp;
        }
        let mut cand: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (v, i as u32))
            .collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        if params.top_k > 0 && (params.top_k as usize) < cand.len() {
            cand.truncate(params.top_k as usize);
        }
        let top_logit = cand[0].0;
        let mut sum = 0.0f32;
        for c in cand.iter_mut() {
            c.0 = (c.0 - top_logit).exp();
            sum += c.0;
        }
        for c in cand.iter_mut() {
            c.0 /= sum;
        }
        if params.min_p > 0.0 && cand.len() > 1 {
            let thresh = cand[0].0 * params.min_p;
            let mut keep = 1usize;
            while keep < cand.len() && cand[keep].0 >= thresh {
                keep += 1;
            }
            cand.truncate(keep);
        }
        if params.top_p > 0.0 && params.top_p < 1.0 && cand.len() > 1 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            while keep < cand.len() {
                cum += cand[keep].0;
                keep += 1;
                if cum >= params.top_p {
                    break;
                }
            }
            cand.truncate(keep.max(1));
        }
        let final_sum: f32 = cand.iter().map(|c| c.0).sum();
        let mut x = *rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *rng_state = x;
        let hi = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as u32;
        let r = hi as f32 * (1.0 / 16_777_216.0) * final_sum;
        let mut acc = 0.0f32;
        for c in &cand {
            acc += c.0;
            if acc >= r {
                return c.1;
            }
        }
        cand.last().map(|c| c.1).unwrap_or(0)
    }

    #[test]
    fn optimized_sampler_matches_reference_and_reuses_scratch() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as f32 / u32::MAX as f32) * 12.0 - 6.0
        };
        for (n, top_k, min_p, top_p) in [
            (257usize, 40, 0.05, 0.9),
            (2048, 8, 0.1, 0.8),
            (4096, 0, 0.05, 0.95),
            (1024, 17, 0.0, 1.0),
        ] {
            let params = SampleParams {
                temperature: 0.73,
                top_k,
                top_p,
                min_p,
                repeat_penalty: 1.07,
                repeat_last_n: 9,
                frequency_penalty: 0.01,
                presence_penalty: 0.02,
                seed: 99,
            };
            let original: Vec<f32> = (0..n).map(|_| next()).collect();
            let history = vec![3u32, 7, 3, 19, usize::MAX as u32, 7, 3];
            let mut a = original.clone();
            let mut b = original.clone();
            let mut sampler = Sampler::new(params.clone());
            let mut rng = 99;
            let expected = reference_sample(params, &mut b, &history, &mut rng);
            let got = sampler.sample(&mut a, &history);
            assert_eq!(
                got, expected,
                "n={n} top_k={top_k} min_p={min_p} top_p={top_p}"
            );
            assert_eq!(a, b);
            let cap = sampler.candidates.capacity();
            assert!(cap >= n);
            let mut again = original.clone();
            sampler.sample(&mut again, &history);
            assert_eq!(sampler.candidates.capacity(), cap);
        }
    }

    #[test]
    fn empty_filters_and_temperature_overflow_fall_back_to_top_one() {
        for (temperature, min_p) in [(1.0, 1.5), (f32::MIN_POSITIVE, 0.0)] {
            let mut sampler = Sampler::new(SampleParams {
                temperature,
                min_p,
                ..SampleParams::default()
            });
            assert_eq!(sampler.sample(&mut [1.0, 5.0, 3.0], &[]), 1);
        }
    }

    #[test]
    fn penalties_keep_masked_logits_unavailable() {
        let mut sampler = Sampler::new(SampleParams {
            temperature: 0.0,
            repeat_penalty: -2.0,
            frequency_penalty: f32::MAX,
            ..SampleParams::default()
        });
        let mut logits = [f32::NEG_INFINITY, 5.0];
        assert_eq!(sampler.sample(&mut logits, &[0, 1, 1]), 1);
        assert_eq!(logits[0], f32::NEG_INFINITY);
    }

    #[test]
    fn typicality_uses_surprise_before_temperature() {
        let params = SampleParams {
            temperature: 0.05,
            top_k: 0,
            top_p: 0.6,
            min_p: 0.8,
            ..SampleParams::default()
        };
        let logits = [
            0.55_f32.ln(),
            0.35_f32.ln(),
            0.095_f32.ln(),
            0.005_f32.ln(),
            f32::NEG_INFINITY,
        ];
        // Token 1 is closest to the entropy. Its 0.35 mass exhausts a 0.3 budget.
        let mut sampler = Sampler::with_config(
            params.clone(),
            SamplerConfig {
                typical_p: 0.3,
                ..SamplerConfig::default()
            },
        );
        let mut input = logits;
        assert_eq!(sampler.sample(&mut input, &[]), 1);

        // With a 0.4 budget, token 0 is also retained and becomes top-p's first token.
        let mut sampler = Sampler::with_config(
            params,
            SamplerConfig {
                typical_p: 0.4,
                ..SamplerConfig::default()
            },
        );
        let mut input = logits;
        assert_eq!(sampler.sample(&mut input, &[]), 0);
        assert_eq!(sampler.candidates, [(1.0, 0)]);
    }

    #[test]
    fn mirostat_v1_estimates_zipf_cutoff_and_updates_mu() {
        let mut sampler = Sampler::with_config(
            SampleParams {
                temperature: 1.0,
                top_k: 1,
                top_p: 0.01,
                min_p: 0.99,
                ..SampleParams::default()
            },
            SamplerConfig {
                typical_p: 0.01,
                mirostat: Mirostat::V1,
                mirostat_tau: 2.0,
                mirostat_eta: 0.5,
            },
        );
        let mut logits = std::array::from_fn::<_, 8, _>(|i| -2.0 * ((i + 1) as f32).ln());
        let token = sampler.sample(&mut logits, &[]) as usize;
        // A slope of 2 and mu of 4 give floor(sqrt(16 / (1 - 1/8))) = 4.
        assert_eq!(sampler.candidates.len(), 4);
        assert!(token < 4);
        let sum: f64 = (1..=4).map(|rank| 1.0 / f64::from(rank * rank)).sum();
        let surprise = (sum * ((token + 1) as f64).powi(2)).log2();
        assert!((sampler.mirostat_mu - (4.0 - 0.5 * (surprise - 2.0))).abs() < 1e-6);
    }

    #[test]
    fn mirostat_v2_adapts_cutoff_across_tokens() {
        let mut sampler = Sampler::with_config(
            SampleParams {
                temperature: 1.0,
                top_k: 1,
                top_p: 0.01,
                min_p: 0.99,
                ..SampleParams::default()
            },
            SamplerConfig {
                typical_p: 0.01,
                mirostat: Mirostat::V2,
                mirostat_tau: 0.375,
                mirostat_eta: 1.0,
            },
        );
        let logits = [
            0.5_f32.ln(),
            0.25_f32.ln(),
            0.125_f32.ln(),
            0.125_f32.ln(),
            f32::NEG_INFINITY,
        ];
        for _ in 0..4 {
            let mut input = logits;
            assert_eq!(sampler.sample(&mut input, &[]), 0);
            assert_eq!(sampler.candidates, [(1.0, 0)]);
        }
        assert_eq!(sampler.mirostat_mu, 2.25);
        let mut input = logits;
        let token = sampler.sample(&mut input, &[]);
        assert_eq!(sampler.candidates, [(1.0, 0), (0.5, 1)]);
        let probability = if token == 0 { 2.0_f64 / 3.0 } else { 1.0 / 3.0 };
        assert!((sampler.mirostat_mu - (2.25 + 0.375 + probability.log2())).abs() < 1e-6);
    }

    #[test]
    fn mirostat_keeps_a_single_unmasked_token_and_supports_greedy_temperature() {
        for mirostat in [Mirostat::V1, Mirostat::V2] {
            let config = SamplerConfig {
                mirostat,
                ..SamplerConfig::default()
            };
            let params = SampleParams {
                temperature: 1.0,
                ..SampleParams::default()
            };
            let mut sampler = Sampler::with_config(params, config);
            assert_eq!(
                sampler.sample(&mut [f32::NEG_INFINITY, 1.0, f32::NAN], &[]),
                1
            );
            assert!(sampler.mirostat_mu.is_finite());

            let params = SampleParams {
                temperature: 0.0,
                ..SampleParams::default()
            };
            let mut sampler = Sampler::with_config(params, config);
            let initial_mu = sampler.mirostat_mu;
            assert_eq!(sampler.sample(&mut [0.0, 1.0], &[]), 1);
            assert_eq!(sampler.mirostat_mu, initial_mu);
        }
    }

    #[test]
    fn greedy_and_penalties_match_reference() {
        let params = SampleParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            frequency_penalty: 0.25,
            presence_penalty: 0.5,
            repeat_last_n: 4,
            ..SampleParams::default()
        };
        let original = vec![1.0, -2.0, 4.0, 4.0, 0.5, -1.0];
        let history = vec![2u32, 3, 2, 5];
        let mut a = original.clone();
        let mut b = original.clone();
        let mut sampler = Sampler::new(params.clone());
        let mut rng = 42;
        assert_eq!(
            sampler.sample(&mut a, &history),
            reference_sample(params, &mut b, &history, &mut rng)
        );
        assert_eq!(a, b);
    }
}
