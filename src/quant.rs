// Index arithmetic identifies SIMD lanes and offsets within quantized blocks.
#![allow(clippy::needless_range_loop)]

use crate::types::{DType, Result, VortexError};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
#[path = "quant_vnni.rs"]
mod vnni;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[path = "quant_neon.rs"]
mod neon;

pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_BYTES: usize = 210;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct ActQ8_0 {
    pub d: f32,
    pub bsum: i32,
    pub qs: [i8; 32],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ8_K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl BlockQ8_K {
    pub(crate) const ZERO: Self = Self {
        d: 0.0,
        qs: [0; 256],
        bsums: [0; 16],
    };
}

#[inline]
pub fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let mut exp = ((h >> 10) & 0x1f) as u32;
    let mut mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 127 - 14;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp = exp.wrapping_sub(1);
            }
            mant &= 0x03ff;
            sign | (exp << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16_scalar(v: f32) -> u16 {
    let f = v.to_bits();
    let sign = (f >> 16) & 0x8000;
    let exp = (((f >> 23) & 0xff) as i32) - 127 + 15;
    let mant = f & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign as u16;
        }
        let mant = mant | 0x0080_0000;
        let shift = (14 - exp) as u32;
        return (sign | (mant >> shift)) as u16;
    }
    if exp >= 31 {
        return (sign | 0x7c00) as u16;
    }
    (sign | ((exp as u32) << 10) | (mant >> 13)) as u16
}

#[inline]
pub fn bf16_to_f32_scalar(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn read_u16_le(p: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([p[off], p[off + 1]])
}

#[inline]
fn read_f32_le(p: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([p[off], p[off + 1], p[off + 2], p[off + 3]])
}

#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn quantize_act_q8_0_into(src: &[f32], dst: &mut [ActQ8_0]) {
    let _profile = crate::cpu_profile::Timer::new("Quantize input");
    let nb = src.len() / 32;
    assert!(dst.len() >= nb, "q8_0 activation scratch too small");
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        unsafe { quantize_act_q8_0_avx2(src, &mut dst[..nb]) };
        return;
    }
    for b in 0..nb {
        let x = &src[b * 32..b * 32 + 32];
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        dst[b].d = d;
        let mut bsum = 0i32;
        for i in 0..32 {
            let mut v = (x[i] * id).round() as i32;
            v = v.clamp(-127, 127);
            dst[b].qs[i] = v as i8;
            bsum += v;
        }
        dst[b].bsum = bsum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize_act_q8_0_avx2(src: &[f32], dst: &mut [ActQ8_0]) {
    let magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let ones = _mm_set1_epi16(1);
    for (block, out) in src.as_chunks::<32>().0.iter().zip(dst) {
        let x = block.as_ptr();
        let mut max = _mm256_setzero_ps();
        for offset in (0..32).step_by(8) {
            max = _mm256_max_ps(
                _mm256_and_ps(_mm256_loadu_ps(x.add(offset)), magnitude),
                max,
            );
        }
        let max = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps::<1>(max));
        let max = _mm_max_ps(max, _mm_movehl_ps(max, max));
        let amax = _mm_cvtss_f32(_mm_max_ss(max, _mm_movehdup_ps(max)));
        out.d = amax / 127.0;
        let inv = _mm256_set1_ps(if amax > 0.0 { 127.0 / amax } else { 0.0 });

        let mut sum = _mm_setzero_si128();
        for half in 0..2 {
            let offset = half * 16;
            let q0 = quantize_k_lanes(_mm256_mul_ps(_mm256_loadu_ps(x.add(offset)), inv));
            let q1 = quantize_k_lanes(_mm256_mul_ps(
                _mm256_loadu_ps(x.add(offset + 8)),
                inv,
            ));
            let lo = _mm_packs_epi32(
                _mm256_castsi256_si128(q0),
                _mm256_extracti128_si256::<1>(q0),
            );
            let hi = _mm_packs_epi32(
                _mm256_castsi256_si128(q1),
                _mm256_extracti128_si256::<1>(q1),
            );
            let packed = _mm_packs_epi16(lo, hi);
            _mm_storeu_si128(out.qs.as_mut_ptr().add(offset).cast(), packed);
            sum = _mm_add_epi32(sum, _mm_madd_epi16(lo, ones));
            sum = _mm_add_epi32(sum, _mm_madd_epi16(hi, ones));
        }
        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0x4e>(sum));
        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0xb1>(sum));
        out.bsum = _mm_cvtsi128_si32(sum);
    }
}

pub fn quantize_act_q8_0(src: &[f32]) -> Vec<ActQ8_0> {
    let mut dst = vec![
        ActQ8_0 {
            d: 0.0,
            bsum: 0,
            qs: [0; 32]
        };
        src.len() / 32
    ];
    quantize_act_q8_0_into(src, &mut dst);
    dst
}

pub fn quantize_act_q8_k_into(src: &[f32], dst: &mut [BlockQ8_K]) {
    let _profile = crate::cpu_profile::Timer::new("Quantize input");
    let nb = src.len() / 256;
    assert!(dst.len() >= nb, "q8_K activation scratch too small");
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        unsafe { quantize_act_q8_k_avx2(src, &mut dst[..nb]) };
        return;
    }
    for (x, out) in src.as_chunks::<256>().0.iter().zip(dst) {
        quantize_q8_k_block_scalar(x, out);
    }
}

fn quantize_q8_k_block_scalar(x: &[f32], out: &mut BlockQ8_K) {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    out.d = amax / 127.0;
    for g in 0..16 {
        let mut sum = 0i16;
        for i in g * 16..(g + 1) * 16 {
            let q = ((x[i] * id).round() as i32).clamp(-127, 127);
            out.qs[i] = q as i8;
            sum += q as i16;
        }
        out.bsums[g] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn exp_ps(x: __m256) -> __m256 {
    // Range reduction with a split ln(2) keeps the remainder accurate.
    let limited = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-104.0)),
        _mm256_set1_ps(89.0),
    );
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        limited,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), limited);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-0.000_212_194_44), r);
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    for c in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let n = _mm256_cvttps_epi32(n);
    let normal = _mm256_min_epi32(
        _mm256_max_epi32(n, _mm256_set1_epi32(-126)),
        _mm256_set1_epi32(127),
    );
    let pow2 = |e| {
        _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            e,
            _mm256_set1_epi32(127),
        )))
    };
    let res = _mm256_mul_ps(
        _mm256_mul_ps(p, pow2(_mm256_sub_epi32(n, normal))),
        pow2(normal),
    );
    _mm256_blendv_ps(res, x, _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn silu_mul_ps(g: __m256, up: __m256) -> __m256 {
    let neg = _mm256_xor_ps(g, _mm256_set1_ps(-0.0));
    _mm256_mul_ps(
        _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0), exp_ps(neg))),
        up,
    )
}

pub(crate) fn silu_mul(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if gate.len() >= 8 && has_avx2_fma() {
        let n = gate.len() / 8 * 8;
        assert!(up.len() >= gate.len());
        unsafe { silu_mul_avx2(&mut gate[..n], &up[..n]) };
        return silu_mul_scalar(&mut gate[n..], &up[n..]);
    }
    silu_mul_scalar(gate, up);
}

fn silu_mul_scalar(gate: &mut [f32], up: &[f32]) {
    let len = gate.len();
    for (g, &u) in gate.iter_mut().zip(&up[..len]) {
        *g = (*g / (1.0 + (-*g).exp())) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_avx2(gate: &mut [f32], up: &[f32]) {
    for i in (0..gate.len()).step_by(8) {
        let g = gate.as_mut_ptr().add(i);
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        _mm256_storeu_ps(g, silu_mul_ps(_mm256_loadu_ps(g), u));
    }
}

pub(crate) fn silu_mul_q8_k(gate: &mut [f32; 256], up: &[f32; 256], out: &mut BlockQ8_K) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        unsafe { silu_mul_q8_k_avx2(gate, up, out) };
        return;
    }
    silu_mul_scalar(gate, up);
    quantize_q8_k_block_scalar(gate, out);
}

pub(crate) fn rms_scale(x: &[f32], eps: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 32 && has_avx2_fma() {
        let ss = unsafe { sum_squares_avx2(x) };
        return 1.0 / (ss / x.len() as f32 + eps).sqrt();
    }
    let ss: f32 = x.iter().map(|v| v * v).sum();
    1.0 / (ss / x.len() as f32 + eps).sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_squares_avx2(x: &[f32]) -> f32 {
    let (chunks, tail) = x.as_chunks::<32>();
    let mut sums = [_mm256_setzero_ps(); 4];
    let mut tail: f32 = tail.iter().map(|v| v * v).sum();
    for chunk in chunks {
        for (i, sum) in sums.iter_mut().enumerate() {
            let v = _mm256_loadu_ps(chunk.as_ptr().add(i * 8));
            *sum = _mm256_fmadd_ps(v, v, *sum);
        }
    }
    tail += hsum256_ps(_mm256_add_ps(
        _mm256_add_ps(sums[0], sums[1]),
        _mm256_add_ps(sums[2], sums[3]),
    ));
    tail
}

pub(crate) fn rms_norm(out: &mut [f32], x: &[f32], weights: &[f32], eps: f32) {
    let scale = rms_scale(x, eps);
    let out = &mut out[..x.len()];
    let weights = &weights[..x.len()];
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 8 && has_avx2_fma() {
        unsafe { apply_rms_norm_avx2(out, Some(x), weights, scale) };
        return;
    }
    for ((out, &x), &weight) in out.iter_mut().zip(x).zip(weights) {
        *out = x * scale * weight;
    }
}

pub(crate) fn rms_norm_in_place(x: &mut [f32], weights: &[f32], eps: f32) {
    let scale = rms_scale(x, eps);
    let len = x.len().min(weights.len());
    #[cfg(target_arch = "x86_64")]
    if len >= 8 && has_avx2_fma() {
        unsafe { apply_rms_norm_avx2(&mut x[..len], None, &weights[..len], scale) };
        return;
    }
    for (value, &weight) in x[..len].iter_mut().zip(weights) {
        *value = *value * scale * weight;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_rms_norm_avx2(
    out: &mut [f32],
    input: Option<&[f32]>,
    weights: &[f32],
    scale: f32,
) {
    let dst = out.as_mut_ptr();
    let src = input.map_or(dst.cast_const(), <[f32]>::as_ptr);
    // The callers supply equal-length slices. In place, each vector is read
    // before it is overwritten.
    let vector_len = out.len() / 8 * 8;
    let scales = _mm256_set1_ps(scale);
    for i in (0..vector_len).step_by(8) {
        let values = _mm256_loadu_ps(src.add(i));
        let weights = _mm256_loadu_ps(weights.as_ptr().add(i));
        let values = _mm256_mul_ps(_mm256_mul_ps(values, scales), weights);
        _mm256_storeu_ps(dst.add(i), values);
    }
    for i in vector_len..out.len() {
        *dst.add(i) = *src.add(i) * scale * weights[i];
    }
}

pub(crate) fn vec_add(dst: &mut [f32], src: &[f32]) {
    let len = dst.len().min(src.len());
    let (dst, src) = (&mut dst[..len], &src[..len]);
    #[cfg(target_arch = "x86_64")]
    if len >= 8 && has_avx2_fma() {
        let vector_len = len / 8 * 8;
        let (dst_vec, dst_tail) = dst.split_at_mut(vector_len);
        let (src_vec, src_tail) = src.split_at(vector_len);
        unsafe { vec_add_avx2(dst_vec, src_vec) };
        return vec_add_scalar(dst_tail, src_tail);
    }
    vec_add_scalar(dst, src);
}

fn vec_add_scalar(dst: &mut [f32], src: &[f32]) {
    for (dst, &src) in dst.iter_mut().zip(src) {
        *dst += src;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_add_avx2(dst: &mut [f32], src: &[f32]) {
    for i in (0..dst.len()).step_by(8) {
        let dst = dst.as_mut_ptr().add(i);
        let src = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), src));
    }
}

pub(crate) fn rms_norm_q8_k(x: &[f32], weights: &[f32], eps: f32, dst: &mut [BlockQ8_K]) {
    let _profile = crate::cpu_profile::Timer::new("RMSNorm + quantize input");
    assert_eq!(x.len(), weights.len());
    assert_eq!(x.len(), dst.len() * 256);
    let scale = rms_scale(x, eps);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        unsafe { rms_norm_q8_k_avx2(x, weights, scale, dst) };
        return;
    }
    for ((x, weights), dst) in x.as_chunks::<256>().0.iter().zip(weights.as_chunks::<256>().0).zip(dst) {
        let normalized: [f32; 256] = std::array::from_fn(|i| x[i] * scale * weights[i]);
        quantize_q8_k_block_scalar(&normalized, dst);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rms_norm_q8_k_avx2(x: &[f32], weights: &[f32], scale: f32, dst: &mut [BlockQ8_K]) {
    let magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let scale = _mm256_set1_ps(scale);
    for ((x, weights), dst) in x.as_chunks::<256>().0.iter().zip(weights.as_chunks::<256>().0).zip(dst) {
        let mut normalized = [0.0; 256];
        let mut max = _mm256_setzero_ps();
        for i in (0..256).step_by(8) {
            let x = _mm256_loadu_ps(x.as_ptr().add(i));
            let w = _mm256_loadu_ps(weights.as_ptr().add(i));
            let v = _mm256_mul_ps(_mm256_mul_ps(x, scale), w);
            _mm256_storeu_ps(normalized.as_mut_ptr().add(i), v);
            max = _mm256_max_ps(_mm256_and_ps(v, magnitude), max);
        }
        store_q8_k_avx2(normalized.as_ptr(), max, dst);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn silu_mul_q8_k_avx2(gate: &mut [f32; 256], up: &[f32; 256], out: &mut BlockQ8_K) {
    let magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut max = _mm256_setzero_ps();
    for i in (0..256).step_by(8) {
        let g = gate.as_mut_ptr().add(i);
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        let activated = silu_mul_ps(_mm256_loadu_ps(g), u);
        _mm256_storeu_ps(g, activated);
        max = _mm256_max_ps(_mm256_and_ps(activated, magnitude), max);
    }
    store_q8_k_avx2(gate.as_ptr(), max, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize_act_q8_k_avx2(src: &[f32], dst: &mut [BlockQ8_K]) {
    let magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    for (block, out) in src.as_chunks::<256>().0.iter().zip(dst) {
        let x = block.as_ptr();
        let mut max0 = _mm256_setzero_ps();
        let mut max1 = _mm256_setzero_ps();
        let mut max2 = _mm256_setzero_ps();
        let mut max3 = _mm256_setzero_ps();
        for offset in (0..256).step_by(32) {
            max0 = _mm256_max_ps(
                _mm256_and_ps(_mm256_loadu_ps(x.add(offset)), magnitude),
                max0,
            );
            max1 = _mm256_max_ps(
                _mm256_and_ps(_mm256_loadu_ps(x.add(offset + 8)), magnitude),
                max1,
            );
            max2 = _mm256_max_ps(
                _mm256_and_ps(_mm256_loadu_ps(x.add(offset + 16)), magnitude),
                max2,
            );
            max3 = _mm256_max_ps(
                _mm256_and_ps(_mm256_loadu_ps(x.add(offset + 24)), magnitude),
                max3,
            );
        }
        let max = _mm256_max_ps(_mm256_max_ps(max0, max1), _mm256_max_ps(max2, max3));
        store_q8_k_avx2(x, max, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn store_q8_k_avx2(x: *const f32, max: __m256, out: &mut BlockQ8_K) {
    let ones = _mm_set1_epi16(1);
    let max = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps::<1>(max));
    let max = _mm_max_ps(max, _mm_movehl_ps(max, max));
    let amax = _mm_cvtss_f32(_mm_max_ss(max, _mm_movehdup_ps(max)));
    out.d = amax / 127.0;
    let inv = _mm256_set1_ps(if amax > 0.0 { 127.0 / amax } else { 0.0 });
    for group in 0..16 {
        let offset = group * 16;
        let q0 = quantize_k_lanes(_mm256_mul_ps(_mm256_loadu_ps(x.add(offset)), inv));
        let q1 = quantize_k_lanes(_mm256_mul_ps(_mm256_loadu_ps(x.add(offset + 8)), inv));
        let lo = _mm_packs_epi32(
            _mm256_castsi256_si128(q0),
            _mm256_extracti128_si256::<1>(q0),
        );
        let hi = _mm_packs_epi32(
            _mm256_castsi256_si128(q1),
            _mm256_extracti128_si256::<1>(q1),
        );
        let packed = _mm_packs_epi16(lo, hi);
        _mm_storeu_si128(out.qs.as_mut_ptr().add(offset).cast(), packed);
        let sum = _mm_add_epi32(_mm_madd_epi16(lo, ones), _mm_madd_epi16(hi, ones));
        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0x4e>(sum));
        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0xb1>(sum));
        out.bsums[group] = _mm_cvtsi128_si32(sum) as i16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn quantize_k_lanes(v: __m256) -> __m256i {
    // Match f32::round, including ties away from zero and NaN saturating to zero.
    let v = _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
    let sign = _mm256_set1_ps(-0.0);
    let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(v);
    let fraction = _mm256_andnot_ps(sign, _mm256_sub_ps(v, rounded));
    let needs_step = _mm256_cmp_ps::<_CMP_GE_OQ>(fraction, _mm256_set1_ps(0.5));
    let step = _mm256_or_ps(_mm256_set1_ps(1.0), _mm256_and_ps(v, sign));
    let rounded = _mm256_add_ps(rounded, _mm256_and_ps(needs_step, step));
    _mm256_cvttps_epi32(_mm256_min_ps(
        _mm256_max_ps(rounded, _mm256_set1_ps(-127.0)),
        _mm256_set1_ps(127.0),
    ))
}

pub fn quantize_act_q8_k(src: &[f32]) -> Vec<BlockQ8_K> {
    let mut dst = vec![
        BlockQ8_K {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16]
        };
        src.len() / 256
    ];
    quantize_act_q8_k_into(src, &mut dst);
    dst
}

#[inline]
fn q32_params(dtype: DType, block: &[u8]) -> (f32, f32, i32, u32, &[u8]) {
    let d = f16_to_f32_scalar(read_u16_le(block, 0));
    match dtype {
        DType::Q4_1 => (
            d,
            f16_to_f32_scalar(read_u16_le(block, 2)),
            0,
            0,
            &block[4..],
        ),
        DType::Q5_0 => (
            d,
            0.0,
            16,
            u32::from_le_bytes([block[2], block[3], block[4], block[5]]),
            &block[6..],
        ),
        DType::Q5_1 => (
            d,
            f16_to_f32_scalar(read_u16_le(block, 2)),
            0,
            u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
            &block[8..],
        ),
        _ => unreachable!(),
    }
}

#[inline]
fn q32_code(qs: &[u8], high: u32, i: usize) -> i32 {
    let low = (qs[i % 16] >> (4 * (i / 16))) & 15;
    low as i32 + (((high >> i) & 1) as i32) * 16
}

#[inline]
fn q3k_scale(block: &[u8], group: usize) -> i32 {
    let low = (block[96 + group % 8] >> (4 * (group / 8))) & 15;
    let high = (block[104 + group % 4] >> (2 * (group / 4))) & 3;
    (low | (high << 4)) as i32 - 32
}

#[inline]
fn qk_params<const Q2: bool>(block: &[u8]) -> (f32, f32, &[u8]) {
    if Q2 {
        (
            f16_to_f32_scalar(read_u16_le(block, 80)),
            f16_to_f32_scalar(read_u16_le(block, 82)),
            &block[16..80],
        )
    } else {
        (
            f16_to_f32_scalar(read_u16_le(block, 108)),
            0.0,
            &block[32..96],
        )
    }
}

#[inline]
fn qk_scale_min<const Q2: bool>(block: &[u8], group: usize) -> (i32, i32) {
    if Q2 {
        ((block[group] & 15) as i32, (block[group] >> 4) as i32)
    } else {
        (q3k_scale(block, group), 0)
    }
}

#[inline]
fn qk_code<const Q2: bool>(block: &[u8], qs: &[u8], group: usize, i: usize) -> i32 {
    let lane = group % 2 * 16 + i;
    let low = (qs[group / 8 * 32 + lane] >> (group % 8 / 2 * 2)) & 3;
    if Q2 {
        low as i32
    } else {
        low as i32
            - if block[lane] & (1 << (group / 2)) == 0 {
                4
            } else {
                0
            }
    }
}

fn dequantize_qk<const Q2: bool>(src: &[u8], dst: &mut [f32], block_bytes: usize) {
    for (block, values) in src.chunks_exact(block_bytes).zip(dst.as_chunks_mut::<256>().0) {
        let (d, dmin, qs) = qk_params::<Q2>(block);
        for (group, values) in values.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let (scale, min) = qk_scale_min::<Q2>(block, group);
            for (i, value) in values.iter_mut().enumerate() {
                *value = d * scale as f32 * qk_code::<Q2>(block, qs, group, i) as f32
                    - dmin * min as f32;
            }
        }
    }
}

pub fn dequantize_row(dtype: DType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n = dst.len();
    if !n.is_multiple_of(dtype.block_size()) {
        return Err(VortexError(format!("invalid {} tensor row length", dtype.name())));
    }
    match dtype {
        DType::F32 => {
            if src.len() < n * 4 {
                return Err(VortexError("short F32 tensor row".into()));
            }
            for i in 0..n {
                dst[i] = read_f32_le(src, i * 4);
            }
        }
        DType::F16 => {
            if src.len() < n * 2 {
                return Err(VortexError("short F16 tensor row".into()));
            }
            for i in 0..n {
                dst[i] = f16_to_f32_scalar(read_u16_le(src, i * 2));
            }
        }
        DType::BF16 => {
            if src.len() < n * 2 {
                return Err(VortexError("short BF16 tensor row".into()));
            }
            for i in 0..n {
                dst[i] = bf16_to_f32_scalar(read_u16_le(src, i * 2));
            }
        }
        DType::Q8_0 => {
            let nb = n / 32;
            if src.len() < nb * Q8_0_BLOCK_BYTES {
                return Err(VortexError("short Q8_0 tensor row".into()));
            }
            for b in 0..nb {
                let base = b * Q8_0_BLOCK_BYTES;
                let d = f16_to_f32_scalar(read_u16_le(src, base));
                for i in 0..32 {
                    dst[b * 32 + i] = d * (src[base + 2 + i] as i8) as f32;
                }
            }
        }
        DType::Q4_0 => {
            let nb = n / 32;
            if src.len() < nb * Q4_0_BLOCK_BYTES {
                return Err(VortexError("short Q4_0 tensor row".into()));
            }
            for b in 0..nb {
                let base = b * Q4_0_BLOCK_BYTES;
                let d = f16_to_f32_scalar(read_u16_le(src, base));
                for i in 0..16 {
                    let byte = src[base + 2 + i];
                    dst[b * 32 + i] = d * ((byte & 0x0f) as i32 - 8) as f32;
                    dst[b * 32 + i + 16] = d * ((byte >> 4) as i32 - 8) as f32;
                }
            }
        }
        DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Q2_K | DType::Q3_K => {
            let block_bytes = dtype.type_bytes();
            if src.len() < dtype.row_bytes(n) {
                return Err(VortexError(format!("invalid {} tensor row length", dtype.name())));
            }
            match dtype {
                DType::Q2_K => dequantize_qk::<true>(src, dst, block_bytes),
                DType::Q3_K => dequantize_qk::<false>(src, dst, block_bytes),
                _ => {
                    for (block, values) in src.chunks_exact(block_bytes).zip(dst.as_chunks_mut::<32>().0) {
                        let (d, m, zero, high, qs) = q32_params(dtype, block);
                        for (i, value) in values.iter_mut().enumerate() {
                            let scaled = d * (q32_code(qs, high, i) - zero) as f32;
                            *value = if dtype == DType::Q5_0 { scaled } else { scaled + m };
                        }
                    }
                }
            }
        }
        DType::Q4_K => {
            let nb = n / 256;
            if src.len() < nb * Q4_K_BLOCK_BYTES {
                return Err(VortexError("short Q4_K tensor row".into()));
            }
            for b in 0..nb {
                let base = b * Q4_K_BLOCK_BYTES;
                let d = f16_to_f32_scalar(read_u16_le(src, base));
                let dmin = f16_to_f32_scalar(read_u16_le(src, base + 2));
                let scales = &src[base + 4..base + 16];
                let qs = &src[base + 16..base + 144];
                for c in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(2 * c, scales);
                    let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
                    let d1 = d * sc0 as f32;
                    let min1 = dmin * m0 as f32;
                    let d2 = d * sc1 as f32;
                    let min2 = dmin * m1 as f32;
                    let q = &qs[32 * c..32 * c + 32];
                    for l in 0..32 {
                        dst[b * 256 + 64 * c + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                        dst[b * 256 + 64 * c + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                }
            }
        }
        DType::Q5_K => {
            let nb = n / 256;
            if src.len() < nb * Q5_K_BLOCK_BYTES {
                return Err(VortexError("short Q5_K tensor row".into()));
            }
            for b in 0..nb {
                let base = b * Q5_K_BLOCK_BYTES;
                let d = f16_to_f32_scalar(read_u16_le(src, base));
                let dmin = f16_to_f32_scalar(read_u16_le(src, base + 2));
                let scales = &src[base + 4..base + 16];
                let qh = &src[base + 16..base + 48];
                let qs = &src[base + 48..base + 176];
                for c in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(2 * c, scales);
                    let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
                    let d1 = d * sc0 as f32;
                    let min1 = dmin * m0 as f32;
                    let d2 = d * sc1 as f32;
                    let min2 = dmin * m1 as f32;
                    let ql = &qs[32 * c..32 * c + 32];
                    let u1 = 1u8 << (2 * c);
                    let u2 = 2u8 << (2 * c);
                    for l in 0..32 {
                        let v1 = (ql[l] & 0x0f) as i32 + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let v2 = (ql[l] >> 4) as i32 + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[b * 256 + 64 * c + l] = d1 * v1 as f32 - min1;
                        dst[b * 256 + 64 * c + 32 + l] = d2 * v2 as f32 - min2;
                    }
                }
            }
        }
        DType::Q6_K => {
            let nb = n / 256;
            if src.len() < nb * Q6_K_BLOCK_BYTES {
                return Err(VortexError("short Q6_K tensor row".into()));
            }
            for b in 0..nb {
                let base = b * Q6_K_BLOCK_BYTES;
                let d = f16_to_f32_scalar(read_u16_le(src, base + 208));
                let ql_all = &src[base..base + 128];
                let qh_all = &src[base + 128..base + 192];
                let sc_all = &src[base + 192..base + 208];
                for h in 0..2 {
                    let ql = &ql_all[64 * h..64 * h + 64];
                    let qh = &qh_all[32 * h..32 * h + 32];
                    let sc = &sc_all[8 * h..8 * h + 8];
                    let ybase = b * 256 + 128 * h;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                        dst[ybase + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        dst[ybase + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        dst[ybase + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        dst[ybase + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        DType::Q8_1 | DType::Q8_K => {
            if src.len() < dtype.row_bytes(n) {
                return Err(VortexError(format!("invalid {} tensor row length", dtype.name())));
            }
            for (block, values) in src
                .chunks_exact(dtype.type_bytes())
                .zip(dst.chunks_exact_mut(dtype.block_size()))
            {
                let d = q8_block_scale(dtype, block);
                for (value, &code) in values.iter_mut().zip(&block[4..]) {
                    *value = d * f32::from(code as i8);
                }
            }
        }
        DType::IQ2_XXS
        | DType::IQ2_XS
        | DType::IQ3_XXS
        | DType::IQ1_S
        | DType::IQ4_NL
        | DType::IQ3_S
        | DType::IQ2_S
        | DType::IQ4_XS
        | DType::IQ1_M
        | DType::TQ1_0
        | DType::TQ2_0
        | DType::MXFP4
        | DType::I8
        | DType::I16
        | DType::I32
        | DType::I64
        | DType::F64 => return crate::quant_iq::dequantize_row(dtype, src, dst),
        DType::Unknown => {
            return Err(VortexError(format!(
                "unsupported dequantize_row dtype: {}",
                dtype.name()
            )));
        }
    }
    Ok(())
}

#[inline]
fn q8_block_scale(dtype: DType, block: &[u8]) -> f32 {
    match dtype {
        DType::Q8_1 => f16_to_f32_scalar(read_u16_le(block, 0)),
        DType::Q8_K => read_f32_le(block, 0),
        _ => unreachable!(),
    }
}

pub(crate) fn vec_dot_float_input(dtype: DType, w: &[u8], x: &[f32]) -> f32 {
    match dtype {
        DType::F32 => vec_dot_f32_bytes(w, x, x.len()),
        DType::F16 => vec_dot_f16_bytes(w, x, x.len()),
        DType::BF16 => vec_dot_bf16_bytes(w, x, x.len()),
        DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::F64 => {
            crate::quant_iq::vec_dot_scalar_bytes(dtype, w, x)
        }
        DType::Q8_1 | DType::Q8_K => w
            .chunks_exact(dtype.type_bytes())
            .zip(x.chunks_exact(dtype.block_size()))
            .flat_map(|(block, act)| {
                let d = q8_block_scale(dtype, block);
                block[4..]
                    .iter()
                    .zip(act)
                    .map(move |(&q, &a)| (d * f32::from(q as i8)) * a)
            })
            .sum(),
        _ => unreachable!(),
    }
}

pub(crate) fn vec_dot_q256_extra(dtype: DType, w: &[u8], x: &[BlockQ8_K]) -> f32 {
    match dtype {
        DType::Q2_K => vec_dot_qk_extra::<true>(w, x),
        DType::Q3_K => vec_dot_qk_extra::<false>(w, x),
        _ => crate::quant_iq::vec_dot_q8_k(dtype, w, x),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2_fma_f16c() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| has_avx2_fma() && is_x86_feature_detected!("f16c"))
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx512_vnni() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && has_avx2_fma_f16c()
    })
}

#[cfg(all(test, not(target_arch = "x86_64")))]
pub(crate) fn has_avx2_fma_f16c() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn hsum256_ps(v: __m256) -> f32 {
    hsum128_ps(_mm_add_ps(
        _mm256_castps256_ps128(v),
        _mm256_extractf128_ps::<1>(v),
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let mut tmp = [0i32; 8];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v);
    tmp.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_i8_i8_avx2(x: __m256i, y: __m256i) -> __m256i {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    let p16 = _mm256_maddubs_epi16(ax, sy);
    _mm256_madd_epi16(p16, _mm256_set1_epi16(1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_u8_i8_avx2(u: __m256i, s: __m256i) -> __m256i {
    let p16 = _mm256_maddubs_epi16(u, s);
    _mm256_madd_epi16(p16, _mm256_set1_epi16(1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn f16_to_f32_fast(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_u32_le_unchecked(p: *const u8) -> u32 {
    u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum128_ps(v: __m128) -> f32 {
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    let v = _mm_add_ss(v, _mm_movehdup_ps(v));
    _mm_cvtss_f32(v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn scale_shuffle_k4(i: usize) -> __m256i {
    static K_SHUFFLE: [u8; 256] = [
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        6, 7, 6, 7, 6, 7, 6, 7, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10,
        11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13,
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12,
        13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    ];
    _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(32 * i) as *const __m256i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn scale_shuffle_q6(part: usize) -> __m256i {
    const SHUFFLES: [[u8; 32]; 4] = {
        let mut masks = [[0; 32]; 4];
        let mut part = 0;
        while part < 4 {
            let mut i = 0;
            while i < 32 {
                masks[part][i] = (part * 4 + (i / 16) * 2 + i % 2) as u8;
                i += 1;
            }
            part += 1;
        }
        masks
    };
    _mm256_loadu_si256(SHUFFLES.as_ptr().add(part).cast())
}

pub fn vec_dot_f32_bytes_scalar(a: &[u8], b: &[f32], n: usize) -> f32 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += read_f32_le(a, i * 4) * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_f32_bytes_avx2(a: &[u8], b: &[f32], n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let pa = a.as_ptr().add(i * 4) as *const f32;
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(8)),
            _mm256_loadu_ps(b.as_ptr().add(i + 8)),
            acc1,
        );
        i += 16;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += read_f32_le(a, i * 4) * b[i];
        i += 1;
    }
    sum
}

pub fn vec_dot_f32_bytes(a: &[u8], b: &[f32], n: usize) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        assert!(a.len() / 4 >= n && b.len() >= n);
        return unsafe { neon::dot_float::<false>(a, b, n) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_f32_bytes_avx2(a, b, n) };
    }
    vec_dot_f32_bytes_scalar(a, b, n)
}

pub fn vec_dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn vec_dot_f16_bytes_scalar(a: &[u8], b: &[f32], n: usize) -> f32 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += f16_to_f32_scalar(read_u16_le(a, i * 2)) * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_f16_bytes_avx2(a: &[u8], b: &[f32], n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let h0 = _mm_loadu_si128(a.as_ptr().add(i * 2) as *const __m128i);
        let h1 = _mm_loadu_si128(a.as_ptr().add((i + 8) * 2) as *const __m128i);
        let fa0 = _mm256_cvtph_ps(h0);
        let fa1 = _mm256_cvtph_ps(h1);
        acc0 = _mm256_fmadd_ps(fa0, _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(fa1, _mm256_loadu_ps(b.as_ptr().add(i + 8)), acc1);
        i += 16;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += f16_to_f32_scalar(read_u16_le(a, i * 2)) * b[i];
        i += 1;
    }
    sum
}

pub fn vec_dot_f16_bytes(a: &[u8], b: &[f32], n: usize) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        assert!(a.len() / 2 >= n && b.len() >= n);
        return unsafe { neon::dot_float::<true>(a, b, n) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_f16_bytes_avx2(a, b, n) };
    }
    vec_dot_f16_bytes_scalar(a, b, n)
}

pub fn vec_dot_bf16_bytes_scalar(a: &[u8], b: &[f32], n: usize) -> f32 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += bf16_to_f32_scalar(read_u16_le(a, i * 2)) * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_bf16_bytes_avx2(a: &[u8], b: &[f32], n: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let raw = _mm_loadu_si128(a.as_ptr().add(i * 2) as *const __m128i);
        let ext = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw));
        acc = _mm256_fmadd_ps(
            _mm256_castsi256_ps(ext),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc,
        );
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += bf16_to_f32_scalar(read_u16_le(a, i * 2)) * b[i];
        i += 1;
    }
    sum
}

pub fn vec_dot_bf16_bytes(a: &[u8], b: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_bf16_bytes_avx2(a, b, n) };
    }
    vec_dot_bf16_bytes_scalar(a, b, n)
}

pub fn vec_dot_q8_0_q8_0_scalar(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    let mut sum = 0.0;
    for b in 0..nb {
        let base = b * Q8_0_BLOCK_BYTES;
        let mut s = 0i32;
        for i in 0..32 {
            s += (w[base + 2 + i] as i8) as i32 * x[b].qs[i] as i32;
        }
        sum += f16_to_f32_scalar(read_u16_le(w, base)) * x[b].d * s as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q8_0_q8_0_avx2(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut b = 0usize;
    while b + 2 <= nb {
        let base0 = b * Q8_0_BLOCK_BYTES;
        let qw0 = _mm256_loadu_si256(w.as_ptr().add(base0 + 2) as *const __m256i);
        let qx0 = _mm256_loadu_si256(x[b].qs.as_ptr() as *const __m256i);
        let d0 = _mm256_set1_ps(f16_to_f32_scalar(read_u16_le(w, base0)) * x[b].d);
        acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(dot_i8_i8_avx2(qw0, qx0)), acc0);

        let base1 = (b + 1) * Q8_0_BLOCK_BYTES;
        let qw1 = _mm256_loadu_si256(w.as_ptr().add(base1 + 2) as *const __m256i);
        let qx1 = _mm256_loadu_si256(x[b + 1].qs.as_ptr() as *const __m256i);
        let d1 = _mm256_set1_ps(f16_to_f32_scalar(read_u16_le(w, base1)) * x[b + 1].d);
        acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(dot_i8_i8_avx2(qw1, qx1)), acc1);
        b += 2;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while b < nb {
        let base = b * Q8_0_BLOCK_BYTES;
        let qw = _mm256_loadu_si256(w.as_ptr().add(base + 2) as *const __m256i);
        let qx = _mm256_loadu_si256(x[b].qs.as_ptr() as *const __m256i);
        sum += f16_to_f32_scalar(read_u16_le(w, base))
            * x[b].d
            * hsum256_epi32(dot_i8_i8_avx2(qw, qx)) as f32;
        b += 1;
    }
    sum
}

pub fn vec_dot_q8_0_q8_0(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    assert!(x.len() >= nb && w.len() / Q8_0_BLOCK_BYTES >= nb);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { neon::dot_32::<8>(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { vnni::dot_32::<8>(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q8_0_q8_0_avx2(w, x, nb) };
    }
    vec_dot_q8_0_q8_0_scalar(w, x, nb)
}

pub fn vec_dot_q4_0_q8_0_scalar(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    let mut sum = 0.0;
    for b in 0..nb {
        let base = b * Q4_0_BLOCK_BYTES;
        let mut s = 0i32;
        for i in 0..16 {
            let byte = w[base + 2 + i];
            s += (byte & 0x0f) as i32 * x[b].qs[i] as i32;
            s += (byte >> 4) as i32 * x[b].qs[i + 16] as i32;
        }
        sum += f16_to_f32_scalar(read_u16_le(w, base)) * x[b].d * (s - 8 * x[b].bsum) as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_0_q8_0_avx2(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0.0f32;
    for b in 0..nb {
        let base = b * Q4_0_BLOCK_BYTES;
        let raw = _mm_loadu_si128(w.as_ptr().add(base + 2) as *const __m128i);
        let shifted = _mm_srli_epi16::<4>(raw);
        let interleaved = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(raw), shifted);
        let u4 = _mm256_and_si256(interleaved, mask0f);
        let q8 = _mm256_loadu_si256(x[b].qs.as_ptr() as *const __m256i);
        let d = f16_to_f32_scalar(read_u16_le(w, base)) * x[b].d;
        acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d),
            _mm256_cvtepi32_ps(dot_u8_i8_avx2(u4, q8)),
            acc,
        );
        corr += d * x[b].bsum as f32;
    }
    hsum256_ps(acc) - 8.0 * corr
}

pub fn vec_dot_q4_0_q8_0(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        assert!(x.len() >= nb && w.len() / Q4_0_BLOCK_BYTES >= nb);
        return unsafe { neon::dot_32::<4>(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        assert!(x.len() >= nb && w.len() / Q4_0_BLOCK_BYTES >= nb);
        return unsafe { vnni::dot_32::<4>(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q4_0_q8_0_avx2(w, x, nb) };
    }
    vec_dot_q4_0_q8_0_scalar(w, x, nb)
}

pub(crate) fn vec_dot_q32_extra_scalar(dtype: DType, w: &[u8], x: &[ActQ8_0]) -> f32 {
    let mut sum = 0.0;
    for (block, act) in w.chunks_exact(dtype.type_bytes()).zip(x) {
        let (d, m, zero, high, qs) = q32_params(dtype, block);
        let dot: i32 = act
            .qs
            .iter()
            .enumerate()
            .map(|(i, &a)| (q32_code(qs, high, i) - zero) * a as i32)
            .sum();
        sum += act.d * (d * dot as f32 + m * act.bsum as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q32_extra_avx2(dtype: DType, w: &[u8], x: &[ActQ8_0]) -> f32 {
    let lane_bits = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let byte_index = _mm256_setr_epi64x(
        0,
        0x0101010101010101,
        0x0202020202020202,
        0x0303030303030303,
    );
    let mut acc = _mm256_setzero_ps();
    let mut correction = 0.0;
    for (block, act) in w.chunks_exact(dtype.type_bytes()).zip(x) {
        let (d, m, zero, high, qs) = q32_params(dtype, block);
        let raw = _mm_loadu_si128(qs.as_ptr().cast());
        let qs =
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(raw), _mm_srli_epi16::<4>(raw));
        let mut codes = _mm256_and_si256(qs, _mm256_set1_epi8(15));
        if dtype != DType::Q4_1 {
            let high = _mm256_shuffle_epi8(_mm256_set1_epi32(high as i32), byte_index);
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(high, lane_bits), lane_bits);
            codes = _mm256_or_si256(codes, _mm256_and_si256(set, _mm256_set1_epi8(16)));
        }
        let q8 = _mm256_loadu_si256(act.qs.as_ptr().cast());
        acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d * act.d),
            _mm256_cvtepi32_ps(dot_u8_i8_avx2(codes, q8)),
            acc,
        );
        correction += act.d * (m - zero as f32 * d) * act.bsum as f32;
    }
    hsum256_ps(acc) + correction
}

pub(crate) fn vec_dot_q32_extra(dtype: DType, w: &[u8], x: &[ActQ8_0]) -> f32 {
    if matches!(dtype, DType::IQ4_NL | DType::MXFP4) {
        return crate::quant_iq::vec_dot_q8_0(dtype, w, x);
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q32_extra_avx2(dtype, w, x) };
    }
    vec_dot_q32_extra_scalar(dtype, w, x)
}

pub(crate) fn vec_dot_qk_extra_scalar<const Q2: bool>(w: &[u8], x: &[BlockQ8_K]) -> f32 {
    let mut sum = 0.0;
    let bytes = if Q2 { DType::Q2_K } else { DType::Q3_K }.type_bytes();
    for (block, act) in w.chunks_exact(bytes).zip(x) {
        let (d, dmin, qs) = qk_params::<Q2>(block);
        let mut dot = 0;
        let mut mins = 0;
        for (group, activations) in act.qs.as_chunks::<16>().0.iter().enumerate() {
            let (scale, min) = qk_scale_min::<Q2>(block, group);
            let group_dot: i32 = activations
                .iter()
                .enumerate()
                .map(|(i, &a)| qk_code::<Q2>(block, qs, group, i) * a as i32)
                .sum();
            dot += scale * group_dot;
            mins += min * act.bsums[group] as i32;
        }
        sum += act.d * (d * dot as f32 - dmin * mins as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_qk_extra_avx2<const Q2: bool>(w: &[u8], x: &[BlockQ8_K]) -> f32 {
    let mut sum = 0.0;
    let bytes = if Q2 { DType::Q2_K } else { DType::Q3_K }.type_bytes();
    let low_mask = _mm256_set1_epi8(3);
    for (block, act) in w.chunks_exact(bytes).zip(x) {
        let (d, dmin, qs) = qk_params::<Q2>(block);
        let high = if Q2 {
            _mm256_setzero_si256()
        } else {
            _mm256_loadu_si256(block.as_ptr().cast())
        };
        let mut dot = _mm256_setzero_si256();
        let mut correction = 0;
        for (pair, activations) in act.qs.as_chunks::<32>().0.iter().enumerate() {
            let raw = _mm256_loadu_si256(qs.as_ptr().add(pair / 4 * 32).cast());
            let shift = _mm_cvtsi32_si128((pair % 4 * 2) as i32);
            let mut codes = _mm256_and_si256(_mm256_srl_epi16(raw, shift), low_mask);
            if !Q2 {
                let bit = _mm256_set1_epi8((1u8 << pair) as i8);
                let set = _mm256_cmpeq_epi8(_mm256_and_si256(high, bit), bit);
                codes = _mm256_or_si256(codes, _mm256_and_si256(set, _mm256_set1_epi8(4)));
            }
            let q8 = _mm256_loadu_si256(activations.as_ptr().cast());
            let (s0, m0) = qk_scale_min::<Q2>(block, pair * 2);
            let (s1, m1) = qk_scale_min::<Q2>(block, pair * 2 + 1);
            let scales = _mm256_set_m128i(_mm_set1_epi16(s1 as i16), _mm_set1_epi16(s0 as i16));
            dot = _mm256_add_epi32(
                dot,
                _mm256_madd_epi16(_mm256_maddubs_epi16(codes, q8), scales),
            );
            let (c0, c1) = if Q2 { (m0, m1) } else { (4 * s0, 4 * s1) };
            correction += c0 * act.bsums[pair * 2] as i32 + c1 * act.bsums[pair * 2 + 1] as i32;
        }
        let dot = hsum256_epi32(dot);
        let (dot, mins) = if Q2 {
            (dot, correction)
        } else {
            (dot - correction, 0)
        };
        sum = (act.d * d).mul_add(dot as f32, sum - act.d * dmin * mins as f32);
    }
    sum
}

pub(crate) fn vec_dot_qk_extra<const Q2: bool>(w: &[u8], x: &[BlockQ8_K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_qk_extra_avx2::<Q2>(w, x) };
    }
    vec_dot_qk_extra_scalar::<Q2>(w, x)
}

pub fn vec_dot_q4_k_q8_k_scalar(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let mut total = 0.0;
    for b in 0..nb {
        let base = b * Q4_K_BLOCK_BYTES;
        let d = f16_to_f32_scalar(read_u16_le(w, base)) * x[b].d;
        let dmin = f16_to_f32_scalar(read_u16_le(w, base + 2)) * x[b].d;
        let scales = &w[base + 4..base + 16];
        let qs = &w[base + 16..base + 144];
        let mut sumi = 0i32;
        let mut sum_mins = 0i32;
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * c, scales);
            let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
            sum_mins += m0 as i32 * (x[b].bsums[4 * c] as i32 + x[b].bsums[4 * c + 1] as i32);
            sum_mins += m1 as i32 * (x[b].bsums[4 * c + 2] as i32 + x[b].bsums[4 * c + 3] as i32);
            let q4 = &qs[32 * c..32 * c + 32];
            let q8 = &x[b].qs[64 * c..64 * c + 64];
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            for l in 0..32 {
                s0 += (q4[l] & 0x0f) as i32 * q8[l] as i32;
                s1 += (q4[l] >> 4) as i32 * q8[l + 32] as i32;
            }
            sumi += sc0 as i32 * s0 + sc1 as i32 * s1;
        }
        total += d * sumi as f32 - dmin * sum_mins as f32;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn unpack_q4_scale_mins(w: *const u8) -> __m256i {
    let head = _mm_loadl_epi64(w.add(4).cast());
    let tail = _mm_cvtsi32_si128(read_u32_le_unchecked(w.add(12)) as i32);
    let mask = _mm_set1_epi8(15);
    let tail_low = _mm_and_si128(tail, mask);
    let tail_high = _mm_and_si128(_mm_srli_epi16::<4>(tail), mask);
    let low_bits = _mm_unpacklo_epi32(tail_low, tail_high);
    let high_bits = _mm_and_si128(_mm_srli_epi16::<2>(head), _mm_set1_epi8(48));
    let first = _mm_and_si128(head, _mm_set1_epi8(63));
    let last = _mm_or_si128(high_bits, low_bits);
    _mm256_cvtepu8_epi16(_mm_unpacklo_epi32(first, last))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn vec_dot_q4_k_q8_k_avx2(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let m4 = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    let wp = w.as_ptr();
    for b in 0..nb {
        let base = b * Q4_K_BLOCK_BYTES;
        let wb = wp.add(base);
        if b + 3 < nb {
            _mm_prefetch(
                wp.add(base + 3 * Q4_K_BLOCK_BYTES) as *const i8,
                _MM_HINT_T0,
            );
        }
        let xb = x.get_unchecked(b);
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le_unchecked(wb) as i32));
        let d = _mm_cvtss_f32(dm) * xb.d;
        let dmin = -_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm)) * xb.d;

        let mins_and_scales = unpack_q4_scale_mins(wb);
        let q8sums = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);
        let mut q4 = wb.add(16);
        let mut q8 = xb.qs.as_ptr();
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j));
            let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));
            let bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4l = _mm256_and_si256(bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
            let q8h = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum256_ps(acc) + hsum128_ps(acc_m)
}

pub fn vec_dot_q4_k_q8_k(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    assert!(x.len() >= nb && w.len() / Q4_K_BLOCK_BYTES >= nb);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { neon::dot_k::<4>(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { vnni::dot_q4_k(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q4_k_q8_k_avx2(w, x, nb) };
    }
    vec_dot_q4_k_q8_k_scalar(w, x, nb)
}

pub fn vec_dot_q5_k_q8_k_scalar(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let mut total = 0.0;
    for b in 0..nb {
        let base = b * Q5_K_BLOCK_BYTES;
        let d = f16_to_f32_scalar(read_u16_le(w, base)) * x[b].d;
        let dmin = f16_to_f32_scalar(read_u16_le(w, base + 2)) * x[b].d;
        let scales = &w[base + 4..base + 16];
        let qh = &w[base + 16..base + 48];
        let qs = &w[base + 48..base + 176];
        let mut sumi = 0i32;
        let mut sum_mins = 0i32;
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * c, scales);
            let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
            sum_mins += m0 as i32 * (x[b].bsums[4 * c] as i32 + x[b].bsums[4 * c + 1] as i32);
            sum_mins += m1 as i32 * (x[b].bsums[4 * c + 2] as i32 + x[b].bsums[4 * c + 3] as i32);
            let ql = &qs[32 * c..32 * c + 32];
            let q8 = &x[b].qs[64 * c..64 * c + 64];
            let u1 = 1u8 << (2 * c);
            let u2 = 2u8 << (2 * c);
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            for l in 0..32 {
                let a0 = (ql[l] & 0x0f) as i32 + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let a1 = (ql[l] >> 4) as i32 + if (qh[l] & u2) != 0 { 16 } else { 0 };
                s0 += a0 * q8[l] as i32;
                s1 += a1 * q8[l + 32] as i32;
            }
            sumi += sc0 as i32 * s0 + sc1 as i32 * s1;
        }
        total += d * sumi as f32 - dmin * sum_mins as f32;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5_k_q8_k_avx2(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..nb {
        let base = b * Q5_K_BLOCK_BYTES;
        let d = f16_to_f32_scalar(read_u16_le(w, base)) * x[b].d;
        let dmin = f16_to_f32_scalar(read_u16_le(w, base + 2)) * x[b].d;
        let scales = &w[base + 4..base + 16];
        let qh = &w[base + 16..base + 48];
        let qs = &w[base + 48..base + 176];
        let mut sumi = 0i32;
        let mut sum_mins = 0i32;
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * c, scales);
            let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
            sum_mins += m0 as i32 * (x[b].bsums[4 * c] as i32 + x[b].bsums[4 * c + 1] as i32);
            sum_mins += m1 as i32 * (x[b].bsums[4 * c + 2] as i32 + x[b].bsums[4 * c + 3] as i32);
            let ql = &qs[32 * c..32 * c + 32];
            let q8p = x[b].qs.as_ptr().add(64 * c);
            let u1 = 1u8 << (2 * c);
            let u2 = 2u8 << (2 * c);
            let mut v0 = [0u8; 32];
            let mut v1 = [0u8; 32];
            for l in 0..32 {
                v0[l] = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                v1[l] = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
            }
            let p0 = _mm256_maddubs_epi16(
                _mm256_loadu_si256(v0.as_ptr() as *const __m256i),
                _mm256_loadu_si256(q8p as *const __m256i),
            );
            let p1 = _mm256_maddubs_epi16(
                _mm256_loadu_si256(v1.as_ptr() as *const __m256i),
                _mm256_loadu_si256(q8p.add(32) as *const __m256i),
            );
            let s32 = _mm256_add_epi32(
                _mm256_madd_epi16(p0, _mm256_set1_epi16(sc0 as i16)),
                _mm256_madd_epi16(p1, _mm256_set1_epi16(sc1 as i16)),
            );
            sumi += hsum256_epi32(s32);
        }
        total += d * sumi as f32 - dmin * sum_mins as f32;
    }
    total
}

pub fn vec_dot_q5_k_q8_k(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        assert!(x.len() >= nb && w.len() / Q5_K_BLOCK_BYTES >= nb);
        return unsafe { neon::dot_k::<5>(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q5_k_q8_k_avx2(w, x, nb) };
    }
    vec_dot_q5_k_q8_k_scalar(w, x, nb)
}

pub fn vec_dot_q6_k_q8_k_scalar(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let mut total = 0.0;
    for b in 0..nb {
        let base = b * Q6_K_BLOCK_BYTES;
        let d = f16_to_f32_scalar(read_u16_le(w, base + 208)) * x[b].d;
        let ql_all = &w[base..base + 128];
        let qh_all = &w[base + 128..base + 192];
        let sc_all = &w[base + 192..base + 208];
        let mut sumi = 0i32;
        for h in 0..2 {
            let ql = &ql_all[64 * h..64 * h + 64];
            let qh = &qh_all[32 * h..32 * h + 32];
            let sc = &sc_all[8 * h..8 * h + 8];
            let q8 = &x[b].qs[128 * h..128 * h + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                sumi += (sc[is] as i8) as i32 * q1 * q8[l] as i32
                    + (sc[is + 2] as i8) as i32 * q2 * q8[l + 32] as i32
                    + (sc[is + 4] as i8) as i32 * q3 * q8[l + 64] as i32
                    + (sc[is + 6] as i8) as i32 * q4 * q8[l + 96] as i32;
            }
        }
        total += d * sumi as f32;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn vec_dot_q6_k_q8_k_avx2(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (b, xb) in x.get_unchecked(..nb).iter().enumerate() {
        let wb = w.as_ptr().add(b * Q6_K_BLOCK_BYTES);
        if b + 3 < nb {
            _mm_prefetch(wb.add(3 * Q6_K_BLOCK_BYTES).cast(), _MM_HINT_T0);
        }
        let d = f16_to_f32_fast(wb.add(208).cast::<u16>().read_unaligned()) * xb.d;
        let sum = q6_k_block_sum(wb, xb);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum256_ps(acc)
}

pub fn vec_dot_q6_k_q8_k(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    assert!(x.len() >= nb && w.len() / Q6_K_BLOCK_BYTES >= nb);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { neon::dot_k::<6>(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { vnni::dot_q6_k(w, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q6_k_q8_k_avx2(w, x, nb) };
    }
    vec_dot_q6_k_q8_k_scalar(w, x, nb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q8_0_q8_0_2rows_avx2(
    w0: &[u8],
    w1: &[u8],
    x: &[ActQ8_0],
    nb: usize,
) -> (f32, f32) {
    let mut acc00 = _mm256_setzero_ps();
    let mut acc01 = _mm256_setzero_ps();
    let mut acc10 = _mm256_setzero_ps();
    let mut acc11 = _mm256_setzero_ps();
    let mut b = 0usize;
    while b + 2 <= nb {
        if b + 4 < nb {
            let ahead = (b + 4) * Q8_0_BLOCK_BYTES;
            _mm_prefetch(w0.as_ptr().add(ahead).cast(), _MM_HINT_T0);
            _mm_prefetch(w1.as_ptr().add(ahead).cast(), _MM_HINT_T0);
        }
        let base0 = b * Q8_0_BLOCK_BYTES;
        let base1 = (b + 1) * Q8_0_BLOCK_BYTES;
        let qx0 = _mm256_loadu_si256(x[b].qs.as_ptr().cast());
        let qx1 = _mm256_loadu_si256(x[b + 1].qs.as_ptr().cast());

        let qw00 = _mm256_loadu_si256(w0.as_ptr().add(base0 + 2).cast());
        let qw01 = _mm256_loadu_si256(w0.as_ptr().add(base1 + 2).cast());
        let qw10 = _mm256_loadu_si256(w1.as_ptr().add(base0 + 2).cast());
        let qw11 = _mm256_loadu_si256(w1.as_ptr().add(base1 + 2).cast());

        let d00 = _mm256_set1_ps(f16_to_f32_scalar(read_u16_le(w0, base0)) * x[b].d);
        let d01 = _mm256_set1_ps(f16_to_f32_scalar(read_u16_le(w0, base1)) * x[b + 1].d);
        let d10 = _mm256_set1_ps(f16_to_f32_scalar(read_u16_le(w1, base0)) * x[b].d);
        let d11 = _mm256_set1_ps(f16_to_f32_scalar(read_u16_le(w1, base1)) * x[b + 1].d);

        acc00 = _mm256_fmadd_ps(d00, _mm256_cvtepi32_ps(dot_i8_i8_avx2(qw00, qx0)), acc00);
        acc01 = _mm256_fmadd_ps(d01, _mm256_cvtepi32_ps(dot_i8_i8_avx2(qw01, qx1)), acc01);
        acc10 = _mm256_fmadd_ps(d10, _mm256_cvtepi32_ps(dot_i8_i8_avx2(qw10, qx0)), acc10);
        acc11 = _mm256_fmadd_ps(d11, _mm256_cvtepi32_ps(dot_i8_i8_avx2(qw11, qx1)), acc11);
        b += 2;
    }
    let mut sum0 = hsum256_ps(_mm256_add_ps(acc00, acc01));
    let mut sum1 = hsum256_ps(_mm256_add_ps(acc10, acc11));
    if b < nb {
        let base = b * Q8_0_BLOCK_BYTES;
        let qx = _mm256_loadu_si256(x[b].qs.as_ptr().cast());
        let qw0 = _mm256_loadu_si256(w0.as_ptr().add(base + 2).cast());
        let qw1 = _mm256_loadu_si256(w1.as_ptr().add(base + 2).cast());
        sum0 += f16_to_f32_scalar(read_u16_le(w0, base))
            * x[b].d
            * hsum256_epi32(dot_i8_i8_avx2(qw0, qx)) as f32;
        sum1 += f16_to_f32_scalar(read_u16_le(w1, base))
            * x[b].d
            * hsum256_epi32(dot_i8_i8_avx2(qw1, qx)) as f32;
    }
    (sum0, sum1)
}

#[inline]
pub fn vec_dot_q8_0_q8_0_2rows(w0: &[u8], w1: &[u8], x: &[ActQ8_0], nb: usize) -> (f32, f32) {
    assert!(x.len() >= nb && w0.len() / Q8_0_BLOCK_BYTES >= nb && w1.len() / Q8_0_BLOCK_BYTES >= nb);
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { vnni::dot_q8_0_2rows(w0, w1, x, nb) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q8_0_q8_0_2rows_avx2(w0, w1, x, nb) };
    }
    (vec_dot_q8_0_q8_0(w0, x, nb), vec_dot_q8_0_q8_0(w1, x, nb))
}

#[inline]
pub fn vec_dot_q4_0_q8_0_2rows(w0: &[u8], w1: &[u8], x: &[ActQ8_0], nb: usize) -> (f32, f32) {
    // Two independent rows are evaluated back-to-back. At the machine-code
    // level their dependency chains interleave across the divider/FMA latency
    // while sharing the already-hot quantized activation stream in L1.
    (vec_dot_q4_0_q8_0(w0, x, nb), vec_dot_q4_0_q8_0(w1, x, nb))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn vec_dot_q4_k_q8_k_2rows_avx2(
    w0: &[u8],
    w1: &[u8],
    x: &[BlockQ8_K],
    nb: usize,
) -> (f32, f32) {
    // Keeping the row loop in a target-feature caller lets LLVM inline both
    // row kernels while preserving their independent memory streams. That
    // removes two ABI boundaries per row pair without increasing register
    // pressure by manually interleaving the innermost SIMD operations.
    (
        vec_dot_q4_k_q8_k_avx2(w0, x, nb),
        vec_dot_q4_k_q8_k_avx2(w1, x, nb),
    )
}

#[inline]
pub fn vec_dot_q4_k_q8_k_2rows(w0: &[u8], w1: &[u8], x: &[BlockQ8_K], nb: usize) -> (f32, f32) {
    assert!(
        x.len() >= nb && w0.len() / Q4_K_BLOCK_BYTES >= nb && w1.len() / Q4_K_BLOCK_BYTES >= nb
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { (vnni::dot_q4_k(w0, x, nb), vnni::dot_q4_k(w1, x, nb)) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q4_k_q8_k_2rows_avx2(w0, w1, x, nb) };
    }
    (vec_dot_q4_k_q8_k(w0, x, nb), vec_dot_q4_k_q8_k(w1, x, nb))
}

#[inline]
pub fn vec_dot_q5_k_q8_k_2rows(w0: &[u8], w1: &[u8], x: &[BlockQ8_K], nb: usize) -> (f32, f32) {
    // Two independent rows are evaluated back-to-back. At the machine-code
    // level their dependency chains interleave across the divider/FMA latency
    // while sharing the already-hot quantized activation stream in L1.
    (vec_dot_q5_k_q8_k(w0, x, nb), vec_dot_q5_k_q8_k(w1, x, nb))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn vec_dot_q6_k_q8_k_2rows_avx2(
    w0: &[u8],
    w1: &[u8],
    x: &[BlockQ8_K],
    nb: usize,
) -> (f32, f32) {
    (
        vec_dot_q6_k_q8_k_avx2(w0, x, nb),
        vec_dot_q6_k_q8_k_avx2(w1, x, nb),
    )
}

#[inline]
pub fn vec_dot_q6_k_q8_k_2rows(w0: &[u8], w1: &[u8], x: &[BlockQ8_K], nb: usize) -> (f32, f32) {
    assert!(
        x.len() >= nb && w0.len() / Q6_K_BLOCK_BYTES >= nb && w1.len() / Q6_K_BLOCK_BYTES >= nb
    );
    // Independent accumulators keep the single-row kernel's working set within
    // the register file. Both rows still reuse the same hot Q8 activation.
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { (vnni::dot_q6_k(w0, x, nb), vnni::dot_q6_k(w1, x, nb)) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { vec_dot_q6_k_q8_k_2rows_avx2(w0, w1, x, nb) };
    }
    (vec_dot_q6_k_q8_k(w0, x, nb), vec_dot_q6_k_q8_k(w1, x, nb))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q6_k_block_sum(w: *const u8, x: &BlockQ8_K) -> __m256i {
    let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(192).cast()));
    let sums = _mm256_loadu_si256(x.bsums.as_ptr().cast());
    let mut sum = _mm256_sub_epi32(
        _mm256_setzero_si256(),
        _mm256_slli_epi32::<5>(_mm256_madd_epi16(sums, scales)),
    );
    for h in 0..2 {
        let scales = if h == 0 {
            _mm256_permute2x128_si256::<0x00>(scales, scales)
        } else {
            _mm256_permute2x128_si256::<0x11>(scales, scales)
        };
        let hi = _mm256_loadu_si256(w.add(128 + h * 32).cast());
        let lo0 = _mm256_loadu_si256(w.add(h * 64).cast());
        let lo1 = _mm256_loadu_si256(w.add(h * 64 + 32).cast());
        macro_rules! part {
            ($part:literal, $lo:ident) => {{
                let xq = _mm256_loadu_si256(x.qs.as_ptr().add(h * 128 + $part * 32).cast());
                let weight = unpack_q6::<$part>($lo, hi);
                let scale = _mm256_shuffle_epi8(scales, scale_shuffle_q6($part));
                _mm256_madd_epi16(scale, _mm256_maddubs_epi16(weight, xq))
            }};
        }
        let lo = _mm256_add_epi32(part!(0, lo0), part!(1, lo1));
        let hi = _mm256_add_epi32(part!(2, lo0), part!(3, lo1));
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(lo, hi));
    }
    sum
}

// ----------------------------------------------------------------------------
// Register-blocked batched prefill kernels. Activations use token-major layout
// (`xq[token * nb + block]`); every quantized weight byte is decoded once and
// then applied to B independent activation vectors.
// ----------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q8_0_row_avx2<const B: usize>(
    w: &[u8],
    xq: &[ActQ8_0],
    nb: usize,
    out: &mut [f32; B],
) {
    let mut acc: [__m256; B] = std::array::from_fn(|_| _mm256_setzero_ps());
    for b in 0..nb {
        let base = b * Q8_0_BLOCK_BYTES;
        let qw = _mm256_loadu_si256(w.as_ptr().add(base + 2) as *const __m256i);
        let dw = f16_to_f32_scalar(read_u16_le(w, base));
        for t in 0..B {
            let x = &xq[t * nb + b];
            let qx = _mm256_loadu_si256(x.qs.as_ptr() as *const __m256i);
            let dot = dot_i8_i8_avx2(qw, qx);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * x.d), _mm256_cvtepi32_ps(dot), acc[t]);
        }
    }
    for t in 0..B {
        out[t] = hsum256_ps(acc[t]);
    }
}

pub fn gemm_q8_0_q8_0_batch<const B: usize>(
    w: &[u8],
    xq: &[ActQ8_0],
    nb: usize,
    out: &mut [f32; B],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemm_q8_0_row_avx2(w, xq, nb, out) };
    }
    for t in 0..B {
        out[t] = vec_dot_q8_0_q8_0(w, &xq[t * nb..(t + 1) * nb], nb);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q4_0_row_avx2<const B: usize>(
    w: &[u8],
    xq: &[ActQ8_0],
    nb: usize,
    out: &mut [f32; B],
) {
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut acc: [__m256; B] = std::array::from_fn(|_| _mm256_setzero_ps());
    let mut corr = [0.0f32; B];
    for b in 0..nb {
        let base = b * Q4_0_BLOCK_BYTES;
        let raw = _mm_loadu_si128(w.as_ptr().add(base + 2) as *const __m128i);
        let shifted = _mm_srli_epi16::<4>(raw);
        let interleaved = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(raw), shifted);
        let u4 = _mm256_and_si256(interleaved, mask0f);
        let dw = f16_to_f32_scalar(read_u16_le(w, base));
        for t in 0..B {
            let x = &xq[t * nb + b];
            let qx = _mm256_loadu_si256(x.qs.as_ptr() as *const __m256i);
            let d = dw * x.d;
            acc[t] = _mm256_fmadd_ps(
                _mm256_set1_ps(d),
                _mm256_cvtepi32_ps(dot_u8_i8_avx2(u4, qx)),
                acc[t],
            );
            corr[t] += d * x.bsum as f32;
        }
    }
    for t in 0..B {
        out[t] = hsum256_ps(acc[t]) - 8.0 * corr[t];
    }
}

pub fn gemm_q4_0_q8_0_batch<const B: usize>(
    w: &[u8],
    xq: &[ActQ8_0],
    nb: usize,
    out: &mut [f32; B],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemm_q4_0_row_avx2(w, xq, nb, out) };
    }
    for t in 0..B {
        out[t] = vec_dot_q4_0_q8_0(w, &xq[t * nb..(t + 1) * nb], nb);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q4_k_row_avx2<const B: usize>(
    w: &[u8],
    xq: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; B],
) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut total = [0.0f32; B];
    let xbases: [*const BlockQ8_K; B] = std::array::from_fn(|t| xq.as_ptr().add(t * nb));
    let wp = w.as_ptr();
    for b in 0..nb {
        let base = b * Q4_K_BLOCK_BYTES;
        let wb = wp.add(base);
        if b + 1 < nb {
            _mm_prefetch(wp.add(base + Q4_K_BLOCK_BYTES) as *const i8, _MM_HINT_T0);
        }
        let dw = f16_to_f32_fast(read_u16_le(w, base));
        let dminw = -f16_to_f32_fast(read_u16_le(w, base + 2));
        let mut utmp = [
            read_u32_le_unchecked(wb.add(4)),
            read_u32_le_unchecked(wb.add(8)),
            read_u32_le_unchecked(wb.add(12)),
            0,
        ];
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));
        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);
        let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
        let q4base = wb.add(16);
        let mut acc: [__m256i; B] = std::array::from_fn(|_| _mm256_setzero_si256());
        let mut corr = [0.0f32; B];
        for t in 0..B {
            let x = &*xbases[t].add(b);
            let q8sums = _mm256_loadu_si256(x.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256::<0>(q8sums),
                _mm256_extracti128_si256::<1>(q8sums),
            );
            let prod = _mm_madd_epi16(mins, q8s);
            corr[t] = dminw * x.d * hsum128_ps(_mm_cvtepi32_ps(prod));
        }
        for c in 0..4 {
            let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * c));
            let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * c + 1));
            let raw = _mm256_loadu_si256(q4base.add(32 * c) as *const __m256i);
            let lo = _mm256_and_si256(raw, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask0f);
            for t in 0..B {
                let x = &*xbases[t].add(b);
                let q8p = x.qs.as_ptr().add(64 * c);
                let xlo = _mm256_loadu_si256(q8p as *const __m256i);
                let xhi = _mm256_loadu_si256(q8p.add(32) as *const __m256i);
                let plo = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(lo, xlo));
                let phi = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(hi, xhi));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_add_epi32(plo, phi));
            }
        }
        for t in 0..B {
            let xd = (*xbases[t].add(b)).d;
            total[t] += dw * xd * hsum256_epi32(acc[t]) as f32 + corr[t];
        }
    }
    *out = total;
}

pub fn gemm_q4_k_q8_k_batch<const B: usize>(
    w: &[u8],
    xq: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; B],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemm_q4_k_row_avx2(w, xq, nb, out) };
    }
    for t in 0..B {
        out[t] = vec_dot_q4_k_q8_k(w, &xq[t * nb..(t + 1) * nb], nb);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q5_k_row_avx2<const B: usize>(
    w: &[u8],
    xq: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; B],
) {
    let mask0f = _mm256_set1_epi8(0x0f);
    let v16 = _mm256_set1_epi8(16);
    let mut total = [0.0f32; B];
    for b in 0..nb {
        let base = b * Q5_K_BLOCK_BYTES;
        let dw = f16_to_f32_scalar(read_u16_le(w, base));
        let dminw = f16_to_f32_scalar(read_u16_le(w, base + 2));
        let scales = &w[base + 4..base + 16];
        let qhv = _mm256_loadu_si256(w.as_ptr().add(base + 16) as *const __m256i);
        let qsbase = w.as_ptr().add(base + 48);
        let mut acc: [__m256i; B] = std::array::from_fn(|_| _mm256_setzero_si256());
        let mut sum_mins = [0i32; B];
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * c, scales);
            let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
            let raw = _mm256_loadu_si256(qsbase.add(32 * c) as *const __m256i);
            let lo4 = _mm256_and_si256(raw, mask0f);
            let hi4 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask0f);
            let bitlo = 1u8 << (2 * c);
            let bithi = 2u8 << (2 * c);
            let mlo = _mm256_set1_epi8(bitlo as i8);
            let mhi = _mm256_set1_epi8(bithi as i8);
            let hlo = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, mlo), mlo), v16);
            let hhi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, mhi), mhi), v16);
            let lo = _mm256_or_si256(lo4, hlo);
            let hi = _mm256_or_si256(hi4, hhi);
            let vsc0 = _mm256_set1_epi16(sc0 as i16);
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            for t in 0..B {
                let x = &xq[t * nb + b];
                sum_mins[t] += m0 as i32 * (x.bsums[4 * c] as i32 + x.bsums[4 * c + 1] as i32)
                    + m1 as i32 * (x.bsums[4 * c + 2] as i32 + x.bsums[4 * c + 3] as i32);
                let q8p = x.qs.as_ptr().add(64 * c);
                let xlo = _mm256_loadu_si256(q8p as *const __m256i);
                let xhi = _mm256_loadu_si256(q8p.add(32) as *const __m256i);
                let plo = _mm256_maddubs_epi16(lo, xlo);
                let phi = _mm256_maddubs_epi16(hi, xhi);
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(plo, vsc0));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(phi, vsc1));
            }
        }
        for t in 0..B {
            let xd = xq[t * nb + b].d;
            total[t] += dw * xd * hsum256_epi32(acc[t]) as f32 - dminw * xd * sum_mins[t] as f32;
        }
    }
    *out = total;
}

pub fn gemm_q5_k_q8_k_batch<const B: usize>(
    w: &[u8],
    xq: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; B],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemm_q5_k_row_avx2(w, xq, nb, out) };
    }
    for t in 0..B {
        out[t] = vec_dot_q5_k_q8_k(w, &xq[t * nb..(t + 1) * nb], nb);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q6_k_row_avx2<const B: usize>(
    w: &[u8],
    xq: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; B],
) {
    let mask0f = _mm256_set1_epi8(0x0f);
    let mask03 = _mm256_set1_epi8(0x03);
    let mut total = [0.0f32; B];
    for b in 0..nb {
        let base = b * Q6_K_BLOCK_BYTES;
        let dw = f16_to_f32_scalar(read_u16_le(w, base + 208));
        let mut acc: [__m256i; B] = std::array::from_fn(|_| _mm256_setzero_si256());
        for h in 0..2 {
            let ql = w.as_ptr().add(base + 64 * h);
            let qh = w.as_ptr().add(base + 128 + 32 * h);
            let sc = &w[base + 192 + 8 * h..base + 192 + 8 * h + 8];
            let ql0 = _mm256_loadu_si256(ql as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh as *const __m256i);
            let u1 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask03)),
            );
            let u2 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask03)),
            );
            let u3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask03)),
            );
            let u4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask03)),
            );
            macro_rules! make_sc {
                ($lo:expr, $hi:expr) => {{
                    let lo128 = _mm_set1_epi16(($lo) as i16);
                    let hi128 = _mm_set1_epi16(($hi) as i16);
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo128), hi128)
                }};
            }
            let sc1 = make_sc!(sc[0] as i8, sc[1] as i8);
            let sc2 = make_sc!(sc[2] as i8, sc[3] as i8);
            let sc3 = make_sc!(sc[4] as i8, sc[5] as i8);
            let sc4 = make_sc!(sc[6] as i8, sc[7] as i8);
            for t in 0..B {
                let q8 = xq[t * nb + b].qs.as_ptr().add(128 * h);
                let p1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256(q8 as *const __m256i));
                let p2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256(q8.add(32) as *const __m256i));
                let p3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256(q8.add(64) as *const __m256i));
                let p4 = _mm256_maddubs_epi16(u4, _mm256_loadu_si256(q8.add(96) as *const __m256i));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p1, sc1));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p2, sc2));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p3, sc3));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p4, sc4));
            }
        }
        let sc16 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(base + 192) as *const __m128i));
        for t in 0..B {
            let x = &xq[t * nb + b];
            let bsum16 = _mm256_loadu_si256(x.bsums.as_ptr() as *const __m256i);
            let corr32 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc16, bsum16));
            let sumi = _mm256_sub_epi32(acc[t], corr32);
            total[t] += dw * x.d * hsum256_epi32(sumi) as f32;
        }
    }
    *out = total;
}

pub fn gemm_q6_k_q8_k_batch<const B: usize>(
    w: &[u8],
    xq: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; B],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemm_q6_k_row_avx2(w, xq, nb, out) };
    }
    for t in 0..B {
        out[t] = vec_dot_q6_k_q8_k(w, &xq[t * nb..(t + 1) * nb], nb);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_f32_row8_avx2(w: &[u8], xmat: &[f32], cols: usize, out: &mut [f32; 8]) {
    let mut acc: [__m256; 8] = std::array::from_fn(|_| _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= cols {
        let wp = w.as_ptr().add(i * 4) as *const f32;
        let w0 = _mm256_loadu_ps(wp);
        let w1 = _mm256_loadu_ps(wp.add(8));
        for t in 0..8 {
            let xp = xmat.as_ptr().add(t * cols + i);
            acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc[t]);
            acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), acc[t]);
        }
        i += 16;
    }
    for t in 0..8 {
        let mut s = hsum256_ps(acc[t]);
        let mut j = i;
        while j < cols {
            s += read_f32_le(w, j * 4) * xmat[t * cols + j];
            j += 1;
        }
        out[t] = s;
    }
}

pub fn gemm_f32_batch8(w: &[u8], xmat: &[f32], cols: usize, out: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemm_f32_row8_avx2(w, xmat, cols, out) };
    }
    for t in 0..8 {
        out[t] = vec_dot_f32_bytes(w, &xmat[t * cols..(t + 1) * cols], cols);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_f16_row8_avx2(w: &[u8], xmat: &[f32], cols: usize, out: &mut [f32; 8]) {
    let mut acc: [__m256; 8] = std::array::from_fn(|_| _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= cols {
        let h0 = _mm_loadu_si128(w.as_ptr().add(i * 2) as *const __m128i);
        let h1 = _mm_loadu_si128(w.as_ptr().add((i + 8) * 2) as *const __m128i);
        let w0 = _mm256_cvtph_ps(h0);
        let w1 = _mm256_cvtph_ps(h1);
        for t in 0..8 {
            let xp = xmat.as_ptr().add(t * cols + i);
            acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc[t]);
            acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), acc[t]);
        }
        i += 16;
    }
    for t in 0..8 {
        let mut s = hsum256_ps(acc[t]);
        let mut j = i;
        while j < cols {
            s += f16_to_f32_scalar(read_u16_le(w, j * 2)) * xmat[t * cols + j];
            j += 1;
        }
        out[t] = s;
    }
}

pub fn gemm_f16_batch8(w: &[u8], xmat: &[f32], cols: usize, out: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemm_f16_row8_avx2(w, xmat, cols, out) };
    }
    for t in 0..8 {
        out[t] = vec_dot_f16_bytes(w, &xmat[t * cols..(t + 1) * cols], cols);
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone)]
#[repr(align(64))]
pub(crate) struct ActivationPanel(pub [f32; 16]);

/// Transpose token-major activations into 16-token panels. Every K position
/// occupies a single cache line and can be read by two aligned YMM loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn pack_activation_panels(
    x: &[f32],
    batch: usize,
    cols: usize,
    out: &mut [ActivationPanel],
) {
    for (tile, panel) in out.chunks_exact_mut(cols).enumerate() {
        for half in [0, 8] {
            let first_token = tile * 16 + half;
            let tokens = batch.saturating_sub(first_token).min(8);
            for (block, dest) in panel.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let k = block * 8;
                let mut rows = [_mm256_setzero_ps(); 8];
                for (t, row) in rows[..tokens].iter_mut().enumerate() {
                    *row = _mm256_loadu_ps(x.as_ptr().add((first_token + t) * cols + k));
                }
                let a0 = _mm256_unpacklo_ps(rows[0], rows[1]);
                let a1 = _mm256_unpackhi_ps(rows[0], rows[1]);
                let a2 = _mm256_unpacklo_ps(rows[2], rows[3]);
                let a3 = _mm256_unpackhi_ps(rows[2], rows[3]);
                let a4 = _mm256_unpacklo_ps(rows[4], rows[5]);
                let a5 = _mm256_unpackhi_ps(rows[4], rows[5]);
                let a6 = _mm256_unpacklo_ps(rows[6], rows[7]);
                let a7 = _mm256_unpackhi_ps(rows[6], rows[7]);
                let lo = [
                    _mm256_shuffle_ps::<0x44>(a0, a2),
                    _mm256_shuffle_ps::<0xee>(a0, a2),
                    _mm256_shuffle_ps::<0x44>(a1, a3),
                    _mm256_shuffle_ps::<0xee>(a1, a3),
                ];
                let hi = [
                    _mm256_shuffle_ps::<0x44>(a4, a6),
                    _mm256_shuffle_ps::<0xee>(a4, a6),
                    _mm256_shuffle_ps::<0x44>(a5, a7),
                    _mm256_shuffle_ps::<0xee>(a5, a7),
                ];
                for i in 0..4 {
                    _mm256_store_ps(
                        dest[i].0.as_mut_ptr().add(half),
                        _mm256_permute2f128_ps::<0x20>(lo[i], hi[i]),
                    );
                    _mm256_store_ps(
                        dest[i + 4].0.as_mut_ptr().add(half),
                        _mm256_permute2f128_ps::<0x31>(lo[i], hi[i]),
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) const PREFILL_ROWS: usize = 24;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dequant_k_group<const SIGNED: bool>(
    mut qs: __m128i,
    scale: __m256,
    offset: __m256,
    out: *mut f32,
) {
    for i in [0, 8] {
        let values = if SIGNED {
            _mm256_cvtepi8_epi32(qs)
        } else {
            _mm256_cvtepu8_epi32(qs)
        };
        _mm256_storeu_ps(
            out.add(i),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(values), scale, offset),
        );
        qs = _mm_srli_si128::<8>(qs);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dequant_panel_q4(block: *const u8, out: *mut f32) {
    let scales = std::slice::from_raw_parts(block.add(4), 12);
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le_unchecked(block) as i32));
    let d = _mm_cvtss_f32(dm);
    let m = -_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
    let mask = _mm256_set1_epi8(15);
    for group in 0..4 {
        let packed = _mm256_loadu_si256(block.add(16 + 32 * group).cast());
        let lo = _mm256_and_si256(packed, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
        for (i, qs) in [lo, hi].into_iter().enumerate() {
            let j = group * 2 + i;
            let (scale, min) = get_scale_min_k4(j, scales);
            let scale = _mm256_set1_ps(d * scale as f32);
            let offset = _mm256_set1_ps(m * min as f32);
            dequant_k_group::<false>(_mm256_castsi256_si128(qs), scale, offset, out.add(j * 32));
            dequant_k_group::<false>(
                _mm256_extracti128_si256::<1>(qs),
                scale,
                offset,
                out.add(j * 32 + 16),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn unpack_q6<const PART: usize>(lo: __m256i, hi: __m256i) -> __m256i {
    let lo = if PART < 2 {
        lo
    } else {
        _mm256_srli_epi16::<4>(lo)
    };
    let hi = match PART {
        0 => _mm256_slli_epi16::<4>(hi),
        1 => _mm256_slli_epi16::<2>(hi),
        2 => hi,
        _ => _mm256_srli_epi16::<2>(hi),
    };
    _mm256_or_si256(
        _mm256_and_si256(lo, _mm256_set1_epi8(15)),
        _mm256_and_si256(hi, _mm256_set1_epi8(48)),
    )
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dequant_panel_q5(block: *const u8, out: *mut f32) {
    let d = f16_to_f32_fast(block.cast::<u16>().read_unaligned());
    let dmin = f16_to_f32_fast(block.add(2).cast::<u16>().read_unaligned());
    let scales = std::slice::from_raw_parts(block.add(4), 12);
    for c in 0..4 {
        let (sc0, m0) = get_scale_min_k4(2 * c, scales);
        let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
        let d0 = d * sc0 as f32;
        let d1 = d * sc1 as f32;
        let min0 = dmin * m0 as f32;
        let min1 = dmin * m1 as f32;
        let bit0 = 1u8 << (2 * c);
        let bit1 = 2u8 << (2 * c);
        for l in 0..32 {
            let packed = *block.add(48 + 32 * c + l);
            let high = *block.add(16 + l);
            let v0 = (packed & 0x0f) as i32 + if high & bit0 != 0 { 16 } else { 0 };
            let v1 = (packed >> 4) as i32 + if high & bit1 != 0 { 16 } else { 0 };
            *out.add(64 * c + l) = d0 * v0 as f32 - min0;
            *out.add(64 * c + 32 + l) = d1 * v1 as f32 - min1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dequant_panel_q6(block: *const u8, out: *mut f32) {
    let d = f16_to_f32_fast(block.add(208).cast::<u16>().read_unaligned());
    let zero = _mm256_setzero_ps();
    for h in 0..2 {
        let lo0 = _mm256_loadu_si256(block.add(h * 64).cast());
        let lo1 = _mm256_loadu_si256(block.add(h * 64 + 32).cast());
        let hi = _mm256_loadu_si256(block.add(128 + h * 32).cast());
        let qs = [
            unpack_q6::<0>(lo0, hi),
            unpack_q6::<1>(lo1, hi),
            unpack_q6::<2>(lo0, hi),
            unpack_q6::<3>(lo1, hi),
        ];
        for (i, qs) in qs.into_iter().enumerate() {
            let qs = _mm256_sub_epi8(qs, _mm256_set1_epi8(32));
            let group = h * 8 + i * 2;
            let scales = block.add(192 + group).cast::<i8>();
            let s0 = _mm256_set1_ps(d * *scales as f32);
            let s1 = _mm256_set1_ps(d * *scales.add(1) as f32);
            dequant_k_group::<true>(_mm256_castsi256_si128(qs), s0, zero, out.add(group * 16));
            dequant_k_group::<true>(
                _mm256_extracti128_si256::<1>(qs),
                s1,
                zero,
                out.add((group + 1) * 16),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dequant_panel_q8(block: *const u8, out: *mut f32) {
    let d = f16_to_f32_fast(u16::from_le(block.cast::<u16>().read_unaligned()));
    let scale = _mm256_set1_ps(d);
    let zero = _mm256_setzero_ps();
    dequant_k_group::<true>(_mm_loadu_si128(block.add(2).cast()), scale, zero, out);
    dequant_k_group::<true>(_mm_loadu_si128(block.add(18).cast()), scale, zero, out.add(16));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn fma_panel_6x16(
    x: *const ActivationPanel,
    w: &[[f32; 256]; 6],
    out: &mut [[f32; 64]; 6],
    token: usize,
    width: usize,
) {
    let o0 = out[0].as_mut_ptr().add(token);
    let o1 = out[1].as_mut_ptr().add(token);
    let o2 = out[2].as_mut_ptr().add(token);
    let o3 = out[3].as_mut_ptr().add(token);
    let o4 = out[4].as_mut_ptr().add(token);
    let o5 = out[5].as_mut_ptr().add(token);
    let mut a0 = _mm256_loadu_ps(o0);
    let mut a1 = _mm256_loadu_ps(o1);
    let mut a2 = _mm256_loadu_ps(o2);
    let mut a3 = _mm256_loadu_ps(o3);
    let mut a4 = _mm256_loadu_ps(o4);
    let mut a5 = _mm256_loadu_ps(o5);
    let mut b0 = _mm256_loadu_ps(o0.add(8));
    let mut b1 = _mm256_loadu_ps(o1.add(8));
    let mut b2 = _mm256_loadu_ps(o2.add(8));
    let mut b3 = _mm256_loadu_ps(o3.add(8));
    let mut b4 = _mm256_loadu_ps(o4.add(8));
    let mut b5 = _mm256_loadu_ps(o5.add(8));
    macro_rules! lane {
        ($row:literal, $a:ident, $b:ident, $k:ident, $x0:ident, $x1:ident) => {
            let weight = _mm256_broadcast_ss(&w[$row][$k]);
            $a = _mm256_fmadd_ps($x0, weight, $a);
            $b = _mm256_fmadd_ps($x1, weight, $b);
        };
    }
    for k in 0..width {
        let x = x.add(k).cast::<f32>();
        let x0 = _mm256_load_ps(x);
        let x1 = _mm256_load_ps(x.add(8));
        lane!(0, a0, b0, k, x0, x1);
        lane!(1, a1, b1, k, x0, x1);
        lane!(2, a2, b2, k, x0, x1);
        lane!(3, a3, b3, k, x0, x1);
        lane!(4, a4, b4, k, x0, x1);
        lane!(5, a5, b5, k, x0, x1);
    }
    _mm256_storeu_ps(o0, a0);
    _mm256_storeu_ps(o1, a1);
    _mm256_storeu_ps(o2, a2);
    _mm256_storeu_ps(o3, a3);
    _mm256_storeu_ps(o4, a4);
    _mm256_storeu_ps(o5, a5);
    _mm256_storeu_ps(o0.add(8), b0);
    _mm256_storeu_ps(o1.add(8), b1);
    _mm256_storeu_ps(o2.add(8), b2);
    _mm256_storeu_ps(o3.add(8), b3);
    _mm256_storeu_ps(o4.add(8), b4);
    _mm256_storeu_ps(o5.add(8), b5);
}

/// Decode a six-row weight tile into L1 and reuse it across all tokens.
/// Four consecutive tiles reuse the same activation super-block in L2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gemm_panel_avx2(
    dtype: DType,
    weights: &[u8],
    row_bytes: usize,
    rows: usize,
    panel: &[ActivationPanel],
    cols: usize,
    out: &mut [[f32; 64]; PREFILL_ROWS],
) {
    let mut decoded = [[0.0; 256]; 6];
    let block_size = dtype.block_size();
    let block_bytes = dtype.type_bytes();
    let row_tiles = rows.div_ceil(6);
    for k in (0..cols).step_by(256) {
        let width = (cols - k).min(256);
        for (group, dest) in out.as_chunks_mut::<6>().0.iter_mut().take(row_tiles).enumerate() {
            let first = group * 6;
            for (r, row) in decoded.iter_mut().enumerate() {
                if first + r >= rows {
                    row[..width].fill(0.0);
                    continue;
                }
                let block = weights
                    .as_ptr()
                    .add((first + r) * row_bytes + k / block_size * block_bytes);
                match dtype {
                    DType::Q4_K => dequant_panel_q4(block, row.as_mut_ptr()),
                    DType::Q5_K => dequant_panel_q5(block, row.as_mut_ptr()),
                    DType::Q6_K => dequant_panel_q6(block, row.as_mut_ptr()),
                    DType::Q8_0 => {
                        for (i, values) in row[..width].as_chunks_mut::<32>().0.iter_mut().enumerate() {
                            dequant_panel_q8(block.add(i * Q8_0_BLOCK_BYTES), values.as_mut_ptr());
                        }
                    }
                    _ => unreachable!(),
                }
            }
            for (tile, x) in panel.chunks_exact(cols).enumerate() {
                fma_panel_6x16(x.as_ptr().add(k), &decoded, dest, tile * 16, width);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone)]
#[repr(C, align(32))]
pub(crate) struct Q8PanelBlock {
    quants: [[u32; 8]; 64],
    sums: [[i16; 16]; 4],
    scales: [f32; 8],
}

#[cfg(target_arch = "x86_64")]
impl Q8PanelBlock {
    pub(crate) fn zero() -> Self {
        Self {
            quants: [[0; 8]; 64],
            sums: [[0; 16]; 4],
            scales: [0.0; 8],
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn pack_q8_panels(src: &[BlockQ8_K], batch: usize, nb: usize, dst: &mut [Q8PanelBlock]) {
    for (tile, panel) in dst.chunks_exact_mut(nb).enumerate() {
        for (k, block) in panel.iter_mut().enumerate() {
            for t in 0..8 {
                let token = tile * 8 + t;
                if token >= batch {
                    block.scales[t] = 0.0;
                    for section in &mut block.sums {
                        section[2 * t..2 * t + 2].fill(0);
                    }
                    for packet in &mut block.quants {
                        packet[t] = 0;
                    }
                    continue;
                }
                let x = &src[token * nb + k];
                block.scales[t] = x.d;
                for group in 0..8 {
                    block.sums[group / 2][2 * t + group % 2] =
                        x.bsums[group * 2] + x.bsums[group * 2 + 1];
                }
                for (packet, bytes) in block.quants.iter_mut().zip(x.qs.as_chunks::<4>().0) {
                    packet[t] = u32::from_le_bytes([
                        bytes[0] as u8,
                        bytes[1] as u8,
                        bytes[2] as u8,
                        bytes[3] as u8,
                    ]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
struct UnpackedQ4 {
    quants: [u32; 64],
    scales: [i16; 8],
    mins: [i16; 8],
    d: f32,
    m: f32,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn unpack_q4_panel(block: *const u8, out: &mut UnpackedQ4) {
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le_unchecked(block) as i32));
    out.d = _mm_cvtss_f32(dm);
    out.m = -_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
    let mask = _mm256_set1_epi8(15);
    for group in 0..4 {
        let packed = _mm256_loadu_si256(block.add(16 + 32 * group).cast());
        let lo = _mm256_and_si256(packed, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
        _mm256_storeu_si256(out.quants.as_mut_ptr().add(group * 16).cast(), lo);
        _mm256_storeu_si256(out.quants.as_mut_ptr().add(group * 16 + 8).cast(), hi);
    }
    let scales_and_mins = unpack_q4_scale_mins(block);
    _mm_storeu_si128(
        out.scales.as_mut_ptr().cast(),
        _mm256_castsi256_si128(scales_and_mins),
    );
    _mm_storeu_si128(
        out.mins.as_mut_ptr().cast(),
        _mm256_extracti128_si256::<1>(scales_and_mins),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dot_panel_4x8(w: &[UnpackedQ4; 4], x: &Q8PanelBlock, dst: &mut [[f32; 64]], t: usize) {
    let zero = _mm256_setzero_si256();
    let mut dots = [zero; 4];
    for group in 0..8 {
        // Each i16 lane accumulates 16 products, bounded by 16 * 15 * 127.
        let mut s0 = zero;
        let mut s1 = zero;
        let mut s2 = zero;
        let mut s3 = zero;
        for i in group * 8..(group + 1) * 8 {
            let act = _mm256_load_si256(x.quants[i].as_ptr().cast());
            let q0 = _mm256_set1_epi32(w[0].quants[i] as i32);
            let q1 = _mm256_set1_epi32(w[1].quants[i] as i32);
            let q2 = _mm256_set1_epi32(w[2].quants[i] as i32);
            let q3 = _mm256_set1_epi32(w[3].quants[i] as i32);
            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(q0, act));
            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(q1, act));
            s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(q2, act));
            s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(q3, act));
        }
        for (r, subtotal) in [s0, s1, s2, s3].into_iter().enumerate() {
            let sc = _mm256_set1_epi16(w[r].scales[group]);
            dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(sc, subtotal));
        }
    }
    let dx = _mm256_load_ps(x.scales.as_ptr());
    for (r, dst) in dst.iter_mut().enumerate() {
        let mut min_dot = zero;
        for (group, xs) in x.sums.iter().enumerate() {
            let xs = _mm256_load_si256(xs.as_ptr().cast());
            let m = w[r]
                .mins
                .as_ptr()
                .add(group * 2)
                .cast::<i32>()
                .read_unaligned();
            min_dot = _mm256_add_epi32(min_dot, _mm256_madd_epi16(xs, _mm256_set1_epi32(m)));
        }
        let d = _mm256_mul_ps(_mm256_set1_ps(w[r].d), dx);
        let m = _mm256_mul_ps(_mm256_set1_ps(w[r].m), dx);
        let out = dst.as_mut_ptr().add(t);
        let biased = _mm256_fmadd_ps(m, _mm256_cvtepi32_ps(min_dot), _mm256_loadu_ps(out));
        _mm256_storeu_ps(out, _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dots[r]), biased));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gemm_q4_k_packed_avx2(
    weights: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Q8PanelBlock],
    cols: usize,
    out: &mut [[f32; 64]; PREFILL_ROWS],
) {
    let nb = cols / 256;
    let mut w = std::array::from_fn(|_| UnpackedQ4 {
        quants: [0; 64],
        scales: [0; 8],
        mins: [0; 8],
        d: 0.0,
        m: 0.0,
    });
    for k in 0..nb {
        for (group, dest) in out[..rows].chunks_mut(4).enumerate() {
            for (r, decoded) in w[..dest.len()].iter_mut().enumerate() {
                let row = group * 4 + r;
                let block = weights.as_ptr().add(row * row_bytes + k * Q4_K_BLOCK_BYTES);
                unpack_q4_panel(block, decoded);
            }
            for (tile, panel) in x.chunks_exact(nb).enumerate() {
                dot_panel_4x8(&w, &panel[k], dest, tile * 8);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Lossless repacked CPU weight cache for Q4_K / Q6_K.
//
// Raw GGUF super-blocks are 144/210 bytes: non-power-of-two, unaligned, and
// their packed 6-bit scale/min tables are re-decoded with `get_scale_min_k4`
// on every token. The repacked form keeps the exact quantized payload (zero
// lossy steps) but stores the super-block header pre-decoded:
//   * Q4_K: 148-byte unit — f16 d/dmin, byte-aligned scales and mins
//     (0..63), then the untouched 128-byte nibble payload.
//   * Q6_K: 210-byte unit — f16 d, clean signed scale lanes, then the
//     untouched ql/qh payloads in GGUF order so the merge shuffles stay valid.
// Rows are interleaved in 4-row tiles ordered k-major: for every K
// super-block the four output rows sit contiguously, so a decode GEMV walks
// one sequential hardware-prefetched stream while sharing one BlockQ8_K
// load across four rows. Units stay byte-lean on purpose: decode is
// DRAM-bandwidth bound, so formats that expand the payload (for example
// nibble-isolated Q4_K at 2.2x bytes) cost more than the unpacking they save.
// Every repacked kernel performs the same integer arithmetic and f32 update
// order as the raw kernels, so results match them bit for bit.
// ----------------------------------------------------------------------------

pub const REPACK_TILE_ROWS: usize = 4;

#[derive(Clone)]
#[repr(C)]
pub struct RepackedQ4Block {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 8],
    pub mins: [u8; 8],
    pub quants: [u8; 128],
}

impl RepackedQ4Block {
    pub const ZERO: Self = Self {
        d: 0,
        dmin: 0,
        scales: [0; 8],
        mins: [0; 8],
        quants: [0; 128],
    };
}

#[derive(Clone)]
#[repr(C)]
pub struct RepackedQ6Block {
    pub d: u16,
    pub scales: [i8; 16],
    pub ql: [u8; 128],
    pub qh: [u8; 64],
}

impl RepackedQ6Block {
    pub const ZERO: Self = Self {
        d: 0,
        scales: [0; 16],
        ql: [0; 128],
        qh: [0; 64],
    };
}

pub enum RepackedBlocks {
    Q4K(Vec<RepackedQ4Block>),
    Q6K(Vec<RepackedQ6Block>),
}

/// Repacked copy of one weight matrix. Block `(tile, k, lane)` — row
/// `tile * REPACK_TILE_ROWS + lane`, super-block `k` — lives at index
/// `(tile * nb + k) * REPACK_TILE_ROWS + lane`.
pub struct RepackedWeights {
    pub rows: usize,
    pub cols: usize,
    pub blocks: RepackedBlocks,
}

/// Runtime gate for every repacked path. Repacking only pays off behind the
/// AVX2 kernels that consume it, so non-x86 hosts never build a cache.
#[cfg(target_arch = "x86_64")]
pub(crate) fn avx2_runtime_present() -> bool {
    has_avx2_fma_f16c()
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn avx2_runtime_present() -> bool {
    false
}

fn repack_q4_k_tile(
    data: &[u8],
    rows: usize,
    row_bytes: usize,
    nb: usize,
    tile: usize,
    out: &mut [RepackedQ4Block],
) {
    for k in 0..nb {
        for lane in 0..REPACK_TILE_ROWS {
            let row = tile * REPACK_TILE_ROWS + lane;
            let blk = &mut out[k * REPACK_TILE_ROWS + lane];
            if row >= rows {
                *blk = RepackedQ4Block::ZERO;
                continue;
            }
            let base = row * row_bytes + k * Q4_K_BLOCK_BYTES;
            blk.d = read_u16_le(data, base);
            blk.dmin = read_u16_le(data, base + 2);
            let scales = &data[base + 4..base + 16];
            for j in 0..8 {
                let (sc, min) = get_scale_min_k4(j, scales);
                blk.scales[j] = sc;
                blk.mins[j] = min;
            }
            blk.quants.copy_from_slice(&data[base + 16..base + 144]);
        }
    }
}

fn repack_q6_k_tile(
    data: &[u8],
    rows: usize,
    row_bytes: usize,
    nb: usize,
    tile: usize,
    out: &mut [RepackedQ6Block],
) {
    for k in 0..nb {
        for lane in 0..REPACK_TILE_ROWS {
            let row = tile * REPACK_TILE_ROWS + lane;
            let blk = &mut out[k * REPACK_TILE_ROWS + lane];
            if row >= rows {
                *blk = RepackedQ6Block::ZERO;
                continue;
            }
            let base = row * row_bytes + k * Q6_K_BLOCK_BYTES;
            blk.d = read_u16_le(data, base + 208);
            for j in 0..16 {
                blk.scales[j] = data[base + 192 + j] as i8;
            }
            blk.ql.copy_from_slice(&data[base..base + 128]);
            blk.qh.copy_from_slice(&data[base + 128..base + 192]);
        }
    }
}

/// Build the repacked copy of a Q4_K or Q6_K tensor, spreading tiles across
/// the caller's thread pool. Lossless: every scale, min, and quantized code
/// is copied verbatim. The buffer is allocated uninitialized and every unit
/// (including tile padding) is written by the workers, so first-touch page
/// faults also parallelize instead of serializing in a zeroing memset.
pub fn repack_weights(
    dtype: DType,
    data: &[u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
    pool: &crate::thread_pool::ThreadPool,
) -> RepackedWeights {
    let nb = cols / 256;
    let tiles = rows.div_ceil(REPACK_TILE_ROWS);
    let _profile = crate::cpu_profile::Timer::new("Repack");
    let blocks = match dtype {
        DType::Q4_K => {
            let mut blocks =
                Box::<[RepackedQ4Block]>::new_uninit_slice(tiles * nb * REPACK_TILE_ROWS);
            let addr = blocks.as_mut_ptr() as usize;
            pool.parallel_for(tiles, |first, end| {
                for tile in first..end {
                    let units = unsafe {
                        std::slice::from_raw_parts_mut(
                            (addr as *mut RepackedQ4Block)
                                .add(tile * nb * REPACK_TILE_ROWS),
                            nb * REPACK_TILE_ROWS,
                        )
                    };
                    repack_q4_k_tile(data, rows, row_bytes, nb, tile, units);
                }
            });
            RepackedBlocks::Q4K(Vec::from(unsafe { blocks.assume_init() }))
        }
        DType::Q6_K => {
            let mut blocks =
                Box::<[RepackedQ6Block]>::new_uninit_slice(tiles * nb * REPACK_TILE_ROWS);
            let addr = blocks.as_mut_ptr() as usize;
            pool.parallel_for(tiles, |first, end| {
                for tile in first..end {
                    let units = unsafe {
                        std::slice::from_raw_parts_mut(
                            (addr as *mut RepackedQ6Block)
                                .add(tile * nb * REPACK_TILE_ROWS),
                            nb * REPACK_TILE_ROWS,
                        )
                    };
                    repack_q6_k_tile(data, rows, row_bytes, nb, tile, units);
                }
            });
            RepackedBlocks::Q6K(Vec::from(unsafe { blocks.assume_init() }))
        }
        _ => unreachable!("repack_weights only accepts Q4_K/Q6_K"),
    };
    RepackedWeights { rows, cols, blocks }
}

impl RepackedWeights {
    pub fn nb(&self) -> usize {
        self.cols / 256
    }

    pub fn q4(&self) -> Option<&[RepackedQ4Block]> {
        match &self.blocks {
            RepackedBlocks::Q4K(blocks) => Some(blocks),
            _ => None,
        }
    }

    pub fn q6(&self) -> Option<&[RepackedQ6Block]> {
        match &self.blocks {
            RepackedBlocks::Q6K(blocks) => Some(blocks),
            _ => None,
        }
    }

    /// Four-row interleaved decode GEMV over one tile: `out[r]` is the dot
    /// product of row `tile * REPACK_TILE_ROWS + r` with `x`.
    pub fn vec_dot_tile(&self, tile: usize, x: &[BlockQ8_K], out: &mut [f32; REPACK_TILE_ROWS]) {
        let nb = self.nb();
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_f16c() {
            unsafe {
                match &self.blocks {
                    RepackedBlocks::Q4K(blocks) => vec_dot_q4_k_repacked_tile_avx2(
                        &blocks[tile * nb * REPACK_TILE_ROWS..(tile + 1) * nb * REPACK_TILE_ROWS],
                        x,
                        nb,
                        out,
                    ),
                    RepackedBlocks::Q6K(blocks) => vec_dot_q6_k_repacked_tile_avx2(
                        &blocks[tile * nb * REPACK_TILE_ROWS..(tile + 1) * nb * REPACK_TILE_ROWS],
                        x,
                        nb,
                        out,
                    ),
                }
            }
            return;
        }
        for lane in 0..REPACK_TILE_ROWS {
            out[lane] = self.vec_dot_row_scalar(tile, lane, x, nb);
        }
    }

    /// Strided single-row decode GEMV for tile-edge rows.
    pub fn vec_dot_row(&self, row: usize, x: &[BlockQ8_K]) -> f32 {
        let nb = self.nb();
        let tile = row / REPACK_TILE_ROWS;
        let lane = row % REPACK_TILE_ROWS;
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_f16c() {
            return unsafe {
                match &self.blocks {
                    RepackedBlocks::Q4K(blocks) => {
                        vec_dot_q4_k_repacked_row_avx2(blocks, tile, lane, x, nb)
                    }
                    RepackedBlocks::Q6K(blocks) => {
                        vec_dot_q6_k_repacked_row_avx2(blocks, tile, lane, x, nb)
                    }
                }
            };
        }
        self.vec_dot_row_scalar(tile, lane, x, nb)
    }

    fn vec_dot_row_scalar(&self, tile: usize, lane: usize, x: &[BlockQ8_K], nb: usize) -> f32 {
        match &self.blocks {
            RepackedBlocks::Q4K(blocks) => vec_dot_q4_k_repacked_scalar(blocks, tile, lane, x, nb),
            RepackedBlocks::Q6K(blocks) => vec_dot_q6_k_repacked_scalar(blocks, tile, lane, x, nb),
        }
    }
}

pub fn vec_dot_q4_k_repacked_scalar(
    blocks: &[RepackedQ4Block],
    tile: usize,
    lane: usize,
    x: &[BlockQ8_K],
    nb: usize,
) -> f32 {
    let mut total = 0.0;
    for k in 0..nb {
        let blk = &blocks[(tile * nb + k) * REPACK_TILE_ROWS + lane];
        let xb = &x[k];
        let d = f16_to_f32_scalar(blk.d) * xb.d;
        let dmin = f16_to_f32_scalar(blk.dmin) * xb.d;
        let mut sumi = 0i32;
        let mut sum_mins = 0i32;
        for c in 0..4 {
            let sc0 = blk.scales[2 * c] as i32;
            let sc1 = blk.scales[2 * c + 1] as i32;
            sum_mins += blk.mins[2 * c] as i32
                * (xb.bsums[4 * c] as i32 + xb.bsums[4 * c + 1] as i32);
            sum_mins += blk.mins[2 * c + 1] as i32
                * (xb.bsums[4 * c + 2] as i32 + xb.bsums[4 * c + 3] as i32);
            let q4 = &blk.quants[32 * c..32 * c + 32];
            let q8 = &xb.qs[64 * c..64 * c + 64];
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            for l in 0..32 {
                s0 += (q4[l] & 0x0f) as i32 * q8[l] as i32;
                s1 += (q4[l] >> 4) as i32 * q8[l + 32] as i32;
            }
            sumi += sc0 * s0 + sc1 * s1;
        }
        total += d * sumi as f32 - dmin * sum_mins as f32;
    }
    total
}

pub fn vec_dot_q6_k_repacked_scalar(
    blocks: &[RepackedQ6Block],
    tile: usize,
    lane: usize,
    x: &[BlockQ8_K],
    nb: usize,
) -> f32 {
    let mut total = 0.0;
    for k in 0..nb {
        let blk = &blocks[(tile * nb + k) * REPACK_TILE_ROWS + lane];
        let xb = &x[k];
        let d = f16_to_f32_scalar(blk.d) * xb.d;
        let mut sumi = 0i32;
        for h in 0..2 {
            let ql = &blk.ql[64 * h..64 * h + 64];
            let qh = &blk.qh[32 * h..32 * h + 32];
            let sc = &blk.scales[8 * h..8 * h + 8];
            let q8 = &xb.qs[128 * h..128 * h + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                sumi += (sc[is] as i32) * q1 * q8[l] as i32
                    + (sc[is + 2] as i32) * q2 * q8[l + 32] as i32
                    + (sc[is + 4] as i32) * q3 * q8[l + 64] as i32
                    + (sc[is + 6] as i32) * q4 * q8[l + 96] as i32;
            }
        }
        total += d * sumi as f32;
    }
    total
}

// The AVX2 repacked kernels mirror the raw kernels operation for operation:
// identical integer lanes, identical per-block f32 updates, identical k
// order. Results are therefore bit-identical to the raw AVX2 kernels (and to
// the scalar references), which keeps greedy decoding exactly stable.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q4_k_repacked_block_acc_avx2(
    blk: &RepackedQ4Block,
    xb: &BlockQ8_K,
    q8s: __m128i,
    acc: __m256,
    acc_m: __m128,
) -> (__m256, __m128) {
    let m4 = _mm256_set1_epi8(0x0f);
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le_unchecked(blk as *const _ as *const u8) as i32));
    let d = _mm_cvtss_f32(dm) * xb.d;
    let dmin = -_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm)) * xb.d;

    // scales[0..8] and mins[0..8] are contiguous: one load rebuilds the exact
    // 16-lane scales+mins vector the raw kernel derives via bit unpacking.
    let mins_and_scales = _mm256_cvtepu8_epi16(_mm_loadu_si128(blk.scales.as_ptr().cast()));
    let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
    let acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

    let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
    let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);
    let mut q4 = blk.quants.as_ptr();
    let mut q8 = xb.qs.as_ptr();
    let mut sumi = _mm256_setzero_si256();
    for j in 0..4 {
        let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j));
        let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));
        let bits = _mm256_loadu_si256(q4 as *const __m256i);
        q4 = q4.add(32);
        let q4l = _mm256_and_si256(bits, m4);
        let q4h = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
        let q8l = _mm256_loadu_si256(q8 as *const __m256i);
        q8 = q8.add(32);
        let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
        let q8h = _mm256_loadu_si256(q8 as *const __m256i);
        q8 = q8.add(32);
        let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
    }
    let acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    (acc, acc_m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_k_repacked_tile_avx2(
    units: &[RepackedQ4Block],
    x: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; REPACK_TILE_ROWS],
) {
    let mut acc = [_mm256_setzero_ps(); REPACK_TILE_ROWS];
    let mut acc_m = [_mm_setzero_ps(); REPACK_TILE_ROWS];
    let base = units.as_ptr();
    let xp = x.as_ptr();
    for k in 0..nb {
        let xb = &*xp.add(k);
        if k + 1 < nb {
            _mm_prefetch(base.add((k + 1) * REPACK_TILE_ROWS).cast(), _MM_HINT_T0);
        }
        let q8sums = _mm256_loadu_si256(xb.bsums.as_ptr().cast());
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        for r in 0..REPACK_TILE_ROWS {
            let blk = &*base.add(k * REPACK_TILE_ROWS + r);
            (acc[r], acc_m[r]) = q4_k_repacked_block_acc_avx2(blk, xb, q8s, acc[r], acc_m[r]);
        }
    }
    for r in 0..REPACK_TILE_ROWS {
        out[r] = hsum256_ps(acc[r]) + hsum128_ps(acc_m[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_k_repacked_row_avx2(
    blocks: &[RepackedQ4Block],
    tile: usize,
    lane: usize,
    x: &[BlockQ8_K],
    nb: usize,
) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for k in 0..nb {
        let blk = &blocks[(tile * nb + k) * REPACK_TILE_ROWS + lane];
        let xb = &x[k];
        let q8sums = _mm256_loadu_si256(xb.bsums.as_ptr().cast());
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        (acc, acc_m) = q4_k_repacked_block_acc_avx2(blk, xb, q8s, acc, acc_m);
    }
    hsum256_ps(acc) + hsum128_ps(acc_m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q6_k_repacked_block_sum_avx2(
    blk: &RepackedQ6Block,
    xb: &BlockQ8_K,
    sums: __m256i,
) -> __m256i {
    let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.scales.as_ptr().cast()));
    let mut sum = _mm256_sub_epi32(
        _mm256_setzero_si256(),
        _mm256_slli_epi32::<5>(_mm256_madd_epi16(sums, scales)),
    );
    let ql = blk.ql.as_ptr();
    let qh = blk.qh.as_ptr();
    for h in 0..2 {
        let scales = if h == 0 {
            _mm256_permute2x128_si256::<0x00>(scales, scales)
        } else {
            _mm256_permute2x128_si256::<0x11>(scales, scales)
        };
        let hi = _mm256_loadu_si256(qh.add(h * 32).cast());
        let lo0 = _mm256_loadu_si256(ql.add(h * 64).cast());
        let lo1 = _mm256_loadu_si256(ql.add(h * 64 + 32).cast());
        macro_rules! part {
            ($part:literal, $lo:ident) => {{
                let xq = _mm256_loadu_si256(xb.qs.as_ptr().add(h * 128 + $part * 32).cast());
                let weight = unpack_q6::<$part>($lo, hi);
                let scale = _mm256_shuffle_epi8(scales, scale_shuffle_q6($part));
                _mm256_madd_epi16(scale, _mm256_maddubs_epi16(weight, xq))
            }};
        }
        let lo = _mm256_add_epi32(part!(0, lo0), part!(1, lo1));
        let hi = _mm256_add_epi32(part!(2, lo0), part!(3, lo1));
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(lo, hi));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q6_k_repacked_tile_avx2(
    units: &[RepackedQ6Block],
    x: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; REPACK_TILE_ROWS],
) {
    let mut acc = [_mm256_setzero_ps(); REPACK_TILE_ROWS];
    let base = units.as_ptr();
    let xp = x.as_ptr();
    for k in 0..nb {
        let xb = &*xp.add(k);
        if k + 1 < nb {
            _mm_prefetch(base.add((k + 1) * REPACK_TILE_ROWS).cast(), _MM_HINT_T0);
        }
        let sums = _mm256_loadu_si256(xb.bsums.as_ptr().cast());
        for r in 0..REPACK_TILE_ROWS {
            let blk = &*base.add(k * REPACK_TILE_ROWS + r);
            let d = f16_to_f32_fast(blk.d) * xb.d;
            let sum = q6_k_repacked_block_sum_avx2(blk, xb, sums);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc[r]);
        }
    }
    for r in 0..REPACK_TILE_ROWS {
        out[r] = hsum256_ps(acc[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q6_k_repacked_row_avx2(
    blocks: &[RepackedQ6Block],
    tile: usize,
    lane: usize,
    x: &[BlockQ8_K],
    nb: usize,
) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for k in 0..nb {
        let blk = &blocks[(tile * nb + k) * REPACK_TILE_ROWS + lane];
        let xb = &x[k];
        let sums = _mm256_loadu_si256(xb.bsums.as_ptr().cast());
        let d = f16_to_f32_fast(blk.d) * xb.d;
        let sum = q6_k_repacked_block_sum_avx2(blk, xb, sums);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum256_ps(acc)
}

/// Batched prefill for one repacked Q4_K row against eight token-major
/// activation vectors. Mirrors `gemm_q4_k_row_avx2::<8>` exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gemm_q4_k_repacked_row8_avx2(
    blocks: &[RepackedQ4Block],
    row: usize,
    xg: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; 8],
) {
    let tile = row / REPACK_TILE_ROWS;
    let lane = row % REPACK_TILE_ROWS;
    let rowbase = tile * nb * REPACK_TILE_ROWS + lane;
    let mut total = [0.0f32; 8];
    for b in 0..nb {
        let blk = &blocks[rowbase + b * REPACK_TILE_ROWS];
        let dw = f16_to_f32_scalar(blk.d);
        let dminw = -f16_to_f32_scalar(blk.dmin);
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_loadu_si128(blk.scales.as_ptr().cast()));
        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);
        let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
        let mut acc: [__m256i; 8] = std::array::from_fn(|_| _mm256_setzero_si256());
        let mut corr = [0.0f32; 8];
        for t in 0..8 {
            let x = &xg[t * nb + b];
            let q8sums = _mm256_loadu_si256(x.bsums.as_ptr().cast());
            let q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256::<0>(q8sums),
                _mm256_extracti128_si256::<1>(q8sums),
            );
            let prod = _mm_madd_epi16(mins, q8s);
            corr[t] = dminw * x.d * hsum128_ps(_mm_cvtepi32_ps(prod));
        }
        let mask0f = _mm256_set1_epi8(0x0f);
        for c in 0..4 {
            let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * c));
            let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * c + 1));
            let raw = _mm256_loadu_si256(blk.quants.as_ptr().add(32 * c).cast());
            let lo = _mm256_and_si256(raw, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask0f);
            for t in 0..8 {
                let x = &xg[t * nb + b];
                let q8p = x.qs.as_ptr().add(64 * c);
                let xlo = _mm256_loadu_si256(q8p as *const __m256i);
                let xhi = _mm256_loadu_si256(q8p.add(32) as *const __m256i);
                let plo = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(lo, xlo));
                let phi = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(hi, xhi));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_add_epi32(plo, phi));
            }
        }
        for t in 0..8 {
            let xd = xg[t * nb + b].d;
            total[t] += dw * xd * hsum256_epi32(acc[t]) as f32 + corr[t];
        }
    }
    *out = total;
}

/// Batched prefill for one repacked Q6_K row against eight token-major
/// activation vectors. Mirrors `gemm_q6_k_row_avx2::<8>` exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gemm_q6_k_repacked_row8_avx2(
    blocks: &[RepackedQ6Block],
    row: usize,
    xg: &[BlockQ8_K],
    nb: usize,
    out: &mut [f32; 8],
) {
    let tile = row / REPACK_TILE_ROWS;
    let lane = row % REPACK_TILE_ROWS;
    let rowbase = tile * nb * REPACK_TILE_ROWS + lane;
    let mask0f = _mm256_set1_epi8(0x0f);
    let mask03 = _mm256_set1_epi8(0x03);
    let mut total = [0.0f32; 8];
    for b in 0..nb {
        let blk = &blocks[rowbase + b * REPACK_TILE_ROWS];
        let dw = f16_to_f32_fast(blk.d);
        let mut acc: [__m256i; 8] = std::array::from_fn(|_| _mm256_setzero_si256());
        for h in 0..2 {
            let ql = blk.ql.as_ptr().add(h * 64);
            let qh = blk.qh.as_ptr().add(h * 32);
            let ql0 = _mm256_loadu_si256(ql.cast());
            let ql1 = _mm256_loadu_si256(ql.add(32).cast());
            let qhv = _mm256_loadu_si256(qh.cast());
            let u1 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask03)),
            );
            let u2 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask03)),
            );
            let u3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask03)),
            );
            let u4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask03)),
            );
            macro_rules! make_sc {
                ($lo:expr, $hi:expr) => {{
                    let lo128 = _mm_set1_epi16(($lo) as i16);
                    let hi128 = _mm_set1_epi16(($hi) as i16);
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo128), hi128)
                }};
            }
            let sc = &blk.scales[8 * h..8 * h + 8];
            let sc1 = make_sc!(sc[0], sc[1]);
            let sc2 = make_sc!(sc[2], sc[3]);
            let sc3 = make_sc!(sc[4], sc[5]);
            let sc4 = make_sc!(sc[6], sc[7]);
            for t in 0..8 {
                let q8 = xg[t * nb + b].qs.as_ptr().add(128 * h);
                let p1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256(q8 as *const __m256i));
                let p2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256(q8.add(32) as *const __m256i));
                let p3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256(q8.add(64) as *const __m256i));
                let p4 = _mm256_maddubs_epi16(u4, _mm256_loadu_si256(q8.add(96) as *const __m256i));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p1, sc1));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p2, sc2));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p3, sc3));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p4, sc4));
            }
        }
        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.scales.as_ptr().cast()));
        for t in 0..8 {
            let x = &xg[t * nb + b];
            let bsum16 = _mm256_loadu_si256(x.bsums.as_ptr().cast());
            let corr32 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc16, bsum16));
            let sumi = _mm256_sub_epi32(acc[t], corr32);
            total[t] += dw * x.d * hsum256_epi32(sumi) as f32;
        }
    }
    *out = total;
}

/// Portable dispatcher: one repacked row against an eight-token group.
pub fn gemm_repacked_row8(w: &RepackedWeights, row: usize, xg: &[BlockQ8_K], nb: usize, out: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        unsafe {
            match &w.blocks {
                RepackedBlocks::Q4K(blocks) => {
                    gemm_q4_k_repacked_row8_avx2(blocks, row, xg, nb, out)
                }
                RepackedBlocks::Q6K(blocks) => {
                    gemm_q6_k_repacked_row8_avx2(blocks, row, xg, nb, out)
                }
            }
        }
        return;
    }
    let tile = row / REPACK_TILE_ROWS;
    let lane = row % REPACK_TILE_ROWS;
    for (t, value) in out.iter_mut().enumerate() {
        *value = w.vec_dot_row_scalar(tile, lane, &xg[t * nb..(t + 1) * nb], nb);
    }
}

/// Q4_K prefill microkernel over repacked tiles for the int8 panel path
/// (batch >= 32). Builds the same `UnpackedQ4` registers the raw packed
/// kernel derives per call, but with the scale/min decoding already done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn unpack_q4_repacked(blk: &RepackedQ4Block, out: &mut UnpackedQ4) {
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le_unchecked(blk as *const _ as *const u8) as i32));
    out.d = _mm_cvtss_f32(dm);
    out.m = -_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
    let mask = _mm256_set1_epi8(15);
    for group in 0..4 {
        let packed = _mm256_loadu_si256(blk.quants.as_ptr().add(32 * group).cast());
        let lo = _mm256_and_si256(packed, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
        _mm256_storeu_si256(out.quants.as_mut_ptr().add(group * 16).cast(), lo);
        _mm256_storeu_si256(out.quants.as_mut_ptr().add(group * 16 + 8).cast(), hi);
    }
    let sm = _mm256_cvtepu8_epi16(_mm_loadu_si128(blk.scales.as_ptr().cast()));
    _mm_storeu_si128(out.scales.as_mut_ptr().cast(), _mm256_castsi256_si128(sm));
    _mm_storeu_si128(out.mins.as_mut_ptr().cast(), _mm256_extracti128_si256::<1>(sm));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gemm_q4_k_repacked_packed_avx2(
    blocks: &[RepackedQ4Block],
    first_row: usize,
    rows: usize,
    x: &[Q8PanelBlock],
    nb: usize,
    out: &mut [[f32; 64]; PREFILL_ROWS],
) {
    let mut w = std::array::from_fn(|_| UnpackedQ4 {
        quants: [0; 64],
        scales: [0; 8],
        mins: [0; 8],
        d: 0.0,
        m: 0.0,
    });
    let first_tile = first_row / REPACK_TILE_ROWS;
    for k in 0..nb {
        for (group, dest) in out[..rows].chunks_mut(4).enumerate() {
            let tile = first_tile + group;
            for r in 0..dest.len() {
                unpack_q4_repacked(
                    &blocks[(tile * nb + k) * REPACK_TILE_ROWS + r],
                    &mut w[r],
                );
            }
            for (tile, panel) in x.chunks_exact(nb).enumerate() {
                dot_panel_4x8(&w, &panel[k], dest, tile * 8);
            }
        }
    }
}

/// F32-panel dequant of one repacked Q4_K block; identical output values to
/// `dequant_panel_q4` with the scale/min bit unpacking precomputed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dequant_panel_q4_repacked(blk: &RepackedQ4Block, out: *mut f32) {
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le_unchecked(blk as *const _ as *const u8) as i32));
    let d = _mm_cvtss_f32(dm);
    let m = -_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
    let mask = _mm256_set1_epi8(15);
    for group in 0..4 {
        let packed = _mm256_loadu_si256(blk.quants.as_ptr().add(32 * group).cast());
        let lo = _mm256_and_si256(packed, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
        for (i, qs) in [lo, hi].into_iter().enumerate() {
            let j = group * 2 + i;
            let scale = _mm256_set1_ps(d * blk.scales[j] as f32);
            let offset = _mm256_set1_ps(m * blk.mins[j] as f32);
            dequant_k_group::<false>(_mm256_castsi256_si128(qs), scale, offset, out.add(j * 32));
            dequant_k_group::<false>(
                _mm256_extracti128_si256::<1>(qs),
                scale,
                offset,
                out.add(j * 32 + 16),
            );
        }
    }
}

/// F32-panel dequant of one repacked Q6_K block; identical output values to
/// `dequant_panel_q6` with the scales already in clean lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dequant_panel_q6_repacked(blk: &RepackedQ6Block, out: *mut f32) {
    let d = f16_to_f32_fast(blk.d);
    let zero = _mm256_setzero_ps();
    for h in 0..2 {
        let lo0 = _mm256_loadu_si256(blk.ql.as_ptr().add(h * 64).cast());
        let lo1 = _mm256_loadu_si256(blk.ql.as_ptr().add(h * 64 + 32).cast());
        let hi = _mm256_loadu_si256(blk.qh.as_ptr().add(h * 32).cast());
        let qs = [
            unpack_q6::<0>(lo0, hi),
            unpack_q6::<1>(lo1, hi),
            unpack_q6::<2>(lo0, hi),
            unpack_q6::<3>(lo1, hi),
        ];
        for (i, qs) in qs.into_iter().enumerate() {
            let qs = _mm256_sub_epi8(qs, _mm256_set1_epi8(32));
            let group = h * 8 + i * 2;
            let scales = blk.scales.as_ptr().add(group);
            let s0 = _mm256_set1_ps(d * *scales as f32);
            let s1 = _mm256_set1_ps(d * *scales.add(1) as f32);
            dequant_k_group::<true>(_mm256_castsi256_si128(qs), s0, zero, out.add(group * 16));
            dequant_k_group::<true>(
                _mm256_extracti128_si256::<1>(qs),
                s1,
                zero,
                out.add((group + 1) * 16),
            );
        }
    }
}

/// Repacked variant of `gemm_panel_avx2` for the 16-token float panel path
/// (batch 8..31): rows are decoded from the pre-decoded repacked units.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gemm_panel_repacked_avx2(
    w: &RepackedWeights,
    first_row: usize,
    rows: usize,
    panel: &[ActivationPanel],
    cols: usize,
    out: &mut [[f32; 64]; PREFILL_ROWS],
) {
    let mut decoded = [[0.0; 256]; 6];
    let nb = cols / 256;
    let row_tiles = rows.div_ceil(6);
    for k in (0..cols).step_by(256) {
        let width = (cols - k).min(256);
        for (group, dest) in out.as_chunks_mut::<6>().0.iter_mut().take(row_tiles).enumerate() {
            let first = first_row + group * 6;
            for (r, row) in decoded.iter_mut().enumerate() {
                if first + r >= first_row + rows {
                    row[..width].fill(0.0);
                    continue;
                }
                let rowi = first + r;
                let kb = k / 256;
                let unit = (rowi / REPACK_TILE_ROWS * nb + kb) * REPACK_TILE_ROWS
                    + rowi % REPACK_TILE_ROWS;
                match &w.blocks {
                    RepackedBlocks::Q4K(blocks) => {
                        dequant_panel_q4_repacked(&blocks[unit], row.as_mut_ptr())
                    }
                    RepackedBlocks::Q6K(blocks) => {
                        dequant_panel_q6_repacked(&blocks[unit], row.as_mut_ptr())
                    }
                }
            }
            for (tile, x) in panel.chunks_exact(cols).enumerate() {
                fma_panel_6x16(x.as_ptr().add(k), &decoded, dest, tile * 16, width);
            }
        }
    }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * (self.next() as f32 / u32::MAX as f32)
        }
        fn byte(&mut self) -> u8 { (self.next() & 0xff) as u8 }
    }

    fn put_f16(dst: &mut [u8], off: usize, v: f32) {
        dst[off..off + 2].copy_from_slice(&f32_to_f16_scalar(v).to_le_bytes());
    }

    fn close(got: f32, reference: f32, name: &str) {
        let err = (got - reference).abs() / (reference.abs() + 1e-4);
        assert!(err < 2e-5, "{name}: {got} vs {reference} rel={err}");
    }

    #[test]
    fn dequantize_affine_and_five_bit_blocks() {
        for (dtype, d, m, high, low_offset, halves) in [
            (DType::Q4_1, 0.5, -1.0, [0; 4], 4, [-1.0, 6.5]),
            (DType::Q5_0, -0.25, 0.0, [0, 0, 255, 255], 6, [4.0, -3.75]),
            (DType::Q5_1, 0.25, 0.5, [255, 255, 0, 0], 8, [4.5, 4.25]),
        ] {
            let mut block = vec![0; dtype.type_bytes()];
            put_f16(&mut block, 0, d);
            if dtype != DType::Q5_0 {
                put_f16(&mut block, 2, m);
            }
            if low_offset > 4 {
                block[low_offset - 4..low_offset].copy_from_slice(&high);
            }
            block[low_offset..].fill(0xf0);

            let mut row = [f32::NAN; 32];
            dequantize_row(dtype, &block, &mut row).unwrap();
            assert_eq!(row[..16], [halves[0]; 16], "{dtype:?}");
            assert_eq!(row[16..], [halves[1]; 16], "{dtype:?}");
        }
    }

    #[test]
    fn dequantize_two_and_three_bit_k_groups() {
        let mut q2 = [0; 84];
        for pair in q2[..16].as_chunks_mut::<2>().0 {
            *pair = [0x12, 0x34];
        }
        q2[16..48].fill(0xe4);
        q2[48..80].fill(0x1b);
        put_f16(&mut q2, 80, 0.5);
        put_f16(&mut q2, 82, 0.25);
        let q2_expected = [
            -0.25, -0.75, 0.75, 1.25, 1.75, 3.25, 2.75, 5.25,
            2.75, 5.25, 1.75, 3.25, 0.75, 1.25, -0.25, -0.75,
        ];

        let mut q3 = [0; 110];
        q3[..16].fill(0x55);
        q3[16..32].fill(0xaa);
        q3[32..64].fill(0xe4);
        q3[64..96].fill(0x1b);
        q3[96..104].copy_from_slice(&[0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7]);
        q3[104..108].fill(0x78);
        put_f16(&mut q3, 108, 0.25);
        let q3_expected = [0, 124, 90, -29, 8, -10, -6, 21, 72, -25, -52, 54, -4, 9, 8, 0]
            .map(|v| v as f32 * 0.25);

        for (dtype, block, expected) in [
            (DType::Q2_K, q2.as_slice(), q2_expected),
            (DType::Q3_K, q3.as_slice(), q3_expected),
        ] {
            let mut row = [f32::NAN; 256];
            dequantize_row(dtype, block, &mut row).unwrap();
            for (group, value) in row.as_chunks::<16>().0.iter().zip(expected) {
                assert_eq!(group, &[value; 16], "{dtype:?}");
            }
        }
    }

    #[test]
    fn dequantize_rejects_partial_quantized_blocks() {
        for dtype in [
            DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1, DType::Q8_0,
            DType::Q2_K, DType::Q3_K, DType::Q4_K, DType::Q5_K, DType::Q6_K,
        ] {
            let bytes = vec![0; dtype.type_bytes()];
            let mut row = vec![17.0; dtype.block_size() + 1];
            assert!(dequantize_row(dtype, &bytes, &mut row).is_err(), "{dtype:?}");
            assert!(row.iter().all(|&v| v == 17.0), "{dtype:?}");
        }
    }

    #[test]
    fn q8_0_avx2_quantization_matches_scalar_exactly() {
        let mut rng = Lcg(77123);
        let x: Vec<f32> = (0..1024)
            .map(|i| {
                if i < 32 {
                    0.0
                } else {
                    rng.f32(-20.0, 20.0)
                }
            })
            .collect();
        let got = quantize_act_q8_0(&x);
        for (b, got) in got.iter().enumerate() {
            let x = &x[b * 32..b * 32 + 32];
            let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut bsum = 0i32;
            assert_eq!(got.d.to_bits(), (amax / 127.0).to_bits());
            for i in 0..32 {
                let q = ((x[i] * id).round() as i32).clamp(-127, 127);
                bsum += q;
                assert_eq!(got.qs[i], q as i8, "block {b} lane {i}");
            }
            assert_eq!(got.bsum, bsum, "block {b}");
        }
    }

    #[test]
    fn q8_0_two_rows_matches_single_row_and_scalar() {
        let n = 512;
        let nb = n / 32;
        let mut rng = Lcg(9182);
        let x: Vec<f32> = (0..n).map(|_| rng.f32(-1.5, 1.5)).collect();
        let xq = quantize_act_q8_0(&x);
        let mut rows = vec![vec![0u8; nb * Q8_0_BLOCK_BYTES]; 2];
        for (r, row) in rows.iter_mut().enumerate() {
            for b in 0..nb {
                let base = b * Q8_0_BLOCK_BYTES;
                put_f16(row, base, 0.02 + r as f32 * 0.01);
                for i in 0..32 {
                    row[base + 2 + i] = rng.byte();
                }
            }
        }
        let (g0, g1) = vec_dot_q8_0_q8_0_2rows(&rows[0], &rows[1], &xq, nb);
        close(g0, vec_dot_q8_0_q8_0_scalar(&rows[0], &xq, nb), "row0 scalar");
        close(g1, vec_dot_q8_0_q8_0_scalar(&rows[1], &xq, nb), "row1 scalar");
        if has_avx2_fma_f16c() {
            assert_eq!(g0, vec_dot_q8_0_q8_0(&rows[0], &xq, nb));
            assert_eq!(g1, vec_dot_q8_0_q8_0(&rows[1], &xq, nb));
        }
    }

    #[test]
    fn q4_k_and_q6_k_two_rows_match_scalar_references() {
        let n = 512;
        let nb = n / 256;
        let mut rng = Lcg(551124);
        let x: Vec<f32> = (0..n).map(|_| rng.f32(-1.5, 1.5)).collect();
        let xq = quantize_act_q8_k(&x);

        let mut q4_rows = vec![vec![0u8; nb * Q4_K_BLOCK_BYTES]; 4];
        for (r, row) in q4_rows.iter_mut().enumerate() {
            for byte in row.iter_mut() {
                *byte = rng.byte();
            }
            for b in 0..nb {
                let base = b * Q4_K_BLOCK_BYTES;
                put_f16(row, base, 0.015 + r as f32 * 0.007);
                put_f16(row, base + 2, 0.006 + r as f32 * 0.003);
            }
        }
        let (g0, g1) = vec_dot_q4_k_q8_k_2rows(&q4_rows[0], &q4_rows[1], &xq, nb);
        close(g0, vec_dot_q4_k_q8_k_scalar(&q4_rows[0], &xq, nb), "q4 row0 scalar");
        close(g1, vec_dot_q4_k_q8_k_scalar(&q4_rows[1], &xq, nb), "q4 row1 scalar");

        let mut q6_rows = vec![vec![0u8; nb * Q6_K_BLOCK_BYTES]; 4];
        for (r, row) in q6_rows.iter_mut().enumerate() {
            for byte in row.iter_mut() {
                *byte = rng.byte();
            }
            for b in 0..nb {
                put_f16(row, b * Q6_K_BLOCK_BYTES + 208, 0.018 + r as f32 * 0.005);
            }
        }
        let (g0, g1) = vec_dot_q6_k_q8_k_2rows(&q6_rows[0], &q6_rows[1], &xq, nb);
        close(g0, vec_dot_q6_k_q8_k_scalar(&q6_rows[0], &xq, nb), "q6 row0 scalar");
        close(g1, vec_dot_q6_k_q8_k_scalar(&q6_rows[1], &xq, nb), "q6 row1 scalar");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vnni_q8_0_two_rows_matches_scalar_when_available() {
        if !has_avx512_vnni() { return; }
        let nb = 3;
        let x = [ActQ8_0 {
            d: 1.0,
            bsum: i32::from(i8::MIN) * 32,
            qs: [i8::MIN; 32],
        }; 3];
        let mut rows = vec![vec![i8::MIN as u8; nb * Q8_0_BLOCK_BYTES]; 2];
        for row in &mut rows {
            for b in 0..nb { put_f16(row, b * Q8_0_BLOCK_BYTES, 1.0 + b as f32); }
        }
        let (g0, g1) = unsafe { vnni::dot_q8_0_2rows(&rows[0], &rows[1], &x, nb) };
        assert_eq!(g0, vec_dot_q8_0_q8_0_scalar(&rows[0], &x, nb));
        assert_eq!(g1, vec_dot_q8_0_q8_0_scalar(&rows[1], &x, nb));
    }

    fn random_q4_k_rows(rng: &mut Lcg, rows: usize, nb: usize) -> Vec<Vec<u8>> {
        let mut raw = vec![vec![0u8; nb * Q4_K_BLOCK_BYTES]; rows];
        for row in &mut raw {
            for byte in row.iter_mut() {
                *byte = rng.byte();
            }
            for b in 0..nb {
                let base = b * Q4_K_BLOCK_BYTES;
                put_f16(row, base, 0.015);
                put_f16(row, base + 2, 0.006);
            }
        }
        raw
    }

    fn random_q6_k_rows(rng: &mut Lcg, rows: usize, nb: usize) -> Vec<Vec<u8>> {
        let mut raw = vec![vec![0u8; nb * Q6_K_BLOCK_BYTES]; rows];
        for row in &mut raw {
            for byte in row.iter_mut() {
                *byte = rng.byte();
            }
            for b in 0..nb {
                put_f16(row, b * Q6_K_BLOCK_BYTES + 208, 0.018);
            }
        }
        raw
    }

    fn concat_rows(raw: &[Vec<u8>], row_bytes: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(raw.len() * row_bytes);
        for row in raw {
            data.extend_from_slice(row);
        }
        data
    }

    #[test]
    fn repacked_blocks_preserve_every_raw_byte() {
        let nb = 3;
        let mut rng = Lcg(2024);
        let q4 = random_q4_k_rows(&mut rng, 5, nb);
        let data = concat_rows(&q4, nb * Q4_K_BLOCK_BYTES);
        let pool = crate::thread_pool::ThreadPool::new(2);
        let packed = repack_weights(
            DType::Q4_K,
            &data,
            5,
            nb * 256,
            nb * Q4_K_BLOCK_BYTES,
            &pool,
        );
        let blocks = packed.q4().unwrap();
        assert_eq!(blocks.len(), 2 * nb * REPACK_TILE_ROWS);
        for row in 0..5 {
            for k in 0..nb {
                let base = k * Q4_K_BLOCK_BYTES;
                let blk = &blocks[(row / REPACK_TILE_ROWS * nb + k) * REPACK_TILE_ROWS + row % REPACK_TILE_ROWS];
                assert_eq!(blk.d, u16::from_le_bytes([q4[row][base], q4[row][base + 1]]));
                assert_eq!(blk.dmin, u16::from_le_bytes([q4[row][base + 2], q4[row][base + 3]]));
                for j in 0..8 {
                    let (sc, min) = get_scale_min_k4(j, &q4[row][base + 4..base + 16]);
                    assert_eq!(blk.scales[j], sc, "q4 scale {j}");
                    assert_eq!(blk.mins[j], min, "q4 min {j}");
                }
                assert_eq!(blk.quants, &q4[row][base + 16..base + 144]);
            }
        }

        let q6 = random_q6_k_rows(&mut rng, 5, nb);
        let data = concat_rows(&q6, nb * Q6_K_BLOCK_BYTES);
        let packed = repack_weights(
            DType::Q6_K,
            &data,
            5,
            nb * 256,
            nb * Q6_K_BLOCK_BYTES,
            &pool,
        );
        let blocks = packed.q6().unwrap();
        for row in 0..5 {
            for k in 0..nb {
                let base = k * Q6_K_BLOCK_BYTES;
                let blk = &blocks[(row / REPACK_TILE_ROWS * nb + k) * REPACK_TILE_ROWS + row % REPACK_TILE_ROWS];
                assert_eq!(blk.d, u16::from_le_bytes([q6[row][base + 208], q6[row][base + 209]]));
                for j in 0..16 {
                    assert_eq!(blk.scales[j], q6[row][base + 192 + j] as i8, "q6 scale {j}");
                }
                assert_eq!(blk.ql, &q6[row][base..base + 128]);
                assert_eq!(blk.qh, &q6[row][base + 128..base + 192]);
            }
        }
    }

    #[test]
    fn repacked_q4_k_q6_k_gemv_match_raw_kernels() {
        let nb = 3;
        let mut rng = Lcg(8081);
        let x: Vec<f32> = (0..nb * 256).map(|_| rng.f32(-1.5, 1.5)).collect();
        let xq = quantize_act_q8_k(&x);
        let pool = crate::thread_pool::ThreadPool::new(2);
        // Bit-identical comparison is only guaranteed while the raw dispatch
        // and the repacked kernel use the same SIMD backend.
        let exact = !has_avx512_vnni();

        let rows = 5usize;
        let q4 = random_q4_k_rows(&mut rng, rows, nb);
        let data = concat_rows(&q4, nb * Q4_K_BLOCK_BYTES);
        let packed = repack_weights(DType::Q4_K, &data, rows, nb * 256, nb * Q4_K_BLOCK_BYTES, &pool);
        let mut tile_out = [0.0f32; REPACK_TILE_ROWS];
        for tile in 0..rows.div_ceil(REPACK_TILE_ROWS) {
            packed.vec_dot_tile(tile, &xq, &mut tile_out);
            for lane in 0..REPACK_TILE_ROWS {
                let row = tile * REPACK_TILE_ROWS + lane;
                if row >= rows {
                    continue;
                }
                let raw = vec_dot_q4_k_q8_k(&q4[row], &xq, nb);
                let reference = vec_dot_q4_k_q8_k_scalar(&q4[row], &xq, nb);
                close(tile_out[lane], reference, "q4 tile scalar");
                close(packed.vec_dot_row(row, &xq), reference, "q4 row scalar");
                if exact {
                    assert_eq!(tile_out[lane], raw, "q4 tile row {row}");
                    assert_eq!(packed.vec_dot_row(row, &xq), raw, "q4 strided row {row}");
                }
            }
        }

        let q6 = random_q6_k_rows(&mut rng, rows, nb);
        let data = concat_rows(&q6, nb * Q6_K_BLOCK_BYTES);
        let packed = repack_weights(DType::Q6_K, &data, rows, nb * 256, nb * Q6_K_BLOCK_BYTES, &pool);
        for tile in 0..rows.div_ceil(REPACK_TILE_ROWS) {
            packed.vec_dot_tile(tile, &xq, &mut tile_out);
            for lane in 0..REPACK_TILE_ROWS {
                let row = tile * REPACK_TILE_ROWS + lane;
                if row >= rows {
                    continue;
                }
                let reference = vec_dot_q6_k_q8_k_scalar(&q6[row], &xq, nb);
                close(tile_out[lane], reference, "q6 tile scalar");
                close(packed.vec_dot_row(row, &xq), reference, "q6 row scalar");
                if exact {
                    let raw = vec_dot_q6_k_q8_k(&q6[row], &xq, nb);
                    assert_eq!(tile_out[lane], raw, "q6 tile row {row}");
                    assert_eq!(packed.vec_dot_row(row, &xq), raw, "q6 strided row {row}");
                }
            }
        }
    }

    #[test]
    fn repacked_q4_k_q6_k_prefill_match_raw_batch_kernels() {
        let nb = 3;
        let batch = 8;
        let mut rng = Lcg(31337);
        let mut tokens = Vec::with_capacity(batch * nb);
        for _ in 0..batch {
            let x: Vec<f32> = (0..nb * 256).map(|_| rng.f32(-1.5, 1.5)).collect();
            tokens.extend(quantize_act_q8_k(&x));
        }
        let pool = crate::thread_pool::ThreadPool::new(2);
        let exact = !has_avx512_vnni();

        let rows = 6usize;
        let q4 = random_q4_k_rows(&mut rng, rows, nb);
        let data = concat_rows(&q4, nb * Q4_K_BLOCK_BYTES);
        let packed = repack_weights(DType::Q4_K, &data, rows, nb * 256, nb * Q4_K_BLOCK_BYTES, &pool);
        for row in 0..rows {
            let mut got = [f32::NAN; 8];
            gemm_repacked_row8(&packed, row, &tokens, nb, &mut got);
            let mut raw = [f32::NAN; 8];
            gemm_q4_k_q8_k_batch::<8>(&q4[row], &tokens, nb, &mut raw);
            for t in 0..batch {
                close(got[t], raw[t], "q4 prefill");
                if exact {
                    assert_eq!(got[t], raw[t], "q4 prefill row {row} token {t}");
                }
            }
        }

        let q6 = random_q6_k_rows(&mut rng, rows, nb);
        let data = concat_rows(&q6, nb * Q6_K_BLOCK_BYTES);
        let packed = repack_weights(DType::Q6_K, &data, rows, nb * 256, nb * Q6_K_BLOCK_BYTES, &pool);
        for row in 0..rows {
            let mut got = [f32::NAN; 8];
            gemm_repacked_row8(&packed, row, &tokens, nb, &mut got);
            let mut raw = [f32::NAN; 8];
            gemm_q6_k_q8_k_batch::<8>(&q6[row], &tokens, nb, &mut raw);
            for t in 0..batch {
                close(got[t], raw[t], "q6 prefill");
                if exact {
                    assert_eq!(got[t], raw[t], "q6 prefill row {row} token {t}");
                }
            }
        }
    }
}
