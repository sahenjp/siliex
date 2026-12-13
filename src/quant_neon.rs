use super::*;
use std::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_float<const HALF: bool>(w: &[u8], x: &[f32], n: usize) -> f32 {
    let width = if HALF { 2 } else { 4 };
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 8 <= n {
        let p = w.as_ptr().add(i * width);
        let (a0, a1) = if HALF {
            let bits = vreinterpretq_f16_u16(vld1q_u16(p.cast()));
            (
                vcvt_f32_f16(vget_low_f16(bits)),
                vcvt_f32_f16(vget_high_f16(bits)),
            )
        } else {
            (vld1q_f32(p.cast()), vld1q_f32(p.add(16).cast()))
        };
        acc0 = vfmaq_f32(acc0, a0, vld1q_f32(x.as_ptr().add(i)));
        acc1 = vfmaq_f32(acc1, a1, vld1q_f32(x.as_ptr().add(i + 4)));
        i += 8;
    }
    let tail = if HALF {
        vec_dot_f16_bytes_scalar(&w[i * width..], &x[i..], n - i)
    } else {
        vec_dot_f32_bytes_scalar(&w[i * width..], &x[i..], n - i)
    };
    vaddvq_f32(vaddq_f32(acc0, acc1)) + tail
}

#[inline(always)]
unsafe fn dot<const DOTPROD: bool>(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    if DOTPROD {
        vdotq_s32(acc, w, x)
    } else {
        let low = vpaddlq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(x)));
        let high = vpaddlq_s16(vmull_high_s8(w, x));
        vaddq_s32(acc, vaddq_s32(low, high))
    }
}

macro_rules! dispatch_dotprod {
    ($entry:ident, $kernel:ident, $block:ty) => {
        pub(super) unsafe fn $entry<const Q: u8>(w: &[u8], x: &[$block], nb: usize) -> f32 {
            #[target_feature(enable = "neon,dotprod")]
            unsafe fn with_dotprod<const Q: u8>(w: &[u8], x: &[$block], nb: usize) -> f32 {
                $kernel::<Q, true>(w, x, nb)
            }

            #[target_feature(enable = "neon")]
            unsafe fn baseline<const Q: u8>(w: &[u8], x: &[$block], nb: usize) -> f32 {
                $kernel::<Q, false>(w, x, nb)
            }

            if std::arch::is_aarch64_feature_detected!("dotprod") {
                with_dotprod::<Q>(w, x, nb)
            } else {
                baseline::<Q>(w, x, nb)
            }
        }
    };
}

dispatch_dotprod!(dot_32, dot_32_neon, ActQ8_0);
dispatch_dotprod!(dot_k, dot_k_neon, BlockQ8_K);

#[inline(always)]
unsafe fn dot_32_neon<const Q: u8, const DOTPROD: bool>(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    let stride = if Q == 8 {
        Q8_0_BLOCK_BYTES
    } else {
        Q4_0_BLOCK_BYTES
    };
    let mask = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut total = 0.0;
    for (i, xb) in x[..nb].iter().enumerate() {
        let base = i * stride;
        let p = w.as_ptr().add(base + 2);
        let (lo, hi) = if Q == 8 {
            (vld1q_s8(p.cast()), vld1q_s8(p.add(16).cast()))
        } else {
            let packed = vld1q_u8(p);
            (
                vreinterpretq_s8_u8(vandq_u8(packed, mask)),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)),
            )
        };
        let q = xb.qs.as_ptr();
        let acc = dot::<DOTPROD>(zero, lo, vld1q_s8(q));
        let acc = dot::<DOTPROD>(acc, hi, vld1q_s8(q.add(16)));
        let corr = if Q == 4 { 8 * xb.bsum } else { 0 };
        let d = f16_to_f32_scalar(read_u16_le(w, base)) * xb.d;
        total += d * (vaddvq_s32(acc) - corr) as f32;
    }
    total
}

#[inline(always)]
unsafe fn dot_k_neon<const Q: u8, const DOTPROD: bool>(
    w: &[u8],
    x: &[BlockQ8_K],
    nb: usize,
) -> f32 {
    let (stride, qs_offset) = match Q {
        4 => (Q4_K_BLOCK_BYTES, 16),
        5 => (Q5_K_BLOCK_BYTES, 48),
        _ => (Q6_K_BLOCK_BYTES, 0),
    };
    let mask = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut total = 0.0;
    for (i, xb) in x[..nb].iter().enumerate() {
        let base = i * stride;
        let wb = w.as_ptr().add(base);
        if Q == 6 {
            let mut sum = vdupq_n_s32(0);
            for half in 0..2 {
                for lane in 0..2 {
                    let lo = wb.add(half * 64 + lane * 16);
                    let hi = vld1q_u8(wb.add(128 + half * 32 + lane * 16));
                    let q8 = xb.qs.as_ptr().add(half * 128 + lane * 16);
                    for part in 0..4 {
                        let low = vld1q_u8(lo.add((part % 2) * 32));
                        let low = if part < 2 {
                            vandq_u8(low, mask)
                        } else {
                            vshrq_n_u8::<4>(low)
                        };
                        let high = vandq_u8(
                            vshlq_u8(hi, vdupq_n_s8(4 - (2 * part) as i8)),
                            vdupq_n_u8(0x30),
                        );
                        let q6 = vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(low, high), vdupq_n_u8(32)));
                        let prod = dot::<DOTPROD>(zero, q6, vld1q_s8(q8.add(part * 32)));
                        let sc = *wb.add(192 + half * 8 + part * 2 + lane) as i8;
                        sum = vmlaq_n_s32(sum, prod, i32::from(sc));
                    }
                }
            }
            let d = f16_to_f32_scalar(read_u16_le(w, base + 208)) * xb.d;
            total += d * vaddvq_s32(sum) as f32;
        } else {
            let scales = &w[base + 4..base + 16];
            let mut sum = vdupq_n_s32(0);
            let mut min_sum = 0;
            for group in 0..4 {
                let (sl, ml) = get_scale_min_k4(2 * group, scales);
                let (sh, mh) = get_scale_min_k4(2 * group + 1, scales);
                let bs = &xb.bsums[4 * group..][..4];
                min_sum += i32::from(ml) * (i32::from(bs[0]) + i32::from(bs[1]))
                    + i32::from(mh) * (i32::from(bs[2]) + i32::from(bs[3]));
                let q5_shift = 4 - (2 * group) as i8;
                let mut low_sum = zero;
                let mut high_sum = zero;
                for lane in [0, 16] {
                    let qs = vld1q_u8(wb.add(qs_offset + 32 * group + lane));
                    let mut low = vandq_u8(qs, mask);
                    let mut high = vshrq_n_u8::<4>(qs);
                    if Q == 5 {
                        let qh = vld1q_u8(wb.add(16 + lane));
                        let bit4 = vdupq_n_u8(16);
                        low = vorrq_u8(low, vandq_u8(vshlq_u8(qh, vdupq_n_s8(q5_shift)), bit4));
                        high =
                            vorrq_u8(high, vandq_u8(vshlq_u8(qh, vdupq_n_s8(q5_shift - 1)), bit4));
                    }
                    let q8 = xb.qs.as_ptr().add(64 * group + lane);
                    low_sum = dot::<DOTPROD>(low_sum, vreinterpretq_s8_u8(low), vld1q_s8(q8));
                    high_sum =
                        dot::<DOTPROD>(high_sum, vreinterpretq_s8_u8(high), vld1q_s8(q8.add(32)));
                }
                sum = vmlaq_n_s32(sum, low_sum, i32::from(sl));
                sum = vmlaq_n_s32(sum, high_sum, i32::from(sh));
            }
            let d = f16_to_f32_scalar(read_u16_le(w, base)) * xb.d;
            let dmin = f16_to_f32_scalar(read_u16_le(w, base + 2)) * xb.d;
            total += d * vaddvq_s32(sum) as f32 - dmin * min_sum as f32;
        }
    }
    total
}
