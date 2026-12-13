use super::*;

#[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512bw,avx512vl")]
pub(super) unsafe fn dot_32<const Q: u8>(w: &[u8], x: &[ActQ8_0], nb: usize) -> f32 {
    let stride = if Q == 8 {
        Q8_0_BLOCK_BYTES
    } else {
        Q4_0_BLOCK_BYTES
    };
    let zero = _mm256_setzero_si256();
    let bias = _mm256_set1_epi8(i8::MIN);
    let mask = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let mut correction = 0.0;
    for (i, xb) in x[..nb].iter().enumerate() {
        let wb = w.as_ptr().add(i * stride);
        let qx = _mm256_loadu_si256(xb.qs.as_ptr().cast());
        let d = f16_to_f32_fast(wb.cast::<u16>().read_unaligned()) * xb.d;
        let sum = if Q == 8 {
            let qw = _mm256_loadu_si256(wb.add(2).cast());
            // VPDPBUSD takes unsigned weights. Rebias signed weights by 128 and
            // use the activation block sum instead of a second dot product:
            // sum((qw + 128) * qx) - 128 * sum(qx) == sum(qw * qx).
            correction += d * xb.bsum as f32;
            _mm256_dpbusd_epi32(zero, _mm256_xor_si256(qw, bias), qx)
        } else {
            let bits = _mm_loadu_si128(wb.add(2).cast());
            let packed = _mm256_set_m128i(_mm_srli_epi16::<4>(bits), bits);
            correction += d * xb.bsum as f32;
            _mm256_dpbusd_epi32(zero, _mm256_and_si256(packed, mask), qx)
        };
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
    }
    let correction_scale = if Q == 8 { 128.0 } else { 8.0 };
    hsum256_ps(acc) - correction_scale * correction
}

#[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512bw,avx512vl")]
pub(super) unsafe fn dot_q8_0_2rows(
    w0: &[u8],
    w1: &[u8],
    x: &[ActQ8_0],
    nb: usize,
) -> (f32, f32) {
    let zero = _mm256_setzero_si256();
    let bias = _mm256_set1_epi8(i8::MIN);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut corr0 = 0.0f32;
    let mut corr1 = 0.0f32;
    for (i, xb) in x[..nb].iter().enumerate() {
        let base = i * Q8_0_BLOCK_BYTES;
        let qx = _mm256_loadu_si256(xb.qs.as_ptr().cast());
        let qw0 = _mm256_loadu_si256(w0.as_ptr().add(base + 2).cast());
        let qw1 = _mm256_loadu_si256(w1.as_ptr().add(base + 2).cast());
        let d0 = f16_to_f32_fast(w0.as_ptr().add(base).cast::<u16>().read_unaligned()) * xb.d;
        let d1 = f16_to_f32_fast(w1.as_ptr().add(base).cast::<u16>().read_unaligned()) * xb.d;
        let dot0 = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(qw0, bias), qx);
        let dot1 = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(qw1, bias), qx);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(dot0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(dot1), acc1);
        corr0 += d0 * xb.bsum as f32;
        corr1 += d1 * xb.bsum as f32;
    }
    (
        hsum256_ps(acc0) - 128.0 * corr0,
        hsum256_ps(acc1) - 128.0 * corr1,
    )
}

#[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512bw,avx512vl")]
#[inline]
pub(super) unsafe fn dot_q4_k(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let mask = _mm512_set1_epi8(0x0f);
    let mut acc = _mm512_setzero_ps();
    let mut acc_min = _mm_setzero_ps();

    for (i, xb) in x.get_unchecked(..nb).iter().enumerate() {
        let wb = w.as_ptr().add(i * Q4_K_BLOCK_BYTES);
        if i + 3 < nb {
            _mm_prefetch(wb.add(3 * Q4_K_BLOCK_BYTES).cast(), _MM_HINT_T0);
        }
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(read_u32_le_unchecked(wb) as i32));
        let d = _mm_cvtss_f32(dm) * xb.d;
        let dmin = -_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm)) * xb.d;
        let scales_mins = unpack_q4_scale_mins(wb);
        let q8sums = _mm256_loadu_si256(xb.bsums.as_ptr().cast());
        let q8s = _mm_hadd_epi16(
            _mm256_castsi256_si128(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let mins = _mm_madd_epi16(_mm256_extracti128_si256::<1>(scales_mins), q8s);
        acc_min = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(mins), acc_min);

        let scales = std::slice::from_raw_parts(wb.add(4), 12);
        let mut sum = _mm512_setzero_si512();
        for j in 0..4 {
            let bits = _mm256_loadu_si256(wb.add(16 + 32 * j).cast());
            let packed =
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(bits), _mm256_srli_epi16::<4>(bits));
            let q4 = _mm512_and_si512(packed, mask);
            let q8 = _mm512_loadu_si512(xb.qs.as_ptr().add(64 * j).cast());
            let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q4, q8);
            let (lo, _) = get_scale_min_k4(2 * j, scales);
            let (hi, _) = get_scale_min_k4(2 * j + 1, scales);
            let scale =
                _mm512_mask_set1_epi32(_mm512_set1_epi32(i32::from(lo)), 0xff00, i32::from(hi));
            sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(dot, scale));
        }
        acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sum), acc);
    }
    _mm512_reduce_add_ps(acc) + hsum128_ps(acc_min)
}

#[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512bw,avx512vl")]
#[inline]
pub(super) unsafe fn dot_q6_k(w: &[u8], x: &[BlockQ8_K], nb: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (i, xb) in x.get_unchecked(..nb).iter().enumerate() {
        let wb = w.as_ptr().add(i * Q6_K_BLOCK_BYTES);
        if i + 3 < nb {
            _mm_prefetch(wb.add(3 * Q6_K_BLOCK_BYTES).cast(), _MM_HINT_T0);
        }
        let d = f16_to_f32_fast(wb.add(208).cast::<u16>().read_unaligned()) * xb.d;
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(wb.add(192).cast()));
        let sums = _mm256_loadu_si256(xb.bsums.as_ptr().cast());
        let zero = _mm256_setzero_si256();
        let mut sum = _mm256_sub_epi32(
            zero,
            _mm256_slli_epi32::<5>(_mm256_madd_epi16(sums, scales)),
        );
        for half in 0..2 {
            let hi = _mm256_loadu_si256(wb.add(128 + half * 32).cast());
            let lo0 = _mm256_loadu_si256(wb.add(half * 64).cast());
            let lo1 = _mm256_loadu_si256(wb.add(half * 64 + 32).cast());
            macro_rules! part {
                ($part:literal, $lo:ident) => {{
                    let q6 = unpack_q6::<$part>($lo, hi);
                    let q8 = _mm256_loadu_si256(xb.qs.as_ptr().add(half * 128 + $part * 32).cast());
                    let sc = wb.add(192 + half * 8 + $part * 2).cast::<i8>();
                    let scale = _mm256_set_m128i(
                        _mm_set1_epi32(i32::from(*sc.add(1))),
                        _mm_set1_epi32(i32::from(*sc)),
                    );
                    let dot = _mm256_dpbusd_epi32(zero, q6, q8);
                    _mm256_mullo_epi32(dot, scale)
                }};
            }
            let lo = _mm256_add_epi32(part!(0, lo0), part!(1, lo1));
            let hi = _mm256_add_epi32(part!(2, lo0), part!(3, lo1));
            sum = _mm256_add_epi32(sum, _mm256_add_epi32(lo, hi));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum256_ps(acc)
}
