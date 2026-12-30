#[cfg(test)]
mod checks {
    use crate::gguf::GgufFile;
    use crate::grammar::JsonGrammar;
    use crate::kv_cache::KvCache;
    use crate::quant::*;
    use crate::sampler::Sampler;
    use crate::tokenizer::Tokenizer;
    use crate::transformer::{SelfSpeculativeDecoder, Transformer};
    use crate::types::{DType, KvDtype, SampleParams};
    use std::io::Write;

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
        fn byte(&mut self) -> u8 {
            (self.next() & 0xff) as u8
        }
    }

    fn rel_err(got: f32, reference: f32) -> f32 {
        (got - reference).abs() / (reference.abs() + 1e-4)
    }

    fn put_f16(dst: &mut [u8], off: usize, v: f32) {
        dst[off..off + 2].copy_from_slice(&f32_to_f16_scalar(v).to_le_bytes());
    }

    fn check_simd_scalar(name: &str, got: f32, scalar: f32) {
        let err = rel_err(got, scalar);
        assert!(
            err < 2e-5,
            "{name}: dispatch={got} scalar={scalar} rel_err={err}"
        );
    }

    #[test]
    fn test_f16_bf16_conversion() {
        assert_eq!(f16_to_f32_scalar(0x3c00), 1.0);
        assert_eq!(f16_to_f32_scalar(0xc000), -2.0);
        assert_eq!(f32_to_f16_scalar(1.0), 0x3c00);
        assert_eq!(bf16_to_f32_scalar(0x3f80), 1.0);
    }

    #[test]
    fn test_float_simd_with_unaligned_weights_and_tail() {
        let mut weights32 = vec![0u8];
        let mut weights16 = vec![0u8];
        let x: Vec<f32> = (0..19).map(|i| (i as f32 + 1.0) / 16.0).collect();
        for (i, &value) in x.iter().enumerate() {
            let weight = if i % 2 == 0 { value } else { -0.5 * value };
            weights32.extend_from_slice(&weight.to_le_bytes());
            weights16.extend_from_slice(&f32_to_f16_scalar(weight).to_le_bytes());
        }
        for n in [0, 1, 8, 16, 19] {
            check_simd_scalar(
                "f32",
                vec_dot_f32_bytes(&weights32[1..], &x, n),
                vec_dot_f32_bytes_scalar(&weights32[1..], &x, n),
            );
            check_simd_scalar(
                "f16",
                vec_dot_f16_bytes(&weights16[1..], &x, n),
                vec_dot_f16_bytes_scalar(&weights16[1..], &x, n),
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_vnni_signed_byte_extremes() {
        if !has_avx512_vnni() {
            return;
        }
        let mut weights = [i8::MIN as u8; Q8_0_BLOCK_BYTES * 3];
        let x = [
            [i8::MIN; 32],
            [i8::MAX; 32],
            std::array::from_fn(|i| if i % 2 == 0 { i8::MIN } else { i8::MAX }),
        ]
        .map(|qs| ActQ8_0 {
            d: 1.0,
            bsum: qs.iter().map(|&q| i32::from(q)).sum(),
            qs,
        });
        for (i, w) in weights
            .as_chunks_mut::<Q8_0_BLOCK_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            put_f16(w, 0, i as f32 + 1.0);
        }
        assert_eq!(
            vec_dot_q8_0_q8_0(&weights, &x, 3),
            vec_dot_q8_0_q8_0_scalar(&weights, &x, 3)
        );
    }

    #[test]
    fn test_q8_0_dot_rejects_short_slices() {
        let weights = [0; Q8_0_BLOCK_BYTES];
        let activation = [ActQ8_0 {
            d: 0.0,
            bsum: 0,
            qs: [0; 32],
        }];
        assert!(
            std::panic::catch_unwind(|| vec_dot_q8_0_q8_0(&weights[..2], &activation, 1)).is_err()
        );
        assert!(
            std::panic::catch_unwind(|| vec_dot_q8_0_q8_0(&weights, &activation[..0], 1)).is_err()
        );
    }

    #[test]
    fn test_quant_vec_dot_numerical_accuracy() {
        let n = 512usize;
        let mut rng = Lcg(12345);
        let x: Vec<f32> = (0..n).map(|_| rng.f32(-1.5, 1.5)).collect();
        let xq8 = quantize_act_q8_0(&x);
        let xq8k = quantize_act_q8_k(&x);

        // Q8_0 x Q8_0
        let nb32 = n / 32;
        let mut w8 = vec![0u8; nb32 * Q8_0_BLOCK_BYTES];
        for b in 0..nb32 {
            let base = b * Q8_0_BLOCK_BYTES;
            put_f16(&mut w8, base, 0.03);
            for i in 0..32 {
                w8[base + 2 + i] = ((rng.next() % 255) as i32 - 127) as i8 as u8;
            }
        }
        let mut wf = vec![0.0; n];
        dequantize_row(DType::Q8_0, &w8, &mut wf).unwrap();
        let reference = wf.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
        let got = vec_dot_q8_0_q8_0(&w8, &xq8, nb32);
        let scalar = vec_dot_q8_0_q8_0_scalar(&w8, &xq8, nb32);
        assert!(
            rel_err(got, reference) < 0.03,
            "q8 rel err {}",
            rel_err(got, reference)
        );
        check_simd_scalar("q8_0", got, scalar);

        // Q4_0 x Q8_0
        let mut w4 = vec![0u8; nb32 * Q4_0_BLOCK_BYTES];
        for b in 0..nb32 {
            let base = b * Q4_0_BLOCK_BYTES;
            put_f16(&mut w4, base, 0.05);
            for i in 0..16 {
                w4[base + 2 + i] = rng.byte();
            }
        }
        dequantize_row(DType::Q4_0, &w4, &mut wf).unwrap();
        let reference = wf.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
        let got = vec_dot_q4_0_q8_0(&w4, &xq8, nb32);
        let scalar = vec_dot_q4_0_q8_0_scalar(&w4, &xq8, nb32);
        assert!(
            rel_err(got, reference) < 0.03,
            "q4 rel err {}",
            rel_err(got, reference)
        );
        check_simd_scalar("q4_0", got, scalar);

        // K-quants: random layout-valid blocks checked against reference dequantization.
        let nbk = n / 256;
        for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K] {
            let bytes_per = dtype.type_bytes();
            let mut w = vec![0u8; nbk * bytes_per];
            for b in 0..nbk {
                let base = b * bytes_per;
                match dtype {
                    DType::Q4_K => {
                        put_f16(&mut w, base, 0.02);
                        put_f16(&mut w, base + 2, 0.01);
                        for i in 0..12 {
                            w[base + 4 + i] = rng.byte();
                        }
                        for i in 0..128 {
                            w[base + 16 + i] = rng.byte();
                        }
                    }
                    DType::Q5_K => {
                        put_f16(&mut w, base, 0.02);
                        put_f16(&mut w, base + 2, 0.01);
                        for i in 0..12 {
                            w[base + 4 + i] = rng.byte();
                        }
                        for i in 0..32 {
                            w[base + 16 + i] = rng.byte();
                        }
                        for i in 0..128 {
                            w[base + 48 + i] = rng.byte();
                        }
                    }
                    DType::Q6_K => {
                        for i in 0..128 {
                            w[base + i] = rng.byte();
                        }
                        for i in 0..64 {
                            w[base + 128 + i] = rng.byte();
                        }
                        for i in 0..16 {
                            w[base + 192 + i] = ((rng.next() % 25) as i32 - 12) as i8 as u8;
                        }
                        put_f16(&mut w, base + 208, 0.01);
                    }
                    _ => unreachable!(),
                }
            }
            dequantize_row(dtype, &w, &mut wf).unwrap();
            let reference = wf.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
            let (got, scalar) = match dtype {
                DType::Q4_K => (
                    vec_dot_q4_k_q8_k(&w, &xq8k, nbk),
                    vec_dot_q4_k_q8_k_scalar(&w, &xq8k, nbk),
                ),
                DType::Q5_K => (
                    vec_dot_q5_k_q8_k(&w, &xq8k, nbk),
                    vec_dot_q5_k_q8_k_scalar(&w, &xq8k, nbk),
                ),
                DType::Q6_K => (
                    vec_dot_q6_k_q8_k(&w, &xq8k, nbk),
                    vec_dot_q6_k_q8_k_scalar(&w, &xq8k, nbk),
                ),
                _ => unreachable!(),
            };
            assert!(
                rel_err(got, reference) < 0.04,
                "{} rel err {}",
                dtype.name(),
                rel_err(got, reference)
            );
            check_simd_scalar(dtype.name(), got, scalar);
        }
    }

    #[test]
    fn test_batched_quant_gemm_matches_gemv() {
        let n = 512usize;
        let mut rng = Lcg(4242);
        let xs: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..n).map(|_| rng.f32(-1.0, 1.0)).collect())
            .collect();
        let xq8: Vec<ActQ8_0> = xs.iter().flat_map(|x| quantize_act_q8_0(x)).collect();
        let xqk: Vec<BlockQ8_K> = xs.iter().flat_map(|x| quantize_act_q8_k(x)).collect();
        let nb32 = n / 32;
        let nbk = n / 256;

        let mut w8 = vec![0u8; nb32 * Q8_0_BLOCK_BYTES];
        let mut w4 = vec![0u8; nb32 * Q4_0_BLOCK_BYTES];
        for b in 0..nb32 {
            let b8 = b * Q8_0_BLOCK_BYTES;
            put_f16(&mut w8, b8, 0.025);
            for i in 0..32 {
                w8[b8 + 2 + i] = rng.byte();
            }
            let b4 = b * Q4_0_BLOCK_BYTES;
            put_f16(&mut w4, b4, 0.04);
            for i in 0..16 {
                w4[b4 + 2 + i] = rng.byte();
            }
        }
        let mut o8 = [0.0f32; 8];
        gemm_q8_0_q8_0_batch::<8>(&w8, &xq8, nb32, &mut o8);
        let mut o4 = [0.0f32; 8];
        gemm_q4_0_q8_0_batch::<8>(&w4, &xq8, nb32, &mut o4);
        for t in 0..8 {
            let r8 = vec_dot_q8_0_q8_0(&w8, &xq8[t * nb32..(t + 1) * nb32], nb32);
            let r4 = vec_dot_q4_0_q8_0(&w4, &xq8[t * nb32..(t + 1) * nb32], nb32);
            assert!(
                rel_err(o8[t], r8) < 2e-5,
                "q8 batch {t}: {} vs {}",
                o8[t],
                r8
            );
            assert!(
                rel_err(o4[t], r4) < 2e-5,
                "q4 batch {t}: {} vs {}",
                o4[t],
                r4
            );
        }

        for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K] {
            let bytes = dtype.type_bytes();
            let mut w = vec![0u8; nbk * bytes];
            for b in 0..nbk {
                let base = b * bytes;
                match dtype {
                    DType::Q4_K => {
                        put_f16(&mut w, base, 0.02);
                        put_f16(&mut w, base + 2, 0.01);
                        for i in 0..12 {
                            w[base + 4 + i] = rng.byte();
                        }
                        for i in 0..128 {
                            w[base + 16 + i] = rng.byte();
                        }
                    }
                    DType::Q5_K => {
                        put_f16(&mut w, base, 0.02);
                        put_f16(&mut w, base + 2, 0.01);
                        for i in 0..12 {
                            w[base + 4 + i] = rng.byte();
                        }
                        for i in 0..32 {
                            w[base + 16 + i] = rng.byte();
                        }
                        for i in 0..128 {
                            w[base + 48 + i] = rng.byte();
                        }
                    }
                    DType::Q6_K => {
                        for i in 0..192 {
                            w[base + i] = rng.byte();
                        }
                        for i in 0..16 {
                            w[base + 192 + i] = ((rng.next() % 25) as i32 - 12) as i8 as u8;
                        }
                        put_f16(&mut w, base + 208, 0.01);
                    }
                    _ => unreachable!(),
                }
            }
            let mut got = [0.0f32; 8];
            match dtype {
                DType::Q4_K => gemm_q4_k_q8_k_batch::<8>(&w, &xqk, nbk, &mut got),
                DType::Q5_K => gemm_q5_k_q8_k_batch::<8>(&w, &xqk, nbk, &mut got),
                DType::Q6_K => gemm_q6_k_q8_k_batch::<8>(&w, &xqk, nbk, &mut got),
                _ => unreachable!(),
            }
            for t in 0..8 {
                let xt = &xqk[t * nbk..(t + 1) * nbk];
                let reference = match dtype {
                    DType::Q4_K => vec_dot_q4_k_q8_k(&w, xt, nbk),
                    DType::Q5_K => vec_dot_q5_k_q8_k(&w, xt, nbk),
                    DType::Q6_K => vec_dot_q6_k_q8_k(&w, xt, nbk),
                    _ => unreachable!(),
                };
                assert!(
                    rel_err(got[t], reference) < 2e-5,
                    "{} batch {t}: {} vs {}",
                    dtype.name(),
                    got[t],
                    reference
                );
            }
        }
    }

    fn extra_quant_block(dtype: DType, rng: &mut Lcg) -> (Vec<u8>, Vec<f32>) {
        let mut block = vec![0; dtype.type_bytes()];
        let d = if rng.next().is_multiple_of(2) {
            0.03125
        } else {
            0.0625
        };
        let mut values = vec![0.0; dtype.block_size()];
        match dtype {
            DType::Q4_1 | DType::Q5_0 | DType::Q5_1 => {
                let (low, high, offset, zero) = match dtype {
                    DType::Q4_1 => (4, None, -0.25, 0),
                    DType::Q5_0 => (6, Some(2), 0.0, 16),
                    _ => (8, Some(4), 0.125, 0),
                };
                put_f16(&mut block, 0, d);
                if zero == 0 {
                    put_f16(&mut block, 2, offset);
                }
                for (i, weight) in values.iter_mut().enumerate() {
                    let code = rng.byte() & if high.is_some() { 31 } else { 15 };
                    block[low + i % 16] |= (code & 15) << (if i < 16 { 0 } else { 4 });
                    if let Some(high) = high {
                        block[high + i / 8] |= (code >> 4) << (i % 8);
                    }
                    *weight = d * (code as i32 - zero) as f32 + offset;
                }
            }
            DType::Q2_K => {
                let dmin = 0.015625;
                put_f16(&mut block, 80, d);
                put_f16(&mut block, 82, dmin);
                for (chunk, weights) in values.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                    for (pair, pair_weights) in
                        weights.as_chunks_mut::<32>().0.iter_mut().enumerate()
                    {
                        for (half, weights) in
                            pair_weights.as_chunks_mut::<16>().0.iter_mut().enumerate()
                        {
                            let scale = rng.byte() & 15;
                            let min = rng.byte() & 15;
                            block[chunk * 8 + pair * 2 + half] = scale | (min << 4);
                            for (i, weight) in weights.iter_mut().enumerate() {
                                let code = rng.byte() & 3;
                                block[16 + chunk * 32 + half * 16 + i] |= code << (2 * pair);
                                *weight = d * f32::from(scale * code) - dmin * f32::from(min);
                            }
                        }
                    }
                }
            }
            DType::Q3_K => {
                put_f16(&mut block, 108, -d);
                for (group, weights) in values.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let scale = rng.byte() & 63;
                    let (byte, shift) = if group < 8 {
                        (group, 0)
                    } else {
                        (group - 8, 4)
                    };
                    block[96 + byte] |= (scale & 15) << shift;
                    block[104 + group % 4] |= (scale >> 4) << (group / 4 * 2);
                    for (i, weight) in weights.iter_mut().enumerate() {
                        let code = rng.byte() & 7;
                        let lane = (group & 1) * 16 + i;
                        block[32 + (group / 8) * 32 + lane] |= (code & 3) << (group / 2 % 4 * 2);
                        block[lane] |= (code >> 2) << (group / 2);
                        *weight = -d * ((i32::from(scale) - 32) * (i32::from(code) - 4)) as f32;
                    }
                }
            }
            _ => unreachable!(),
        }
        (block, values)
    }

    const EXTRA_QUANTS: [DType; 5] = [
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q2_K,
        DType::Q3_K,
    ];

    #[test]
    fn test_extra_quant_dequantize_dot_and_batched_prefill() {
        use crate::backend::{CpuBackend, MatmulOut};
        use crate::types::{TensorMeta, TensorView};
        use std::sync::Arc;

        let mut cpu = CpuBackend::new(2);
        let mut rng = Lcg(491);
        let (batch, rows, cols) = (11, 5, 512);
        let bias = [0.0, 1.0, -1.0, 0.5, -0.5];
        for dtype in EXTRA_QUANTS {
            let mut packed = Vec::new();
            let mut expected = Vec::new();
            for _ in 0..rows * cols / dtype.block_size() {
                let (block, values) = extra_quant_block(dtype, &mut rng);
                packed.extend(block);
                expected.extend(values);
            }
            let bytes = packed.len();
            let tensor = TensorView::new(
                TensorMeta {
                    name: dtype.name().into(),
                    dims: vec![cols as u64, rows as u64],
                    dtype,
                    offset: 0,
                },
                Arc::new(packed),
                0,
                bytes,
            );
            let activations: Vec<_> = (0..batch * cols).map(|_| rng.f32(-1.0, 1.0)).collect();
            let mut output = vec![f32::NAN; batch * rows];
            cpu.matmul_batch(&mut output, &tensor, &activations, batch, Some(&bias))
                .unwrap();
            for (r, row) in tensor.data().chunks_exact(tensor.row_bytes()).enumerate() {
                let mut decoded = vec![0.0; cols];
                let reference = &expected[r * cols..(r + 1) * cols];
                dequantize_row(dtype, row, &mut decoded).unwrap();
                assert_eq!(decoded, reference, "{}", dtype.name());
                assert!(dequantize_row(dtype, &row[..row.len() - 1], &mut decoded).is_err());
                for (t, token) in activations.chunks_exact(cols).enumerate() {
                    let (scalar, dispatched, x): (_, _, Vec<f64>) = if dtype.block_size() == 32 {
                        let q = quantize_act_q8_0(token);
                        let corrected = q
                            .iter()
                            .flat_map(|b| b.qs.map(|v| f64::from(b.d) * f64::from(v)))
                            .collect();
                        (
                            vec_dot_q32_extra_scalar(dtype, row, &q),
                            vec_dot_q32_extra(dtype, row, &q),
                            corrected,
                        )
                    } else {
                        let q = quantize_act_q8_k(token);
                        let corrected = q
                            .iter()
                            .flat_map(|b| b.qs.map(|v| f64::from(b.d) * f64::from(v)))
                            .collect();
                        let (scalar, dispatched) = if dtype == DType::Q2_K {
                            (
                                vec_dot_qk_extra_scalar::<true>(row, &q),
                                vec_dot_qk_extra::<true>(row, &q),
                            )
                        } else {
                            (
                                vec_dot_qk_extra_scalar::<false>(row, &q),
                                vec_dot_qk_extra::<false>(row, &q),
                            )
                        };
                        (scalar, dispatched, corrected)
                    };
                    let dot = reference
                        .iter()
                        .zip(x)
                        .map(|(&w, x)| f64::from(w) * x)
                        .sum::<f64>() as f32;
                    let tol = 2e-5 + 2e-6 * dot.abs();
                    assert!(
                        (scalar - dot).abs() < tol,
                        "{} portable {scalar} vs {dot}",
                        dtype.name()
                    );
                    assert!(
                        (dispatched - dot).abs() < tol,
                        "{} dispatch {dispatched} vs {dot}",
                        dtype.name()
                    );
                    assert!((output[t * rows + r] - bias[r] - dot).abs() < tol);
                }
            }
            let mut single = [0.0; 5];
            let mut fused = [0.0; 5];
            cpu.matmul_vec(&mut single, &tensor, &activations, Some(&bias))
                .unwrap();
            cpu.matmul_vec_multi(
                &activations,
                &mut [MatmulOut {
                    w: &tensor,
                    out: &mut fused,
                    bias: Some(&bias),
                }],
            )
            .unwrap();
            assert_eq!(single, fused);
            assert_eq!(single, output[..rows]);
        }
    }

    #[test]
    fn test_cpu_k_quant_prefill_panel_matches_scalar() {
        use crate::backend::{CpuBackend, MatmulOut};
        use crate::types::{TensorMeta, TensorView};
        use std::sync::Arc;

        let mut rng = Lcg(1071);
        let cols = 512;
        let make_tensor = |rng: &mut Lcg, dtype, rows| {
            let dtype: DType = dtype;
            let block_bytes = dtype.type_bytes();
            let size = rows * dtype.row_bytes(cols);
            let mut data: Vec<u8> = (0..size).map(|_| rng.byte()).collect();
            for block in data.chunks_exact_mut(block_bytes) {
                if dtype == DType::Q4_K {
                    put_f16(block, 0, 0.003);
                    put_f16(block, 2, 0.002);
                } else {
                    put_f16(block, 208, 0.002);
                }
            }
            TensorView::new(
                TensorMeta {
                    name: dtype.name().into(),
                    dims: vec![cols as u64, rows as u64],
                    dtype,
                    offset: 0,
                },
                Arc::new(data),
                0,
                size,
            )
        };
        let w4 = make_tensor(&mut rng, DType::Q4_K, 25);
        let w6 = make_tensor(&mut rng, DType::Q6_K, 7);
        let mut cpu = CpuBackend::new(3);
        // Alternate full and partial panels to exercise reusable scratch.
        for batch in [64, 17, 8, 33] {
            let x: Vec<_> = (0..batch * cols).map(|_| rng.f32(-1.0, 1.0)).collect();
            let bias: Vec<_> = (0..w4.rows()).map(|_| rng.f32(-1.0, 1.0)).collect();
            let mut o4 = vec![f32::NAN; batch * w4.rows()];
            let mut o6 = vec![f32::NAN; batch * w6.rows()];
            cpu.matmul_batch_multi(
                &x,
                batch,
                &mut [
                    MatmulOut {
                        w: &w4,
                        out: &mut o4,
                        bias: Some(&bias),
                    },
                    MatmulOut {
                        w: &w6,
                        out: &mut o6,
                        bias: None,
                    },
                ],
            )
            .unwrap();
            let mut packed = vec![f32::NAN; batch * w4.rows()];
            cpu.matmul_batch(&mut packed, &w4, &x, batch, Some(&bias))
                .unwrap();
            let mut wf = vec![0.0; cols];
            for (w, output, bias) in [(&w4, &o4, Some(bias.as_slice())), (&w6, &o6, None)] {
                let simd = cfg!(target_arch = "x86_64") && has_avx2_fma_f16c();
                for (r, row) in w.data().chunks_exact(w.row_bytes()).enumerate() {
                    dequantize_row(w.dtype(), row, &mut wf).unwrap();
                    for (t, token) in x.chunks_exact(cols).enumerate() {
                        let dot = if simd {
                            vec_dot_f32_scalar(&wf, token)
                        } else {
                            let q8 = quantize_act_q8_k(token);
                            match w.dtype() {
                                DType::Q4_K => vec_dot_q4_k_q8_k_scalar(row, &q8, q8.len()),
                                _ => vec_dot_q6_k_q8_k_scalar(row, &q8, q8.len()),
                            }
                        };
                        let reference = dot + bias.map_or(0.0, |b| b[r]);
                        if w.dtype() == DType::Q4_K {
                            let packed_reference = if simd && batch >= 32 {
                                let q8 = quantize_act_q8_k(token);
                                vec_dot_q4_k_q8_k_scalar(row, &q8, q8.len()) + bias.unwrap()[r]
                            } else {
                                reference
                            };
                            let actual = packed[t * w.rows() + r];
                            assert!(
                                (actual - packed_reference).abs()
                                    < 0.001 + 0.00001 * packed_reference.abs()
                            );
                        }
                        let actual = output[t * w.rows() + r];
                        assert!(
                            (actual - reference).abs() <= 0.001 + 0.00001 * reference.abs(),
                            "{} batch={batch} token={t} row={r}: {actual} vs {reference}",
                            w.dtype().name(),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_q8_k_activation_rounding_and_block_sums() {
        let mut rng = Lcg(81082);
        let mut x: Vec<_> = (0..3 * 256).map(|_| rng.f32(-127.0, 127.0)).collect();
        x[..6].copy_from_slice(&[-127.0, -126.5, -0.5, 0.5, 126.5, f32::NAN]);
        x[256..512].fill(0.0);
        for (input, output) in x.as_chunks::<256>().0.iter().zip(quantize_act_q8_k(&x)) {
            let max = input.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            assert_eq!(output.d, max / 127.0);
            for (i, &value) in input.iter().enumerate() {
                assert_eq!(
                    output.qs[i],
                    ((value * inv).round() as i32).clamp(-127, 127) as i8
                );
            }
            for (group, sum) in output.qs.as_chunks::<16>().0.iter().zip(output.bsums) {
                assert_eq!(sum, group.iter().map(|&q| q as i16).sum());
            }
        }
    }

    #[test]
    fn rms_norm_matches_scalar() {
        let mut rng = Lcg(12581);
        let mut max_error = 0.0_f32;
        for len in [0, 1, 7, 8, 9, 31, 32, 33, 129, 4101, 16385] {
            let mut input: Vec<_> = (0..=len).map(|_| rng.f32(-4.0, 4.0)).collect();
            let weights: Vec<_> = (0..=len).map(|_| rng.f32(-2.0, 2.0)).collect();
            let eps = 1e-5;
            let scalar_sum: f32 = input[1..].iter().map(|v| v * v).sum();
            let scale = 1.0 / (scalar_sum / len as f32 + eps).sqrt();
            let mut output = vec![7.0; len + 2];
            rms_norm(&mut output[1..], &input[1..], &weights[1..], eps);
            assert_eq!((output[0], output[len + 1]), (7.0, 7.0));
            let normalized = &output[1..len + 1];
            for ((&actual, &x), &w) in normalized.iter().zip(&input[1..]).zip(&weights[1..]) {
                let error = (actual - x * scale * w).abs();
                assert!(error < 1e-5, "length {len}, error {error}");
                max_error = max_error.max(error);
            }
            rms_norm_in_place(&mut input[1..], &weights[1..], eps);
            assert_eq!(&input[1..], normalized);
        }
        eprintln!("RMSNorm max absolute error: {max_error}");
    }

    #[test]
    fn silu_mul_matches_scalar() {
        let mut rng = Lcg(5027);
        let mut max_error = 0.0_f32;
        for len in [0, 1, 7, 8, 9, 31, 32, 33, 4099] {
            let mut gate: Vec<_> = (0..=len).map(|_| rng.f32(-20.0, 20.0)).collect();
            let up: Vec<_> = (0..=len).map(|_| rng.f32(-4.0, 4.0)).collect();
            let expected: Vec<_> = gate[1..]
                .iter()
                .zip(&up[1..])
                .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            silu_mul(&mut gate[1..], &up[1..]);
            for (&actual, expected) in gate[1..].iter().zip(expected) {
                let error = (actual - expected).abs();
                assert!(error < 1e-5, "length {len}, error {error}");
                max_error = max_error.max(error);
            }
        }
        eprintln!("SiLU multiply max absolute error: {max_error}");
    }

    #[test]
    fn vec_add_matches_scalar() {
        let mut rng = Lcg(1789);
        for len in [0, 1, 7, 8, 9, 31, 32, 33, 4099] {
            let mut dst: Vec<_> = (0..len + 2).map(|_| rng.f32(-32.0, 32.0)).collect();
            let src: Vec<_> = (0..=len).map(|_| rng.f32(-32.0, 32.0)).collect();
            let mut expected = dst.clone();
            for (d, &s) in expected[1..].iter_mut().zip(&src[1..]) {
                *d += s;
            }
            vec_add(&mut dst[1..], &src[1..]);
            assert_eq!(dst, expected, "length {len}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_avx2_exp_matches_scalar() {
        if !has_avx2_fma_f16c() {
            return;
        }
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn check(input: [f32; 8]) {
            let mut got = [0.0; 8];
            _mm256_storeu_ps(got.as_mut_ptr(), exp_ps(_mm256_loadu_ps(input.as_ptr())));
            for (x, actual) in input.into_iter().zip(got) {
                let expected = x.exp();
                if expected.is_normal() {
                    assert!(
                        ((actual - expected) / expected).abs() < 1e-6,
                        "{x}: {actual} vs {expected}"
                    );
                } else if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual, expected, "exp({x})");
                }
            }
        }

        for start in (-87_320..88_720).step_by(8) {
            let inputs = std::array::from_fn(|lane| (start + lane as i32) as f32 * 0.001);
            unsafe { check(inputs) };
        }
        unsafe {
            check([
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -110.0,
                -100.0,
                -90.0,
                -0.0,
                89.0,
            ]);
        }
    }

    #[test]
    fn test_silu_mul_q8_k_matches_scalar() {
        let mut rng = Lcg(45819);
        for range in [0.0, 0.1, 6.0, 20.0, 100.0] {
            let mut gate = std::array::from_fn(|_| rng.f32(-range, range));
            let up = std::array::from_fn(|_| rng.f32(-4.0, 4.0));
            let reference =
                std::array::from_fn::<_, 256, _>(|i| gate[i] / (1.0 + (-gate[i]).exp()) * up[i]);
            let max = reference.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let inv = if max != 0.0 { 127.0 / max } else { 0.0 };
            let mut got = BlockQ8_K::ZERO;
            silu_mul_q8_k(&mut gate, &up, &mut got);
            assert!((got.d - max / 127.0).abs() <= 1e-6 * got.d);
            for ((actual, expected), q) in gate.into_iter().zip(reference).zip(got.qs) {
                assert!((actual - expected).abs() <= 1e-6 * expected.abs());
                let nearest = (expected * inv).round() as i32;
                let error = (q as i32 - nearest).abs();
                // The polynomial can move a value across an exact rounding tie.
                assert!(
                    error == 0
                        || (error == 1 && ((expected * inv).fract().abs() - 0.5).abs() < 1e-4)
                );
            }
            for (values, sum) in got.qs.as_chunks::<16>().0.iter().zip(got.bsums) {
                assert_eq!(sum, values.iter().map(|&q| q as i16).sum());
            }
        }
    }

    #[test]
    fn test_batched_attention_causal_prefix_with_sliding_window() {
        use crate::thread_pool::ThreadPool;

        let pool = ThreadPool::new(3);
        let mut cache = KvCache::new(1, 1, 32, 9, KvDtype::F16);
        let k = [0.0; 32];
        for pos in 0..9 {
            cache.append(0, pos, &k, &[pos as f32; 32]);
        }
        let mut out = [f32::NAN; 5 * 2 * 32];
        cache.attend_batch(&pool, 0, 3, 2, 3, &[0.0; 5 * 2 * 32], &mut out, 0.0);
        for (t, heads) in out.as_chunks::<{ 2 * 32 }>().0.iter().enumerate() {
            assert!(heads.iter().all(|&x| x == (t + 2) as f32));
        }
        for (pos, visits) in [0, 1, 2, 3, 3, 3, 2, 1, 0].into_iter().enumerate() {
            assert_eq!(cache.importance(pos), visits * 2 * 256);
        }
    }

    #[test]
    fn test_argmax_keeps_first_maximum_and_ignores_nan() {
        let mut logits = vec![f32::NAN; 131];
        assert_eq!(Sampler::argmax(&logits), 0);
        logits[9] = 2.0;
        logits[65] = 2.0;
        logits[121] = -1.0;
        assert_eq!(Sampler::argmax(&logits), 9);
        logits[130] = 3.0;
        assert_eq!(Sampler::argmax(&logits), 130);
    }

    #[test]
    fn test_kv_cache_f16_attention_and_sampler() {
        let mut rng = Lcg(7);
        let hd = 32usize;
        let mut kvf = KvCache::new(1, 2, hd, 12, KvDtype::F32);
        let mut kvh = KvCache::new(1, 2, hd, 12, KvDtype::F16);
        for p in 0..8 {
            let k: Vec<f32> = (0..2 * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
            let v: Vec<f32> = (0..2 * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
            kvf.append(0, p, &k, &v);
            kvh.append(0, p, &k, &v);
            kvf.record_token(p, p as u32 + 1);
            kvh.record_token(p, p as u32 + 1);
        }
        let q: Vec<f32> = (0..hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut of = vec![0.0; hd];
        let mut oh = vec![0.0; hd];
        kvf.flash_attend_head(0, 0, 8, 0, &q, scale, &mut of);
        kvh.flash_attend_head(0, 0, 8, 0, &q, scale, &mut oh);
        for d in 0..hd {
            assert!((of[d] - oh[d]).abs() < 1e-2);
        }

        let mut logits = vec![0.1, 2.0, -1.0, 0.5];
        let sp = SampleParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..SampleParams::default()
        };
        let mut sampler = Sampler::new(sp);
        assert_eq!(sampler.sample(&mut logits, &[]), 1);
    }

    #[test]
    fn test_kv_cache_q8_attention_and_h2o_sink_eviction() {
        let mut rng = Lcg(1717);
        let hd = 32usize;
        let max_seq = 12usize;
        let mut kvf = KvCache::new(1, 1, hd, max_seq, KvDtype::F32);
        let mut kvq = KvCache::new(1, 1, hd, max_seq, KvDtype::Q8_0);
        assert!(kvq.memory_bytes() < KvCache::new(1, 1, hd, max_seq, KvDtype::F16).memory_bytes());

        for pos in 0..max_seq {
            let k: Vec<f32> = (0..hd).map(|_| rng.f32(-1.0, 1.0)).collect();
            let v: Vec<f32> = (0..hd).map(|_| rng.f32(-1.0, 1.0)).collect();
            kvf.append(0, pos, &k, &v);
            kvq.append(0, pos, &k, &v);
            kvf.record_token(pos, 100 + pos as u32);
            kvq.record_token(pos, 100 + pos as u32);
        }

        let q: Vec<f32> = (0..hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut of = vec![0.0; hd];
        let mut oq = vec![0.0; hd];
        kvf.flash_attend_head(0, 0, max_seq, 0, &q, scale, &mut of);
        kvq.flash_attend_head(0, 0, max_seq, 0, &q, scale, &mut oq);
        assert!((0..max_seq).any(|p| kvq.importance(p) > 0));
        for d in 0..hd {
            assert!(
                (of[d] - oq[d]).abs() < 0.08,
                "q8 attention dim {d}: f32={} q8={}",
                of[d],
                oq[d]
            );
        }

        // Attention-sink positions are never victims. Position 5 is explicitly
        // made the coldest middle token, so H2O must evict exactly that slot.
        for pos in 0..max_seq {
            kvq.set_importance(pos, 1_000);
        }
        kvq.set_importance(0, 0);
        kvq.set_importance(5, 1);
        assert_eq!(kvq.ensure_slot(max_seq), max_seq - 1);
        let shifted = [100, 101, 102, 103, 104, 106, 107, 108, 109, 110, 111];
        assert_eq!(kvq.prefix_match_len(&shifted), shifted.len());
        kvq.record_token(max_seq - 1, 200);
        let reused = [100, 101, 102, 103, 104, 106, 107, 108, 109, 110, 111, 200];
        assert_eq!(kvq.prefix_match_len(&reused), reused.len());
    }

    fn wu32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn wu64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn wf32(b: &mut Vec<u8>, v: f32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn wstr(b: &mut Vec<u8>, s: &str) {
        wu64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    struct TSpec {
        name: String,
        dims: Vec<u64>,
        dtype: DType,
        data: Vec<u8>,
    }

    fn synthetic_gguf(path: &str) {
        synthetic_gguf_with_embedding(path, DType::F32);
    }

    fn synthetic_gguf_with_embedding(path: &str, embedding: DType) {
        synthetic_dense_gguf(path, embedding, false);
    }

    fn synthetic_dense_gguf(path: &str, embedding: DType, qwen3: bool) {
        synthetic_dense_gguf_impl(path, embedding, qwen3, false, 64, 99);
    }

    fn synthetic_dense_gguf_impl(
        path: &str,
        embedding: DType,
        qwen3: bool,
        gemma2: bool,
        context: u32,
        seed: u64,
    ) {
        const VOCAB: u64 = 64;
        let embd = 64.max(embedding.block_size()) as u64;
        const FF: u64 = 128;
        const N_LAYER: u64 = 4;
        const N_HEAD: u64 = 4;
        const N_KV: u64 = 2;
        let arch = if qwen3 {
            "qwen3"
        } else if gemma2 {
            "gemma2"
        } else {
            "llama"
        };
        let hd = if qwen3 { 32 } else { embd / N_HEAD };
        let q_dim = N_HEAD * hd;
        let kv_dim = N_KV * hd;
        let mut rng = Lcg(seed);
        let mut make_t = |name: String, dims: Vec<u64>, fill: Option<f32>| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let dtype = if qwen3 && dims.len() == 2 {
                DType::Q8_0
            } else if name == "token_embd.weight" {
                embedding
            } else {
                DType::F32
            };
            let data = if dtype == DType::F32 {
                let norm = name.ends_with("_norm.weight");
                (0..n)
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
                    .collect()
            } else if qwen3 {
                (0..n / 32)
                    .flat_map(|_| {
                        let mut block = [0; Q8_0_BLOCK_BYTES];
                        put_f16(&mut block, 0, 0.0005);
                        for q in &mut block[2..] {
                            *q = (rng.next() >> 24) as u8;
                        }
                        block
                    })
                    .collect()
            } else {
                (0..n / dtype.block_size())
                    .flat_map(|_| extra_quant_block(dtype, &mut rng).0)
                    .collect()
            };
            TSpec {
                name,
                dims,
                dtype,
                data,
            }
        };
        let mut tensors = vec![
            make_t("token_embd.weight".into(), vec![embd, VOCAB], None),
            make_t("output_norm.weight".into(), vec![embd], Some(1.0)),
            make_t("output.weight".into(), vec![embd, VOCAB], None),
        ];
        for l in 0..N_LAYER {
            let p = format!("blk.{l}.");
            tensors.push(make_t(
                p.clone() + "attn_norm.weight",
                vec![embd],
                Some(1.0),
            ));
            tensors.push(make_t(p.clone() + "attn_q.weight", vec![embd, q_dim], None));
            tensors.push(make_t(
                p.clone() + "attn_k.weight",
                vec![embd, kv_dim],
                None,
            ));
            tensors.push(make_t(
                p.clone() + "attn_v.weight",
                vec![embd, kv_dim],
                None,
            ));
            tensors.push(make_t(
                p.clone() + "attn_output.weight",
                vec![q_dim, embd],
                None,
            ));
            if qwen3 {
                tensors.push(make_t(p.clone() + "attn_q_norm.weight", vec![hd], None));
                tensors.push(make_t(p.clone() + "attn_k_norm.weight", vec![hd], None));
            }
            if gemma2 {
                tensors.push(make_t(
                    p.clone() + "post_attention_norm.weight",
                    vec![embd],
                    Some(1.0),
                ));
                tensors.push(make_t(
                    p.clone() + "post_ffw_norm.weight",
                    vec![embd],
                    Some(1.0),
                ));
            }
            tensors.push(make_t(p.clone() + "ffn_norm.weight", vec![embd], Some(1.0)));
            tensors.push(make_t(p.clone() + "ffn_gate.weight", vec![embd, FF], None));
            tensors.push(make_t(p.clone() + "ffn_up.weight", vec![embd, FF], None));
            tensors.push(make_t(p.clone() + "ffn_down.weight", vec![FF, embd], None));
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        wu32(&mut buf, 3);
        wu64(&mut buf, tensors.len() as u64);
        wu64(
            &mut buf,
            if qwen3 {
                11
            } else if gemma2 {
                13
            } else {
                10
            },
        );
        let kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            wstr(buf, k);
            wu32(buf, 8);
            wstr(buf, v);
        };
        let kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            wstr(buf, k);
            wu32(buf, 4);
            wu32(buf, v);
        };
        let kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
            wstr(buf, k);
            wu32(buf, 6);
            wf32(buf, v);
        };
        kv_str(&mut buf, "general.architecture", arch);
        kv_str(&mut buf, "general.name", "siliex-synth-4L");
        kv_u32(&mut buf, &format!("{arch}.context_length"), context);
        kv_u32(&mut buf, &format!("{arch}.embedding_length"), embd as u32);
        kv_u32(&mut buf, &format!("{arch}.block_count"), N_LAYER as u32);
        kv_u32(
            &mut buf,
            &format!("{arch}.attention.head_count"),
            N_HEAD as u32,
        );
        kv_u32(
            &mut buf,
            &format!("{arch}.attention.head_count_kv"),
            N_KV as u32,
        );
        kv_u32(&mut buf, &format!("{arch}.feed_forward_length"), FF as u32);
        kv_f32(
            &mut buf,
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            1e-5,
        );
        if gemma2 {
            kv_u32(&mut buf, "gemma2.attention.sliding_window", 8);
            kv_f32(&mut buf, "gemma2.attention.logit_softcapping", 30.0);
            kv_f32(&mut buf, "gemma2.final_logit_softcapping", 15.0);
        }
        if qwen3 {
            kv_u32(&mut buf, "qwen3.attention.key_length", hd as u32);
        }
        wstr(&mut buf, "tokenizer.ggml.tokens");
        wu32(&mut buf, 9);
        wu32(&mut buf, 8);
        wu64(&mut buf, VOCAB);
        for i in 0..VOCAB {
            wstr(&mut buf, &format!("t{i}"));
        }

        let mut offset = 0u64;
        for t in &tensors {
            wstr(&mut buf, &t.name);
            wu32(&mut buf, t.dims.len() as u32);
            for &d in &t.dims {
                wu64(&mut buf, d);
            }
            wu32(&mut buf, t.dtype as u32);
            wu64(&mut buf, offset);
            offset += t.data.len() as u64;
            let rem = offset % 32;
            if rem != 0 {
                offset += 32 - rem;
            }
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for t in &tensors {
            buf.extend_from_slice(&t.data);
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        std::fs::File::create(path)
            .unwrap()
            .write_all(&buf)
            .unwrap();
    }

    #[test]
    fn test_attention_logit_softcapping() {
        use crate::thread_pool::ThreadPool;

        let pool = ThreadPool::new(1);
        let mut cache = KvCache::new(1, 1, 2, 2, KvDtype::F32);
        cache.append(0, 0, &[1.0, 0.0], &[2.0, 2.0]);
        cache.append(0, 1, &[0.0, 1.0], &[4.0, 4.0]);
        let mut out = [0.0; 2];
        cache.attend_batch(&pool, 0, 1, 1, 0, &[1.0, 0.0], &mut out, 2.0);
        let cap = 2.0f32;
        let s0 = cap * ((0.5f32.sqrt()) / cap).tanh();
        let s1 = 0.0f32;
        let w0 = s0.exp();
        let w1 = s1.exp();
        let expected = (2.0 * w0 + 4.0 * w1) / (w0 + w1);
        assert!((out[0] - expected).abs() < 1e-6, "{} vs {expected}", out[0]);
        assert!((out[1] - expected).abs() < 1e-6, "{} vs {expected}", out[1]);
    }

    #[test]
    fn test_rope_scaling_tables() {
        use crate::transformer::RopeTable;
        use crate::types::RopeScalingType;

        let mut cfg = crate::types::ModelConfig::default();
        let mut rope = RopeTable::new();
        rope.init(4, 4, 4, 10_000.0, 1.0, &cfg);
        assert!((rope.cos_tab[rope.half] - 1.0f32.cos()).abs() < 1e-7);

        cfg.rope_scaling_type = RopeScalingType::Linear;
        cfg.rope_scaling_factor = 2.0;
        rope.init(4, 4, 4, 10_000.0, 1.0, &cfg);
        assert!((rope.cos_tab[rope.half] - 0.5f32.cos()).abs() < 1e-7);
        assert!((rope.sin_tab[rope.half] - 0.5f32.sin()).abs() < 1e-7);

        cfg.rope_freqs = vec![2.0, 4.0];
        cfg.rope_scaling_type = RopeScalingType::None;
        rope.init(4, 4, 4, 10_000.0, 1.0, &cfg);
        assert!((rope.cos_tab[rope.half] - 0.5f32.cos()).abs() < 1e-7);
        assert!((rope.cos_tab[rope.half + 1] - 0.0025f32.cos()).abs() < 1e-7);

        cfg.rope_freqs.clear();
        cfg.rope_scaling_type = RopeScalingType::Yarn;
        cfg.rope_scaling_factor = 4.0;
        cfg.rope_scaling_original_context_length = 128;
        cfg.rope_scaling_attn_factor = 0.75;
        rope.init(4, 4, 4, 10_000.0, 1.0, &cfg);
        assert!(rope.cos_tab.iter().all(|v| v.abs() <= 0.750001));
    }

    #[test]
    fn test_synthetic_gguf_transformer_prefill_sanity() {
        let path = std::env::temp_dir().join("siliex_synth_llama_rs.gguf");
        let path_s = path.to_string_lossy().into_owned();
        synthetic_gguf(&path_s);
        let gguf = GgufFile::open(&path_s).unwrap();
        let cfg = gguf.extract_config();
        assert_eq!(cfg.n_layer, 4);
        assert_eq!(cfg.n_embd, 64);
        assert_eq!(cfg.vocab_size, 64);
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tok.vocab_size(), 64);

        let mut model = Transformer::new(&gguf, 2).unwrap();
        let prompt: Vec<u32> = (0..24).map(|i| 1 + (i * 7) % 60).collect();
        let mut kv_batch = model.new_kv_cache(64, KvDtype::F32);
        let logits_batch = model.prefill(&prompt, &mut kv_batch).unwrap().to_vec();

        let mut kv_seq = model.new_kv_cache(64, KvDtype::F32);
        let mut logits_seq = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            logits_seq = model.forward(t, i, &mut kv_seq).unwrap().to_vec();
        }
        assert_eq!(logits_batch.len(), logits_seq.len());
        for i in 0..logits_seq.len() {
            assert!(
                (logits_batch[i] - logits_seq[i]).abs() < 2e-4,
                "logit {i}: batch={} seq={}",
                logits_batch[i],
                logits_seq[i]
            );
            assert!(logits_batch[i].is_finite());
        }
        assert!(model
            .prefill(&[], &mut model.new_kv_cache(64, KvDtype::F32))
            .is_err());
        let mut kv_oob = model.new_kv_cache(64, KvDtype::F32);
        assert!(model.forward(u32::MAX, 0, &mut kv_oob).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_extra_quantized_token_embeddings() {
        let path = std::env::temp_dir().join("siliex_synth_quant_embedding_rs.gguf");
        let path_s = path.to_string_lossy().into_owned();
        let prompt = [2, 1, 7, 4, 25, 24, 62, 32];
        for dtype in EXTRA_QUANTS {
            synthetic_gguf_with_embedding(&path_s, dtype);
            let gguf = GgufFile::open(&path_s).unwrap();
            let mut model = Transformer::new(&gguf, 1).unwrap();
            let mut kv = model.new_kv_cache(64, KvDtype::F32);
            let batched = model.prefill(&prompt, &mut kv).unwrap().to_vec();
            kv.clear();
            for (pos, token) in prompt.into_iter().enumerate() {
                model.forward(token, pos, &mut kv).unwrap();
            }
            assert!(
                batched
                    .iter()
                    .zip(model.logits())
                    .all(|(a, b)| { a.is_finite() && (a - b).abs() < 0.0002 }),
                "{}",
                dtype.name()
            );
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_gemma2_post_norms_and_softcapping() {
        let path = std::env::temp_dir().join("siliex_synth_gemma2_rs.gguf");
        let path_s = path.to_string_lossy().into_owned();
        synthetic_dense_gguf_impl(&path_s, DType::F32, false, true, 64, 99);
        let gguf = GgufFile::open(&path_s).unwrap();
        let cfg = gguf.extract_config();
        assert_eq!(cfg.attn_logit_softcapping, 30.0);
        assert_eq!(cfg.final_logit_softcapping, 15.0);
        assert_eq!(
            [0, 1, 2, 3].map(|layer| cfg.layer_sliding_window(layer)),
            [8, 0, 8, 0]
        );
        let mut model = Transformer::new(&gguf, 1).unwrap();
        assert!(model.has_gemma2_post_norms());
        let prompt: Vec<u32> = (0..19).map(|i| 1 + (i * 11) % 60).collect();
        let mut kv = model.new_kv_cache(64, KvDtype::F32);
        let batched = model.prefill(&prompt, &mut kv).unwrap().to_vec();
        assert!(batched.iter().all(|v| v.is_finite() && v.abs() <= 15.0001));
        kv.clear();
        let mut sequential = Vec::new();
        for (pos, &token) in prompt.iter().enumerate() {
            sequential = model.forward(token, pos, &mut kv).unwrap().to_vec();
        }
        assert!(batched
            .iter()
            .zip(&sequential)
            .all(|(a, b)| (a - b).abs() < 2e-4));
        drop((model, gguf));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_qwen3_q8_head_norm_prefill_and_resident_decode_match_cpu() {
        use crate::backend::BackendKind;

        let path = std::env::temp_dir().join("siliex_synth_qwen3_q8.gguf");
        let path_s = path.to_string_lossy();
        synthetic_dense_gguf(&path_s, DType::Q8_0, true);
        let gguf = GgufFile::open(&path_s).unwrap();
        let cfg = gguf.extract_config();
        assert_eq!(cfg.n_head * cfg.head_dim, 2 * cfg.n_embd);
        let mut cpu = Transformer::with_backend(&gguf, 1, BackendKind::Cpu).unwrap();
        let mut cuda = Transformer::with_backend(&gguf, 1, BackendKind::Cuda).unwrap();
        let mut opencl = Transformer::with_backend(&gguf, 1, BackendKind::OpenCl).unwrap();
        let summary = cuda.backend_summary();
        let has_cuda = summary.starts_with("CUDA PTX");
        if has_cuda {
            assert!(summary.contains("resident layers 4/4"), "{summary}");
        } else {
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "{summary}"
            );
        }
        let opencl_summary = opencl.backend_summary();
        let has_opencl = opencl_summary.starts_with("OpenCL");
        if has_opencl {
            assert!(
                opencl_summary.contains("resident layers 4/4"),
                "{opencl_summary}"
            );
        }

        let mut cpu_kv = cpu.new_kv_cache(64, KvDtype::F16);
        let mut cuda_kv = cuda.new_kv_cache(64, KvDtype::F16);
        let mut opencl_kv = opencl.new_kv_cache(64, KvDtype::F16);
        let prompt: Vec<_> = (0..33).map(|i| (i * 13 + 5) % 64).collect();
        let compare = |stage, len, expected: &[f32], actual: &[f32]| {
            let max_error = expected
                .iter()
                .zip(actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(actual.iter().all(|a| a.is_finite()));
            eprintln!("{stage}, {len} prompt tokens: max logit error {max_error}");
            assert!(
                max_error < 0.03,
                "{stage}, {len} prompt tokens: max logit error {max_error}"
            );
        };
        for len in [1, 5, 17, 33] {
            cpu_kv.clear();
            cuda_kv.clear();
            for (pos, &token) in prompt[..len].iter().enumerate() {
                cpu.forward(token, pos, &mut cpu_kv).unwrap();
            }
            let expected = cpu.logits().to_vec();
            if has_cuda {
                let actual = cuda.prefill(&prompt[..len], &mut cuda_kv).unwrap();
                compare("CUDA prefill", len, &expected, actual);
                let expected = cpu.forward(23, len, &mut cpu_kv).unwrap();
                let actual = cuda.forward(23, len, &mut cuda_kv).unwrap();
                compare("CUDA decode", len, expected, actual);
            }
            if has_opencl {
                opencl_kv.clear();
                let actual = opencl.prefill(&prompt[..len], &mut opencl_kv).unwrap();
                compare("OpenCL prefill", len, &expected, actual);
                let expected = cpu.forward(23, len, &mut cpu_kv).unwrap();
                let actual = opencl.forward(23, len, &mut opencl_kv).unwrap();
                compare("OpenCL decode", len, expected, actual);
            }
            cpu_kv.clear();
            let actual = cpu.prefill(&prompt[..len], &mut cpu_kv).unwrap();
            compare("CPU prefill", len, &expected, actual);
        }
        drop((cpu, cuda, opencl, gguf));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn photon_compaction_preserves_softmax_mass_in_each_cache_dtype() {
        use crate::photon::PhotonConfig;

        for dtype in [KvDtype::F32, KvDtype::F16, KvDtype::Q8_0] {
            let mut cache =
                KvCache::with_compaction(2, 2, 2, 64, dtype, Some(PhotonConfig::default()));
            for pos in 0..24 {
                let value = (pos + 1) as f32;
                for layer in 0..2 {
                    cache.append(
                        layer,
                        pos,
                        &[1.0, 1.0, 2.0, 2.0],
                        &[value, value, 2.0 * value, 2.0 * value],
                    );
                }
                cache.record_token(pos, 1);
                if pos == 22 {
                    assert_eq!(cache.active_kv_entries(), 23);
                }
            }
            assert_eq!(cache.active_kv_entries(), 21);
            assert!(cache.memory_bytes() < KvCache::new(2, 2, 2, 24, dtype).memory_bytes());
            for (start, expected) in [(0, 25.0), (6, 31.0 - 4.0 / 18.0), (8, 33.0)] {
                let mut output = [0.0; 2];
                cache.flash_attend_head(1, 1, 24, start, &[1.0, 1.0], 0.5, &mut output);
                for value in output {
                    assert!(
                        (value - expected).abs() < 0.2,
                        "{dtype:?}: {value} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn photon_compaction_works_with_flag_and_converted_gguf() {
        use crate::backend::BackendKind;
        use crate::photon::{convert_gguf_to_photon, PhotonConvertOptions};
        use crate::transformer::TransformerOptions;

        let path =
            std::env::temp_dir().join(format!("siliex_photon_input_{}.gguf", std::process::id()));
        let converted = path.with_extension("photon.gguf");
        synthetic_dense_gguf_impl(&path.to_string_lossy(), DType::F32, false, false, 128, 99);
        convert_gguf_to_photon(&path, &converted, PhotonConvertOptions::default()).unwrap();
        for (gguf_path, flag) in [(&path, true), (&converted, false)] {
            let gguf = GgufFile::open(gguf_path.to_string_lossy()).unwrap();
            let mut model = Transformer::with_options(
                &gguf,
                2,
                BackendKind::Cpu,
                TransformerOptions {
                    photon_compact: flag,
                    ..TransformerOptions::default()
                },
            )
            .unwrap();
            let prompt: Vec<u32> = (0..48).map(|i| 1 + (i * 7) % 60).collect();
            let mut batch = model.new_kv_cache(64, KvDtype::F16);
            let batch_logits = model.prefill(&prompt, &mut batch).unwrap().to_vec();
            let stats = model.photon_stats();
            assert_eq!(stats.dense_tokens, prompt.len());
            assert_eq!(stats.active_kv_entries, 27);
            assert!((stats.live_kv_compression_ratio - 48.0 / 27.0).abs() < 1e-5);

            let mut serial = model.new_kv_cache(128, KvDtype::F16);
            for (pos, &token) in prompt.iter().enumerate() {
                let logits = model.forward(token, pos, &mut serial).unwrap();
                assert!(logits.iter().all(|value| value.is_finite()));
                if pos + 1 == prompt.len() {
                    assert!(logits
                        .iter()
                        .zip(&batch_logits)
                        .all(|(a, b)| (a - b).abs() < 4e-4));
                }
            }
            serial.truncate(23);
            let replayed = model.forward(prompt[23], 23, &mut serial).unwrap().to_vec();
            let fresh = model.prefill(&prompt[..24], &mut batch).unwrap();
            assert!(fresh
                .iter()
                .zip(&replayed)
                .all(|(a, b)| (a - b).abs() < 4e-4));
            assert_eq!(serial.active_kv_entries(), 21);
            let mut token = 1;
            for pos in 24..105 {
                token = model.forward_greedy(token, pos, &mut serial).unwrap();
                assert!((token as usize) < model.config().vocab_size);
            }
            assert_eq!(serial.active_kv_entries(), 42);
            let stats = model.photon_stats();
            assert_eq!(stats.dense_tokens, 105);
            assert!((stats.live_kv_compression_ratio - 2.5).abs() < 1e-5);
        }
        std::fs::remove_file(converted).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn cuda_hybrid_mma_prefill_matches_resident() {
        use crate::backend::BackendKind;
        use crate::transformer::TransformerOptions;

        let path =
            std::env::temp_dir().join(format!("siliex_cuda_hybrid_{}.gguf", std::process::id()));
        let path_str = path.to_string_lossy();
        synthetic_dense_gguf(&path_str, DType::Q8_0, true);
        let gguf = GgufFile::open(path_str).unwrap();
        let opts = TransformerOptions {
            context_size: Some(64),
            ..TransformerOptions::default()
        };
        let mut full = Transformer::with_options(&gguf, 1, BackendKind::Cuda, opts).unwrap();
        let summary = full.backend_summary();
        if !summary.ends_with(", MMA prefill") {
            drop((full, gguf));
            std::fs::remove_file(path).unwrap();
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "{summary}"
            );
            return;
        }
        let prompt: Vec<_> = (0..64).map(|i| (i * 13 + 5) % 64).collect();
        let prefill = |model: &mut Transformer| {
            [8, 17, 33, 64].map(|len| {
                let mut kv = model.new_kv_cache(64, KvDtype::F16);
                assert!(!kv.cpu_only());
                let logits = model.prefill(&prompt[..len], &mut kv).unwrap();
                assert!(logits.iter().all(|value| value.abs() < 1e6));
                logits.to_vec()
            })
        };
        let expected = prefill(&mut full);
        drop(full);

        // This cap fits the synthetic model, full KV cache, rolling arena, and
        // only part of the packed projections.
        let limit = 640 * 1024;
        let opts = TransformerOptions {
            vram_limit_bytes: Some(limit),
            ..opts
        };
        let mut hybrid = Transformer::with_options(&gguf, 1, BackendKind::Cuda, opts).unwrap();
        let summary = hybrid.backend_summary();
        let used = hybrid.vram_used_bytes();
        assert!(
            summary.ends_with(", MMA prefill (hybrid pack)"),
            "{summary}, {used} bytes"
        );
        assert!(used <= limit, "{used} bytes exceeds {limit}");
        let actual = prefill(&mut hybrid);
        drop((hybrid, gguf));
        std::fs::remove_file(path).unwrap();
        assert_eq!(actual, expected);
        eprintln!("{summary}, {used}/{limit} bytes, logit error: 0");
    }

    #[test]
    fn cuda_decode_batch_keeps_independent_positions_and_kv() {
        use crate::backend::BackendKind;
        use crate::transformer::TransformerOptions;

        let path =
            std::env::temp_dir().join(format!("siliex_cuda_batch_{}.gguf", std::process::id()));
        let path_s = path.to_string_lossy();
        synthetic_dense_gguf(&path_s, DType::Q8_0, true);
        let gguf = GgufFile::open(&path_s).unwrap();
        let mut model = Transformer::with_options(
            &gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions {
                cuda_batch_slots: 8,
                ..TransformerOptions::default()
            },
        )
        .unwrap();
        if !model.backend_summary().starts_with("CUDA") {
            assert!(std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none());
        } else {
            assert!(model.backend_summary().contains("8 CUDA decode slots"));
            for slots in [2, 4, 8] {
                let prompts: Vec<Vec<u32>> = (0..slots)
                    .map(|slot| {
                        (0..5 + slot)
                            .map(|t| 1 + (t * 7 + slot * 13) % 61)
                            .collect()
                    })
                    .collect();
                let mut independent: Vec<_> = (0..slots)
                    .map(|_| model.new_kv_cache(64, KvDtype::F16))
                    .collect();
                let mut batched: Vec<_> = (0..slots)
                    .map(|_| model.new_batch_kv_cache(64, KvDtype::F16))
                    .collect();
                for ((base, slot), prompt) in independent.iter_mut().zip(&mut batched).zip(&prompts)
                {
                    assert!(!slot.cpu_only());
                    model.prefill(prompt, base).unwrap();
                    model.prefill(prompt, slot).unwrap();
                }
                for offset in 0..3 {
                    let mut tokens: Vec<_> = (0..slots)
                        .map(|slot| 1 + (slot * 11 + offset * 3) % 61)
                        .collect();
                    let mut positions: Vec<_> = prompts
                        .iter()
                        .map(|prompt| prompt.len() + offset as usize)
                        .collect();
                    let expected: Vec<_> = independent
                        .iter_mut()
                        .zip(&tokens)
                        .zip(&positions)
                        .map(|((kv, &token), &pos)| model.forward(token, pos, kv).unwrap().to_vec())
                        .collect();
                    let mut refs: Vec<_> = batched.iter_mut().collect();
                    let actual = model
                        .forward_batch_decode(&tokens, &positions, &mut refs)
                        .unwrap();
                    let greedy: Vec<_> = actual
                        .as_chunks::<64>()
                        .0
                        .iter()
                        .map(|row| crate::sampler::Sampler::argmax(row))
                        .rev()
                        .collect();
                    for (actual, expected) in actual.as_chunks::<64>().0.iter().zip(&expected) {
                        let error = actual
                            .iter()
                            .zip(expected)
                            .map(|(actual, expected)| (actual - expected).abs())
                            .fold(0.0_f32, f32::max);
                        assert!(
                            error < 0.03,
                            "position {positions:?}, max logit error {error}"
                        );
                    }
                    refs.reverse();
                    tokens.reverse();
                    positions.reverse();
                    let actual = model
                        .forward_batch_greedy(&tokens, &positions, &mut refs)
                        .unwrap();
                    assert_eq!(actual, greedy);
                }
                drop(batched.remove(0));
                let mut replacement = model.new_batch_kv_cache(64, KvDtype::F16);
                assert!(!replacement.cpu_only());
                model.prefill(&[29, 31], &mut replacement).unwrap();
                assert_eq!(batched[0].len(), prompts[1].len() + 3);
            }
        }
        drop((model, gguf));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_resident_partial_offload_matches_cpu_and_full_gpu() {
        use crate::backend::BackendKind;
        use crate::transformer::{GpuLayers, TransformerOptions};

        let path = std::env::temp_dir().join("siliex_synth_offload_rs.gguf");
        let path_s = path.to_string_lossy().into_owned();
        synthetic_gguf(&path_s);
        let gguf = GgufFile::open(&path_s).unwrap();
        let prompt = [1, 5, 12, 7, 2, 23, 4, 21];
        let decode = |layers, backend| {
            let mut model = Transformer::with_options(
                &gguf,
                1,
                backend,
                TransformerOptions {
                    context_size: Some(128),
                    gpu_layers: layers,
                    ..TransformerOptions::default()
                },
            )
            .unwrap();
            assert_eq!(model.context_size(), 64);
            let mut kv = model.new_kv_cache(128, KvDtype::F16);
            assert_eq!(kv.max_seq(), 64);
            let mut logits = vec![model.prefill(&prompt, &mut kv).unwrap().to_vec()];
            for (i, token) in [8, 6, 5, 13].into_iter().enumerate() {
                logits.push(
                    model
                        .forward(token, prompt.len() + i, &mut kv)
                        .unwrap()
                        .to_vec(),
                );
            }
            let summary = model.backend_summary();
            if summary.contains("resident layers") {
                // Loading a second cache must preserve the first cache's resident prefix on reuse.
                let mut other = model.new_kv_cache(64, KvDtype::F16);
                model.prefill(&[2, 4, 6, 8], &mut other).unwrap();
                let same = model.forward(13, prompt.len() + 3, &mut kv).unwrap();
                assert!(same
                    .iter()
                    .zip(logits.last().unwrap())
                    .all(|(a, b)| (a - b).abs() < 0.002));
            }
            (summary, logits)
        };
        let (summary, cpu) = decode(GpuLayers::Count(0), BackendKind::Cuda);
        assert!(summary.starts_with("CPU SIMD"));
        for backend in [BackendKind::Cuda, BackendKind::OpenCl] {
            let (summary, full) = decode(GpuLayers::All, backend);
            if summary.starts_with("CPU SIMD") {
                eprintln!("Skipping resident model check for {backend:?}: no GPU driver");
                continue;
            }
            assert!(summary.contains("resident layers 4/4"), "{summary}");
            let (summary, partial) = decode(GpuLayers::Count(2), backend);
            assert!(summary.contains("resident layers 2/4"), "{summary}");
            for ((cpu, partial), full) in cpu.iter().zip(&partial).zip(&full) {
                assert_eq!(Sampler::argmax(partial), Sampler::argmax(cpu));
                assert_eq!(Sampler::argmax(partial), Sampler::argmax(full));
                assert!(cpu.iter().zip(partial).all(|(a, b)| (a - b).abs() < 0.003));
                assert!(full.iter().zip(partial).all(|(a, b)| (a - b).abs() < 0.003));
            }
        }
        drop(gguf);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_layerskip_split_forward_exactness_and_lossless_greedy_generation() {
        let path = std::env::temp_dir().join("siliex_synth_layerskip_rs.gguf");
        let path_s = path.to_string_lossy().into_owned();
        synthetic_gguf(&path_s);
        let gguf = GgufFile::open(&path_s).unwrap();

        // A partial forward through layers 0..2 followed by a shared-hidden
        // continuation through layers 2..4 must be numerically identical to a
        // single full-depth forward for the same token and cache prefix.
        let prompt = vec![1u32, 5, 12, 7];
        let token = 9u32;
        let pos = prompt.len();
        let mut full_model = Transformer::new(&gguf, 1).unwrap();
        let mut full_kv = full_model.new_kv_cache(64, KvDtype::F32);
        let _ = full_model.prefill(&prompt, &mut full_kv).unwrap();
        let full_logits = full_model
            .forward(token, pos, &mut full_kv)
            .unwrap()
            .to_vec();

        let mut split_model = Transformer::new(&gguf, 1).unwrap();
        let mut split_kv = split_model.new_kv_cache(64, KvDtype::F32);
        let _ = split_model.prefill(&prompt, &mut split_kv).unwrap();
        let _draft_logits = split_model
            .forward_layers(token, pos, &mut split_kv, 2)
            .unwrap()
            .to_vec();
        let hidden = split_model.snapshot_hidden();
        let resumed_logits = split_model
            .forward_from_layer(&hidden, token, pos, &mut split_kv, 2)
            .unwrap()
            .to_vec();
        assert_eq!(full_logits.len(), resumed_logits.len());
        for i in 0..full_logits.len() {
            assert!(
                (full_logits[i] - resumed_logits[i]).abs() < 2e-4,
                "split logits differ at {i}: full={} resumed={}",
                full_logits[i],
                resumed_logits[i]
            );
        }

        // End-to-end greedy generation through the self-speculative verifier
        // must produce the same tokens as ordinary full-depth greedy decoding.
        fn greedy_reference(gguf: &GgufFile, n: usize, capacity: usize) -> Vec<u32> {
            let mut model = Transformer::new(gguf, 1).unwrap();
            let mut kv = model.new_kv_cache(capacity, KvDtype::F32);
            let prompt = [1u32, 5, 12];
            let mut logits = model.prefill(&prompt, &mut kv).unwrap().to_vec();
            let mut out = Vec::new();
            for pos in prompt.len()..prompt.len() + n {
                let next = Sampler::argmax(&logits);
                out.push(next);
                logits = model.forward(next, pos, &mut kv).unwrap().to_vec();
            }
            out
        }

        fn greedy_self_spec(gguf: &GgufFile, n: usize, capacity: usize) -> Vec<u32> {
            let mut model = Transformer::new(gguf, 1).unwrap();
            let mut kv = model.new_kv_cache(capacity, KvDtype::F32);
            let prompt = vec![1u32, 5, 12];
            let logits = model.prefill(&prompt, &mut kv).unwrap().to_vec();
            let mut sampler = Sampler::new(SampleParams {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..SampleParams::default()
            });
            let mut spec = SelfSpeculativeDecoder::new(2, 3);
            let mut history = prompt.clone();
            let mut pos = prompt.len();
            let mut next = Sampler::argmax(&logits);
            let mut out = Vec::new();
            while out.len() < n {
                out.push(next);
                history.push(next);
                let drafted = spec.total_drafted();
                let batch = spec
                    .step(&mut model, &mut kv, &mut sampler, next, pos, &history)
                    .unwrap();
                assert!(spec.total_drafted() - drafted <= capacity.saturating_sub(pos));
                pos += batch.len();
                for &tok in batch.iter().take(batch.len().saturating_sub(1)) {
                    if out.len() < n {
                        out.push(tok);
                        history.push(tok);
                    }
                }
                next = *batch.last().unwrap();
            }
            out.truncate(n);
            out
        }

        for capacity in [64, 8] {
            let reference = greedy_reference(&gguf, 10, capacity);
            let speculative = greedy_self_spec(&gguf, 10, capacity);
            assert_eq!(speculative, reference, "KV capacity {capacity}");
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_json_grammar_accepts_nested_valid_json_and_rejects_invalid() {
        let mut g = JsonGrammar::new();
        let valid = br#"{"name":"siliex\u0041","ok":true,"bad":null,"nums":[-0.5e+2,3,1.2E-7],"nest":{"a":[]}}"#;
        for &b in valid {
            assert!(g.advance_byte(b), "valid JSON byte rejected: {}", b as char);
        }
        assert!(g.is_done());
        assert!(g.advance_byte(b' '));

        let mut bad_key = JsonGrammar::new();
        assert!(bad_key.advance_byte(b'{'));
        assert!(!bad_key.advance_byte(b'a'));

        let mut bad_num = JsonGrammar::new();
        assert!(bad_num.advance_byte(b'0'));
        assert!(!bad_num.advance_byte(b'2'));

        let mut bad_escape = JsonGrammar::new();
        assert!(bad_escape.advance_byte(b'"'));
        assert!(bad_escape.advance_byte(b'\\'));
        assert!(!bad_escape.advance_byte(b'x'));
    }

    #[test]
    fn test_json_grammar_masks_logits_and_permits_eos_only_when_done() {
        let pieces: Vec<Vec<u8>> = vec![
            b"{".to_vec(),
            br#""a""#.to_vec(),
            b":".to_vec(),
            b"1".to_vec(),
            b"}".to_vec(),
            b"x".to_vec(),
            b"<eos>".to_vec(),
        ];
        let eos = 6u32;
        let decode = |id: u32| pieces[id as usize].clone();
        let neg = -f32::INFINITY;

        let mut g = JsonGrammar::new();
        let mut logits = vec![0.0f32; pieces.len()];
        g.mask_logits(&mut logits, eos, decode).unwrap();
        assert!(logits[0].is_finite(), "object start must remain available");
        assert!(
            logits[1].is_finite(),
            "a string is itself a valid JSON value"
        );
        assert!(
            logits[3].is_finite(),
            "a number is itself a valid JSON value"
        );
        assert_eq!(logits[2], neg, "colon cannot start a JSON value");
        assert_eq!(logits[4], neg, "closing brace cannot start a JSON value");
        assert_eq!(logits[5], neg, "x cannot start a JSON value");
        assert_eq!(logits[6], neg, "eos is invalid before JSON completion");

        for id in [0u32, 1, 2, 3] {
            g.accept_piece(&pieces[id as usize]);
        }
        assert!(!g.is_done());
        let mut mid = vec![0.0f32; pieces.len()];
        g.mask_logits(&mut mid, eos, decode).unwrap();
        assert!(mid[4].is_finite(), "closing brace must remain available");
        assert_eq!(mid[5], neg);
        assert_eq!(
            mid[eos as usize], neg,
            "eos is invalid before JSON completion"
        );

        g.accept_piece(&pieces[4]);
        assert!(g.is_done());
        let mut done_logits = vec![0.0f32; pieces.len()];
        g.mask_logits(&mut done_logits, eos, decode).unwrap();
        assert!(
            done_logits[eos as usize].is_finite(),
            "eos must be available after completion"
        );
        assert_eq!(done_logits[5], neg);
    }

    #[test]
    fn test_self_speculative_ewma_draft_length_stays_within_bounds() {
        let mut spec = SelfSpeculativeDecoder::new(2, 3);
        assert_eq!(spec.draft_len(), 3);
        for _ in 0..8 {
            spec.update_acceptance(3, 3);
            assert!(spec.draft_len() <= 6);
        }
        assert_eq!(spec.draft_len(), 6);
        for _ in 0..24 {
            spec.update_acceptance(0, spec.draft_len());
            assert!((1..=6).contains(&spec.draft_len()));
        }
        assert_eq!(spec.draft_len(), 1);
    }

    #[test]
    fn test_multirow_quant_gemv_matches_scalar_reference() {
        let n = 512usize;
        let nbk = n / 256;
        let mut rng = Lcg(918273);
        let x: Vec<f32> = (0..n).map(|_| rng.f32(-1.25, 1.25)).collect();
        let xq = quantize_act_q8_k(&x);
        for dtype in [DType::Q4_K, DType::Q6_K] {
            let bytes = dtype.type_bytes();
            let mut rows = vec![vec![0u8; nbk * bytes]; 2];
            for row in &mut rows {
                for b in 0..nbk {
                    let base = b * bytes;
                    if dtype == DType::Q4_K {
                        put_f16(row, base, 0.02);
                        put_f16(row, base + 2, 0.01);
                        for i in 0..12 {
                            row[base + 4 + i] = rng.byte();
                        }
                        for i in 0..128 {
                            row[base + 16 + i] = rng.byte();
                        }
                    } else {
                        for i in 0..192 {
                            row[base + i] = rng.byte();
                        }
                        for i in 0..16 {
                            row[base + 192 + i] = ((rng.next() % 25) as i32 - 12) as i8 as u8;
                        }
                        put_f16(row, base + 208, 0.01);
                    }
                }
            }
            let (got0, got1) = if dtype == DType::Q4_K {
                vec_dot_q4_k_q8_k_2rows(&rows[0], &rows[1], &xq, nbk)
            } else {
                vec_dot_q6_k_q8_k_2rows(&rows[0], &rows[1], &xq, nbk)
            };
            let (ref0, ref1) = if dtype == DType::Q4_K {
                (
                    vec_dot_q4_k_q8_k_scalar(&rows[0], &xq, nbk),
                    vec_dot_q4_k_q8_k_scalar(&rows[1], &xq, nbk),
                )
            } else {
                (
                    vec_dot_q6_k_q8_k_scalar(&rows[0], &xq, nbk),
                    vec_dot_q6_k_q8_k_scalar(&rows[1], &xq, nbk),
                )
            };
            assert!(
                rel_err(got0, ref0) < 2e-5,
                "{} row0 {} vs {}",
                dtype.name(),
                got0,
                ref0
            );
            assert!(
                rel_err(got1, ref1) < 2e-5,
                "{} row1 {} vs {}",
                dtype.name(),
                got1,
                ref1
            );
        }
    }

    #[test]
    fn test_cuda_ops_ptx_embeds_zero_pcie_kernels() {
        let ptx = include_str!("cuda_ops.ptx");
        for symbol in [
            "rmsnorm_f32",
            "layernorm_f32",
            "add_pos_emb_f32",
            "gelu_tanh_f32",
            "add_bias_f32",
            "add_residual_f32",
            "rope_f32",
            "silu_mul_f32",
            "kv_cache_write",
            "flash_decode_f32",
            "argmax_f32",
            "spec_penalty_f32",
            "embed_f32",
            "embed_f16",
            "embed_q8_0",
            "embed_q4_0",
            "embed_q4_k",
            "embed_q5_k",
            "embed_q6_k",
        ] {
            assert!(
                ptx.contains(&format!(".visible .entry {symbol}")),
                "missing CUDA PTX kernel {symbol}"
            );
        }
    }

    #[test]
    fn test_gpu_resident_architecture_matrix() {
        assert!(crate::transformer::gpu_resident_arch_supported(
            crate::types::ModelArch::Llama
        ));
        assert!(crate::transformer::gpu_resident_arch_supported(
            crate::types::ModelArch::Qwen2
        ));
        assert!(crate::transformer::gpu_resident_arch_supported(
            crate::types::ModelArch::Qwen3
        ));
        assert!(crate::transformer::gpu_resident_arch_supported(
            crate::types::ModelArch::Mistral
        ));
        assert!(crate::transformer::gpu_resident_arch_supported(
            crate::types::ModelArch::Phi3
        ));
        assert!(!crate::transformer::gpu_resident_arch_supported(
            crate::types::ModelArch::Gemma
        ));
        assert!(crate::transformer::gpu_resident_arch_supported(
            crate::types::ModelArch::Gpt2
        ));
    }

    #[test]
    fn test_malformed_and_truncated_gguf_fail_without_panic() {
        for (name, bytes) in [
            ("empty", Vec::new()),
            ("bad-magic", b"NOPE".to_vec()),
            ("truncated-header", b"GGUF\x03\0\0\0".to_vec()),
            ("truncated-metadata", {
                let mut v = b"GGUF\x03\0\0\0".to_vec();
                v.extend_from_slice(&u64::MAX.to_le_bytes());
                v.extend_from_slice(&1u64.to_le_bytes());
                v
            }),
        ] {
            let path = std::env::temp_dir().join(format!("siliex_bad_{name}.gguf"));
            std::fs::write(&path, bytes).unwrap();
            let path_s = path.to_string_lossy().into_owned();
            let result = std::panic::catch_unwind(|| GgufFile::open(&path_s));
            assert!(result.is_ok(), "{name} panicked");
            assert!(result.unwrap().is_err(), "{name} unexpectedly parsed");
            let _ = std::fs::remove_file(path);
        }
    }

    fn write_moe_test_gguf(path: &str, stacked: bool) {
        const VOCAB: u64 = 32;
        const EMBD: u64 = 32;
        const EFF: u64 = 16;
        const N_LAYER: u64 = 1;
        const N_HEAD: u64 = 2;
        const N_KV: u64 = 1;
        const N_EXPERT: u64 = 4;
        const N_USED: u64 = 2;
        const CTX: u64 = 64;
        let q_dim = N_HEAD * (EMBD / N_HEAD);
        let kv_dim = N_KV * (EMBD / N_HEAD);
        let f32_bytes = |n: usize, salt: u32| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = (((i as u32 * 37 + salt * 11) % 97) as f32 - 48.0) / 700.0;
                    v.to_le_bytes()
                })
                .collect()
        };
        let norm_bytes =
            |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
        let mut tensors = vec![
            TSpec {
                name: "token_embd.weight".into(),
                dims: vec![EMBD, VOCAB],
                dtype: DType::F32,
                data: f32_bytes((EMBD * VOCAB) as usize, 1),
            },
            TSpec {
                name: "output_norm.weight".into(),
                dims: vec![EMBD],
                dtype: DType::F32,
                data: norm_bytes(EMBD as usize),
            },
            TSpec {
                name: "output.weight".into(),
                dims: vec![EMBD, VOCAB],
                dtype: DType::F32,
                data: f32_bytes((EMBD * VOCAB) as usize, 2),
            },
        ];
        for l in 0..N_LAYER {
            let p = format!("blk.{l}.");
            tensors.push(TSpec {
                name: p.clone() + "attn_norm.weight",
                dims: vec![EMBD],
                dtype: DType::F32,
                data: norm_bytes(EMBD as usize),
            });
            tensors.push(TSpec {
                name: p.clone() + "attn_q.weight",
                dims: vec![EMBD, q_dim],
                dtype: DType::F32,
                data: f32_bytes((EMBD * q_dim) as usize, 3),
            });
            tensors.push(TSpec {
                name: p.clone() + "attn_k.weight",
                dims: vec![EMBD, kv_dim],
                dtype: DType::F32,
                data: f32_bytes((EMBD * kv_dim) as usize, 4),
            });
            tensors.push(TSpec {
                name: p.clone() + "attn_v.weight",
                dims: vec![EMBD, kv_dim],
                dtype: DType::F32,
                data: f32_bytes((EMBD * kv_dim) as usize, 5),
            });
            tensors.push(TSpec {
                name: p.clone() + "attn_output.weight",
                dims: vec![q_dim, EMBD],
                dtype: DType::F32,
                data: f32_bytes((q_dim * EMBD) as usize, 6),
            });
            tensors.push(TSpec {
                name: p.clone() + "ffn_norm.weight",
                dims: vec![EMBD],
                dtype: DType::F32,
                data: norm_bytes(EMBD as usize),
            });
            tensors.push(TSpec {
                name: p.clone() + "ffn_gate_inp.weight",
                dims: vec![EMBD, N_EXPERT],
                dtype: DType::F32,
                data: f32_bytes((EMBD * N_EXPERT) as usize, 7),
            });
            let expert_bytes =
                |kind: u32, e: u64, n: usize| f32_bytes(n, 100 + kind * 20 + e as u32);
            let cat = |kind: u32, n_one: usize| {
                let mut out = Vec::new();
                for e in 0..N_EXPERT {
                    out.extend_from_slice(&expert_bytes(kind, e, n_one));
                }
                out
            };
            if stacked {
                tensors.push(TSpec {
                    name: p.clone() + "ffn_gate_exps.weight",
                    dims: vec![EMBD, EFF, N_EXPERT],
                    dtype: DType::F32,
                    data: cat(0, (EMBD * EFF) as usize),
                });
                tensors.push(TSpec {
                    name: p.clone() + "ffn_up_exps.weight",
                    dims: vec![EMBD, EFF, N_EXPERT],
                    dtype: DType::F32,
                    data: cat(1, (EMBD * EFF) as usize),
                });
                tensors.push(TSpec {
                    name: p.clone() + "ffn_down_exps.weight",
                    dims: vec![EFF, EMBD, N_EXPERT],
                    dtype: DType::F32,
                    data: cat(2, (EFF * EMBD) as usize),
                });
            } else {
                for e in 0..N_EXPERT {
                    tensors.push(TSpec {
                        name: format!("{p}ffn_gate.{e}.weight"),
                        dims: vec![EMBD, EFF],
                        dtype: DType::F32,
                        data: expert_bytes(0, e, (EMBD * EFF) as usize),
                    });
                    tensors.push(TSpec {
                        name: format!("{p}ffn_up.{e}.weight"),
                        dims: vec![EMBD, EFF],
                        dtype: DType::F32,
                        data: expert_bytes(1, e, (EMBD * EFF) as usize),
                    });
                    tensors.push(TSpec {
                        name: format!("{p}ffn_down.{e}.weight"),
                        dims: vec![EFF, EMBD],
                        dtype: DType::F32,
                        data: expert_bytes(2, e, (EFF * EMBD) as usize),
                    });
                }
            }
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        wu32(&mut buf, 3);
        wu64(&mut buf, tensors.len() as u64);
        wu64(&mut buf, 10);
        let kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            wstr(buf, k);
            wu32(buf, 8);
            wstr(buf, v);
        };
        let kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            wstr(buf, k);
            wu32(buf, 4);
            wu32(buf, v);
        };
        kv_str(&mut buf, "general.architecture", "qwen3moe");
        kv_str(&mut buf, "general.name", "siliex-synth-moe");
        kv_u32(&mut buf, "qwen3moe.context_length", CTX as u32);
        kv_u32(&mut buf, "qwen3moe.embedding_length", EMBD as u32);
        kv_u32(&mut buf, "qwen3moe.block_count", N_LAYER as u32);
        kv_u32(&mut buf, "qwen3moe.attention.head_count", N_HEAD as u32);
        kv_u32(&mut buf, "qwen3moe.attention.head_count_kv", N_KV as u32);
        kv_u32(&mut buf, "qwen3moe.expert_count", N_EXPERT as u32);
        kv_u32(&mut buf, "qwen3moe.expert_used_count", N_USED as u32);
        kv_u32(&mut buf, "qwen3moe.expert_feed_forward_length", EFF as u32);
        let mut offset = 0u64;
        for t in &tensors {
            wstr(&mut buf, &t.name);
            wu32(&mut buf, t.dims.len() as u32);
            for &d in &t.dims {
                wu64(&mut buf, d);
            }
            wu32(&mut buf, t.dtype as u32);
            wu64(&mut buf, offset);
            offset += t.data.len() as u64;
            let rem = offset % 32;
            if rem != 0 {
                offset += 32 - rem;
            }
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for t in &tensors {
            buf.extend_from_slice(&t.data);
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        std::fs::File::create(path)
            .unwrap()
            .write_all(&buf)
            .unwrap();
    }

    #[test]
    fn test_moe_router_cache_and_stacked_per_expert_layouts() {
        use crate::moe::{topk_softmax, ExpertKey, MoeExpertCache};
        let weights = topk_softmax(&[0.2, 2.0, -1.0, 1.0], 2);
        let sum: f32 = weights.iter().map(|(_, w)| w).sum();
        assert_eq!(weights.len(), 2);
        assert_eq!(weights[0].0, 1);
        assert_eq!(weights[1].0, 3);
        assert!((sum - 1.0).abs() < 1e-6);

        let mut cache = MoeExpertCache::new(128);
        let a = ExpertKey::new(0, 0);
        let b = ExpertKey::new(0, 1);
        let c = ExpertKey::new(0, 2);
        assert!(!cache.access(a, 64).hot);
        assert!(cache.access(a, 64).hot);
        assert!(!cache.access(b, 64).hot);
        assert!(!cache.access(c, 64).hot);
        let telemetry = cache.telemetry();
        assert_eq!(telemetry.hits, 1);
        assert_eq!(telemetry.misses, 3);
        assert!(telemetry.evictions >= 1);

        let mut logits = Vec::new();
        for stacked in [true, false] {
            let path = std::env::temp_dir().join(format!("siliex_moe_{stacked}.gguf"));
            let path_s = path.to_string_lossy().into_owned();
            write_moe_test_gguf(&path_s, stacked);
            let gguf = GgufFile::open(&path_s).unwrap();
            let cfg = gguf.extract_config();
            assert_eq!(cfg.n_expert, 4);
            assert_eq!(cfg.n_expert_used, 2);
            assert_eq!(cfg.expert_ff_dim, 16);
            let mut model = Transformer::new(&gguf, 1).unwrap();
            let mut kv = model.new_kv_cache(64, KvDtype::F32);
            logits.push(model.prefill(&[1, 3, 5, 7], &mut kv).unwrap().to_vec());
            assert!(logits.last().unwrap().iter().all(|v| v.is_finite()));
            drop((model, gguf));
            let _ = std::fs::remove_file(path);
        }
        assert_eq!(logits[0].len(), logits[1].len());
        for (i, (&a, &b)) in logits[0].iter().zip(&logits[1]).enumerate() {
            assert!(
                (a - b).abs() < 2e-4,
                "layout logits differ at {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn test_continuous_batch_scheduler_four_slot_greedy_parity() {
        use crate::scheduler::{ContinuousBatchScheduler, SchedulerRequest};
        let path = std::env::temp_dir().join("siliex_synth_scheduler_rs.gguf");
        let path_s = path.to_string_lossy().into_owned();
        synthetic_gguf(&path_s);
        let gguf = GgufFile::open(&path_s).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let prompts: Vec<Vec<u32>> = vec![
            vec![1, 5, 12],
            vec![1, 7, 13],
            vec![1, 9, 14],
            vec![1, 11, 15],
        ];
        let mut references = Vec::new();
        for prompt in &prompts {
            let mut model = Transformer::new(&gguf, 1).unwrap();
            let mut kv = model.new_kv_cache(64, KvDtype::F32);
            let mut logits = model.prefill(prompt, &mut kv).unwrap().to_vec();
            let mut out = Vec::new();
            for step in 0..8 {
                let tok = Sampler::argmax(&logits);
                out.push(tok);
                if step + 1 < 8 {
                    logits = model
                        .forward(tok, prompt.len() + step, &mut kv)
                        .unwrap()
                        .to_vec();
                }
            }
            references.push(out);
        }

        let mut model = Transformer::new(&gguf, 1).unwrap();
        let mut scheduler = ContinuousBatchScheduler::new(4, KvDtype::F32, 64, &tokenizer);
        let mut receivers = Vec::new();
        for prompt in &prompts {
            let (tx, rx) = std::sync::mpsc::channel();
            scheduler.submit(SchedulerRequest::greedy(prompt.clone(), 8, tx));
            receivers.push(rx);
        }
        scheduler.run_until_idle(&mut model).unwrap();
        for (i, rx) in receivers.iter().enumerate() {
            let events: Vec<_> = rx.try_iter().collect();
            let tokens: Vec<u32> = events.iter().filter_map(|e| e.token()).collect();
            assert_eq!(tokens, references[i], "slot {i} token mismatch");
            assert!(events.iter().any(|e| e.is_finished()));
        }
        drop((model, gguf));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn cuda_speculative_greedy_matches_standard_generation() {
        use crate::backend::BackendKind;
        use crate::transformer::{SpeculativeDecoder, TransformerOptions};

        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let target_path = dir.join(format!("siliex_spec_target_{pid}.gguf"));
        let draft_path = dir.join(format!("siliex_spec_draft_{pid}.gguf"));
        let target_s = target_path.to_string_lossy().into_owned();
        let draft_s = draft_path.to_string_lossy().into_owned();
        // The draft shares the target's weights but embeds with a different
        // precision, so its proposals are strongly correlated yet
        // occasionally disagree: an honest acceptance/rejection mix.
        synthetic_dense_gguf_impl(&target_s, DType::Q8_0, true, false, 64, 99);
        synthetic_dense_gguf_impl(&draft_s, DType::F32, true, false, 64, 99);
        let target_gguf = GgufFile::open(&target_s).unwrap();
        let draft_gguf = GgufFile::open(&draft_s).unwrap();
        let prompt: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
        let params = SampleParams {
            temperature: 0.0,
            ..SampleParams::default()
        };
        let count = 24;

        let mut standard = Transformer::with_options(
            &target_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        if !standard.backend_summary().starts_with("CUDA") {
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "CUDA device unavailable"
            );
            return;
        }
        let mut history = prompt.clone();
        let mut kv = standard.new_kv_cache(64, KvDtype::F16);
        let mut sampler = Sampler::new(params.clone());
        let mut logits = standard.prefill(&prompt, &mut kv).unwrap().to_vec();
        let mut reference = Vec::new();
        for _ in 0..count {
            let token = sampler.sample(&mut logits, &history);
            reference.push(token);
            history.push(token);
            logits = standard
                .forward(token, history.len() - 1, &mut kv)
                .unwrap()
                .to_vec();
        }
        drop((standard, kv));

        let mut target = Transformer::with_options(
            &target_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        let mut draft = Transformer::with_options(
            &draft_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        let mut decoder = SpeculativeDecoder::new(
            &mut target,
            &mut draft,
            &prompt,
            params,
            4,
            64,
            KvDtype::F16,
        )
        .unwrap();
        assert!(
            decoder.device_verify(),
            "device-resident verification expected"
        );
        let mut actual = Vec::new();
        while actual.len() < count {
            let block = decoder.step(count - actual.len(), |_| false).unwrap();
            assert!(!block.is_empty());
            actual.extend_from_slice(block);
        }
        assert_eq!(
            actual, reference,
            "greedy tokens must match standard generation"
        );
        assert_eq!(
            decoder.accepted(),
            decoder.drafted(),
            "a correlated draft should be fully accepted, drafted={} accepted={}",
            decoder.drafted(),
            decoder.accepted()
        );
        drop(decoder);
        drop((target, draft, target_gguf, draft_gguf));
        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_file(&draft_path);
    }

    /// An uncorrelated draft is rejected everywhere: every block commits only
    /// the corrected token and the recurrent-state rollback runs, while the
    /// committed stream still matches standard greedy generation exactly.
    #[test]
    fn cuda_speculative_rejections_match_standard_generation() {
        use crate::backend::BackendKind;
        use crate::transformer::{SpeculativeDecoder, TransformerOptions};

        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let target_path = dir.join(format!("siliex_spec_rej_target_{pid}.gguf"));
        let draft_path = dir.join(format!("siliex_spec_rej_draft_{pid}.gguf"));
        let target_s = target_path.to_string_lossy().into_owned();
        let draft_s = draft_path.to_string_lossy().into_owned();
        synthetic_dense_gguf_impl(&target_s, DType::Q8_0, true, false, 64, 99);
        synthetic_dense_gguf_impl(&draft_s, DType::Q8_0, true, false, 64, 4242);
        let target_gguf = GgufFile::open(&target_s).unwrap();
        let draft_gguf = GgufFile::open(&draft_s).unwrap();
        let prompt: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
        let params = SampleParams {
            temperature: 0.0,
            ..SampleParams::default()
        };
        let count = 24;

        let mut standard = Transformer::with_options(
            &target_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        if !standard.backend_summary().starts_with("CUDA") {
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "CUDA device unavailable"
            );
            return;
        }
        let mut history = prompt.clone();
        let mut kv = standard.new_kv_cache(64, KvDtype::F16);
        let mut sampler = Sampler::new(params.clone());
        let mut logits = standard.prefill(&prompt, &mut kv).unwrap().to_vec();
        let mut reference = Vec::new();
        for _ in 0..count {
            let token = sampler.sample(&mut logits, &history);
            reference.push(token);
            history.push(token);
            logits = standard
                .forward(token, history.len() - 1, &mut kv)
                .unwrap()
                .to_vec();
        }
        drop((standard, kv));

        let mut target = Transformer::with_options(
            &target_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        let mut draft = Transformer::with_options(
            &draft_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        let mut decoder = SpeculativeDecoder::new(
            &mut target,
            &mut draft,
            &prompt,
            params,
            4,
            64,
            KvDtype::F16,
        )
        .unwrap();
        assert!(
            decoder.device_verify(),
            "device-resident verification expected"
        );
        let mut actual = Vec::new();
        while actual.len() < count {
            let block = decoder.step(count - actual.len(), |_| false).unwrap();
            assert!(!block.is_empty());
            actual.extend_from_slice(block);
        }
        assert_eq!(
            actual, reference,
            "greedy tokens must match standard generation"
        );
        assert_eq!(
            decoder.accepted(),
            0,
            "an uncorrelated draft must be rejected, drafted={}",
            decoder.drafted()
        );
        drop(decoder);
        drop((target, draft, target_gguf, draft_gguf));
        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_file(&draft_path);
    }

    #[test]
    fn cuda_self_spec_greedy_matches_standard_generation() {
        use crate::backend::BackendKind;
        use crate::transformer::TransformerOptions;

        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let path = dir.join(format!("siliex_self_spec_{pid}.gguf"));
        let path_s = path.to_string_lossy().into_owned();
        synthetic_dense_gguf(&path_s, DType::Q8_0, true);
        let gguf = GgufFile::open(&path_s).unwrap();
        let prompt: Vec<u32> = vec![5, 9, 2, 6, 5, 3, 5];
        let params = SampleParams {
            temperature: 0.0,
            ..SampleParams::default()
        };
        let count = 24;

        let mut model =
            Transformer::with_options(&gguf, 1, BackendKind::Cuda, TransformerOptions::default())
                .unwrap();
        if !model.backend_summary().starts_with("CUDA") {
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "CUDA device unavailable"
            );
            return;
        }

        // Standard greedy reference.
        let mut history = prompt.clone();
        let mut kv = model.new_kv_cache(64, KvDtype::F16);
        let mut sampler = Sampler::new(params.clone());
        let mut logits = model.prefill(&prompt, &mut kv).unwrap().to_vec();
        let mut reference = Vec::new();
        for _ in 0..count {
            let token = sampler.sample(&mut logits, &history);
            reference.push(token);
            history.push(token);
            logits = model
                .forward(token, history.len() - 1, &mut kv)
                .unwrap()
                .to_vec();
        }
        drop(kv);

        // LayerSkip with device-resident drafting and verification.
        let mut spec = SelfSpeculativeDecoder::new(2, 3);
        let mut kv = model.new_kv_cache(64, KvDtype::F16);
        let mut sampler = Sampler::new(params);
        let mut logits = model.prefill(&prompt, &mut kv).unwrap().to_vec();
        let mut history = prompt.clone();
        let mut next_tok = sampler.sample(&mut logits, &history);
        let mut pos = history.len();
        let mut generated = 0;
        let mut actual = Vec::new();
        while generated < count {
            actual.push(next_tok);
            history.push(next_tok);
            generated += 1;
            if generated >= count {
                break;
            }
            let batch = spec
                .step(&mut model, &mut kv, &mut sampler, next_tok, pos, &history)
                .unwrap();
            pos += batch.len();
            for &tok in batch.iter().take(batch.len().saturating_sub(1)) {
                if generated >= count {
                    break;
                }
                actual.push(tok);
                history.push(tok);
                generated += 1;
            }
            next_tok = *batch.last().unwrap_or(&next_tok);
        }
        assert_eq!(
            actual, reference,
            "LayerSkip tokens must match standard generation"
        );
        assert!(
            !kv.cpu_only(),
            "LayerSkip verification must stay device-resident"
        );
        assert!(spec.total_accepted() > 0, "expected some acceptance");
        drop((spec, kv, model, gguf));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cuda_speculative_stochastic_rejection_runs_on_device() {
        use crate::backend::BackendKind;
        use crate::transformer::{SpeculativeDecoder, TransformerOptions};

        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let target_path = dir.join(format!("siliex_spec_st_target_{pid}.gguf"));
        let draft_path = dir.join(format!("siliex_spec_st_draft_{pid}.gguf"));
        let target_s = target_path.to_string_lossy().into_owned();
        let draft_s = draft_path.to_string_lossy().into_owned();
        synthetic_dense_gguf_impl(&target_s, DType::Q8_0, true, false, 64, 99);
        synthetic_dense_gguf_impl(&draft_s, DType::Q8_0, true, false, 64, 1234);
        let target_gguf = GgufFile::open(&target_s).unwrap();
        let draft_gguf = GgufFile::open(&draft_s).unwrap();
        let prompt: Vec<u32> = vec![7, 11, 2, 13, 1];
        let params = SampleParams {
            temperature: 0.8,
            ..SampleParams::default()
        };
        let count = 24;

        let mut target = Transformer::with_options(
            &target_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        if !target.backend_summary().starts_with("CUDA") {
            assert!(
                std::env::var_os("SILIEX_CUDA_TEST_MMA").is_none(),
                "CUDA device unavailable"
            );
            return;
        }
        let mut draft = Transformer::with_options(
            &draft_gguf,
            1,
            BackendKind::Cuda,
            TransformerOptions::default(),
        )
        .unwrap();
        let mut decoder = SpeculativeDecoder::new(
            &mut target,
            &mut draft,
            &prompt,
            params,
            4,
            64,
            KvDtype::F16,
        )
        .unwrap();
        assert!(
            decoder.device_verify(),
            "device-resident verification expected"
        );
        let mut actual = Vec::new();
        while actual.len() < count {
            let block = decoder.step(count - actual.len(), |_| false).unwrap();
            assert!(!block.is_empty());
            for &token in block {
                assert!(token < 64, "token outside the vocabulary");
                actual.push(token);
            }
        }
        assert!(decoder.accepted() > 0, "expected some acceptance");
        drop(decoder);
        drop((target, draft, target_gguf, draft_gguf));
        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_file(&draft_path);
    }
}
