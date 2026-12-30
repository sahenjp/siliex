# siliex

`siliex` runs dense and supported mixture-of-experts GGUF language models on CPU, CUDA, AMD HIP, or OpenCL. The Cargo dependency list is empty. GPU drivers load at runtime.

## Quickstart

Build with `cargo build --release`, then start the local server with a supported GGUF:

```sh
./target/release/siliex serve -m model.gguf --backend cpu \
  --image-model fast=builtin:512 --image-model quality=builtin:1536
```

Open `http://127.0.0.1:8080/` for streaming chat, image previews, model switching, and live GPU telemetry. The Playground serves its HTML, styles, and scripts from the local server and needs no internet connection.

## Backends

- **CUDA PTX 7.0.** Builds without the CUDA SDK. On `sm_80` and newer, eligible Q4_K, Q5_K, Q6_K, and Q8_0 projections use tiled FP16 Tensor Core MMA with optional split-K reduction for prefill batches of up to 512 tokens. For `Q4_K` and `Q6_K`, MMA accumulates in FP16 and periodically promotes partial sums to FP32. Set `SILIEX_CUDA_FP32_ACCUM=1` to accumulate in FP32 throughout. The GEMM epilogue fuses `SiLU(Gate) * Up`.
  - **Attention and decode.** Causal FlashAttention processes queries in tiles of 32 for eligible FP16 KV caches. Q5_K also supports native Q8_1 integer dot-product kernels for decode and batched prefill when MMA is unavailable. Supported devices without Tensor Core prefill use quantized kernels. GPU-resident decode supports grouped-query attention and fuses per-head Q/K normalization, RoPE, and FP16 KV cache writes. Greedy decode can replay CUDA Graphs and copy only the selected token ID to the host.
  - **GPU-resident models.** Qwen3.5 hybrid layers support Gated DeltaNet with both fused and separate QKV, gate, beta, and alpha projections. GPT-2 runs on the GPU with LayerNorm, learned position embeddings, bias terms, GELU, and CUDA Graph replay.
- **AMD HIP/ROCm.** Loads HIP and HIPRTC at runtime. It compiles quantized GEMV and batched projection kernels for the detected Wave32 RDNA or Wave64 CDNA device. Operations without a supported HIP kernel use the CPU backend.
- **OpenCL 1.2+.** Supports 64-token split-K tiled batched prefill, native Q5_K embedding, GEMV, and tiled prefill, fused QKV projections across quantization formats, Q8_1 GEMV, and FlashDecode with direct Q8_1 output. GPU-resident execution includes Qwen3 per-head Q/K normalization, Phi-3 fused QKV layouts, and GPT-2 (LayerNorm, learned position embeddings, bias terms, and GELU). Kernel sizing adapts to `CL_DEVICE_MAX_WORK_GROUP_SIZE` and `CL_DEVICE_LOCAL_MEM_SIZE`. AMD, Mesa, and RustiCL devices use wave-aligned workgroup sizing and relaxed math, with a baseline compiler fallback. The generic implementation supports workgroup limits down to 8 work-items and 3 KiB of local memory.
- **CPU SIMD.** On x86-64, runtime AVX2, FMA, and F16C detection enables causal attention kernels, lossless lazy weight repacking for Q4_K and Q6_K on Linux when sufficient memory is available (bit-identical to raw weights; disable with `SILIEX_CPU_NO_REPACK=1`), and 6 × 16 prefill panels for Q4_K, Q6_K, and Q8_0. AVX-512 VNNI accelerates supported quantized dot products. On ARM64, NEON kernels also use the `dotprod` extension when detected. The CPU backend uses an adaptive-spin thread pool for parallel work and includes portable scalar fallbacks.

`--backend auto` tries CUDA, HIP, OpenCL, and CPU in that order. `--backend cuda` falls back to OpenCL and CPU. `--backend hip` also accepts `rocm` or `amd` and falls back to OpenCL and CPU. `--backend opencl` falls back to CPU. `--backend cpu` skips GPU probing. The CLI reports the selected backend on standard error.

Linux uses dynamic driver loading and POSIX `mmap`. Windows uses `LoadLibraryA` for `nvcuda.dll` and `OpenCL.dll`, and `CreateFileMappingW` for GGUF files. macOS loads OpenCL through `OpenCL.framework`.

## GGUF compatibility

The CPU backend supports 32 tensor formats. CUDA PTX and OpenCL share 17 native weight formats, and CUDA PTX also supports BF16 for a total of 18. GPU eligibility depends on the model layout and operation.

| Backends | Tensor formats |
| --- | --- |
| CPU, CUDA PTX, and OpenCL | `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `TQ1_0`, `TQ2_0` |
| CPU and CUDA PTX | `BF16` |
| CPU | `F64`, `I8`, `I16`, `I32`, `I64`, `Q8_1`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` |

GGUF text model coverage spans 60+ architecture strings and aliases across these families.

- LLaMA 1–4, Qwen 1–3.5 (including MoE and Next), Gemma 1–4, Mistral, Phi 2–3 and Phi-MoE, GPT-2, GPT-J, GPT-NeoX, and GPT-OSS.
- DeepSeek2 with MLA and MoE, PLaMo 1–3, Command-R and Cohere2, OLMo, OLMo 2 and OLMoE, Granite (including MoE and hybrid variants), MiniCPM and MiniCPM3.
- Falcon, StableLM, StarCoder2, BLOOM, MPT, Baichuan, ChatGLM and GLM-4, Nemotron and Nemotron-H, Mamba, Mamba2, and Jamba.
- InternLM2, Exaone, Grok, DBRX, Arctic, and SmolLM.

## Build and test

```sh
cargo build --release
cargo test --release
```

The default build is portable. The executable is `target/release/siliex`.

```sh
# Optimize for the current machine.
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Strip symbols from the portable release executable.
CARGO_PROFILE_RELEASE_STRIP=symbols cargo build --release
```

## Command line

```sh
siliex=./target/release/siliex
model=qwen2.5-1.5b-instruct-q4_k_m.gguf

"$siliex" info -m "$model"
"$siliex" bench -m "$model" --pp 64 --tg 128 --backend auto -t 8
"$siliex" run -m "$model" -p "Explain how a cache works." -n 128
"$siliex" serve -m "$model" --host 127.0.0.1 --port 8080 --backend auto
```

The loader reads GGUF metadata and uses zero-copy tensor views over the memory-mapped file. RoPE handling includes `rope_freqs.weight`, linear scaling, and YaRN metadata. Gemma 2 supports alternating local and global attention, post-attention and post-feed-forward normalization, and logit softcapping. Gemma 3 uses separate RoPE settings for local and global attention.

Use `--ctx-size` (`-c`) to set the context length within the model's limit. The runtime budgets VRAM for weights, working buffers, and the KV cache. Use `--gpu-layers` (`-ngl`) with `auto`, `all`, or a layer count. With partial offload, the GPU processes the initial layers and the CPU processes the remaining layers.

```sh
"$siliex" run -m "$model" -p 'Return a JSON object with an "answer" field.' --json -n 128
"$siliex" run -m "$model" -p "Explain how a cache works." --self-spec 14 --temp 0
"$siliex" run -m "$model" -p "Explain how a cache works." --draft-model draft.gguf --draft-max 4
"$siliex" run -m "$model" -p "Explain how a cache works." --kv-dtype q8_0 --kv-budget 64
```

- `--json` uses a built-in JSON grammar to constrain decoding. Allow enough output tokens for the value to close.
- `--self-spec 14` enables LayerSkip self-speculative decoding. It drafts with the first 14 layers and verifies with the full model.
- `--draft-model` uses a second GGUF to propose tokens that the target model verifies. The models must share token IDs. `--draft-max` sets the maximum proposals per block and defaults to 4.
- Both `--self-spec` (for dense models) and `--draft-model` support VRAM-resident CUDA verification: plain greedy decoding (`--temp 0` without typical or Mirostat sampling) verifies sequentially on device for bit-exact parity with standard decoding, while stochastic decoding verifies in a single batched pass, using rejection sampling for `--draft-model` and sample-and-match for `--self-spec`.
- `--kv-dtype` selects `f32`, `f16`, or `q8_0` storage. `--kv-budget` caps the cache in tokens. When the cache fills, H2O (Heavy-Hitter Oracle) eviction uses accumulated attention scores while protecting attention sinks and recent tokens.

Byte-pair encoding (BPE) uses a priority queue for an O(n log n) merge pass.

### HTTP and SSE

`serve` exposes an OpenAI-compatible API and a browser playground at `http://127.0.0.1:8080/` with the command above. Use `GET /health` for status, `GET /v1/models` for the model ID, and `POST /v1/chat/completions` for chat. Set `"response_format": {"type": "json_object"}` to constrain output to JSON. Set `"stream": true` for Server-Sent Events, ending with `data: [DONE]`.

Both completion endpoints accept `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, and `repeat_last_n`. Set the output limit with `max_tokens` or `max_completion_tokens`. For streaming requests, `"stream_options": {"include_usage": true}` adds a usage chunk before `[DONE]`.

The server handles connections concurrently. Request size limits, socket timeouts, and a separate cap on completion requests keep capacity available for status and model-list requests. Chat formatting detects ChatML, Llama 3, Gemma, Phi-3, Mistral, and Llama 2 templates and recognizes model-specific end-of-turn tokens.

### Continuous batching and MoE

`serve --max-batch 4` admits up to four active completions and fills slots as requests finish. Each slot owns its KV cache. For compatible CUDA-resident models with an F16 cache, decode batches share GPU projection kernels and apply attention to each slot's GPU KV history at its own position. Eligible greedy multi-slot CUDA batches replay CUDA Graphs and return token IDs. CPU batching remains available for other configurations. Use `bench --batch 4` to measure aggregate decode throughput with four populated slots.

The scheduler processes prompts in bounded chunks so existing requests can continue decoding during a long prefill. With compatible CPU KV caches, it can reuse cached attention state for prompts that share a token prefix. `GET /v1/gpu/status` reports prefix-cache hits and saved prompt tokens.

Supported GGUF mixture-of-experts layouts use top-k routing. The hot-expert cache tracks frequency and recency so frequently used experts can stay on the accelerator within its weight budget. `GET /v1/gpu/status` reports the cache hit rate and the active and queued completion counts.

### PHOTON and RecGen

```sh
"$siliex" photon-convert -m "$model" -o model-photon.gguf \
  --chunk-size 4 --levels 2 --local-window 16
"$siliex" info -m model-photon.gguf
"$siliex" run -m model-photon.gguf -p "The capital of Japan is"
```

The converter preserves the original tensors and adds PHOTON metadata and deterministic projection weights. The CLI reports the tensor and byte counts and the theoretical hierarchical reduction. Use `--no-recgen` to disable recursive generation during conversion.

`run` and `serve` detect PHOTON GGUFs automatically. Use `--photon` to run the hierarchy on an ordinary GGUF with default settings. PHOTON tracks hierarchy entries and RecGen steps from host-visible hidden states. Use `--photon-compact` on a regular GGUF to enable live attention KV compaction. Converted GGUFs enable compaction automatically. Compaction retains the recent window and attention sinks and merges older chunks into weighted KV entries. The synthetic CPU regression test verifies a 2.5× reduction in live entries (105 tokens to 42 entries) with constant settings across both activation paths. The ratio depends on sequence length and configuration and measures occupied KV entries. Merging trades some attention detail for a smaller cache.

### Image generation and VRAM partitions

```sh
"$siliex" serve -m "$model" --backend cuda --max-batch 4 \
  --vram-limit 7000 --image-vram-reserve 2048 \
  --image-model fast=builtin:512 --image-model quality=builtin:1536
```

The server partitions its VRAM budget into LLM capacity, dedicated image capacity, and 512 MiB of headroom. The LLM backends enforce their allocation budget. Image admission and switching use each registered model's declared peak MiB, including runner scratch space. Idle model reservations can be evicted to make room while in-flight jobs retain their reservations.

Repeat `--image-model ID=PATH[:MiB]` to register an image model. The built-in model generates deterministic PNG previews on the CPU. To run diffusion models, supply a runner command template with `--image-runner`, for example `'sd-cli -m {model} -p {prompt} -o {output} -W {width} -H {height} --steps {steps} --seed {seed}'`. The server passes the substituted arguments directly to the configured executable and expects a PNG at `{output}`. External VRAM usage depends on the runner's configuration and the accuracy of the registered peak estimate.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/images/generations` | Accepts a prompt, `model` ID or `"auto"`, and optional size, steps, and seed. Returns `data[0].b64_json` plus `siliex_report` with the selected model, switch, evictions, timing, VRAM usage, and a readable summary. |
| `GET /v1/images/models` | Lists registered models and their active and resident states. |
| `POST /v1/images/models/select` | Accepts `{"model":"quality"}` and returns a switch report. |
| `GET /v1/gpu/status` | Reports the VRAM partitions, image jobs, active image model, and LLM and PHOTON telemetry. |

Auto routing favors a higher-quality fitting model for large resolutions and prompts containing words such as `detailed` or `4k`. Draft prompts, high LLM batch load, and tight VRAM favor a compact model. The response includes the reason for each choice. Built-in presets generate procedural previews with the same CPU renderer. Diffusion quality depends on the external models and runner.

The Playground streams chat with a token rate and first-token latency, sampling controls, and a JSON-mode toggle. The Image Generation tab supports explicit model switches and shows the rendered PNG with its switch report. The telemetry bar displays the VRAM budget, active LLM slots, MoE cache hit rate, and live PHOTON KV compaction ratio.

### Environment variables

| Variable | Effect |
| --- | --- |
| `SILIEX_CUDA_DEVICE` | Prefer a zero-based CUDA device index. |
| `SILIEX_HIP_DEVICE` | Prefer a zero-based HIP device index. |
| `SILIEX_OPENCL_DEVICE` | Prefer a zero-based OpenCL device index or a case-insensitive device-name substring. |
| `SILIEX_CUDA_NO_MMA` | Set to disable CUDA Tensor Core kernels. |
| `SILIEX_CUDA_FP32_ACCUM` | Set to force FP32 Tensor Core accumulation during CUDA MMA prefill. Unset to restore the default. |
| `SILIEX_CUDA_NO_GRAPH` | Set to disable CUDA Graph capture and replay. |
| `SILIEX_CUDA_NO_REPACK` | Set to disable CUDA decode weight repacking for `Q4_K` and `Q6_K`. |
| `SILIEX_CPU_NO_REPACK` | Set to `1` to disable lossless lazy CPU weight repacking for `Q4_K` and `Q6_K`. |
| `SILIEX_SPEC_DEBUG` | Set to enable speculative decoding logs (including per-block statistics for `--draft-model`), or set to `2` to also run differential checks against single-token decoding in `--draft-model` mode. |

## Multi-model benchmarks

Throughput is in tokens per second on Linux x86-64 with an NVIDIA GeForce RTX 3070 and an AMD Ryzen 7 5700X. CPU benchmarks use eight threads. `pp64` and `pp512` measure prompt processing, and `tg128` measures generation of 128 tokens. Where shown, `ctx64` and `ctx512` indicate the number of tokens in the KV cache when generation starts.

| Model | Device | Measurements | siliex | llama.cpp |
| --- | --- | --- | ---: | ---: |
| Qwen2.5-1.5B-Instruct Q4_K_M | GPU (CUDA / Vulkan) | pp64 / pp512 / tg128 (ctx64) / tg128 (ctx512) | 7,895 / 11,666 / 326 / 294 | 5,207 / 9,519 / 268 / 248 |
| Qwen2.5-1.5B-Instruct Q4_K_M | CPU (8 threads) | pp64 / pp512 / tg128 | 228.41 / 236.15 / 34.67 | 153.6 / 178.6 / 33.71 |
| Qwen3-0.6B Q8_0 | GPU (CUDA / Vulkan) | pp64 / pp512 / tg128 (ctx64) / tg128 (ctx512) | 12,280 / 27,694 / 426 / 398 | 9,944 / 18,380 / 382 / 347 |
| Qwen3-0.6B Q8_0 | CPU (8 threads) | pp64 / pp512 / tg128 | 242.70 / 244.45 / 36.66 | 203.1 / 232.4 / 30.44 |
| Qwen3-4B Q4_K_M | GPU | pp64 / pp512 / tg128 (ctx64) / tg128 (ctx512) | 4,147 / 6,597 / 149 / 141 | 2,278 / 4,918 / 111 / 116 |
| Qwen3-4B Q4_K_M | CPU (8 threads) | pp64 / tg128 | 55.51 / 6.71 | 26.09 / 4.06 |
| Qwen3.5 Hybrid 0.8B (Gated DeltaNet) Q4_K_M | GPU | pp64 / tg128 | 10,854 / 503.9 | 8,083 / 300.4 |
| PLaMo-3 0.8B Q4_K_M | GPU | pp64 / tg128 | 15,647 / 586.5 | 12,571 / 432.9 |
| GPT-2 310M Q8_0 | GPU | pp64 / tg128 | 19,656 / 697.0 | 11,896 / 284.5 |

An earlier run measured Llama-3.2-1B-Instruct Q4_K_M with `pp64 / tg128`. The siliex figures are medians of three runs with a 64-token prefix for decode. The llama.cpp figures are means of three runs on build 12359 (`b1b770d90d`) with an empty KV cache at the start of decode.

| Device | siliex | llama.cpp |
| --- | ---: | ---: |
| GPU (CUDA / Vulkan) | 10,030.32 / 394.02 | 7,563.86 / 363.22 |
| CPU (8 threads) | 318.34 / 41.71 | 304.20 / 41.95 |

That earlier run also measured Candle 0.11.1 on Qwen2.5-1.5B-Instruct Q4_K_M at 170.53 / 19.62 tokens per second (`pp64 / tg128`, CPU with eight threads).

Use the same GGUF file for both engines. The commands below reproduce the earlier benchmark workloads. To exercise a 512-token prompt in siliex, set `--pp 512`. To time llama.cpp generation after a 64- or 512-token prefix, use `-p 0 -n 128 -d 64` or `-p 0 -n 128 -d 512`.

```sh
for backend in cuda cpu; do
  "$siliex" bench -m "$model" --pp 64 --tg 128 --backend "$backend" -t 8
done

llama-bench -m "$model" -p 64 -n 128 -t 8 -ngl 99 -r 3
llama-bench -m "$model" -p 64 -n 128 -t 8 -ngl 0 --device none --no-op-offload 1 -r 3
```

For Candle, use `candle-core` and `candle-transformers` 0.11.1 in a release runner with `RAYON_NUM_THREADS=8`. Load the GGUF with `quantized_qwen2::ModelWeights` on `Device::Cpu` and clear the KV cache before each trial. For `pp64`, time a forward pass at position zero over the 64 token IDs `1000 + 37 * i` for `i = 0..63` and report the second pass. For `tg128`, prepare the same prefix before timing, then average the throughput of two trials of 128 single-token forward passes with argmax at each step.

## Scope and known limitations

- GPU residency and batched prefill depend on the model architecture, quantization, and available VRAM.
- Linux runtimes were tested on the hardware above. Windows x86-64 and macOS ARM64 were cross-checked with Cargo. Native operation on those hosts and performance on other GPU models remain unverified.

## License

MIT
