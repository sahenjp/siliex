use siliex::backend::BackendKind;
use siliex::gguf::GgufFile;
use siliex::gpu_orchestrator::{parse_gpu_orchestrator_cli, ImagePipelineOrchestrator};
use siliex::grammar::JsonGrammar;
use siliex::photon::{self, PhotonConfig, PhotonConvertOptions};
use siliex::sampler::{Mirostat, Sampler, SamplerConfig};
use siliex::server::HttpServer;
use siliex::tokenizer::Tokenizer;
use siliex::transformer::{
    GpuLayers, SelfSpeculativeDecoder, SpeculativeDecoder, Transformer, TransformerOptions,
};
use siliex::types::{KvDtype, Result, SampleParams, SiliexError};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn print_usage() {
    print!(
        r"siliex  |  Local GGUF inference and image generation

Usage: siliex <command> [options]

Commands:
  info -m <FILE>              Inspect a GGUF model
  bench -m <FILE>             Measure prompt and decode throughput
  run -m <FILE>               Generate text from a prompt
  serve -m <FILE>             Start the HTTP API and browser playground
  photon-convert -m <FILE> -o <FILE>
                              Write a GGUF with PHOTON metadata and weights

General:
  -h, --help                  Show this help
  -V, --version               Show the package version
  -m, --model <FILE>          Input GGUF model

Inference (bench, run, serve):
  --backend <NAME>            auto, cpu, cuda, hip (rocm, amd), or opencl
  -t, --threads <N>           CPU worker count (0 selects automatically)
  -c, --ctx-size, --ctx <N>   Context length in tokens
  -ngl, --gpu-layers <N>      Offload auto, all, or N layers
  --kv-dtype <TYPE>           f32, f16 (default), or q8_0
  --kv-budget <N>             Limit KV cache capacity in tokens
  --photon                    Enable PHOTON tracking
  --photon-compact            Enable live PHOTON KV compaction

Benchmark:
  --pp <N>                    Prompt tokens (default 64)
  --tg <N>                    Generated tokens per slot (default 128)
  --batch <N>                 Decode slots (1–16, default 1)

Text generation:
  -p, --prompt <TEXT>         Input text (default Hello)
  -f, --file <FILE>           Read the prompt from a UTF-8 text file
  -sys, --system-prompt <TEXT>
                              Format a system message with the model's chat template
  -n, --n-predict <N>         Maximum new tokens (default 128)
  --temp <VALUE>              Sampling temperature (0 for greedy)
  --top-k <N>                 Limit sampling to the top N tokens
  --top-p <VALUE>             Cumulative probability threshold
  --min-p <VALUE>             Relative probability threshold
  --typical, --typical-p <P>  Local typicality probability (default 1, disabled)
  --mirostat <0|1|2>          Use Mirostat v1 or v2 in place of probability filters
  --mirostat-tau, --mirostat-ent <T>
                              Mirostat target surprise in bits (default 5)
  --mirostat-eta, --mirostat-lr <E>
                              Mirostat learning rate (default 0.1)
  --json                      Constrain output to a JSON object
  --self-spec <K>             Draft with the first K layers
  --draft-model <FILE>        Draft with a second GGUF model
  --draft-max <N>             Maximum proposals per draft block (default 4)

Server:
  --host <ADDR>               Bind address (default 127.0.0.1)
  --port <PORT>               HTTP port (default 8080)
  --max-batch <N>             Active LLM slots (1–16, default 4)
  --vram-limit <MiB>          Total VRAM budget
  --image-vram-reserve <MiB> Image partition capacity
  --image-model <ID=PATH[:MiB]>
                              Register an image model (repeatable)
  --image-runner <CMD>        External image runner command template

PHOTON conversion:
  -o, --output <FILE>         Output GGUF model
  --chunk-size <N>            Tokens per chunk (default 4)
  --levels <N>                Hierarchy levels (default 2)
  --local-window <N>          Dense recent-token window (default 16)
  --no-recgen                 Disable recursive generation metadata
"
    );
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<()> {
    let args = std::env::args_os()
        .map(|arg| {
            arg.into_string()
                .map_err(|_| SiliexError("arguments must be valid UTF-8".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }
    if matches!(args[1].as_str(), "-V" | "--version") {
        println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let cmd = args[1].as_str();
    if matches!(cmd, "info" | "bench" | "run" | "serve" | "photon-convert")
        && args
            .get(2)
            .is_some_and(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        print_usage();
        return Ok(());
    }
    let mut model_path = String::new();
    let mut output_path = String::new();
    let mut conversion = PhotonConvertOptions::default();
    let mut image_args = Vec::new();
    let mut prompt = String::from("Hello");
    let mut system_prompt = String::new();
    let mut n_predict = 128usize;
    let mut pp = 64usize;
    let mut tg = 128usize;
    let mut batch = 1usize;
    let mut max_batch = 4usize;
    let mut n_threads = 0usize;
    let mut options = TransformerOptions::default();
    let mut kv_dtype = KvDtype::F16;
    let mut kv_budget = 0usize;
    let mut self_spec = 0usize;
    let mut draft_path = None;
    let mut draft_max = 4usize;
    let mut json_mode = false;
    let mut host = String::from("127.0.0.1");
    let mut port = 8080u16;
    let mut sp = SampleParams::default();
    let mut sampling = SamplerConfig::default();
    let mut backend_kind = BackendKind::Auto;

    let mut i = 2usize;
    while i < args.len() {
        let a = args[i].as_str();
        let mut next_val = || -> Result<String> {
            if i + 1 >= args.len() {
                return Err(SiliexError(format!("missing value for {a}")));
            }
            i += 1;
            Ok(args[i].clone())
        };
        match a {
            "-m" | "--model" => model_path = next_val()?,
            "-o" | "--output" if cmd == "photon-convert" => output_path = next_val()?,
            "--chunk-size" | "--levels" | "--local-window" if cmd == "photon-convert" => {
                let value = next_val()?
                    .parse()
                    .map_err(|_| SiliexError(format!("invalid {a} value")))?;
                match a {
                    "--chunk-size" => conversion.chunk_size = value,
                    "--levels" => conversion.levels = value,
                    _ => conversion.local_window = value,
                }
            }
            "--no-recgen" if cmd == "photon-convert" => conversion.recgen = false,
            "--photon" => options.photon = true,
            "--photon-compact" => options.photon_compact = true,
            "--vram-limit" | "--image-vram-reserve" | "--image-model" | "--image-runner"
                if cmd == "serve" =>
            {
                image_args.push(a.to_owned());
                image_args.push(next_val()?);
            }
            "-p" | "--prompt" => prompt = next_val()?,
            "-f" | "--file" if cmd == "run" => {
                let path = next_val()?;
                prompt = std::fs::read_to_string(&path).map_err(|err| {
                    SiliexError(format!("cannot read prompt file {path:?}: {err}"))
                })?;
                if prompt.ends_with('\n') {
                    prompt.pop();
                }
            }
            "-sys" | "--system-prompt" if cmd == "run" => system_prompt = next_val()?,
            "-n" | "--n-predict" => {
                n_predict = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid -n value".to_string()))?
            }
            "--pp" => {
                pp = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --pp value".into()))?
            }
            "--tg" => {
                tg = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --tg value".into()))?
            }
            "--batch" => {
                batch = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --batch value".into()))?;
                if !(1..=16).contains(&batch) {
                    return Err(SiliexError("--batch must be in 1..=16".into()));
                }
            }
            "--max-batch" => {
                max_batch = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --max-batch value".into()))?;
                if !(1..=16).contains(&max_batch) {
                    return Err(SiliexError("--max-batch must be in 1..=16".into()));
                }
            }
            "-t" | "--threads" => {
                n_threads = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid thread count".into()))?
            }
            "-c" | "--ctx-size" | "--ctx" => {
                options.context_size = Some(
                    next_val()?
                        .parse()
                        .map_err(|_| SiliexError("invalid context length".into()))?,
                );
            }
            "-ngl" | "--gpu-layers" => {
                let value = next_val()?;
                options.gpu_layers = match value.as_str() {
                    "all" => GpuLayers::All,
                    "auto" => GpuLayers::Auto,
                    _ => GpuLayers::Count(value.parse().map_err(|_| {
                        SiliexError(
                            "GPU layer count must be a nonnegative integer, all, or auto".into(),
                        )
                    })?),
                };
            }
            "--kv-dtype" => kv_dtype = KvDtype::parse(&next_val()?)?,
            "--kv-budget" => {
                kv_budget = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --kv-budget value".into()))?
            }
            "--self-spec" => {
                self_spec = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --self-spec value".into()))?
            }
            "--draft-model" if cmd == "run" => draft_path = Some(next_val()?),
            "--draft-max" if cmd == "run" => {
                draft_max = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --draft-max value".into()))?;
                if draft_max == 0 {
                    return Err(SiliexError("--draft-max must be positive".into()));
                }
            }
            "--json" => json_mode = true,
            "--host" => host = next_val()?,
            "--port" => {
                port = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --port value".into()))?
            }
            "--backend" => backend_kind = BackendKind::parse(&next_val()?)?,
            "--temp" => {
                sp.temperature = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --temp value".into()))?
            }
            "--top-k" => {
                sp.top_k = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --top-k value".into()))?
            }
            "--top-p" => {
                sp.top_p = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --top-p value".into()))?
            }
            "--min-p" => {
                sp.min_p = next_val()?
                    .parse()
                    .map_err(|_| SiliexError("invalid --min-p value".into()))?
            }
            "--typical" | "--typical-p" if cmd == "run" => {
                sampling.typical_p = parse_sampling_value(a, &next_val()?, 0.0..=1.0)?;
            }
            "--mirostat" if cmd == "run" => {
                sampling.mirostat = match next_val()?.as_str() {
                    "0" => Mirostat::Disabled,
                    "1" => Mirostat::V1,
                    "2" => Mirostat::V2,
                    _ => return Err(SiliexError("--mirostat must be 0, 1, or 2".into())),
                };
            }
            "--mirostat-tau" | "--mirostat-ent" if cmd == "run" => {
                sampling.mirostat_tau = parse_sampling_value(a, &next_val()?, 0.0..=f32::MAX)?;
            }
            "--mirostat-eta" | "--mirostat-lr" if cmd == "run" => {
                sampling.mirostat_eta = parse_sampling_value(a, &next_val()?, 0.0..=f32::MAX)?;
            }
            _ => {
                return Err(SiliexError(format!("unknown argument: {a}")));
            }
        }
        i += 1;
    }

    if draft_path.is_some() && (self_spec > 0 || json_mode) {
        return Err(SiliexError(
            "--draft-model cannot be combined with --self-spec or --json".into(),
        ));
    }
    if draft_path.is_some() && (sampling.typical_p < 1.0 || sampling.mirostat != Mirostat::Disabled)
    {
        return Err(SiliexError(
            "--draft-model cannot be combined with active local typicality or Mirostat".into(),
        ));
    }
    if model_path.is_empty() {
        print_usage();
        return Err(SiliexError("missing model path (-m <model.gguf>)".into()));
    }
    if cmd == "photon-convert" {
        if output_path.is_empty() {
            return Err(SiliexError("missing output path (-o <output.gguf>)".into()));
        }
        let report = photon::convert_gguf_to_photon(
            Path::new(&model_path),
            Path::new(&output_path),
            conversion,
        )
        .map_err(SiliexError)?;
        println!(
            "Tensors: {} -> {}",
            report.input_tensors, report.output_tensors
        );
        println!("Bytes:   {} -> {}", report.input_bytes, report.output_bytes);
        println!(
            "Theoretical PHOTON KV reduction: {:.2}x",
            report.theoretical_kv_reduction
        );
        return Ok(());
    }
    let gguf = GgufFile::open(&model_path)?;
    let cfg = gguf.extract_config();
    let cache_capacity = |model: &Transformer| {
        if kv_budget > 0 {
            model.context_size().min(kv_budget)
        } else {
            model.context_size()
        }
    };

    match cmd {
        "info" => {
            println!("Model:     {}", cfg.model_name);
            println!("Arch:      {}", cfg.arch_str);
            println!("Layers:    {}", cfg.n_layer);
            println!("Embd:      {}  FF: {}", cfg.n_embd, cfg.n_ff);
            println!(
                "Heads:     {} (KV: {}, dim: {})",
                cfg.n_head, cfg.n_head_kv, cfg.head_dim
            );
            println!("Vocab:     {}  Ctx: {}", cfg.vocab_size, cfg.context_length);
            println!(
                "Tensors:   {}  Size: {:.1} MiB",
                gguf.tensors().len(),
                gguf.file_size() as f64 / (1024.0 * 1024.0)
            );
            if let Some(config) = photon::extract_photon_config(&gguf)
                .or_else(|| (options.photon || options.photon_compact).then(PhotonConfig::default))
            {
                println!("PHOTON:    chunk {}, levels {}, window {}, RecGen {}, theoretical reduction {:.2}x",
                    config.chunk_size, config.levels, config.local_window, config.recgen_enabled,
                    config.theoretical_compression_ratio());
            }
            Ok(())
        }
        "bench" => {
            options.cuda_batch_slots = batch;
            if options.context_size.is_none() {
                options.context_size = Some(pp.saturating_add(tg).saturating_add(8).max(1));
            }
            let mut model = Transformer::with_options(&gguf, n_threads, backend_kind, options)?;
            eprintln!("[backend] {}", model.backend_summary());
            let context = cache_capacity(&model);
            let bench_context = if options.context_size.is_some() {
                context
            } else {
                context.min(pp.saturating_add(tg).saturating_add(8))
            };
            let mut kv = model.new_kv_cache(bench_context, kv_dtype);
            let prompt_toks = vec![1u32; pp];
            let profile_cpu = (backend_kind == BackendKind::Cpu
                || options.gpu_layers == GpuLayers::Count(0))
                && std::env::var_os("SILIEX_CPU_PROFILE").is_some_and(|v| v == "1");
            if profile_cpu {
                siliex::cpu_profile::begin();
            }
            let t0 = Instant::now();
            let _ = model.prefill(&prompt_toks, &mut kv)?;
            let pp_sec = t0.elapsed().as_secs_f64();
            if profile_cpu {
                siliex::cpu_profile::report("prefill");
                siliex::cpu_profile::begin();
            }

            let mut tok = 1u32;
            let mut pos = prompt_toks.len();

            let tg_sec = if batch == 1 {
                let t2 = Instant::now();
                for _ in 0..tg {
                    tok = model.forward_greedy(tok, pos, &mut kv)?;
                    pos += 1;
                }
                t2.elapsed().as_secs_f64()
            } else {
                let mut kvs: Vec<_> = (0..batch)
                    .map(|_| model.new_batch_kv_cache(bench_context, kv_dtype))
                    .collect();
                for kv in &mut kvs {
                    let _ = model.prefill(&prompt_toks, kv)?;
                }
                let mut toks = vec![1u32; batch];
                let mut positions = vec![prompt_toks.len(); batch];
                let mut refs: Vec<_> = kvs.iter_mut().collect();
                let t2 = Instant::now();
                for _ in 0..tg {
                    toks = model.forward_batch_greedy(&toks, &positions, &mut refs)?;
                    for pos in &mut positions {
                        *pos += 1;
                    }
                }
                t2.elapsed().as_secs_f64()
            };
            if profile_cpu {
                siliex::cpu_profile::report("decode");
            }
            println!(
                "Prompt eval (pp{}): {:.2} tok/s ({:.2} ms)",
                pp,
                pp as f64 / pp_sec.max(1e-9),
                pp_sec * 1000.0
            );
            if batch == 1 {
                println!(
                    "Token gen   (tg{}): {:.2} tok/s ({:.2} ms)",
                    tg,
                    tg as f64 / tg_sec.max(1e-9),
                    tg_sec * 1000.0
                );
            } else {
                println!(
                    "Token gen   (tg{} x batch{}): {:.2} aggregate tok/s ({:.2} per-slot tok/s, {:.2} ms)",
                    tg,
                    batch,
                    (tg * batch) as f64 / tg_sec.max(1e-9),
                    tg as f64 / tg_sec.max(1e-9),
                    tg_sec * 1000.0
                );
            }
            Ok(())
        }
        "serve" => {
            let image_options = parse_gpu_orchestrator_cli(&image_args)
                .map_err(|error| SiliexError(error.to_string()))?;
            options.vram_limit_bytes = Some(
                image_options
                    .config
                    .llm_reserved_mb
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| {
                        SiliexError("LLM VRAM budget exceeds the platform size limit".into())
                    })?,
            );
            options.cuda_batch_slots = max_batch;
            let images = Arc::new(
                ImagePipelineOrchestrator::new(image_options.config)
                    .map_err(|error| SiliexError(error.to_string()))?,
            );
            for spec in image_options.models {
                images
                    .register_model(spec)
                    .map_err(|error| SiliexError(error.to_string()))?;
            }
            let tokenizer = Tokenizer::from_gguf(&gguf)?;
            let mut model = Transformer::with_options(&gguf, n_threads, backend_kind, options)?;
            eprintln!("[backend] {}", model.backend_summary());
            let context = cache_capacity(&model);
            let server =
                HttpServer::new_batched(&mut model, &tokenizer, kv_dtype, context, max_batch);
            server.with_image_pipeline(images)?.serve(&host, port)
        }
        "run" => {
            let tokenizer = Tokenizer::from_gguf(&gguf)?;
            let mut model = Transformer::with_options(&gguf, n_threads, backend_kind, options)?;
            eprintln!("[backend] {}", model.backend_summary());
            if self_spec > 0 && !json_mode && model.photon_config().is_some() {
                return Err(SiliexError(
                    "LayerSkip and PHOTON cannot share the same decoding session".into(),
                ));
            }
            let mut tokens = tokenizer.encode_prompt(&prompt, &system_prompt);
            if tokens.is_empty() {
                tokens.push(tokenizer.bos_id());
            }
            let capacity = cache_capacity(&model);
            if let Some(path) = draft_path {
                let draft_gguf = GgufFile::open(path)?;
                let draft_tokenizer = Tokenizer::from_gguf(&draft_gguf)?;
                if !tokenizer.shares_token_ids_with(&draft_tokenizer) {
                    return Err(SiliexError(
                        "draft and target models must share token IDs".into(),
                    ));
                }
                drop(draft_tokenizer);
                let draft_options = TransformerOptions {
                    context_size: Some(capacity),
                    ..Default::default()
                };
                // Draft on the requested backend so a CUDA target can keep the
                // draft resident too; fall back to a CPU draft when the device
                // cannot host a second context.
                let mut draft = match Transformer::with_options(
                    &draft_gguf,
                    n_threads,
                    backend_kind,
                    draft_options,
                ) {
                    Ok(draft) => draft,
                    Err(_) if backend_kind == BackendKind::Cuda => Transformer::with_options(
                        &draft_gguf,
                        n_threads,
                        BackendKind::Cpu,
                        draft_options,
                    )?,
                    Err(error) => return Err(error),
                };
                let start = Instant::now();
                let mut decoder = SpeculativeDecoder::new(
                    &mut model, &mut draft, &tokens, sp, draft_max, capacity, kv_dtype,
                )?;
                let prompt_time = start.elapsed();
                let start = Instant::now();
                let mut out = std::io::stdout().lock();
                let mut generated = 0;
                'decode: while generated < n_predict {
                    let block = decoder.step(n_predict - generated, |id| tokenizer.is_eos(id))?;
                    for &token in block {
                        if tokenizer.is_eos(token) {
                            break 'decode;
                        }
                        out.write_all(&tokenizer.decode_token_bytes(token))?;
                        out.flush()?;
                        generated += 1;
                    }
                }
                eprintln!(
                    "\n[speculative] drafted={} accepted={} acceptance_rate={:.1}%",
                    decoder.drafted(),
                    decoder.accepted(),
                    decoder.acceptance_rate() * 100.0,
                );
                report_run(
                    tokens.len(),
                    generated,
                    prompt_time.as_secs_f64(),
                    start.elapsed().as_secs_f64(),
                );
                return Ok(());
            }
            let mut kv = model.new_kv_cache(capacity, kv_dtype);
            let mut sampler = Sampler::with_config(sp, sampling);

            let t0 = Instant::now();
            let mut logits = model.prefill(&tokens, &mut kv)?.to_vec();
            let pp_time = t0.elapsed().as_secs_f64();
            let tg_start = Instant::now();

            let mut history = tokens.clone();
            let mut pos = tokens.len();
            let mut generated = 0usize;
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            if self_spec > 0 && !json_mode {
                let mut spec = SelfSpeculativeDecoder::new(self_spec, 3);
                let mut next_tok = sampler.sample(&mut logits, &history);
                while generated < n_predict && !tokenizer.is_eos(next_tok) {
                    out.write_all(&tokenizer.decode_token_bytes(next_tok))?;
                    out.flush()?;
                    history.push(next_tok);
                    generated += 1;
                    if generated >= n_predict {
                        break;
                    }
                    let batch =
                        spec.step(&mut model, &mut kv, &mut sampler, next_tok, pos, &history)?;
                    pos += batch.len();
                    let mut hit_eos = false;
                    for &tok in batch.iter().take(batch.len().saturating_sub(1)) {
                        if tokenizer.is_eos(tok) {
                            hit_eos = true;
                            break;
                        }
                        if generated >= n_predict {
                            break;
                        }
                        out.write_all(&tokenizer.decode_token_bytes(tok))?;
                        out.flush()?;
                        history.push(tok);
                        generated += 1;
                    }
                    if hit_eos {
                        break;
                    }
                    next_tok = *batch.last().unwrap_or(&next_tok);
                }
                eprintln!(
                    "\n[LayerSkip] accepted {}/{} draft tokens",
                    spec.total_accepted(),
                    spec.total_drafted()
                );
            } else {
                let mut grammar = JsonGrammar::new();
                for step in 0..n_predict {
                    if json_mode {
                        grammar.mask_tokenizer_logits(&mut logits, &tokenizer)?;
                    }
                    let next_tok = sampler.sample(&mut logits, &history);
                    if tokenizer.is_eos(next_tok) {
                        break;
                    }
                    let piece = tokenizer.decode_token_bytes(next_tok);
                    out.write_all(&piece)?;
                    out.flush()?;
                    history.push(next_tok);
                    generated += 1;
                    if json_mode {
                        grammar.accept_piece(&piece);
                        if grammar.is_done() {
                            break;
                        }
                    }
                    if step + 1 < n_predict {
                        logits = model.forward(next_tok, pos, &mut kv)?.to_vec();
                        pos += 1;
                    }
                }
            }
            drop(out);
            let tg_time = tg_start.elapsed().as_secs_f64();
            if model.photon_config().is_some() {
                let stats = model.photon_stats();
                eprintln!(
                    "\n[PHOTON] tokens={}, RecGen steps={}, hierarchical entries={}, ratio={:.2}x",
                    stats.tokens_processed,
                    stats.recgen_steps,
                    stats.coarse_kv_entries,
                    stats.kv_compression_ratio
                );
                eprintln!(
                    "[PHOTON KV] dense_tokens={}, active_kv_entries={}, compression={:.2}x",
                    stats.dense_tokens, stats.active_kv_entries, stats.live_kv_compression_ratio
                );
            }
            report_run(tokens.len(), generated, pp_time, tg_time);
            Ok(())
        }
        _ => {
            print_usage();
            Err(SiliexError(format!("unknown command: {cmd}")))
        }
    }
}

fn parse_sampling_value(
    option: &str,
    arg: &str,
    bounds: std::ops::RangeInclusive<f32>,
) -> Result<f32> {
    arg.parse::<f32>()
        .ok()
        .filter(|value| bounds.contains(value))
        .ok_or_else(|| SiliexError(format!("invalid {option} value: {arg:?}")))
}

fn report_run(prompt_len: usize, generated: usize, prompt_time: f64, decode_time: f64) {
    eprintln!(
        "\n[siliex] pp={} ({:.1} tok/s), tg={} ({:.1} tok/s)",
        prompt_len,
        prompt_len as f64 / prompt_time.max(1e-9),
        generated,
        generated as f64 / decode_time.max(1e-9),
    );
}
