use crate::backend_cuda::CudaBackend;
use crate::backend_hip::HipBackend;
use crate::backend_opencl::OpenClBackend;
use crate::quant::*;
use crate::thread_pool::ThreadPool;
use crate::types::{DType, Result, SiliexError, TensorView};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Auto,
    Cpu,
    Cuda,
    Hip,
    OpenCl,
}

impl BackendKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "auto" | "gpu" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "hip" | "rocm" | "amd" => Ok(Self::Hip),
            "opencl" | "ocl" | "cl" => Ok(Self::OpenCl),
            _ => Err(SiliexError(format!(
                "unknown backend: {s} (expected: auto|cpu|cuda|hip|opencl)"
            ))),
        }
    }
}

pub struct MatmulOut<'a> {
    pub w: &'a TensorView,
    pub out: &'a mut [f32],
    pub bias: Option<&'a [f32]>,
}

// A view may reinterpret the same storage with different dimensions. Keep
// the backing alive and include the entire matrix layout in the cache key.
type RepackKey = (usize, usize, DType, usize, usize);

struct RepackCache {
    enabled: bool,
    full: bool,
    remaining: usize,
    map: HashMap<RepackKey, CachedRepack>,
}

struct CachedRepack {
    _source: TensorView,
    weights: Arc<RepackedWeights>,
}

impl RepackCache {
    fn new() -> Self {
        Self {
            enabled: std::env::var_os("SILIEX_CPU_NO_REPACK").is_none_or(|v| v != "1")
                && avx2_runtime_present(),
            full: false,
            remaining: 0,
            map: HashMap::new(),
        }
    }

    fn key(w: &TensorView) -> RepackKey {
        (
            w.data().as_ptr() as usize,
            w.n_bytes(),
            w.dtype(),
            w.rows(),
            w.cols(),
        )
    }

    fn lookup(&self, w: &TensorView) -> Option<Arc<RepackedWeights>> {
        if !self.enabled || !matches!(w.dtype(), DType::Q4_K | DType::Q6_K) {
            return None;
        }
        self.map
            .get(&Self::key(w))
            .map(|entry| Arc::clone(&entry.weights))
    }
}

// MemAvailable includes reclaimable mmap pages. A cgroup may have much
// less headroom than the host, including limits on parent slices.
fn repack_headroom() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = info.lines().find_map(|line| {
        line.strip_prefix("MemAvailable:")?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
    })?;
    let mut free = kb.checked_mul(1024)?;
    if let Ok(groups) = std::fs::read_to_string("/proc/self/cgroup") {
        if let Some(group) = groups.lines().find_map(|s| s.strip_prefix("0::/")) {
            let root = std::path::Path::new("/sys/fs/cgroup");
            let path = root.join(group);
            for dir in path.ancestors().take_while(|dir| dir.starts_with(root)) {
                let read = |key| {
                    std::fs::read_to_string(dir.join(key))
                        .ok()?
                        .trim()
                        .parse::<u64>()
                        .ok()
                };
                if let Some(limit) = read("memory.max") {
                    free = free.min(limit.saturating_sub(read("memory.current")?));
                }
            }
        }
    }
    Some(free.saturating_sub((free / 4).max(512 << 20)))
}

/// CPU SIMD backend with persistent activation-quantization scratch.
pub struct CpuBackend {
    pub pool: ThreadPool,
    xq8_0: Vec<ActQ8_0>,
    xq8k: Vec<BlockQ8_K>,
    ffn_xq8k: Vec<BlockQ8_K>,
    batch_xq8_0: Vec<ActQ8_0>,
    batch_xq8k: Vec<BlockQ8_K>,
    #[cfg(target_arch = "x86_64")]
    batch_panel: Vec<ActivationPanel>,
    #[cfg(target_arch = "x86_64")]
    batch_q8_panel: Vec<Q8PanelBlock>,
    repacked: RepackCache,
}

impl CpuBackend {
    pub fn new(n_threads: usize) -> Self {
        Self {
            pool: ThreadPool::new(n_threads),
            xq8_0: Vec::new(),
            xq8k: Vec::new(),
            ffn_xq8k: Vec::new(),
            batch_xq8_0: Vec::new(),
            batch_xq8k: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            batch_panel: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            batch_q8_panel: Vec::new(),
            repacked: RepackCache::new(),
        }
    }

    pub fn prepare_activation_scratch(&mut self, max_cols: usize) {
        let n32 = max_cols.div_ceil(32);
        let nk = max_cols.div_ceil(256);
        self.xq8_0.resize(
            n32,
            ActQ8_0 {
                d: 0.0,
                bsum: 0,
                qs: [0; 32],
            },
        );
        self.xq8k.resize(
            nk,
            BlockQ8_K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            },
        );
        self.batch_xq8_0.resize(
            64 * n32,
            ActQ8_0 {
                d: 0.0,
                bsum: 0,
                qs: [0; 32],
            },
        );
        self.batch_xq8k.resize(
            64 * nk,
            BlockQ8_K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            },
        );
    }

    fn check_shape(
        out_len: usize,
        x_len: usize,
        w: &TensorView,
        bias: Option<&[f32]>,
    ) -> Result<(usize, usize, usize)> {
        let rows = w.rows();
        let cols = w.cols();
        let dtype = w.dtype();
        let block_size = dtype.block_size();
        let shape_error = || SiliexError(format!("bad matmul shape for tensor {}", w.meta.name));
        if out_len < rows
            || x_len < cols
            || !cols.is_multiple_of(block_size)
            || bias.is_some_and(|b| b.len() < rows)
        {
            return Err(shape_error());
        }
        let row_bytes = (cols / block_size)
            .checked_mul(dtype.type_bytes())
            .filter(|rb| rb.checked_mul(rows).is_some_and(|len| len <= w.n_bytes()))
            .ok_or_else(shape_error)?;
        Ok((rows, cols, row_bytes))
    }

    /// Lazily build (or fetch) the repacked copy of a Q4_K/Q6_K tensor. The
    /// copy is only ever built for weights that actually run on this CPU
    /// backend, so fully GPU-resident sessions never spend RAM or time here.
    fn repacked_ensure(&mut self, w: &TensorView) -> Option<Arc<RepackedWeights>> {
        if let Some(cached) = self.repacked.lookup(w) {
            return Some(cached);
        }
        if !self.repacked.enabled || !matches!(w.dtype(), DType::Q4_K | DType::Q6_K) {
            return None;
        }
        let rows = w.rows();
        let cols = w.cols();
        if self.repacked.full || rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
            return None;
        }
        let needed = rows
            .div_ceil(REPACK_TILE_ROWS)
            .checked_mul(cols / 256)?
            .checked_mul(size_of::<RepackedTile>())?;
        // Once memory is tight, retain existing hits but avoid retrying
        // allocation and probing the OS on every subsequent token.
        // Recheck headroom at least every 128 MiB, without scanning
        // procfs and all parent cgroups once per small projection.
        if needed > self.repacked.remaining {
            let free = repack_headroom().unwrap_or(0);
            if free < needed as u64 {
                self.repacked.full = true;
                return None;
            }
            self.repacked.remaining = (free.min(128 << 20) as usize).max(needed);
        }
        if self.repacked.map.try_reserve(1).is_err() {
            self.repacked.full = true;
            return None;
        }
        let Some(weights) =
            try_repack_weights(w.dtype(), w.data(), rows, cols, w.row_bytes(), &self.pool)
        else {
            self.repacked.full = true;
            return None;
        };
        self.repacked.remaining -= needed;
        let weights = Arc::new(weights);
        self.repacked.map.insert(
            RepackCache::key(w),
            CachedRepack {
                _source: w.clone(),
                weights: Arc::clone(&weights),
            },
        );
        Some(weights)
    }

    /// Tile-parallel repacked decode GEMV: one worker owns whole 4-row tiles
    /// so every weight stream stays sequential and the shared activation
    /// super-block stays hot across its four rows.
    fn matmul_vec_k_repacked(
        &self,
        out: &mut [f32],
        rp: &RepackedWeights,
        xq: &[BlockQ8_K],
        bias: Option<&[f32]>,
    ) {
        let rows = rp.rows;
        let nb = rp.nb();
        if nb == 0 {
            for (r, value) in out.iter_mut().enumerate().take(rows) {
                *value = bias.map_or(0.0, |b| b[r]);
            }
            return;
        }
        let out_addr = out.as_mut_ptr() as usize;
        self.pool
            .parallel_for(rows.div_ceil(REPACK_TILE_ROWS), |first, end| {
                for tile in first..end {
                    let base = tile * REPACK_TILE_ROWS;
                    let count = (rows - base).min(REPACK_TILE_ROWS);
                    let mut vals = [0.0f32; REPACK_TILE_ROWS];
                    rp.vec_dot_tile(tile, xq, &mut vals);
                    for (lane, &value) in vals.iter().enumerate().take(count) {
                        let r = base + lane;
                        unsafe {
                            *(out_addr as *mut f32).add(r) = value + bias.map_or(0.0, |b| b[r]);
                        }
                    }
                }
            });
    }

    /// Parallel quantized GEMV: out[0..rows] = W[rows x cols] * x[0..cols].
    pub fn matmul_vec(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<()> {
        let (rows, cols, rb) = Self::check_shape(out.len(), x.len(), w, bias)?;
        let dtype = w.dtype();
        let data = w.data();
        match dtype {
            DType::Q8_0 | DType::Q4_0 => {
                let nb = cols / 32;
                if self.xq8_0.len() < nb {
                    self.xq8_0.resize(
                        nb,
                        ActQ8_0 {
                            d: 0.0,
                            bsum: 0,
                            qs: [0; 32],
                        },
                    );
                }
                quantize_act_q8_0_into(&x[..cols], &mut self.xq8_0[..nb]);
                let pool = &self.pool;
                let xq = &self.xq8_0[..nb];
                pool.parallel_rows(rows, out, |r0, _r1, out_chunk| {
                    let mut local = 0usize;
                    while local + 2 <= out_chunk.len() {
                        let r = r0 + local;
                        let row0 = &data[r * rb..(r + 1) * rb];
                        let row1 = &data[(r + 1) * rb..(r + 2) * rb];
                        let (v0, v1) = if dtype == DType::Q8_0 {
                            vec_dot_q8_0_q8_0_2rows(row0, row1, xq, nb)
                        } else {
                            vec_dot_q4_0_q8_0_2rows(row0, row1, xq, nb)
                        };
                        out_chunk[local] = v0 + bias.map_or(0.0, |b| b[r]);
                        out_chunk[local + 1] = v1 + bias.map_or(0.0, |b| b[r + 1]);
                        local += 2;
                    }
                    while local < out_chunk.len() {
                        let r = r0 + local;
                        let row = &data[r * rb..(r + 1) * rb];
                        let v = if dtype == DType::Q8_0 {
                            vec_dot_q8_0_q8_0(row, xq, nb)
                        } else {
                            vec_dot_q4_0_q8_0(row, xq, nb)
                        };
                        out_chunk[local] = v + bias.map_or(0.0, |b| b[r]);
                        local += 1;
                    }
                });
            }
            DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::IQ4_NL | DType::MXFP4 => {
                let nb = cols / 32;
                self.xq8_0.resize(
                    self.xq8_0.len().max(nb),
                    ActQ8_0 {
                        d: 0.0,
                        bsum: 0,
                        qs: [0; 32],
                    },
                );
                let xq = &mut self.xq8_0[..nb];
                quantize_act_q8_0_into(&x[..cols], xq);
                self.pool.parallel_rows(rows, out, |r0, _, out_chunk| {
                    for (r, value) in (r0..).zip(out_chunk) {
                        *value = vec_dot_q32_extra(dtype, &data[r * rb..(r + 1) * rb], xq)
                            + bias.map_or(0.0, |b| b[r]);
                    }
                });
            }
            dtype if uses_q8_k(dtype) => {
                let nb = cols / 256;
                if self.xq8k.len() < nb {
                    self.xq8k.resize(
                        nb,
                        BlockQ8_K {
                            d: 0.0,
                            qs: [0; 256],
                            bsums: [0; 16],
                        },
                    );
                }
                quantize_act_q8_k_into(&x[..cols], &mut self.xq8k[..nb]);
                if matches!(dtype, DType::Q4_K | DType::Q6_K) {
                    self.repacked_ensure(w);
                }
                self.matmul_vec_k(out, w, &self.xq8k[..nb], bias);
            }
            DType::F32
            | DType::F16
            | DType::BF16
            | DType::I8
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F64
            | DType::Q8_1
            | DType::Q8_K => {
                let pool = &self.pool;
                pool.parallel_rows(rows, out, |r0, _r1, out_chunk| {
                    for (j, o) in out_chunk.iter_mut().enumerate() {
                        let r = r0 + j;
                        let row = &data[r * rb..(r + 1) * rb];
                        let v = vec_dot_float_input(dtype, row, &x[..cols]);
                        *o = v + bias.map_or(0.0, |b| b[r]);
                    }
                });
            }
            _ => {
                return Err(SiliexError(format!(
                    "unsupported matmul dtype: {}",
                    dtype.name()
                )))
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_gated_ffn_k(
        &mut self,
        gate: Option<&TensorView>,
        up: &TensorView,
        down: &TensorView,
        x: &[f32],
        norm: &[f32],
        eps: f32,
        gate_out: &mut [f32],
        up_out: &mut [f32],
    ) -> bool {
        let hidden = down.cols();
        let up_offset = if gate.is_none() { hidden } else { 0 };
        let gate = gate.unwrap_or(up);
        let cols = gate.cols();
        if ![gate, up, down].iter().all(|w| uses_q8_k(w.dtype()))
            || cols == 0
            || hidden == 0
            || !cols.is_multiple_of(256)
            || !hidden.is_multiple_of(256)
            || up.cols() != cols
            || up.rows() != up_offset + hidden
            || gate.rows() != up_offset + hidden
            || gate_out.len() < hidden
            || up_out.len() < hidden
            || x.len() != cols
            || norm.len() != cols
        {
            return false;
        }

        let nb = cols / 256;
        let rp_gate = self.repacked_ensure(gate);
        let rp_up = self.repacked_ensure(up);
        self.repacked_ensure(down);
        self.xq8k.resize(nb, BlockQ8_K::ZERO);
        self.ffn_xq8k.resize(hidden / 256, BlockQ8_K::ZERO);
        rms_norm_q8_k(x, norm, eps, &mut self.xq8k);
        let xq = &self.xq8k;
        let profile = crate::cpu_profile::active();
        let activation = std::sync::atomic::AtomicU64::new(0);
        // Split GEMVs evenly by row. A worker can quantize each full block
        // in its partition as soon as the two sets of rows are ready.
        let threads = self.pool.num_threads().min(hidden / 256);
        let g_addr = gate_out.as_mut_ptr() as usize;
        let u_addr = up_out.as_mut_ptr() as usize;
        let q_addr = self.ffn_xq8k.as_mut_ptr() as usize;
        let split = |task| task * hidden / threads;
        self.pool.parallel_for(threads, |first, end| {
            for task in first..end {
                let r0 = split(task);
                let r1 = split(task + 1);
                let g = unsafe {
                    std::slice::from_raw_parts_mut((g_addr as *mut f32).add(r0), r1 - r0)
                };
                let u = unsafe {
                    std::slice::from_raw_parts_mut((u_addr as *mut f32).add(r0), r1 - r0)
                };
                matmul_k_rows(gate, r0, xq, g, None, rp_gate.as_deref());
                matmul_k_rows(up, up_offset + r0, xq, u, None, rp_up.as_deref());

                let start = profile.then(std::time::Instant::now);
                for k in r0.div_ceil(256)..r1 / 256 {
                    let i = k * 256 - r0;
                    let (Some(g), Some(u)) = (g[i..].first_chunk_mut(), u[i..].first_chunk())
                    else {
                        continue;
                    };
                    let dst = unsafe { &mut *(q_addr as *mut BlockQ8_K).add(k) };
                    silu_mul_q8_k(g, u, dst);
                }
                if let Some(start) = start {
                    activation.fetch_max(
                        start.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
            }
        });
        // Only blocks crossing a worker boundary still need quantizing.
        let start = profile.then(std::time::Instant::now);
        for row in (1..threads).map(split).filter(|row| row % 256 != 0) {
            let k = row / 256;
            let offset = k * 256;
            let (Some(g), Some(u)) = (
                gate_out[offset..].first_chunk_mut(),
                up_out[offset..].first_chunk(),
            ) else {
                return false;
            };
            silu_mul_q8_k(g, u, &mut self.ffn_xq8k[k]);
        }
        if let Some(start) = start {
            activation.fetch_add(
                start.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        if profile {
            crate::cpu_profile::add(
                "Activation",
                std::time::Duration::from_nanos(
                    activation.load(std::sync::atomic::Ordering::Relaxed),
                ),
            );
        }
        true
    }

    pub(crate) fn matmul_ffn_down_k(
        &self,
        out: &mut [f32],
        down: &TensorView,
        bias: Option<&[f32]>,
    ) -> Result<()> {
        Self::check_shape(out.len(), self.ffn_xq8k.len() * 256, down, bias)?;
        self.matmul_vec_k(out, down, &self.ffn_xq8k, bias);
        Ok(())
    }

    pub(crate) fn try_matmul_rms_k(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        norm: &[f32],
        eps: f32,
    ) -> bool {
        let cols = w.cols();
        if !uses_q8_k(w.dtype())
            || cols == 0
            || !cols.is_multiple_of(256)
            || out.len() < w.rows()
            || x.len() != cols
            || norm.len() != cols
        {
            return false;
        }
        self.xq8k.resize(cols / 256, BlockQ8_K::ZERO);
        rms_norm_q8_k(x, norm, eps, &mut self.xq8k);
        if matches!(w.dtype(), DType::Q4_K | DType::Q6_K) {
            self.repacked_ensure(w);
        }
        self.matmul_vec_k(out, w, &self.xq8k, None);
        true
    }

    /// MoE projections share a single quantized input across selected experts.
    pub(crate) fn matmul_expert_k(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        act: &[BlockQ8_K],
    ) -> Result<()> {
        Self::check_shape(out.len(), act.len() * 256, w, None)?;
        self.repacked_ensure(w);
        self.matmul_vec_k(out, w, act, None);
        Ok(())
    }

    fn matmul_vec_k(
        &self,
        out: &mut [f32],
        w: &TensorView,
        xq: &[BlockQ8_K],
        bias: Option<&[f32]>,
    ) {
        if let Some(rp) = self
            .repacked
            .lookup(w)
            .filter(|_| matches!(w.dtype(), DType::Q4_K | DType::Q6_K) && w.cols() >= 256)
        {
            self.matmul_vec_k_repacked(out, &rp, xq, bias);
            return;
        }
        self.pool.parallel_rows(w.rows(), out, |r0, _, chunk| {
            matmul_k_rows(w, r0, xq, chunk, bias, None);
        });
    }

    /// Multiply token-major activations by one weight matrix.
    pub fn matmul_batch(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        xmat: &[f32],
        batch: usize,
        bias: Option<&[f32]>,
    ) -> Result<()> {
        self.matmul_batch_multi(xmat, batch, &mut [MatmulOut { w, out, bias }])
    }

    /// Project the same activation panel into Q/K/V or Gate/Up together.
    pub(crate) fn matmul_batch_multi(
        &mut self,
        xmat: &[f32],
        batch: usize,
        specs: &mut [MatmulOut<'_>],
    ) -> Result<()> {
        for spec in specs.iter() {
            if matches!(spec.w.dtype(), DType::Q4_K | DType::Q6_K) {
                self.repacked_ensure(spec.w);
            }
        }
        #[cfg(target_arch = "x86_64")]
        if (8..=64).contains(&batch) && has_avx2_fma_f16c() {
            let cols = specs.first().map_or(0, |spec| spec.w.cols());
            if cols > 0
                && specs.iter().all(|spec| {
                    spec.w.cols() == cols
                        && match spec.w.dtype() {
                            DType::Q8_0 => cols.is_multiple_of(32),
                            DType::Q4_K | DType::Q5_K | DType::Q6_K => {
                                cols.is_multiple_of(256)
                                    && (batch >= 32 || spec.w.dtype() != DType::Q5_K)
                            }
                            _ => false,
                        }
                })
            {
                return self.matmul_batch_panel(xmat, batch, cols, specs);
            }
        }
        for spec in specs {
            self.matmul_batch_legacy(spec.out, spec.w, xmat, batch, spec.bias)?;
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    fn matmul_batch_panel(
        &mut self,
        xmat: &[f32],
        batch: usize,
        cols: usize,
        specs: &mut [MatmulOut<'_>],
    ) -> Result<()> {
        struct Projection<'a> {
            w: &'a TensorView,
            out_addr: usize,
            bias: Option<&'a [f32]>,
            first_tile: usize,
            repacked: Option<Arc<RepackedWeights>>,
        }

        let mut total_tiles = 0;
        let mut projections = Vec::with_capacity(specs.len());
        for spec in specs {
            let (rows, _, _) = Self::check_shape(
                spec.out.len() / batch,
                xmat.len() / batch,
                spec.w,
                spec.bias,
            )?;
            projections.push(Projection {
                w: spec.w,
                out_addr: spec.out.as_mut_ptr() as usize,
                bias: spec.bias,
                first_tile: total_tiles,
                repacked: self.repacked.lookup(spec.w),
            });
            total_tiles += rows.div_ceil(PREFILL_ROWS);
        }

        let use_int8 = batch >= 32;
        let uniform_dtype = projections.first().map(|spec| spec.w.dtype());
        let uniform = uniform_dtype
            .is_some_and(|dtype| projections.iter().all(|spec| spec.w.dtype() == dtype));
        let needs_int8 = use_int8
            && uniform
            && uniform_dtype
                .is_some_and(|dtype| matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K));
        let needs_q8_int8 = use_int8 && uniform && uniform_dtype == Some(DType::Q8_0);
        let needs_float_panel = !use_int8 || !uniform;
        if needs_int8 {
            let nb = cols / 256;
            let tiles = batch.div_ceil(8);
            self.batch_xq8k.resize(
                tiles * 8 * nb,
                BlockQ8_K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16],
                },
            );
            let _profile = crate::cpu_profile::Timer::new("Quantize + pack input");
            // Only the Q4 kernel consumes the transposed panel. Q5/Q6
            // read token-major activations directly.
            let pack_panel = uniform_dtype == Some(DType::Q4_K);
            if pack_panel {
                self.batch_q8_panel.resize(tiles * nb, Q8PanelBlock::zero());
            }
            let quant_addr = self.batch_xq8k.as_mut_ptr() as usize;
            let panel_addr = self.batch_q8_panel.as_mut_ptr() as usize;
            self.pool.parallel_for(tiles, |first, end| {
                let t0 = first * 8;
                let t1 = (end * 8).min(batch);
                // Each worker owns complete panels and their input blocks.
                unsafe {
                    let blocks = std::slice::from_raw_parts_mut(
                        (quant_addr as *mut BlockQ8_K).add(t0 * nb),
                        (t1 - t0) * nb,
                    );
                    quantize_act_q8_k_into(&xmat[t0 * cols..t1 * cols], blocks);
                    if pack_panel {
                        let panels = std::slice::from_raw_parts_mut(
                            (panel_addr as *mut Q8PanelBlock).add(first * nb),
                            (end - first) * nb,
                        );
                        pack_q8_panels(blocks, t1 - t0, nb, panels);
                    }
                }
            });
        }
        if needs_q8_int8 {
            let nb = cols / 32;
            let tiles = batch.div_ceil(8);
            self.batch_xq8_0.resize(
                tiles * 8 * nb,
                ActQ8_0 {
                    d: 0.0,
                    bsum: 0,
                    qs: [0; 32],
                },
            );
            let quant_addr = self.batch_xq8_0.as_mut_ptr() as usize;
            self.pool.parallel_for(tiles, |first, end| {
                let t0 = first * 8;
                let t1 = (end * 8).min(batch);
                unsafe {
                    let blocks = std::slice::from_raw_parts_mut(
                        (quant_addr as *mut ActQ8_0).add(t0 * nb),
                        (t1 - t0) * nb,
                    );
                    quantize_act_q8_0_into(&xmat[t0 * cols..t1 * cols], blocks);
                }
            });
        }
        if needs_float_panel {
            let _profile = crate::cpu_profile::Timer::new("Pack input");
            self.batch_panel
                .resize(batch.div_ceil(16) * cols, ActivationPanel([0.0; 16]));
            // This path was selected only after runtime feature detection.
            unsafe { pack_activation_panels(xmat, batch, cols, &mut self.batch_panel) };
        }

        let panel = &self.batch_panel;
        let q8_panel = &self.batch_q8_panel;
        self.pool.parallel_for(total_tiles, |first, end| {
            for (projection, next) in projections.iter().zip(
                projections
                    .iter()
                    .skip(1)
                    .map(|p| p.first_tile)
                    .chain([total_tiles]),
            ) {
                let w = projection.w;
                let rows = w.rows();
                let rb = w.dtype().row_bytes(cols);
                for tile in first.max(projection.first_tile)..end.min(next) {
                    let row = (tile - projection.first_tile) * PREFILL_ROWS;
                    let nrows = (rows - row).min(PREFILL_ROWS);
                    let weights = &w.data()[row * rb..(row + nrows) * rb];
                    let mut result = [[0.0; 64]; PREFILL_ROWS];
                    // The caller checked AVX2/FMA/F16C. Each row tile belongs
                    // to exactly one worker, even in the token-major output.
                    unsafe {
                        if needs_q8_int8 && w.dtype() == DType::Q8_0 {
                            gemm_q8_0_rows_batch_avx2(
                                weights,
                                rb,
                                nrows,
                                &self.batch_xq8_0,
                                batch,
                                cols / 32,
                                &mut result,
                            );
                        } else if needs_int8
                            && matches!(w.dtype(), DType::Q4_K | DType::Q5_K | DType::Q6_K)
                        {
                            if w.dtype() == DType::Q4_K {
                                match projection.repacked.as_ref().and_then(|rp| rp.q4()) {
                                    Some(blocks) => gemm_q4_k_repacked_packed_avx2(
                                        blocks,
                                        row,
                                        nrows,
                                        q8_panel,
                                        cols / 256,
                                        &mut result,
                                    ),
                                    None => gemm_q4_k_packed_avx2(
                                        weights,
                                        rb,
                                        nrows,
                                        q8_panel,
                                        cols,
                                        &mut result,
                                    ),
                                }
                            } else if let Some(blocks) =
                                projection.repacked.as_deref().and_then(|rp| rp.q6())
                            {
                                let nb = cols / 256;
                                for g in 0..batch.div_ceil(8) {
                                    let xg = &self.batch_xq8k[g * 8 * nb..(g + 1) * 8 * nb];
                                    for (r, row_out) in result[..nrows].iter_mut().enumerate() {
                                        let mut vals = [0.0f32; 8];
                                        gemm_repacked_row8_avx2::<true>(
                                            blocks,
                                            row + r,
                                            xg,
                                            nb,
                                            &mut vals,
                                        );
                                        let end = (g * 8 + 8).min(batch);
                                        for t in g * 8..end {
                                            row_out[t] = vals[t - g * 8];
                                        }
                                    }
                                }
                            } else {
                                gemm_k_rows_batch_avx2(
                                    w.dtype(),
                                    weights,
                                    rb,
                                    nrows,
                                    &self.batch_xq8k,
                                    batch,
                                    cols / 256,
                                    &mut result,
                                );
                            }
                        } else if let Some(rp) = projection
                            .repacked
                            .as_deref()
                            .filter(|_| matches!(w.dtype(), DType::Q4_K | DType::Q6_K))
                        {
                            gemm_panel_repacked_avx2(rp, row, nrows, panel, cols, &mut result);
                        } else {
                            gemm_panel_avx2(
                                w.dtype(),
                                weights,
                                rb,
                                nrows,
                                panel,
                                cols,
                                &mut result,
                            );
                        }
                    }
                    for (r, values) in result[..nrows].iter().enumerate() {
                        let row = row + r;
                        let bias = projection.bias.map_or(0.0, |b| b[row]);
                        for (t, &value) in values[..batch].iter().enumerate() {
                            unsafe {
                                *(projection.out_addr as *mut f32).add(t * rows + row) =
                                    value + bias;
                            }
                        }
                    }
                }
            }
        });
        Ok(())
    }

    /// Portable prefill and small batches retain the quantized dot products.
    fn matmul_batch_legacy(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        xmat: &[f32],
        batch: usize,
        bias: Option<&[f32]>,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        if batch == 1 {
            return self.matmul_vec(out, w, xmat, bias);
        }
        let (rows, cols, rb) = Self::check_shape(out.len() / batch, xmat.len() / batch, w, bias)?;
        let dtype = w.dtype();
        let data = w.data();
        let out_addr = out.as_mut_ptr() as usize;
        let pool = &self.pool;
        match dtype {
            DType::Q8_0
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::IQ4_NL
            | DType::MXFP4 => {
                let nb = cols / 32;
                let batch_padded = batch.div_ceil(8) * 8;
                let need = batch_padded * nb;
                if self.batch_xq8_0.len() < need {
                    self.batch_xq8_0.resize(
                        need,
                        ActQ8_0 {
                            d: 0.0,
                            bsum: 0,
                            qs: [0; 32],
                        },
                    );
                }
                for t in 0..batch {
                    let x = &xmat[t * cols..(t + 1) * cols];
                    quantize_act_q8_0_into(x, &mut self.batch_xq8_0[t * nb..(t + 1) * nb]);
                }
                for t in batch..batch_padded {
                    for z in &mut self.batch_xq8_0[t * nb..(t + 1) * nb] {
                        *z = ActQ8_0 {
                            d: 0.0,
                            bsum: 0,
                            qs: [0; 32],
                        };
                    }
                }
                let xq = &self.batch_xq8_0[..need];
                pool.parallel_for(rows, |r0, r1| {
                    for r in r0..r1 {
                        let row = &data[r * rb..(r + 1) * rb];
                        for g in 0..batch_padded / 8 {
                            let xg = &xq[g * 8 * nb..(g + 1) * 8 * nb];
                            let mut vals = [0.0f32; 8];
                            match dtype {
                                DType::Q8_0 => gemm_q8_0_q8_0_batch::<8>(row, xg, nb, &mut vals),
                                DType::Q4_0 => gemm_q4_0_q8_0_batch::<8>(row, xg, nb, &mut vals),
                                _ => {
                                    for (value, act) in vals.iter_mut().zip(xg.chunks(nb.max(1))) {
                                        *value = vec_dot_q32_extra(dtype, row, act);
                                    }
                                }
                            }
                            let t_end = (g * 8 + 8).min(batch);
                            for t in g * 8..t_end {
                                unsafe {
                                    *(out_addr as *mut f32).add(t * rows + r) =
                                        vals[t - g * 8] + bias.map_or(0.0, |b| b[r]);
                                }
                            }
                        }
                    }
                });
            }
            dtype if uses_q8_k(dtype) => {
                let nb = cols / 256;
                let batch_padded = batch.div_ceil(8) * 8;
                let need = batch_padded * nb;
                if self.batch_xq8k.len() < need {
                    self.batch_xq8k.resize(
                        need,
                        BlockQ8_K {
                            d: 0.0,
                            qs: [0; 256],
                            bsums: [0; 16],
                        },
                    );
                }
                for t in 0..batch {
                    let x = &xmat[t * cols..(t + 1) * cols];
                    quantize_act_q8_k_into(x, &mut self.batch_xq8k[t * nb..(t + 1) * nb]);
                }
                for t in batch..batch_padded {
                    for z in &mut self.batch_xq8k[t * nb..(t + 1) * nb] {
                        *z = BlockQ8_K {
                            d: 0.0,
                            qs: [0; 256],
                            bsums: [0; 16],
                        };
                    }
                }
                let xq = &self.batch_xq8k[..need];
                let repacked = self.repacked.lookup(w);
                pool.parallel_for(rows, |r0, r1| {
                    for r in r0..r1 {
                        let row = &data[r * rb..(r + 1) * rb];
                        for g in 0..batch_padded / 8 {
                            let xg = &xq[g * 8 * nb..(g + 1) * 8 * nb];
                            let mut vals = [0.0f32; 8];
                            match dtype {
                                DType::Q4_K if repacked.is_some() => {
                                    gemm_repacked_row8(
                                        repacked.as_deref().unwrap(),
                                        r,
                                        xg,
                                        nb,
                                        &mut vals,
                                    );
                                }
                                DType::Q6_K if repacked.is_some() => {
                                    gemm_repacked_row8(
                                        repacked.as_deref().unwrap(),
                                        r,
                                        xg,
                                        nb,
                                        &mut vals,
                                    );
                                }
                                DType::Q4_K => gemm_q4_k_q8_k_batch::<8>(row, xg, nb, &mut vals),
                                DType::Q5_K => gemm_q5_k_q8_k_batch::<8>(row, xg, nb, &mut vals),
                                DType::Q6_K => gemm_q6_k_q8_k_batch::<8>(row, xg, nb, &mut vals),
                                _ => {
                                    for (value, act) in vals.iter_mut().zip(xg.chunks(nb.max(1))) {
                                        *value = vec_dot_q256_extra(dtype, row, act);
                                    }
                                }
                            }
                            let t_end = (g * 8 + 8).min(batch);
                            for t in g * 8..t_end {
                                unsafe {
                                    *(out_addr as *mut f32).add(t * rows + r) =
                                        vals[t - g * 8] + bias.map_or(0.0, |b| b[r]);
                                }
                            }
                        }
                    }
                });
            }
            DType::F32
            | DType::F16
            | DType::BF16
            | DType::I8
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F64
            | DType::Q8_1
            | DType::Q8_K => {
                pool.parallel_for(rows, |r0, r1| {
                    for r in r0..r1 {
                        let row = &data[r * rb..(r + 1) * rb];
                        if batch == 8 && matches!(dtype, DType::F32 | DType::F16) {
                            let mut vals = [0.0f32; 8];
                            if dtype == DType::F32 {
                                gemm_f32_batch8(row, xmat, cols, &mut vals);
                            } else {
                                gemm_f16_batch8(row, xmat, cols, &mut vals);
                            }
                            for (t, val) in vals.into_iter().enumerate() {
                                unsafe {
                                    *(out_addr as *mut f32).add(t * rows + r) =
                                        val + bias.map_or(0.0, |b| b[r]);
                                }
                            }
                        } else {
                            for t in 0..batch {
                                let x = &xmat[t * cols..(t + 1) * cols];
                                let v = vec_dot_float_input(dtype, row, x);
                                unsafe {
                                    *(out_addr as *mut f32).add(t * rows + r) =
                                        v + bias.map_or(0.0, |b| b[r]);
                                }
                            }
                        }
                    }
                });
            }
            _ => {
                return Err(SiliexError(format!(
                    "unsupported batched matmul dtype: {}",
                    dtype.name()
                )))
            }
        }
        Ok(())
    }

    pub fn matmul_vec_multi(&mut self, x: &[f32], specs: &mut [MatmulOut<'_>]) -> Result<()> {
        if specs.is_empty() {
            return Ok(());
        }
        let cols = specs[0].w.cols();
        if x.len() < cols {
            return Err(SiliexError(
                "input vector shorter than projection width".into(),
            ));
        }
        let mut total_rows = 0usize;
        let mut need_q32 = false;
        let mut need_qk = false;
        for spec in specs.iter() {
            let w = spec.w;
            let (rows, _, _) = Self::check_shape(spec.out.len(), x.len(), w, spec.bias)?;
            if w.cols() != cols {
                return Err(SiliexError(format!(
                    "bad fused matmul shape for tensor {}",
                    w.meta.name
                )));
            }
            if matches!(w.dtype(), DType::Q4_K | DType::Q6_K) {
                self.repacked_ensure(w);
            }
            match w.dtype() {
                DType::Q8_0
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::IQ4_NL
                | DType::MXFP4 => need_q32 = true,
                dtype if uses_q8_k(dtype) => need_qk = true,
                DType::F32
                | DType::F16
                | DType::BF16
                | DType::I8
                | DType::I16
                | DType::I32
                | DType::I64
                | DType::F64
                | DType::Q8_1
                | DType::Q8_K => {}
                dtype => {
                    return Err(SiliexError(format!(
                        "unsupported fused matmul dtype: {}",
                        dtype.name()
                    )))
                }
            }
            total_rows = total_rows.saturating_add(rows);
        }
        if total_rows == 0 {
            return Ok(());
        }

        let nb32 = cols / 32;
        let nbk = cols / 256;
        if need_q32 {
            if self.xq8_0.len() < nb32 {
                self.xq8_0.resize(
                    nb32,
                    ActQ8_0 {
                        d: 0.0,
                        bsum: 0,
                        qs: [0; 32],
                    },
                );
            }
            quantize_act_q8_0_into(&x[..cols], &mut self.xq8_0[..nb32]);
        }
        if need_qk {
            if self.xq8k.len() < nbk {
                self.xq8k.resize(
                    nbk,
                    BlockQ8_K {
                        d: 0.0,
                        qs: [0; 256],
                        bsums: [0; 16],
                    },
                );
            }
            quantize_act_q8_k_into(&x[..cols], &mut self.xq8k[..nbk]);
        }

        #[derive(Clone)]
        struct Spec<'a> {
            w: &'a TensorView,
            bias: Option<&'a [f32]>,
            out_addr: usize,
            rows: usize,
            rb: usize,
            start: usize,
            repacked: Option<Arc<RepackedWeights>>,
        }
        let empty = Spec {
            w: specs[0].w,
            bias: None,
            out_addr: 0,
            rows: 0,
            rb: 0,
            start: 0,
            repacked: None,
        };
        let mut spill;
        let mut inline: [Spec<'_>; 3] = [empty.clone(), empty.clone(), empty.clone()];
        let worker_specs = if specs.len() <= inline.len() {
            &mut inline[..specs.len()]
        } else {
            spill = vec![empty; specs.len()];
            &mut spill
        };
        let mut start = 0usize;
        for (job, spec) in worker_specs.iter_mut().zip(specs) {
            *job = Spec {
                w: spec.w,
                bias: spec.bias,
                out_addr: spec.out.as_mut_ptr() as usize,
                rows: spec.w.rows(),
                rb: spec.w.dtype().row_bytes(cols),
                start,
                repacked: self.repacked.lookup(spec.w),
            };
            start += spec.w.rows();
        }
        let xq32: &[ActQ8_0] = if need_q32 { &self.xq8_0[..nb32] } else { &[] };
        let xqk: &[BlockQ8_K] = if need_qk { &self.xq8k[..nbk] } else { &[] };
        let worker_specs = &*worker_specs;
        self.pool.parallel_for(total_rows, |g0, g1| {
            let mut gr = g0;
            while gr < g1 {
                let mut si = 0usize;
                while si + 1 < worker_specs.len() && gr >= worker_specs[si + 1].start {
                    si += 1;
                }
                let spec = &worker_specs[si];
                let local0 = gr - spec.start;
                let local1 = spec.rows.min(local0 + (g1 - gr));
                let dtype = spec.w.dtype();
                if uses_q8_k(dtype) {
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(
                            (spec.out_addr as *mut f32).add(local0),
                            local1 - local0,
                        )
                    };
                    matmul_k_rows(
                        spec.w,
                        local0,
                        xqk,
                        out,
                        spec.bias,
                        spec.repacked.as_deref(),
                    );
                    gr += out.len();
                    continue;
                }
                let data = spec.w.data();
                let mut r = local0;
                while r < local1 {
                    if r + 1 < local1 && matches!(dtype, DType::Q8_0 | DType::Q4_0) {
                        let row0 = &data[r * spec.rb..(r + 1) * spec.rb];
                        let row1 = &data[(r + 1) * spec.rb..(r + 2) * spec.rb];
                        let (v0, v1) = match dtype {
                            DType::Q8_0 => vec_dot_q8_0_q8_0_2rows(row0, row1, xq32, nb32),
                            _ => vec_dot_q4_0_q8_0_2rows(row0, row1, xq32, nb32),
                        };
                        unsafe {
                            *(spec.out_addr as *mut f32).add(r) =
                                v0 + spec.bias.map_or(0.0, |b| b[r]);
                            *(spec.out_addr as *mut f32).add(r + 1) =
                                v1 + spec.bias.map_or(0.0, |b| b[r + 1]);
                        }
                        r += 2;
                    } else {
                        let row = &data[r * spec.rb..(r + 1) * spec.rb];
                        let v = match dtype {
                            DType::Q8_0 => vec_dot_q8_0_q8_0(row, xq32, nb32),
                            DType::Q4_0 => vec_dot_q4_0_q8_0(row, xq32, nb32),
                            DType::Q4_1
                            | DType::Q5_0
                            | DType::Q5_1
                            | DType::IQ4_NL
                            | DType::MXFP4 => vec_dot_q32_extra(dtype, row, xq32),
                            _ => vec_dot_float_input(dtype, row, &x[..cols]),
                        };
                        unsafe {
                            *(spec.out_addr as *mut f32).add(r) =
                                v + spec.bias.map_or(0.0, |b| b[r]);
                        }
                        r += 1;
                    }
                }
                gr += local1 - local0;
            }
        });
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
fn gemm_q8_0_rows_batch_avx2(
    weights: &[u8],
    row_bytes: usize,
    rows: usize,
    xq: &[ActQ8_0],
    batch: usize,
    nb: usize,
    out: &mut [[f32; 64]; PREFILL_ROWS],
) {
    let groups = batch.div_ceil(8);
    for r in 0..rows {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        for g in 0..groups {
            let xg = &xq[g * 8 * nb..(g + 1) * 8 * nb];
            let mut vals = [0.0f32; 8];
            gemm_q8_0_q8_0_batch::<8>(row, xg, nb, &mut vals);
            let end = (g * 8 + 8).min(batch);
            for t in g * 8..end {
                out[r][t] = vals[t - g * 8];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn gemm_k_rows_batch_avx2(
    dtype: DType,
    weights: &[u8],
    row_bytes: usize,
    rows: usize,
    xq: &[BlockQ8_K],
    batch: usize,
    nb: usize,
    out: &mut [[f32; 64]; PREFILL_ROWS],
) {
    let groups = batch.div_ceil(8);
    for r in 0..rows {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        for g in 0..groups {
            let xg = &xq[g * 8 * nb..(g + 1) * 8 * nb];
            let mut vals = [0.0f32; 8];
            match dtype {
                DType::Q4_K => gemm_q4_k_q8_k_batch::<8>(row, xg, nb, &mut vals),
                DType::Q5_K => gemm_q5_k_q8_k_batch::<8>(row, xg, nb, &mut vals),
                _ => gemm_q6_k_q8_k_batch::<8>(row, xg, nb, &mut vals),
            }
            let end = (g * 8 + 8).min(batch);
            for t in g * 8..end {
                out[r][t] = vals[t - g * 8];
            }
        }
    }
}

fn uses_q8_k(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q2_K
            | DType::Q3_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::IQ2_XXS
            | DType::IQ2_XS
            | DType::IQ3_XXS
            | DType::IQ1_S
            | DType::IQ3_S
            | DType::IQ2_S
            | DType::IQ4_XS
            | DType::IQ1_M
            | DType::TQ1_0
            | DType::TQ2_0
    )
}

fn matmul_k_rows(
    w: &TensorView,
    first: usize,
    xq: &[BlockQ8_K],
    out: &mut [f32],
    bias: Option<&[f32]>,
    repacked: Option<&RepackedWeights>,
) {
    let nb = w.cols() / 256;
    let rb = w.row_bytes();
    if nb == 0 {
        for (i, value) in out.iter_mut().enumerate() {
            *value = bias.map_or(0.0, |b| b[first + i]);
        }
        return;
    }
    let dtype = w.dtype();
    if let Some(rp) = repacked.filter(|_| matches!(dtype, DType::Q4_K | DType::Q6_K)) {
        matmul_k_rows_repacked(rp, first, xq, out, bias);
        return;
    }
    let weights = &w.data()[first * rb..(first + out.len()) * rb];
    if !matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K) {
        for (i, (row, value)) in weights.chunks_exact(rb).zip(out).enumerate() {
            *value = vec_dot_q256_extra(dtype, row, xq) + bias.map_or(0.0, |b| b[first + i]);
        }
        return;
    }

    let (pairs, tail) = out.as_chunks_mut::<2>();
    for (i, (rows, dst)) in weights.chunks_exact(2 * rb).zip(pairs).enumerate() {
        let (r0, r1) = rows.split_at(rb);
        let (v0, v1) = match dtype {
            DType::Q4_K => vec_dot_q4_k_q8_k_2rows(r0, r1, xq, nb),
            DType::Q5_K => vec_dot_q5_k_q8_k_2rows(r0, r1, xq, nb),
            _ => vec_dot_q6_k_q8_k_2rows(r0, r1, xq, nb),
        };
        let row = first + 2 * i;
        dst[0] = v0 + bias.map_or(0.0, |b| b[row]);
        dst[1] = v1 + bias.map_or(0.0, |b| b[row + 1]);
    }
    if let [last] = tail {
        let row = &weights[weights.len() - rb..];
        let value = match dtype {
            DType::Q4_K => vec_dot_q4_k_q8_k(row, xq, nb),
            DType::Q5_K => vec_dot_q5_k_q8_k(row, xq, nb),
            _ => vec_dot_q6_k_q8_k(row, xq, nb),
        };
        *last = value + bias.map_or(0.0, |b| b[first + weights.len() / rb - 1]);
    }
}

/// Repacked GEMV over an arbitrary row range: full 4-row tiles run the
/// interleaved kernel, tile-edge rows fall back to the strided kernel.
fn matmul_k_rows_repacked(
    rp: &RepackedWeights,
    first: usize,
    xq: &[BlockQ8_K],
    out: &mut [f32],
    bias: Option<&[f32]>,
) {
    let end = first + out.len();
    let mut r = first;
    while r < end && !r.is_multiple_of(REPACK_TILE_ROWS) {
        out[r - first] = rp.vec_dot_row(r, xq) + bias.map_or(0.0, |b| b[r]);
        r += 1;
    }
    let mut vals = [0.0f32; REPACK_TILE_ROWS];
    while r + REPACK_TILE_ROWS <= end {
        rp.vec_dot_tile(r / REPACK_TILE_ROWS, xq, &mut vals);
        for (lane, value) in vals.iter().enumerate() {
            out[r - first + lane] = *value + bias.map_or(0.0, |b| b[r + lane]);
        }
        r += REPACK_TILE_ROWS;
    }
    while r < end {
        out[r - first] = rp.vec_dot_row(r, xq) + bias.map_or(0.0, |b| b[r]);
        r += 1;
    }
}

/// CPU/GPU compute router. GPU backends are optional, dynamically loaded, and
/// fall back to CPU whenever initialization or a particular operator fails.
pub struct ComputeBackend {
    pub cpu: CpuBackend,
    cuda: Option<CudaBackend>,
    hip: Option<HipBackend>,
    opencl: Option<OpenClBackend>,
    cpu_projections: bool,
}

impl ComputeBackend {
    pub fn new(n_threads: usize, kind: BackendKind) -> Self {
        let cuda = if matches!(kind, BackendKind::Auto | BackendKind::Cuda) {
            CudaBackend::try_init()
        } else {
            None
        };
        let hip = if cuda.is_none() && matches!(kind, BackendKind::Auto | BackendKind::Hip) {
            HipBackend::try_init()
        } else {
            None
        };
        let opencl = if cuda.is_none()
            && hip.is_none()
            && matches!(
                kind,
                BackendKind::Auto | BackendKind::Cuda | BackendKind::Hip | BackendKind::OpenCl
            ) {
            OpenClBackend::try_init()
        } else {
            None
        };
        Self {
            cpu: CpuBackend::new(n_threads),
            cuda,
            hip,
            opencl,
            cpu_projections: false,
        }
    }

    pub fn prepare_activation_scratch(&mut self, max_cols: usize) {
        self.cpu.prepare_activation_scratch(max_cols);
    }

    pub(crate) fn cuda(&self) -> Option<&CudaBackend> {
        self.cuda.as_ref()
    }

    pub(crate) fn cuda_mut(&mut self) -> Option<&mut CudaBackend> {
        self.cuda.as_mut()
    }

    pub(crate) fn opencl_mut(&mut self) -> Option<&mut OpenClBackend> {
        self.opencl.as_mut()
    }

    pub(crate) fn use_cpu_projections(&mut self) {
        self.cpu_projections = true;
    }

    pub(crate) fn set_vram_limit(&mut self, limit: usize) {
        if let Some(cuda) = &mut self.cuda {
            cuda.set_vram_limit(limit);
        }
        if let Some(hip) = &mut self.hip {
            hip.set_vram_limit(limit);
        }
        if let Some(ocl) = &mut self.opencl {
            ocl.set_vram_limit(limit);
        }
    }

    pub(crate) fn vram_used(&self) -> usize {
        self.cuda.as_ref().map_or(0, CudaBackend::vram_used)
            + self.hip.as_ref().map_or(0, HipBackend::vram_used)
            + self.opencl.as_ref().map_or(0, OpenClBackend::vram_used)
    }

    pub(crate) fn available_vram(&self) -> usize {
        self.cuda.as_ref().map_or(0, CudaBackend::available_vram)
            + self.hip.as_ref().map_or(0, HipBackend::available_vram)
            + self
                .opencl
                .as_ref()
                .map_or(0, OpenClBackend::available_vram)
    }

    pub(crate) fn cpu_only(&self) -> bool {
        self.cpu_projections || (self.cuda.is_none() && self.hip.is_none() && self.opencl.is_none())
    }

    pub(crate) fn evict_weight(&mut self, w: &TensorView) {
        if let Some(cuda) = &mut self.cuda {
            cuda.evict_weight(w);
        }
        if let Some(hip) = &mut self.hip {
            hip.evict_weight(w);
        }
        if let Some(opencl) = &mut self.opencl {
            opencl.evict_weight(w);
        }
    }

    pub fn summary(&self) -> String {
        if let Some(c) = &self.cuda {
            return format!(
                "CUDA PTX ({}, {} MiB VRAM) + CPU ({} threads)",
                c.device_name(),
                c.total_mem_bytes() / (1024 * 1024),
                self.cpu.pool.num_threads()
            );
        }
        if let Some(h) = &self.hip {
            return format!(
                "HIP ({}, {}, Wave{}, {} MiB VRAM) + CPU ({} threads)",
                h.device_name(),
                h.arch_name(),
                h.wave_size(),
                h.total_mem_bytes() / (1024 * 1024),
                self.cpu.pool.num_threads()
            );
        }
        if let Some(o) = &self.opencl {
            return format!(
                "OpenCL ({}, {} MiB VRAM) + CPU ({} threads)",
                o.device_name(),
                o.total_mem_bytes() / (1024 * 1024),
                self.cpu.pool.num_threads()
            );
        }
        format!("CPU SIMD ({} threads)", self.cpu.pool.num_threads())
    }

    pub fn matmul_vec(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<()> {
        if self.cpu_projections {
            return self.cpu.matmul_vec(out, w, x, bias);
        }
        if let Some(cuda) = &mut self.cuda {
            if cuda.try_matmul_vec(out, w, x, bias) {
                return Ok(());
            }
        }
        if let Some(hip) = &mut self.hip {
            if hip.try_matmul_vec(out, w, x, bias) {
                return Ok(());
            }
        }
        if let Some(opencl) = &mut self.opencl {
            if opencl.try_matmul_vec(out, w, x, bias) {
                return Ok(());
            }
        }
        self.cpu.matmul_vec(out, w, x, bias)
    }

    pub fn matmul_vec_multi(&mut self, x: &[f32], specs: &mut [MatmulOut<'_>]) -> Result<()> {
        if self.cpu_only() {
            return self.cpu.matmul_vec_multi(x, specs);
        }
        for spec in specs.iter_mut() {
            self.matmul_vec(&mut *spec.out, spec.w, x, spec.bias)?;
        }
        Ok(())
    }

    pub(crate) fn matmul_batch_multi(
        &mut self,
        xmat: &[f32],
        batch: usize,
        specs: &mut [MatmulOut<'_>],
    ) -> Result<()> {
        if self.hip.is_some() && !self.cpu_projections {
            for spec in specs {
                self.matmul_batch(spec.out, spec.w, xmat, batch, spec.bias)?;
            }
            return Ok(());
        }
        self.cpu.matmul_batch_multi(xmat, batch, specs)
    }

    pub fn matmul_batch(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        xmat: &[f32],
        batch: usize,
        bias: Option<&[f32]>,
    ) -> Result<()> {
        if !self.cpu_projections {
            if let Some(hip) = &mut self.hip {
                if hip.try_matmul_batch(out, w, xmat, batch, bias) {
                    return Ok(());
                }
            }
        }
        self.cpu.matmul_batch(out, w, xmat, batch, bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{
        dequantize_row, f32_to_f16_scalar, quantize_act_q8_0, quantize_act_q8_k,
        vec_dot_f32_scalar, vec_dot_q4_k_q8_k, vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k,
        vec_dot_q8_0_q8_0,
    };
    use crate::types::TensorMeta;
    use std::sync::Arc;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 32) as u32
        }
        fn f32(&mut self) -> f32 {
            (self.next() as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
        fn byte(&mut self) -> u8 {
            (self.next() & 0xff) as u8
        }
    }
    fn put_f16(dst: &mut [u8], off: usize, v: f32) {
        dst[off..off + 2].copy_from_slice(&f32_to_f16_scalar(v).to_le_bytes());
    }
    fn tensor(dtype: DType, rows: usize, cols: usize, seed: u64) -> TensorView {
        let mut rng = Lcg(seed);
        let rb = dtype.row_bytes(cols);
        let mut data: Vec<u8> = (0..rows * rb).map(|_| rng.byte()).collect();
        for r in 0..rows {
            for b in 0..cols / dtype.block_size() {
                let base = r * rb + b * dtype.type_bytes();
                match dtype {
                    DType::Q8_0 => put_f16(&mut data, base, 0.02),
                    DType::Q4_1 | DType::Q5_1 => {
                        put_f16(&mut data, base, 0.03125);
                        put_f16(&mut data, base + 2, -0.0625);
                    }
                    DType::Q5_0 => put_f16(&mut data, base, -0.03125),
                    DType::Q2_K => {
                        put_f16(&mut data, base + 80, 0.03125);
                        put_f16(&mut data, base + 82, 0.015625);
                    }
                    DType::Q3_K => put_f16(&mut data, base + 108, -0.03125),
                    DType::Q4_K | DType::Q5_K => {
                        put_f16(&mut data, base, 0.02);
                        put_f16(&mut data, base + 2, 0.01);
                    }
                    DType::Q6_K => put_f16(&mut data, base + 208, 0.02),
                    _ => unreachable!(),
                }
            }
        }
        let len = data.len();
        TensorView::new(
            TensorMeta {
                name: format!("mixed-{seed}"),
                dims: vec![cols as u64, rows as u64],
                dtype,
                offset: 0,
            },
            Arc::new(data),
            0,
            len,
        )
    }

    #[test]
    fn extra_quants_matmul_matches_dequantized_rows() {
        let (rows, cols, batch) = (3, 512, 9);
        let bias = [0.25, -0.5, 0.0];
        let mut rng = Lcg(1348);
        // Every 32-lane block shares an exact activation step with its 256-lane block.
        let activations: Vec<_> = (0..batch * cols)
            .map(|i| match i / cols {
                0 => 0.0,
                t => {
                    let code = if i % 32 == 0 {
                        127
                    } else {
                        (rng.next() % 251) as i32 - 125
                    };
                    code as f32 * (1 << (t % 4)) as f32 / 64.0
                }
            })
            .collect();
        let tensors = [
            DType::Q2_K,
            DType::Q3_K,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
        ]
        .map(|dtype| tensor(dtype, rows, cols, 10 + dtype as u64));
        let mut cpu = CpuBackend::new(2);
        for w in &tensors {
            let mut batched = vec![f32::NAN; batch * rows];
            cpu.matmul_batch(&mut batched, w, &activations, batch, Some(&bias))
                .unwrap();

            let rows_f32: Vec<_> = w
                .data()
                .chunks_exact(w.row_bytes())
                .map(|row| {
                    let mut values = vec![0.0; cols];
                    dequantize_row(w.dtype(), row, &mut values).unwrap();
                    values
                })
                .collect();
            for (t, x) in activations.chunks_exact(cols).enumerate() {
                let mut single = [f32::NAN; 3];
                cpu.matmul_vec(&mut single, w, x, Some(&bias)).unwrap();
                for (r, weights) in rows_f32.iter().enumerate() {
                    let expected = vec_dot_f32_scalar(weights, x) + bias[r];
                    for got in [single[r], batched[t * rows + r]] {
                        assert!(
                            (got - expected).abs() <= 1e-4 + 1e-6 * expected.abs(),
                            "{:?} token {t} row {r}: {got} vs {expected}",
                            w.dtype(),
                        );
                    }
                }
            }
        }

        let x = &activations[cols..2 * cols];
        let mut fused = [[f32::NAN; 3]; 5];
        let mut specs: Vec<_> = tensors
            .iter()
            .zip(&mut fused)
            .map(|(w, out)| MatmulOut {
                w,
                out,
                bias: Some(&bias),
            })
            .collect();
        cpu.matmul_vec_multi(x, &mut specs).unwrap();
        for (w, fused) in tensors.iter().zip(fused) {
            let mut single = [f32::NAN; 3];
            cpu.matmul_vec(&mut single, w, x, Some(&bias)).unwrap();
            assert_eq!(fused, single, "{:?}", w.dtype());
        }
    }

    #[test]
    fn mixed_dtype_prefill_panel_matches_legacy_and_row_kernels() {
        let batch = 32;
        let rows = 24;
        let cols = 512;
        let dtypes = [DType::Q4_K, DType::Q6_K, DType::Q5_K, DType::Q8_0];
        let tensors: Vec<_> = dtypes
            .iter()
            .enumerate()
            .map(|(i, &d)| tensor(d, rows, cols, 100 + i as u64))
            .collect();
        let mut rng = Lcg(777);
        let x: Vec<f32> = (0..batch * cols).map(|_| rng.f32()).collect();
        let mut fast: Vec<Vec<f32>> = dtypes
            .iter()
            .map(|_| vec![f32::NAN; batch * rows])
            .collect();
        let mut reference: Vec<Vec<f32>> = dtypes.iter().map(|_| vec![0.0; batch * rows]).collect();
        let mut cpu = CpuBackend::new(2);
        {
            let mut specs: Vec<MatmulOut<'_>> = tensors
                .iter()
                .zip(fast.iter_mut())
                .map(|(w, out)| MatmulOut { w, out, bias: None })
                .collect();
            cpu.matmul_batch_multi(&x, batch, &mut specs).unwrap();
        }
        for (i, w) in tensors.iter().enumerate() {
            cpu.matmul_batch_legacy(&mut reference[i], w, &x, batch, None)
                .unwrap();
        }
        for (i, &dtype) in dtypes.iter().enumerate() {
            let mut wf = vec![0.0; cols];
            for r in 0..rows {
                let row =
                    &tensors[i].data()[r * dtype.row_bytes(cols)..(r + 1) * dtype.row_bytes(cols)];
                dequantize_row(dtype, row, &mut wf).unwrap();
                for t in 0..2 {
                    let expected = vec_dot_f32_scalar(&wf, &x[t * cols..(t + 1) * cols]);
                    let got = fast[i][t * rows + r];
                    assert!(
                        (got - expected).abs() < 0.001 + 0.00001 * expected.abs(),
                        "mixed {} t{t} r{r}: {got} vs {expected}",
                        dtype.name()
                    );
                }
            }

            let mut single = vec![f32::NAN; batch * rows];
            let mut legacy = vec![0.0; batch * rows];
            {
                let mut specs = [MatmulOut {
                    w: &tensors[i],
                    out: &mut single,
                    bias: None,
                }];
                cpu.matmul_batch_multi(&x, batch, &mut specs).unwrap();
            }
            cpu.matmul_batch_legacy(&mut legacy, &tensors[i], &x, batch, None)
                .unwrap();
            for t in 0..2 {
                for r in 0..rows {
                    let got = single[t * rows + r];
                    let expected = legacy[t * rows + r];
                    assert!(
                        (got - expected).abs() < 0.001 + 0.00001 * expected.abs(),
                        "uniform {} t{t} r{r}: {got} vs {expected}",
                        dtype.name()
                    );
                }
            }
        }

        // Spot-check the quantized row-kernel contracts used by the panel path.
        let x32 = quantize_act_q8_0(&x[..cols]);
        let xk = quantize_act_q8_k(&x[..cols]);
        let row8 = &tensors[3].data()[..DType::Q8_0.row_bytes(cols)];
        assert!((vec_dot_q8_0_q8_0(row8, &x32, cols / 32) - reference[3][0]).abs() < 2e-3);
        for (i, dtype) in [(0usize, DType::Q4_K), (2, DType::Q5_K), (1, DType::Q6_K)] {
            let row = &tensors[i].data()[..dtype.row_bytes(cols)];
            let got = match dtype {
                DType::Q4_K => vec_dot_q4_k_q8_k(row, &xk, cols / 256),
                DType::Q5_K => vec_dot_q5_k_q8_k(row, &xk, cols / 256),
                _ => vec_dot_q6_k_q8_k(row, &xk, cols / 256),
            };
            assert!(
                (got - reference[i][0]).abs() < 2e-3,
                "{} row kernel",
                dtype.name()
            );
        }
    }

    impl CpuBackend {
        #[cfg(test)]
        fn disable_repack_for_test(&mut self) {
            self.repacked.enabled = false;
        }
    }

    #[test]
    fn repacked_cache_distinguishes_views_and_keeps_hits_when_full() {
        let mut cpu = CpuBackend::new(2);
        cpu.repacked.enabled = true;
        cpu.repacked.remaining = 1 << 20;
        let w = tensor(DType::Q4_K, 4, 512, 717);
        let a = cpu.repacked_ensure(&w).unwrap();
        let mut reshaped = w.clone();
        reshaped.meta.dims = vec![256, 8];
        assert!(cpu.repacked.lookup(&reshaped).is_none());
        let b = cpu.repacked_ensure(&reshaped).unwrap();
        assert_eq!((a.rows, a.nb()), (4, 2));
        assert_eq!((b.rows, b.nb()), (8, 1));
        cpu.repacked.full = true;
        assert!(Arc::ptr_eq(&a, &cpu.repacked_ensure(&w).unwrap()));
        let uncached = tensor(DType::Q6_K, 4, 512, 718);
        assert!(cpu.repacked_ensure(&uncached).is_none());
        let x = vec![0.5; 512];
        let mut out = [0.0; 4];
        cpu.matmul_vec(&mut out, &uncached, &x, None).unwrap();
        let xq = quantize_act_q8_k(&x);
        for (row, &value) in uncached.data().chunks_exact(uncached.row_bytes()).zip(&out) {
            assert_eq!(value, vec_dot_q6_k_q8_k(row, &xq, 2));
        }
    }

    #[test]
    fn repacked_matmul_paths_match_raw_backends_bit_exactly() {
        let (rows, cols) = (29, 512);
        let bias: Vec<f32> = (0..rows).map(|r| 0.25 - r as f32 * 0.1).collect();
        let mut rng = Lcg(4242);
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let tensors = [
            tensor(DType::Q4_K, rows, cols, 9001),
            tensor(DType::Q6_K, rows, cols, 9002),
        ];

        let mut fast = CpuBackend::new(2);
        let mut raw = CpuBackend::new(2);
        raw.disable_repack_for_test();

        // Decode GEMV through the full dispatch, including the lazy cache.
        for w in &tensors {
            let mut a = vec![f32::NAN; rows];
            let mut b = vec![f32::NAN; rows];
            fast.matmul_vec(&mut a, w, &x, Some(&bias)).unwrap();
            raw.matmul_vec(&mut b, w, &x, Some(&bias)).unwrap();
            assert_eq!(a, b, "{:?} decode", w.dtype());
        }

        // Fused multi-spec GEMV exercises arbitrary row ranges.
        {
            let mut a = [vec![f32::NAN; rows], vec![f32::NAN; rows]];
            let mut b = [vec![f32::NAN; rows], vec![f32::NAN; rows]];
            let mut fast_specs: Vec<_> = tensors
                .iter()
                .zip(&mut a)
                .map(|(w, out)| MatmulOut {
                    w,
                    out,
                    bias: Some(&bias),
                })
                .collect();
            let mut raw_specs: Vec<_> = tensors
                .iter()
                .zip(&mut b)
                .map(|(w, out)| MatmulOut {
                    w,
                    out,
                    bias: Some(&bias),
                })
                .collect();
            fast.matmul_vec_multi(&x, &mut fast_specs).unwrap();
            raw.matmul_vec_multi(&x, &mut raw_specs).unwrap();
            assert_eq!(a, b);
        }

        // Prefill: int8 panel (batch 32), float panel (batch 16), and the
        // legacy 8-token-group path (batch 3).
        for batch in [64usize, 33, 32, 16, 3] {
            let xmat: Vec<f32> = (0..batch * cols).map(|_| rng.f32()).collect();
            for w in &tensors {
                let mut a = vec![f32::NAN; batch * rows];
                let mut b = vec![f32::NAN; batch * rows];
                fast.matmul_batch(&mut a, w, &xmat, batch, Some(&bias))
                    .unwrap();
                raw.matmul_batch(&mut b, w, &xmat, batch, Some(&bias))
                    .unwrap();
                assert_eq!(a, b, "{:?} prefill batch {batch}", w.dtype());
            }
        }

        // Unsupported CPUs and memory-constrained hosts stay on the raw path.
        if fast.repacked.enabled && !fast.repacked.full {
            assert!(fast.repacked.lookup(&tensors[0]).is_some());
        }
        assert!(raw.repacked.lookup(&tensors[0]).is_none());
    }
}
