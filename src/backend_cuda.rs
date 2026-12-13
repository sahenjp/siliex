// Kernel launches use explicit buffer addresses, dimensions, and strides.
#![allow(clippy::too_many_arguments)]

use crate::dynlib::DynLib;
use crate::types::{DType, TensorView};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};
use std::sync::Arc;

type CuResult = i32;
type CuDevice = i32;
// The shipped PTX uses 64-bit address parameters on every host.
type CuDevicePtr = u64;
type CuDriverPtr = usize;
type CuContext = *mut c_void;
type CuStream = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_INVALID_VALUE: i32 = 1;
const CUDA_VRAM_HEADROOM: usize = 384 * 1024 * 1024;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

type CuInit = unsafe extern "system" fn(u32) -> CuResult;
type CuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> CuResult;
type CuDeviceGet = unsafe extern "system" fn(*mut CuDevice, i32) -> CuResult;
type CuDeviceGetName = unsafe extern "system" fn(*mut c_char, i32, CuDevice) -> CuResult;
type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult;
type CuDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, CuDevice) -> CuResult;
type CuCtxCreate = unsafe extern "system" fn(*mut CuContext, u32, CuDevice) -> CuResult;
type CuCtxDestroy = unsafe extern "system" fn(CuContext) -> CuResult;
type CuCtxSetCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
type CuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
type CuModuleLoadData = unsafe extern "system" fn(*mut CuModule, *const c_void) -> CuResult;
type CuModuleUnload = unsafe extern "system" fn(CuModule) -> CuResult;
type CuModuleGetFunction = unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type CuMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult;
type CuMemAlloc = unsafe extern "system" fn(*mut CuDriverPtr, usize) -> CuResult;
type CuMemFree = unsafe extern "system" fn(CuDriverPtr) -> CuResult;
type CuMemcpyHtoD = unsafe extern "system" fn(CuDriverPtr, *const c_void, usize) -> CuResult;
type CuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CuDriverPtr, usize) -> CuResult;
type CuLaunchKernel = unsafe extern "system" fn(
    CuFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type CuStreamCreate = unsafe extern "system" fn(*mut CuStream, u32) -> CuResult;
type CuStreamDestroy = unsafe extern "system" fn(CuStream) -> CuResult;

struct CudaFns {
    init: CuInit,
    device_count: CuDeviceGetCount,
    device_get: CuDeviceGet,
    device_name: CuDeviceGetName,
    total_mem: CuDeviceTotalMem,
    device_attribute: CuDeviceGetAttribute,
    ctx_create: CuCtxCreate,
    ctx_destroy: CuCtxDestroy,
    ctx_set: CuCtxSetCurrent,
    ctx_sync: CuCtxSynchronize,
    mod_load: CuModuleLoadData,
    mod_unload: CuModuleUnload,
    mod_fn: CuModuleGetFunction,
    mem_info: CuMemGetInfo,
    alloc: CuMemAlloc,
    free: CuMemFree,
    htod: CuMemcpyHtoD,
    dtoh: CuMemcpyDtoH,
    launch: CuLaunchKernel,
    stream_create: CuStreamCreate,
    stream_sync: unsafe extern "system" fn(CuStream) -> CuResult,
    stream_destroy: CuStreamDestroy,
}

impl CudaFns {
    #[inline]
    unsafe fn alloc(&self, ptr: &mut CuDevicePtr, bytes: usize) -> CuResult {
        let mut driver_ptr = 0;
        let status = (self.alloc)(&mut driver_ptr, bytes);
        if status == CUDA_SUCCESS {
            *ptr = driver_ptr as CuDevicePtr;
        }
        status
    }

    #[inline]
    unsafe fn free(&self, ptr: CuDevicePtr) -> CuResult {
        let Ok(ptr) = CuDriverPtr::try_from(ptr) else {
            return CUDA_ERROR_INVALID_VALUE;
        };
        (self.free)(ptr)
    }

    #[inline]
    unsafe fn htod(&self, dst: CuDevicePtr, src: *const c_void, bytes: usize) -> CuResult {
        let Ok(dst) = CuDriverPtr::try_from(dst) else {
            return CUDA_ERROR_INVALID_VALUE;
        };
        (self.htod)(dst, src, bytes)
    }

    #[inline]
    unsafe fn dtoh(&self, dst: *mut c_void, src: CuDevicePtr, bytes: usize) -> CuResult {
        let Ok(src) = CuDriverPtr::try_from(src) else {
            return CUDA_ERROR_INVALID_VALUE;
        };
        (self.dtoh)(dst, src, bytes)
    }
}

type CuGraph = *mut c_void;
type CuGraphExec = *mut c_void;

#[derive(Clone, Copy)]
enum GraphCapture {
    WithMode(unsafe extern "system" fn(CuStream, u32) -> CuResult),
    Legacy(unsafe extern "system" fn(CuStream) -> CuResult),
}

#[derive(Clone, Copy)]
enum GraphInstantiate {
    Flags(unsafe extern "system" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult),
    Legacy(
        unsafe extern "system" fn(
            *mut CuGraphExec,
            CuGraph,
            *mut *mut c_void,
            *mut c_char,
            usize,
        ) -> CuResult,
    ),
}

#[derive(Clone, Copy)]
struct GraphFns {
    begin: GraphCapture,
    end: unsafe extern "system" fn(CuStream, *mut CuGraph) -> CuResult,
    instantiate: GraphInstantiate,
    launch: unsafe extern "system" fn(CuGraphExec, CuStream) -> CuResult,
    destroy: unsafe extern "system" fn(CuGraph) -> CuResult,
    exec_destroy: unsafe extern "system" fn(CuGraphExec) -> CuResult,
    host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> CuResult,
    host_free: unsafe extern "system" fn(*mut c_void) -> CuResult,
    copy_step: unsafe extern "system" fn(CuDriverPtr, *const c_void, usize, CuStream) -> CuResult,
}

impl GraphFns {
    fn load(lib: &DynLib) -> Option<Self> {
        if std::env::var_os("VORTEX_CUDA_NO_GRAPH").is_some()
            || std::env::var_os("VORTEX_CUDA_DEBUG").is_some()
        {
            return None;
        }
        // The signatures below match the corresponding CUDA driver exports.
        unsafe {
            Some(Self {
                begin: if let Some(f) = lib.sym(b"cuStreamBeginCapture_v2\0") {
                    GraphCapture::WithMode(f)
                } else {
                    GraphCapture::Legacy(lib.sym(b"cuStreamBeginCapture\0")?)
                },
                end: lib.sym(b"cuStreamEndCapture\0")?,
                instantiate: if let Some(f) = lib.sym(b"cuGraphInstantiateWithFlags\0") {
                    GraphInstantiate::Flags(f)
                } else {
                    GraphInstantiate::Legacy(lib.sym(b"cuGraphInstantiate\0")?)
                },
                launch: lib.sym(b"cuGraphLaunch\0")?,
                destroy: lib.sym(b"cuGraphDestroy\0")?,
                exec_destroy: lib.sym(b"cuGraphExecDestroy\0")?,
                host_alloc: lib.sym(b"cuMemHostAlloc\0")?,
                host_free: lib.sym(b"cuMemFreeHost\0")?,
                copy_step: lib.sym(b"cuMemcpyHtoDAsync_v2\0")?,
            })
        }
    }

    unsafe fn begin(&self, stream: CuStream) -> bool {
        match self.begin {
            GraphCapture::WithMode(f) => f(stream, 1) == CUDA_SUCCESS, // Thread-local capture
            GraphCapture::Legacy(f) => f(stream) == CUDA_SUCCESS,
        }
    }

    unsafe fn capture(&self, stream: CuStream, enqueue: impl FnOnce() -> bool) -> CuGraphExec {
        let mut exec = std::ptr::null_mut();
        if self.begin(stream) {
            let enqueued = enqueue();
            let mut captured = std::ptr::null_mut();
            let ended = (self.end)(stream, &mut captured) == CUDA_SUCCESS;
            if enqueued && ended && !self.instantiate(&mut exec, captured) && !exec.is_null() {
                (self.exec_destroy)(exec);
                exec = std::ptr::null_mut();
            }
            if !captured.is_null() {
                (self.destroy)(captured);
            }
        }
        exec
    }

    unsafe fn instantiate(&self, exec: &mut CuGraphExec, graph: CuGraph) -> bool {
        use std::ptr::null_mut;
        match self.instantiate {
            GraphInstantiate::Flags(f) => f(exec, graph, 0) == CUDA_SUCCESS,
            GraphInstantiate::Legacy(f) => {
                f(exec, graph, null_mut(), null_mut(), 0) == CUDA_SUCCESS
            }
        }
    }
}

struct DecodeGraph {
    fns: GraphFns,
    exec: CuGraphExec,
    host_step: *mut [u32; 2],
    device_step: CuDevicePtr,
}

impl DecodeGraph {
    const STEP_BYTES: usize = std::mem::size_of::<[u32; 2]>();

    unsafe fn new(fns: GraphFns, driver: &CudaFns) -> Option<Self> {
        let mut device_step = 0;
        if driver.alloc(&mut device_step, Self::STEP_BYTES) != CUDA_SUCCESS {
            return None;
        }
        let mut host_step = std::ptr::null_mut();
        if (fns.host_alloc)(&mut host_step, Self::STEP_BYTES, 0) != CUDA_SUCCESS {
            driver.free(device_step);
            return None;
        }
        Some(Self {
            fns,
            exec: std::ptr::null_mut(),
            host_step: host_step.cast(),
            device_step,
        })
    }

    unsafe fn destroy(self, driver: &CudaFns, stream: CuStream) {
        (driver.stream_sync)(stream);
        if !self.exec.is_null() {
            (self.fns.exec_destroy)(self.exec);
        }
        (self.fns.host_free)(self.host_step.cast());
        driver.free(self.device_step);
    }
}

struct BatchDecodeGraphs {
    fns: GraphFns,
    read_ids: unsafe extern "system" fn(*mut c_void, CuDriverPtr, usize, CuStream) -> CuResult,
    exec: [[Option<CuGraphExec>; 16]; 2],
    host_steps: *mut u8,
}

impl BatchDecodeGraphs {
    const STEP_BYTES: usize = 16 * 24;

    unsafe fn new(fns: GraphFns, lib: &DynLib) -> Option<Self> {
        let read_ids = lib.sym(b"cuMemcpyDtoHAsync_v2\0")?;
        let mut host_steps = std::ptr::null_mut();
        if (fns.host_alloc)(&mut host_steps, Self::STEP_BYTES, 0) != CUDA_SUCCESS {
            return None;
        }
        Some(Self {
            fns, read_ids, exec: [[None; 16]; 2], host_steps: host_steps.cast(),
        })
    }

    unsafe fn destroy(self, driver: &CudaFns, stream: CuStream) {
        (driver.stream_sync)(stream);
        for exec in self.exec.into_iter().flatten().flatten() {
            if !exec.is_null() {
                (self.fns.exec_destroy)(exec);
            }
        }
        (self.fns.host_free)(self.host_steps.cast());
    }
}

struct TensorCoreKernels {
    module: CuModule,
    gemm: CuFunction,
    sum_split_k: CuFunction,
    pack: CuFunction,
    cast_input: CuFunction,
    silu_mul: CuFunction,
    flash_prefill: CuFunction,
}

// Keep the baseline operations loadable on SM70. The Tensor Core entry lives
// in cuda_ops.ptx and is linked into the SM80 PTX module.
const CUDA_OPS: &str = include_str!("cuda_ops.ptx");
const SM80_OPS_MARKER: &str = "// BEGIN SM80 OPERATIONS\n";

impl TensorCoreKernels {
    unsafe fn load(fns: &CudaFns) -> Option<Self> {
        let (_, ampere_ops) = CUDA_OPS.split_once(SM80_OPS_MARKER)?;
        let ptx = CString::new([include_str!("cuda_mma.ptx"), ampere_ops].concat()).ok()?;
        let mut module = std::ptr::null_mut();
        let rc = (fns.mod_load)(&mut module, ptx.as_ptr().cast());
        if rc != CUDA_SUCCESS {
            if std::env::var_os("VORTEX_CUDA_DEBUG").is_some() {
                eprintln!("CUDA Tensor Core PTX module load failed: {rc}");
            }
            return None;
        }
        let mut gemm = std::ptr::null_mut();
        let mut sum_split_k = std::ptr::null_mut();
        let mut pack = std::ptr::null_mut();
        let mut cast_input = std::ptr::null_mut();
        let mut silu_mul = std::ptr::null_mut();
        let mut flash_prefill = std::ptr::null_mut();
        if (fns.mod_fn)(&mut gemm, module, c"gemm_k_f16".as_ptr()) != CUDA_SUCCESS
            || (fns.mod_fn)(&mut sum_split_k, module, c"sum_split_k".as_ptr()) != CUDA_SUCCESS
            || (fns.mod_fn)(&mut pack, module, c"pack_gemm_k".as_ptr()) != CUDA_SUCCESS
            || (fns.mod_fn)(&mut cast_input, module, c"cast_gemm_input_f16".as_ptr())
                != CUDA_SUCCESS
            || (fns.mod_fn)(&mut silu_mul, module, c"silu_mul_f16".as_ptr()) != CUDA_SUCCESS
            || (fns.mod_fn)(&mut flash_prefill, module, c"flash_prefill_tiled_f16".as_ptr())
                != CUDA_SUCCESS
        {
            (fns.mod_unload)(module);
            return None;
        }
        Some(Self {
            module,
            gemm,
            sum_split_k,
            pack,
            cast_input,
            silu_mul,
            flash_prefill,
        })
    }
}

pub struct CudaBackend {
    _lib: Arc<DynLib>,
    fns: CudaFns,
    ctx: CuContext,
    stream: CuStream,
    decode_graph: Option<DecodeGraph>,
    batch_decode_graphs: RefCell<Option<BatchDecodeGraphs>>,
    debug: bool,
    gemv_mod: CuModule,
    ops_mod: CuModule,
    tensor_cores: Option<TensorCoreKernels>,
    fn_f32: CuFunction,
    fn_f16: CuFunction,
    fn_bf16: CuFunction,
    fn_q8: CuFunction,
    fn_q4: CuFunction,
    fn_q4_1: CuFunction,
    fn_q5_0: CuFunction,
    fn_q5_1: CuFunction,
    fn_q2_k: CuFunction,
    fn_q3_k: CuFunction,
    fn_iq4_nl: CuFunction,
    fn_iq4_xs: CuFunction,
    fn_mxfp4: CuFunction,
    fn_tq1_0: CuFunction,
    fn_tq2_0: CuFunction,
    fn_q4k: CuFunction,
    fn_q4k_unaligned: CuFunction,
    fn_q5k: CuFunction,
    fn_q6k: CuFunction,
    fn_qkv_k: CuFunction,
    fn_gemm_q4k: CuFunction,
    fn_gemm_q5k: CuFunction,
    fn_gemm_q6k: CuFunction,
    fn_quant_q8: CuFunction,
    fn_quant_q8_batch: CuFunction,
    fn_add_residual: CuFunction,
    fn_add_bias: CuFunction,
    fn_rmsnorm: CuFunction,
    fn_rmsnorm_q8: CuFunction,
    fn_rmsnorm_f16: CuFunction,
    fn_copy_heads: CuFunction,
    fn_attention_gate: CuFunction,
    fn_delta_conv: CuFunction,
    fn_delta_l2: CuFunction,
    fn_delta_update: CuFunction,
    fn_delta_gate: CuFunction,
    fn_rope: CuFunction,
    fn_rope_batch: CuFunction,
    fn_silu_mul: CuFunction,
    fn_silu_mul_q8: CuFunction,
    fn_rope_kv_write: CuFunction,
    fn_silu_mul_batch: CuFunction,
    fn_gelu: CuFunction,
    fn_kv_write: CuFunction,
    fn_kv_evict: CuFunction,
    fn_kv_write_batch_f16: CuFunction,
    fn_flash_decode: CuFunction,
    fn_flash_decode_f16: CuFunction,
    fn_flash_decode_batch_f16: CuFunction,
    fn_argmax: CuFunction,
    fn_embed_f32: CuFunction,
    fn_embed_f16: CuFunction,
    fn_embed_q8: CuFunction,
    fn_embed_q4: CuFunction,
    fn_embed_q4k: CuFunction,
    fn_embed_q5k: CuFunction,
    fn_embed_q6k: CuFunction,
    fn_embed_q41: CuFunction,
    fn_embed_q50: CuFunction,
    fn_embed_q51: CuFunction,
    fn_embed_q2k: CuFunction,
    fn_embed_q3k: CuFunction,
    fn_embed_iq4nl: CuFunction,
    fn_embed_iq4xs: CuFunction,
    fn_embed_mxfp4: CuFunction,
    fn_embed_tq10: CuFunction,
    fn_embed_tq20: CuFunction,
    device_name: String,
    multiprocessors: usize,
    total_mem: usize,
    vram_budget: usize,
    used_vram: usize,
    resident_allocs: Vec<(CuDevicePtr, usize)>,
    weights: HashMap<usize, CuDevicePtr>,
    d_x: CuDevicePtr,
    d_out: CuDevicePtr,
    d_x_cap: usize,
    d_out_cap: usize,
}

// CUDA owns these opaque handles. A worker binds the context to its own
// thread before using the backend, and mutable access remains exclusive.
unsafe impl Send for CudaBackend {}

pub(crate) struct WorkerContext {
    _lib: Arc<DynLib>,
    set_current: CuCtxSetCurrent,
    _thread_bound: std::marker::PhantomData<*mut ()>,
}

impl Drop for WorkerContext {
    fn drop(&mut self) {
        // Each connection runs on a fresh OS thread.
        unsafe { (self.set_current)(std::ptr::null_mut()) };
    }
}

impl CudaBackend {
    pub(crate) fn bind_worker_context(&self) -> Option<WorkerContext> {
        let status = unsafe { (self.fns.ctx_set)(self.ctx) };
        if status != CUDA_SUCCESS {
            return None;
        }
        Some(WorkerContext {
            _lib: Arc::clone(&self._lib),
            set_current: self.fns.ctx_set,
            _thread_bound: std::marker::PhantomData,
        })
    }

    pub fn try_init() -> Option<Self> {
        let (baseline_ops, _) = CUDA_OPS.split_once(SM80_OPS_MARKER)?;
        #[cfg(windows)]
        let names = &[c"nvcuda.dll"];
        #[cfg(not(windows))]
        let names = &[c"libcuda.so.1", c"libcuda.so"];
        let lib = DynLib::open(names)?;
        macro_rules! sym {
            ($t:ty, $n:literal) => {
                unsafe { lib.sym::<$t>(concat!($n, "\0").as_bytes()) }?
            };
            ($t:ty, $n:literal, $alt:literal) => {
                unsafe {
                    lib.sym::<$t>(concat!($n, "\0").as_bytes())
                        .or_else(|| lib.sym::<$t>(concat!($alt, "\0").as_bytes()))
                }?
            };
        }
        macro_rules! sized_sym {
            ($t:ty, $n:literal, $legacy:literal) => {{
                #[cfg(target_pointer_width = "64")]
                let symbol = sym!($t, $n);
                #[cfg(target_pointer_width = "32")]
                let symbol = sym!($t, $n, $legacy);
                symbol
            }};
        }
        let fns = CudaFns {
            init: sym!(CuInit, "cuInit"),
            device_count: sym!(CuDeviceGetCount, "cuDeviceGetCount"),
            device_get: sym!(CuDeviceGet, "cuDeviceGet"),
            device_name: sym!(CuDeviceGetName, "cuDeviceGetName"),
            total_mem: sized_sym!(CuDeviceTotalMem, "cuDeviceTotalMem_v2", "cuDeviceTotalMem"),
            device_attribute: sym!(CuDeviceGetAttribute, "cuDeviceGetAttribute"),
            ctx_create: sym!(CuCtxCreate, "cuCtxCreate_v2", "cuCtxCreate"),
            ctx_destroy: sym!(CuCtxDestroy, "cuCtxDestroy_v2", "cuCtxDestroy"),
            ctx_set: sym!(CuCtxSetCurrent, "cuCtxSetCurrent"),
            ctx_sync: sym!(CuCtxSynchronize, "cuCtxSynchronize"),
            mod_load: sym!(CuModuleLoadData, "cuModuleLoadData"),
            mod_unload: sym!(CuModuleUnload, "cuModuleUnload"),
            mod_fn: sym!(CuModuleGetFunction, "cuModuleGetFunction"),
            mem_info: sized_sym!(CuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo"),
            alloc: sized_sym!(CuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc"),
            free: sized_sym!(CuMemFree, "cuMemFree_v2", "cuMemFree"),
            htod: sized_sym!(CuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD"),
            dtoh: sized_sym!(CuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH"),
            launch: sym!(CuLaunchKernel, "cuLaunchKernel"),
            stream_create: sym!(CuStreamCreate, "cuStreamCreate"),
            stream_sync: sym!(unsafe extern "system" fn(CuStream) -> CuResult, "cuStreamSynchronize"),
            stream_destroy: sym!(CuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy"),
        };
        unsafe {
            if (fns.init)(0) != CUDA_SUCCESS {
                return None;
            }
            let mut count = 0;
            if (fns.device_count)(&mut count) != CUDA_SUCCESS || count <= 0 {
                return None;
            }
            let preferred = std::env::var("VORTEX_CUDA_DEVICE")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .filter(|&i| i >= 0 && i < count);
            let mut dev = -1;
            let mut compute_major = 0;
            for step in 0..count {
                let ordinal = preferred.map_or(step, |p| {
                    if step == 0 {
                        p
                    } else if step <= p {
                        step - 1
                    } else {
                        step
                    }
                });
                let mut candidate = 0;
                if (fns.device_get)(&mut candidate, ordinal) != CUDA_SUCCESS {
                    continue;
                }
                let mut major = 0;
                let mut minor = 0;
                if (fns.device_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    candidate,
                ) != CUDA_SUCCESS
                    || (fns.device_attribute)(
                        &mut minor,
                        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        candidate,
                    ) != CUDA_SUCCESS
                {
                    continue;
                }
                if major > 7 || (major == 7 && minor >= 0) {
                    dev = candidate;
                    compute_major = major;
                    break;
                }
            }
            if dev < 0 {
                return None;
            }
            let mut multiprocessors = 0;
            (fns.device_attribute)(&mut multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
            let mut name = [0 as c_char; 256];
            (fns.device_name)(name.as_mut_ptr(), 256, dev);
            let bytes = name.iter().map(|&c| c as u8).collect::<Vec<_>>();
            let end = bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len());
            let device_name = String::from_utf8_lossy(&bytes[..end]).into_owned();
            let mut total_mem = 0usize;
            (fns.total_mem)(&mut total_mem, dev);
            let mut ctx = std::ptr::null_mut();
            if (fns.ctx_create)(&mut ctx, 0, dev) != CUDA_SUCCESS {
                return None;
            }
            let mut stream = std::ptr::null_mut();
            if (fns.stream_create)(&mut stream, 1) != CUDA_SUCCESS {
                (fns.ctx_destroy)(ctx);
                return None;
            }
            let gemv_ptx = CString::new(include_str!("cuda_gemv.ptx")).ok()?;
            let ops_ptx = CString::new(baseline_ops).ok()?;
            let mut gemv_mod = std::ptr::null_mut();
            let mut ops_mod = std::ptr::null_mut();
            let gemv_load = (fns.mod_load)(&mut gemv_mod, gemv_ptx.as_ptr().cast());
            let ops_load = (fns.mod_load)(&mut ops_mod, ops_ptx.as_ptr().cast());
            if gemv_load != CUDA_SUCCESS || ops_load != CUDA_SUCCESS {
                if std::env::var_os("VORTEX_CUDA_DEBUG").is_some() {
                    eprintln!("CUDA PTX module load failed: gemv={gemv_load} ops={ops_load}");
                }
                if !gemv_mod.is_null() {
                    (fns.mod_unload)(gemv_mod);
                }
                if !ops_mod.is_null() {
                    (fns.mod_unload)(ops_mod);
                }
                (fns.stream_destroy)(stream);
                (fns.ctx_destroy)(ctx);
                return None;
            }
            macro_rules! getfn {
                ($m:expr, $n:literal) => {{
                    let mut f = std::ptr::null_mut();
                    if (fns.mod_fn)(&mut f, $m, concat!($n, "\0").as_ptr().cast()) != CUDA_SUCCESS {
                        (fns.mod_unload)(gemv_mod);
                        (fns.mod_unload)(ops_mod);
                        (fns.stream_destroy)(stream);
                        (fns.ctx_destroy)(ctx);
                        return None;
                    }
                    f
                }};
            }
            let graph_fns = GraphFns::load(&lib);
            let mut backend = Self {
                fn_f32: getfn!(gemv_mod, "gemv_f32"),
                fn_f16: getfn!(gemv_mod, "gemv_f16"),
                fn_bf16: getfn!(gemv_mod, "gemv_bf16"),
                fn_q8: getfn!(gemv_mod, "gemv_q8_0_dp4a"),
                fn_q4: getfn!(gemv_mod, "gemv_q4_0"),
                fn_q4_1: getfn!(gemv_mod, "gemv_q4_1"),
                fn_q5_0: getfn!(gemv_mod, "gemv_q5_0"),
                fn_q5_1: getfn!(gemv_mod, "gemv_q5_1"),
                fn_q2_k: getfn!(gemv_mod, "gemv_q2_k"),
                fn_q3_k: getfn!(gemv_mod, "gemv_q3_k"),
                fn_iq4_nl: getfn!(gemv_mod, "gemv_iq4_nl"),
                fn_iq4_xs: getfn!(gemv_mod, "gemv_iq4_xs"),
                fn_mxfp4: getfn!(gemv_mod, "gemv_mxfp4"),
                fn_tq1_0: getfn!(gemv_mod, "gemv_tq1_0"),
                fn_tq2_0: getfn!(gemv_mod, "gemv_tq2_0"),
                fn_q4k: getfn!(gemv_mod, "gemv_q4_k_fast"),
                fn_q4k_unaligned: getfn!(gemv_mod, "gemv_q4_k"),
                fn_q5k: getfn!(gemv_mod, "gemv_q5_k_fast"),
                fn_q6k: getfn!(gemv_mod, "gemv_q6_k_fast"),
                fn_qkv_k: getfn!(gemv_mod, "gemv_qkv_k"),
                fn_gemm_q4k: getfn!(gemv_mod, "gemm_q4_k_q8_1"),
                fn_gemm_q5k: getfn!(gemv_mod, "gemm_q5_k_q8_1"),
                fn_gemm_q6k: getfn!(gemv_mod, "gemm_q6_k_q8_1"),
                fn_quant_q8: getfn!(ops_mod, "quantize_x_q8_1"),
                fn_quant_q8_batch: getfn!(ops_mod, "quantize_q8_1_batch"),
                fn_add_residual: getfn!(ops_mod, "add_residual_f32"),
                fn_add_bias: getfn!(ops_mod, "add_bias_f32"),
                fn_rmsnorm: getfn!(ops_mod, "rmsnorm_f32"),
                fn_rmsnorm_q8: getfn!(ops_mod, "rmsnorm_q8_1_f32"),
                fn_rmsnorm_f16: getfn!(ops_mod, "rmsnorm_batch_f16"),
                fn_copy_heads: getfn!(ops_mod, "copy_heads"),
                fn_attention_gate: getfn!(ops_mod, "attention_sigmoid_gate"),
                fn_delta_conv: getfn!(ops_mod, "delta_conv_silu"),
                fn_delta_l2: getfn!(ops_mod, "delta_l2_qk"),
                fn_delta_update: getfn!(ops_mod, "delta_recurrent"),
                fn_delta_gate: getfn!(ops_mod, "delta_rms_silu"),
                fn_rope: getfn!(ops_mod, "rope_f32"),
                fn_rope_batch: getfn!(ops_mod, "rope_batch"),
                fn_silu_mul: getfn!(ops_mod, "silu_mul_f32"),
                fn_silu_mul_q8: getfn!(ops_mod, "silu_mul_q8_1_f32"),
                fn_rope_kv_write: getfn!(ops_mod, "rope_kv_write_f16"),
                fn_silu_mul_batch: getfn!(ops_mod, "silu_mul_batch"),
                fn_gelu: getfn!(ops_mod, "gelu_tanh_f32"),
                fn_kv_evict: getfn!(ops_mod, "kv_cache_evict_f16"),
                fn_kv_write: getfn!(ops_mod, "kv_cache_write"),
                fn_kv_write_batch_f16: getfn!(ops_mod, "kv_cache_write_batch_f16"),
                fn_flash_decode: getfn!(ops_mod, "flash_decode_f32"),
                fn_flash_decode_f16: getfn!(ops_mod, "flash_decode_f16"),
                fn_flash_decode_batch_f16: getfn!(ops_mod, "flash_decode_batch_f16"),
                fn_argmax: getfn!(ops_mod, "argmax_f32"),
                fn_embed_f32: getfn!(ops_mod, "embed_f32"),
                fn_embed_f16: getfn!(ops_mod, "embed_f16"),
                fn_embed_q8: getfn!(ops_mod, "embed_q8_0"),
                fn_embed_q4: getfn!(ops_mod, "embed_q4_0"),
                fn_embed_q4k: getfn!(ops_mod, "embed_q4_k"),
                fn_embed_q5k: getfn!(ops_mod, "embed_q5_k"),
                fn_embed_q6k: getfn!(ops_mod, "embed_q6_k"),
                fn_embed_q41: getfn!(gemv_mod, "embed_q4_1"),
                fn_embed_q50: getfn!(gemv_mod, "embed_q5_0"),
                fn_embed_q51: getfn!(gemv_mod, "embed_q5_1"),
                fn_embed_q2k: getfn!(gemv_mod, "embed_q2_k"),
                fn_embed_q3k: getfn!(gemv_mod, "embed_q3_k"),
                fn_embed_iq4nl: getfn!(gemv_mod, "embed_iq4_nl"),
                fn_embed_iq4xs: getfn!(gemv_mod, "embed_iq4_xs"),
                fn_embed_mxfp4: getfn!(gemv_mod, "embed_mxfp4"),
                fn_embed_tq10: getfn!(gemv_mod, "embed_tq1_0"),
                fn_embed_tq20: getfn!(gemv_mod, "embed_tq2_0"),
                device_name,
                multiprocessors: multiprocessors.max(0) as usize,
                total_mem,
                vram_budget: total_mem.saturating_sub(CUDA_VRAM_HEADROOM),
                used_vram: 0,
                resident_allocs: Vec::new(),
                weights: HashMap::new(),
                d_x: 0,
                d_out: 0,
                d_x_cap: 0,
                d_out_cap: 0,
                decode_graph: graph_fns.and_then(|graph| DecodeGraph::new(graph, &fns)),
                batch_decode_graphs: RefCell::new(None),
                debug: std::env::var_os("VORTEX_CUDA_DEBUG").is_some(),
                tensor_cores: if compute_major >= 8
                    && std::env::var_os("VORTEX_CUDA_NO_MMA").is_none()
                {
                    TensorCoreKernels::load(&fns)
                } else {
                    None
                },
                _lib: Arc::new(lib),
                fns,
                ctx,
                stream,
                gemv_mod,
                ops_mod,
            };
            backend.vram_budget = backend.available_vram() + backend.vram_used();
            Some(backend)
        }
    }

    /// Capture only the resident greedy path. All addresses and launch dimensions
    /// are stable for this model, while token and position are read from device_step.
    pub(crate) fn launch_greedy_graph(
        &mut self,
        token: u32,
        pos: u32,
        enqueue: impl FnOnce(&mut Self, CuDevicePtr) -> bool,
    ) -> Option<bool> {
        let mut graph = self.decode_graph.take()?;
        unsafe {
            if (self.fns.ctx_set)(self.ctx) != CUDA_SUCCESS {
                self.decode_graph = Some(graph);
                return Some(false);
            }
            if graph.exec.is_null() {
                if !graph.fns.begin(self.stream) {
                    graph.destroy(&self.fns, self.stream);
                    return None;
                }
                let enqueued = enqueue(self, graph.device_step);
                let mut captured = std::ptr::null_mut();
                let ended = (graph.fns.end)(self.stream, &mut captured) == CUDA_SUCCESS;
                let ready = enqueued && ended && graph.fns.instantiate(&mut graph.exec, captured);
                if !captured.is_null() {
                    (graph.fns.destroy)(captured);
                }
                if !ready {
                    graph.destroy(&self.fns, self.stream);
                    return None;
                }
            }
            // Greedy decode synchronizes in read_token before reusing the pinned input.
            graph.host_step.write([token, pos]);
            let ok = (graph.fns.copy_step)(
                graph.device_step as CuDriverPtr,
                graph.host_step.cast(),
                DecodeGraph::STEP_BYTES,
                self.stream,
            ) == CUDA_SUCCESS
                && (graph.fns.launch)(graph.exec, self.stream) == CUDA_SUCCESS;
            if ok {
                self.decode_graph = Some(graph);
            } else {
                graph.destroy(&self.fns, self.stream);
            }
            Some(ok)
        }
    }

    pub(crate) fn enable_batch_decode_graphs(&mut self) {
        if let Some(graph) = &self.decode_graph {
            *self.batch_decode_graphs.get_mut() = unsafe { BatchDecodeGraphs::new(graph.fns, &self._lib) };
        }
    }

    pub(crate) fn launch_decode_batch(
        &self,
        device_steps: CuDevicePtr,
        steps: &[u8],
        batch: usize,
        greedy: bool,
        enqueue: impl Fn() -> bool,
    ) -> bool {
        unsafe {
            if (self.fns.ctx_set)(self.ctx) != CUDA_SUCCESS {
                return false;
            }
            let mut graphs = self.batch_decode_graphs.borrow_mut();
            let Some(graphs) = graphs.as_mut() else {
                return self.copy_to_device(device_steps, steps.as_ptr().cast(), steps.len()) && enqueue();
            };
            let Some(exec) = batch.checked_sub(1).and_then(|i| graphs.exec[usize::from(greedy)].get_mut(i)) else {
                return false;
            };
            if steps.len() > BatchDecodeGraphs::STEP_BYTES {
                return false;
            }
            let exec = *exec.get_or_insert_with(|| graphs.fns.capture(self.stream, &enqueue));
            std::ptr::copy_nonoverlapping(steps.as_ptr(), graphs.host_steps, steps.len());
            if (graphs.fns.copy_step)(
                device_steps as CuDriverPtr, graphs.host_steps.cast(), steps.len(), self.stream,
            ) != CUDA_SUCCESS {
                return false;
            }
            if exec.is_null() {
                enqueue()
            } else {
                (graphs.fns.launch)(exec, self.stream) == CUDA_SUCCESS
            }
        }
    }

    pub(crate) fn read_batch_tokens(&self, dst: &mut [u32], from: CuDevicePtr) -> bool {
        let graphs = self.batch_decode_graphs.borrow();
        let Some(graphs) = graphs.as_ref() else {
            return self.read_tokens(dst, from);
        };
        unsafe {
            if (graphs.read_ids)(
                graphs.host_steps.cast(), from as CuDriverPtr, std::mem::size_of_val(dst), self.stream,
            ) != CUDA_SUCCESS || (self.fns.stream_sync)(self.stream) != CUDA_SUCCESS {
                return false;
            }
            std::ptr::copy_nonoverlapping(graphs.host_steps.cast(), dst.as_mut_ptr(), dst.len());
        }
        true
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }
    pub fn total_mem_bytes(&self) -> usize {
        self.total_mem
    }

    unsafe fn launch(&self, f: CuFunction, gx: u32, bx: u32, params: &mut [*mut c_void]) -> bool {
        self.launch_grid(f, [gx, 1, 1], bx, params)
    }

    unsafe fn launch_grid(
        &self,
        f: CuFunction,
        grid: [u32; 3],
        bx: u32,
        params: &mut [*mut c_void],
    ) -> bool {
        self.launch_grid_shared(f, grid, bx, 0, params)
    }

    unsafe fn launch_grid_shared(
        &self,
        f: CuFunction,
        grid: [u32; 3],
        bx: u32,
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> bool {
        let rc = (self.fns.launch)(
            f,
            grid[0],
            grid[1],
            grid[2],
            bx,
            1,
            1,
            shared_bytes,
            self.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if self.debug {
            let src = (self.fns.ctx_sync)();
            if rc != CUDA_SUCCESS || src != CUDA_SUCCESS {
                eprintln!(
                    "CUDA launch failed: rc={rc} sync={src} grid={grid:?} block={bx} fn={f:?}"
                );
            }
            return rc == CUDA_SUCCESS && src == CUDA_SUCCESS;
        }
        rc == CUDA_SUCCESS
    }

    pub(crate) fn gemv_uses_q8(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::Q8_0
                | DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q2_K
                | DType::Q3_K
                | DType::IQ4_NL
                | DType::IQ4_XS
                | DType::MXFP4
                | DType::TQ1_0
                | DType::TQ2_0
        )
    }

    fn uses_row_gemv_batch(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q2_K
                | DType::Q3_K
                | DType::IQ4_NL
                | DType::IQ4_XS
                | DType::MXFP4
                | DType::TQ1_0
                | DType::TQ2_0
        )
    }

    pub fn supports_dtype(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::Q8_0
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q2_K
                | DType::Q3_K
                | DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
                | DType::IQ4_NL
                | DType::IQ4_XS
                | DType::MXFP4
                | DType::TQ1_0
                | DType::TQ2_0
        )
    }

    pub fn vram_budget_bytes(&self) -> usize {
        self.vram_budget
    }

    pub(crate) fn set_vram_limit(&mut self, limit: usize) {
        self.vram_budget = self.vram_budget.min(limit);
        if self.vram_budget < DecodeGraph::STEP_BYTES {
            if let Some(graph) = self.decode_graph.take() {
                unsafe { graph.destroy(&self.fns, self.stream) };
            }
        }
    }

    pub(crate) fn vram_used(&self) -> usize {
        self.used_vram + usize::from(self.decode_graph.is_some()) * DecodeGraph::STEP_BYTES
    }

    pub(crate) fn available_vram(&self) -> usize {
        let budget = self.vram_budget.saturating_sub(self.vram_used());
        let (mut free, mut total) = (0, 0);
        unsafe {
            (self.fns.ctx_set)(self.ctx);
            if (self.fns.mem_info)(&mut free, &mut total) == CUDA_SUCCESS {
                return budget.min(free.saturating_sub(CUDA_VRAM_HEADROOM));
            }
        }
        budget
    }

    pub(crate) fn reset_resident(&mut self) {
        unsafe {
            (self.fns.ctx_set)(self.ctx);
            if let Some(graphs) = self.batch_decode_graphs.get_mut().take() {
                graphs.destroy(&self.fns, self.stream);
            }
            for (ptr, bytes) in self.resident_allocs.drain(..) {
                self.fns.free(ptr);
                self.used_vram -= bytes;
            }
            self.weights.clear();
            self.d_x = 0;
            self.d_out = 0;
            self.d_x_cap = 0;
            self.d_out_cap = 0;
        }
    }

    pub fn alloc_dev(&mut self, bytes: usize) -> Option<CuDevicePtr> {
        if self.vram_used().saturating_add(bytes) > self.vram_budget {
            return None;
        }
        unsafe {
            (self.fns.ctx_set)(self.ctx);
            let mut p = 0;
            if self.fns.alloc(&mut p, bytes.max(16)) != CUDA_SUCCESS {
                return None;
            }
            self.used_vram += bytes;
            self.resident_allocs.push((p, bytes));
            Some(p)
        }
    }

    unsafe fn copy_to_device(&self, dst: CuDevicePtr, src: *const c_void, bytes: usize) -> bool {
        // Pageable HtoD can return after staging the bytes on the legacy
        // stream. The inference stream is nonblocking and cannot wait implicitly.
        self.fns.htod(dst, src, bytes) == CUDA_SUCCESS
            && (self.fns.stream_sync)(std::ptr::null_mut()) == CUDA_SUCCESS
    }

    pub fn htod_bytes(&mut self, dst: CuDevicePtr, src: &[u8]) -> bool {
        unsafe {
            (self.fns.ctx_set)(self.ctx);
            self.copy_to_device(dst, src.as_ptr().cast(), src.len())
        }
    }

    pub fn upload_concat_weights2(
        &mut self,
        a: &TensorView,
        b: &TensorView,
    ) -> Option<CuDevicePtr> {
        if a.dtype() != b.dtype() || a.cols() != b.cols() || a.rows() != b.rows() {
            return None;
        }
        let ab = a.rows() * a.dtype().row_bytes(a.cols());
        if a.data().len() < ab || b.data().len() < ab {
            return None;
        }
        let p = self.alloc_dev(ab * 2)?;
        if !self.htod_bytes(p, &a.data()[..ab]) || !self.htod_bytes(p + ab as u64, &b.data()[..ab])
        {
            self.free_dev(p, ab * 2);
            return None;
        }
        Some(p)
    }

    pub fn upload_f32_vec(&mut self, v: &[f32]) -> Option<CuDevicePtr> {
        if v.is_empty() {
            return Some(0);
        }
        let p = self.alloc_dev(v.len() * 4)?;
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        if self.htod_bytes(p, bytes) {
            Some(p)
        } else {
            self.free_dev(p, v.len() * 4);
            None
        }
    }

    pub fn evict_weight(&mut self, w: &TensorView) {
        let key = w.data().as_ptr() as usize;
        let bytes = w.rows().saturating_mul(w.dtype().row_bytes(w.cols()));
        if let Some(ptr) = self.weights.remove(&key) {
            let _ = self.synchronize();
            self.free_dev(ptr, bytes);
        }
    }

    pub fn get_or_upload_weight(&mut self, w: &TensorView) -> Option<CuDevicePtr> {
        let cols = w.cols();
        let bytes = w.rows() * w.dtype().row_bytes(cols);
        if !Self::supports_dtype(w.dtype()) || w.data().len() < bytes {
            return None;
        }
        let key = w.data().as_ptr() as usize;
        if let Some(&p) = self.weights.get(&key) {
            return Some(p);
        }
        let ptr = self.alloc_dev(bytes)?;
        if !self.htod_bytes(ptr, &w.data()[..bytes]) {
            self.free_dev(ptr, bytes);
            return None;
        }
        self.weights.insert(key, ptr);
        Some(ptr)
    }

    pub fn launch_quantize_q8_1(&self, dst: CuDevicePtr, src: CuDevicePtr, n: u32) -> bool {
        if n == 0 || !n.is_multiple_of(32) {
            return false;
        }
        let mut dd = dst;
        let mut ss = src;
        let mut nb = n / 32;
        let mut params = [
            (&mut dd as *mut u64).cast::<c_void>(),
            (&mut ss as *mut u64).cast::<c_void>(),
            (&mut nb as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_quant_q8, nb, 32, &mut params) }
    }

    pub fn launch_gemv_dev(
        &self,
        d_out: CuDevicePtr,
        d_w: CuDevicePtr,
        dtype: DType,
        rows: usize,
        cols: usize,
        d_x: CuDevicePtr,
        d_x_q8: CuDevicePtr,
        d_bias: CuDevicePtr,
    ) -> bool {
        if rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
            return false;
        }
        unsafe {
            (self.fns.ctx_set)(self.ctx);
            let mut rows32 = rows as u32;
            let mut cols32 = cols as u32;
            let mut out = d_out;
            let mut w = d_w;
            if matches!(
                dtype,
                DType::Q2_K
                    | DType::Q3_K
                    | DType::Q4_K
                    | DType::Q5_K
                    | DType::Q6_K
                    | DType::IQ4_XS
                    | DType::TQ1_0
                    | DType::TQ2_0
            ) && !cols.is_multiple_of(256)
            {
                return false;
            }
            if matches!(
                dtype,
                DType::Q8_0
                    | DType::Q4_0
                    | DType::Q4_1
                    | DType::Q5_0
                    | DType::Q5_1
                    | DType::IQ4_NL
                    | DType::MXFP4
            ) && !cols.is_multiple_of(32)
            {
                return false;
            }
            let use_q8 = Self::gemv_uses_q8(dtype);
            let unaligned_q4k = dtype == DType::Q4_K && (!d_w.is_multiple_of(16) || !d_x_q8.is_multiple_of(8));
            let f = match dtype {
                DType::F32 => self.fn_f32,
                DType::F16 => self.fn_f16,
                DType::BF16 => self.fn_bf16,
                DType::Q4_0 => self.fn_q4,
                DType::Q4_1 => self.fn_q4_1,
                DType::Q5_0 => self.fn_q5_0,
                DType::Q5_1 => self.fn_q5_1,
                DType::Q2_K => self.fn_q2_k,
                DType::Q3_K => self.fn_q3_k,
                DType::IQ4_NL => self.fn_iq4_nl,
                DType::IQ4_XS => self.fn_iq4_xs,
                DType::MXFP4 => self.fn_mxfp4,
                DType::TQ1_0 => self.fn_tq1_0,
                DType::TQ2_0 => self.fn_tq2_0,
                DType::Q8_0 => self.fn_q8,
                DType::Q4_K if unaligned_q4k => self.fn_q4k_unaligned,
                DType::Q4_K => self.fn_q4k,
                DType::Q5_K => self.fn_q5k,
                DType::Q6_K => self.fn_q6k,
                _ => return false,
            };
            let mut xin = if use_q8 { d_x_q8 } else { d_x };
            let mut bias = d_bias;
            let mut gp = [
                (&mut out as *mut u64).cast::<c_void>(),
                (&mut w as *mut u64).cast::<c_void>(),
                (&mut xin as *mut u64).cast::<c_void>(),
                (&mut rows32 as *mut u32).cast::<c_void>(),
                (&mut cols32 as *mut u32).cast::<c_void>(),
                (&mut bias as *mut u64).cast::<c_void>(),
            ];
            let (rows_per_cta, threads) = match dtype {
                DType::Q4_K if unaligned_q4k => (16, 128),
                DType::Q4_K | DType::Q5_K | DType::Q6_K if rows >= 65_536 && cols > 768 => (8, 256),
                DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::Q8_0 => (4, 128),
                _ => (1, 32),
            };
            let ok = self.launch(f, rows.div_ceil(rows_per_cta) as u32, threads, &mut gp);
            if !ok && self.debug {
                eprintln!(
                    "CUDA gemv failed: dtype={} rows={rows} cols={cols}",
                    dtype.name()
                );
            }
            if !ok {
                return false;
            }
            if d_bias != 0 && !use_q8 {
                self.launch_add_bias(d_out, d_bias, rows as u32)
            } else {
                true
            }
        }
    }

    pub(crate) fn launch_residual_gemv(
        &self,
        residual: CuDevicePtr,
        scratch: CuDevicePtr,
        weight: CuDevicePtr,
        tensor: &TensorView,
        input: CuDevicePtr,
        quantized_input: CuDevicePtr,
    ) -> bool {
        let dtype = tensor.dtype();
        let rows = tensor.rows();
        let cols = tensor.cols();
        if Self::gemv_uses_q8(dtype) {
            self.launch_gemv_dev(
                residual,
                weight,
                dtype,
                rows,
                cols,
                input,
                quantized_input,
                residual,
            )
        } else {
            // Float and Q4_0 GEMV do not read a residual before writing the output.
            self.launch_gemv_dev(
                scratch,
                weight,
                dtype,
                rows,
                cols,
                input,
                quantized_input,
                0,
            ) && self.launch_add_residual(residual, scratch, rows as u32)
        }
    }

    pub(crate) fn qkv_k_compatible(
        weights: [&TensorView; 3],
        device_weights: [CuDevicePtr; 3],
    ) -> bool {
        let [q, k, v] = weights;
        q.rows() > 0
            && k.rows() > 0
            && q.rows() <= (u32::MAX - 3) as usize
            && k.rows() <= (u32::MAX - 3) as usize
            && k.rows() == v.rows()
            && q.cols() > 0
            && q.cols() <= u32::MAX as usize
            && q.cols() % 256 == 0
            && weights.into_iter().zip(device_weights).all(|(w, ptr)| {
                ptr != 0
                    && w.cols() == q.cols()
                    && match w.dtype() {
                        DType::Q4_K => ptr % 16 == 0,
                        DType::Q5_K => ptr % 16 == 0,
                        DType::Q6_K => ptr % 2 == 0,
                        _ => false,
                    }
            })
    }

    pub(crate) fn launch_qkv_k(
        &self,
        outputs: [CuDevicePtr; 3],
        weights: [CuDevicePtr; 3],
        biases: [CuDevicePtr; 3],
        tensors: [&TensorView; 3],
        xq: CuDevicePtr,
    ) -> bool {
        let [q, k, _] = tensors;
        let mask = tensors.iter().enumerate().fold(0u32, |mask, (i, w)| {
            mask | (match w.dtype() { DType::Q6_K => 1, DType::Q5_K => 2, _ => 0 } << (2 * i))
        });
        let [q_out, k_out, v_out] = outputs;
        let [wq, wk, wv] = weights;
        let [bq, bk, bv] = biases;
        let mut pointers = [q_out, k_out, v_out, wq, wk, wv, bq, bk, bv, xq];
        let mut shape = [q.rows() as u32, k.rows() as u32, q.cols() as u32, mask];
        let mut params = [std::ptr::null_mut(); 14];
        params[..10].copy_from_slice(&pointers.each_mut().map(|p| (p as *mut u64).cast()));
        params[10..].copy_from_slice(&shape.each_mut().map(|p| (p as *mut u32).cast()));
        let ctas = shape[0].div_ceil(4) + 2 * shape[1].div_ceil(4);
        unsafe { self.launch(self.fn_qkv_k, ctas, 128, &mut params) }
    }

    pub fn launch_quantize_q8_1_batch(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        n: u32,
        batch: u32,
    ) -> bool {
        self.launch_quantize_q8_1_strided(dst, src, n, n, batch)
    }

    pub(crate) fn launch_quantize_q8_1_strided(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        n: u32,
        mut stride: u32,
        batch: u32,
    ) -> bool {
        if stride < n || n == 0 || !n.is_multiple_of(32) || batch == 0 {
            return false;
        }
        let mut dd = dst;
        let mut ss = src;
        let mut nn = n;
        let mut params = [
            (&mut dd as *mut u64).cast::<c_void>(),
            (&mut ss as *mut u64).cast::<c_void>(),
            (&mut nn as *mut u32).cast::<c_void>(),
            (&mut stride as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_quant_q8_batch, (n / 32) * batch, 32, &mut params) }
    }

    pub(crate) fn has_tensor_cores(&self) -> bool {
        self.tensor_cores.is_some()
    }

    pub(crate) fn supports_prefill_matrix(dtype: DType, cols: usize, mma: bool) -> bool {
        let q8_alignment = if mma { 64 } else { 32 };
        cols > 0
            && match dtype {
                DType::F32 | DType::F16 | DType::BF16 => !mma,
                DType::Q8_0 => cols.is_multiple_of(q8_alignment),
                DType::Q4_K | DType::Q5_K | DType::Q6_K => cols.is_multiple_of(256),
                DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::IQ4_NL | DType::MXFP4 => {
                    !mma && cols.is_multiple_of(32)
                }
                DType::Q2_K | DType::Q3_K | DType::IQ4_XS | DType::TQ1_0 | DType::TQ2_0 => {
                    !mma && cols.is_multiple_of(256)
                }
                _ => false,
            }
    }

    pub(crate) fn tensor_weight_bytes(dtype: DType, rows: usize, cols: usize) -> usize {
        let tile_bytes = match dtype {
            DType::Q8_0 => 1088,
            DType::Q5_K => 768,
            DType::Q6_K => 1152,
            _ => 640,
        };
        rows.div_ceil(32) * (cols / 32) * tile_bytes
    }

    // Keep boundaries aligned to both GEMM row tile sizes (32 and 64).
    pub(crate) const MMA_PACK_ROW_ALIGNMENT: usize = 64;

    fn tensor_weight_format(dtype: DType) -> u32 {
        match dtype {
            DType::Q5_K => 3,
            DType::Q8_0 => 2,
            DType::Q6_K => 1,
            _ => 0,
        }
    }

    pub(crate) fn pack_tensor_weight(
        &self,
        mut dst: CuDevicePtr,
        mut src: CuDevicePtr,
        dtype: DType,
        mut rows: u32,
        mut cols: u32,
    ) -> bool {
        let Some(kernels) = &self.tensor_cores else {
            return false;
        };
        if rows == 0 || !Self::supports_prefill_matrix(dtype, cols as usize, true) {
            return false;
        }
        let mut format = Self::tensor_weight_format(dtype);
        let mut params = [
            (&mut dst as *mut u64).cast(),
            (&mut src as *mut u64).cast(),
            (&mut rows as *mut u32).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut format as *mut u32).cast(),
        ];
        unsafe {
            self.launch_grid(
                kernels.pack,
                [rows.div_ceil(32), cols / 32, 1],
                128,
                &mut params,
            )
        }
    }

    pub(crate) fn cast_tensor_input(
        &self,
        mut dst: CuDevicePtr,
        mut src: CuDevicePtr,
        mut cols: u32,
        mut stride: u32,
        tokens: u32,
    ) -> bool {
        let Some(kernels) = &self.tensor_cores else {
            return false;
        };
        let mut total = cols * tokens;
        let mut params = [
            (&mut dst as *mut u64).cast(),
            (&mut src as *mut u64).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut stride as *mut u32).cast(),
            (&mut total as *mut u32).cast(),
        ];
        unsafe { self.launch(kernels.cast_input, total.div_ceil(512), 256, &mut params) }
    }

    pub(crate) fn launch_silu_mul_f16(
        &self,
        mut dst: CuDevicePtr,
        mut gate_up: CuDevicePtr,
        mut channels: u32,
        batch: u32,
    ) -> bool {
        let Some(kernels) = &self.tensor_cores else {
            return false;
        };
        let mut total = channels * batch;
        let mut params = [
            (&mut dst as *mut u64).cast(),
            (&mut gate_up as *mut u64).cast(),
            (&mut channels as *mut u32).cast(),
            (&mut total as *mut u32).cast(),
        ];
        unsafe { self.launch(kernels.silu_mul, total.div_ceil(256), 256, &mut params) }
    }

    pub(crate) fn free_dev(&mut self, ptr: CuDevicePtr, bytes: usize) {
        if unsafe { self.fns.free(ptr) } == CUDA_SUCCESS {
            self.used_vram -= bytes;
            self.resident_allocs.retain(|&(allocated, _)| allocated != ptr);
        }
    }

    pub(crate) const MAX_TENSOR_GEMM_TOKENS: usize = 512;
    const TENSOR_GEMM_TOKEN_TILE: usize = 64;
    const TENSOR_GEMM_NO_SPLIT_TOKENS: usize = 128;

    fn tensor_gemm_tile_rows(rows: usize, tokens: usize) -> usize {
        if rows >= 4096 && tokens >= 32 {
            64
        } else {
            32
        }
    }

    fn tensor_gemm_splits(&self, rows: usize, cols: usize, tokens: usize) -> usize {
        let tiles = rows.div_ceil(Self::tensor_gemm_tile_rows(rows, tokens))
            * tokens.div_ceil(Self::TENSOR_GEMM_TOKEN_TILE);
        if tokens >= Self::TENSOR_GEMM_NO_SPLIT_TOKENS
            || (self.multiprocessors != 0 && tiles >= 2 * self.multiprocessors)
        {
            return 1;
        }
        // More K slices keep the GPU busy when there are few output row tiles.
        let splits = match (rows, cols) {
            (8192.., _) => 1,
            (4096.., 4096..) => 2,
            (2049.., 4096..) => 4,
            (_, 4096..) | (..=1024, 3072..) | (..=512, 1024..) => 8,
            (..=2048, 3072..) | (..=1536, 1024..) | (..=512, _) => 4,
            (..=2048, _) => 2,
            _ => 1,
        };
        splits.min((cols / 64).max(1))
    }

    pub(crate) fn tensor_gemm_scratch_bytes(&self, rows: usize, cols: usize, capacity: usize) -> usize {
        (1..=capacity.min(Self::TENSOR_GEMM_NO_SPLIT_TOKENS - 1))
            .map(|tokens| {
                let splits = self.tensor_gemm_splits(rows, cols, tokens);
                if splits > 1 { rows * tokens * splits * 4 } else { 0 }
            })
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn launch_tensor_gemm(
        &self,
        out: CuDevicePtr,
        scratch: CuDevicePtr,
        weights: CuDevicePtr,
        dtype: DType,
        rows: u32,
        cols: u32,
        input: CuDevicePtr,
        tokens: u32,
        bias: CuDevicePtr,
        residual: bool,
    ) -> bool {
        self.launch_tensor_gemm_rows(
            out, scratch, weights, dtype, rows, rows, cols, input, tokens, bias, residual,
        )
    }

    pub(crate) fn launch_tensor_gemm_with_pack(
        &self,
        out: CuDevicePtr,
        split_scratch: CuDevicePtr,
        packed: CuDevicePtr,
        rolling: Option<(CuDevicePtr, usize)>,
        weights: CuDevicePtr,
        dtype: DType,
        rows: u32,
        cols: u32,
        input: CuDevicePtr,
        tokens: u32,
        bias: CuDevicePtr,
        residual: bool,
    ) -> bool {
        if packed != 0 {
            self.launch_tensor_gemm(
                out, split_scratch, packed, dtype, rows, cols, input, tokens, bias, residual,
            )
        } else if let Some(rolling) = rolling {
            self.launch_tensor_gemm_rolling(
                out, split_scratch, rolling, weights, dtype, rows, cols, input, tokens, bias, residual,
            )
        } else {
            false
        }
    }

    fn launch_tensor_gemm_rolling(
        &self,
        out: CuDevicePtr,
        split_scratch: CuDevicePtr,
        (packed, packed_bytes): (CuDevicePtr, usize),
        weights: CuDevicePtr,
        dtype: DType,
        rows: u32,
        cols: u32,
        input: CuDevicePtr,
        tokens: u32,
        bias: CuDevicePtr,
        residual: bool,
    ) -> bool {
        if !Self::supports_prefill_matrix(dtype, cols as usize, true) || rows == 0 {
            return false;
        }
        let alignment = Self::MMA_PACK_ROW_ALIGNMENT;
        let weight_bytes = Self::tensor_weight_bytes(dtype, rows as usize, cols as usize);
        let chunk_rows = if weight_bytes <= packed_bytes {
            rows as usize
        } else {
            let tile_bytes = Self::tensor_weight_bytes(dtype, alignment, cols as usize);
            packed_bytes / tile_bytes * alignment
        };
        if chunk_rows == 0 {
            return false;
        }
        let row_bytes = dtype.row_bytes(cols as usize);
        // Packing, GEMM and any split-K reduction are ordered on the same stream.
        (0..rows as usize).step_by(chunk_rows).all(|start| {
            let len = chunk_rows.min(rows as usize - start) as u32;
            let offset = start as u64 * 4;
            let bias = if bias == 0 { 0 } else { bias + offset };
            self.pack_tensor_weight(packed, weights + (start * row_bytes) as u64, dtype, len, cols)
                && self.launch_tensor_gemm_rows(
                    out + offset, split_scratch, packed, dtype, len, rows, cols, input, tokens, bias, residual,
                )
        })
    }

    fn launch_tensor_gemm_rows(
        &self,
        mut out: CuDevicePtr,
        mut scratch: CuDevicePtr,
        mut weights: CuDevicePtr,
        dtype: DType,
        mut rows: u32,
        mut out_stride: u32,
        mut cols: u32,
        mut input: CuDevicePtr,
        mut tokens: u32,
        mut bias: CuDevicePtr,
        residual: bool,
    ) -> bool {
        let Some(kernels) = &self.tensor_cores else {
            return false;
        };
        if !Self::supports_prefill_matrix(dtype, cols as usize, true)
            || rows == 0
            || tokens == 0
            || tokens as usize > Self::MAX_TENSOR_GEMM_TOKENS
        {
            return false;
        }
        if out_stride.checked_mul(tokens).is_none() || cols.checked_mul(tokens).is_none() {
            return false;
        }
        let mut splits =
            self.tensor_gemm_splits(out_stride as usize, cols as usize, tokens as usize) as u32;
        let reduce = splits > 1;
        if reduce && scratch == 0 {
            return false;
        }
        let mut dst = if reduce { scratch } else { out };
        let mut dst_stride = if reduce { rows } else { out_stride };
        let mut gemm_bias = if reduce || residual { 0 } else { bias };
        let mut gemm_residual = u32::from(residual && !reduce);
        let mut format = Self::tensor_weight_format(dtype);
        let tile_rows = Self::tensor_gemm_tile_rows(out_stride as usize, tokens as usize) as u32;
        // A staged weight tile holds 32 FP16 values per row. Two
        // 64-token activation tiles fit in the remaining 8 KiB.
        let mut subtiles = if cols >= 4096 && out_stride <= 4096 { 1 } else { 2 };
        let shared_bytes = tile_rows * 64 * subtiles + 8192;
        let mut params = [
            (&mut dst as *mut u64).cast(),
            (&mut weights as *mut u64).cast(),
            (&mut input as *mut u64).cast(),
            (&mut gemm_bias as *mut u64).cast(),
            (&mut rows as *mut u32).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut tokens as *mut u32).cast(),
            (&mut format as *mut u32).cast(),
            (&mut subtiles as *mut u32).cast(),
            (&mut gemm_residual as *mut u32).cast(),
            (&mut dst_stride as *mut u32).cast(),
        ];
        let grid = [rows.div_ceil(tile_rows), tokens.div_ceil(Self::TENSOR_GEMM_TOKEN_TILE as u32), splits];
        if !unsafe {
            self.launch_grid_shared(kernels.gemm, grid, 4 * tile_rows, shared_bytes, &mut params)
        } {
            return false;
        }
        if !reduce {
            return true;
        }
        let mut total = rows * tokens;
        let mut residual = u32::from(residual);
        let mut params = [
            (&mut out as *mut u64).cast(),
            (&mut scratch as *mut u64).cast(),
            (&mut bias as *mut u64).cast(),
            (&mut rows as *mut u32).cast(),
            (&mut total as *mut u32).cast(),
            (&mut splits as *mut u32).cast(),
            (&mut residual as *mut u32).cast(),
            (&mut out_stride as *mut u32).cast(),
        ];
        unsafe { self.launch(kernels.sum_split_k, total.div_ceil(256), 256, &mut params) }
    }

    pub fn launch_gemm8_dev(
        &self,
        d_out: CuDevicePtr,
        d_w: CuDevicePtr,
        dtype: DType,
        rows: usize,
        cols: usize,
        _d_x: CuDevicePtr,
        d_x_q8: CuDevicePtr,
        d_bias: CuDevicePtr,
    ) -> bool {
        self.launch_dp4a_gemm(d_out, d_w, dtype, rows, cols, d_x_q8, d_bias, 8)
    }

    pub(crate) fn launch_dp4a_gemm(
        &self, d_out: CuDevicePtr, d_w: CuDevicePtr, dtype: DType, rows: usize, cols: usize,
        d_x_q8: CuDevicePtr, d_bias: CuDevicePtr, mut batch: u32,
    ) -> bool {
        if !matches!(batch, 4 | 8) || rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
            return false;
        }
        if !Self::supports_prefill_matrix(dtype, cols, false) {
            return false;
        }
        if Self::uses_row_gemv_batch(dtype) {
            let Some(out_stride) = rows.checked_mul(4) else {
                return false;
            };
            let Some(x_stride) = (cols / 32).checked_mul(40) else {
                return false;
            };
            for token in 0..batch as usize {
                let Some(out_offset) = token.checked_mul(out_stride) else {
                    return false;
                };
                let Some(x_offset) = token.checked_mul(x_stride) else {
                    return false;
                };
                if !self.launch_gemv_dev(
                    d_out + out_offset as u64,
                    d_w,
                    dtype,
                    rows,
                    cols,
                    0,
                    d_x_q8 + x_offset as u64,
                    d_bias,
                ) {
                    return false;
                }
            }
            return true;
        }
        let mut rows32 = rows as u32;
        let mut cols32 = cols as u32;
        let mut out = d_out;
        let mut w = d_w;
        let mut xin = d_x_q8;
        let mut bias = d_bias;
        let gp = [
            (&mut out as *mut u64).cast::<c_void>(),
            (&mut w as *mut u64).cast::<c_void>(),
            (&mut xin as *mut u64).cast::<c_void>(),
            (&mut rows32 as *mut u32).cast::<c_void>(),
            (&mut cols32 as *mut u32).cast::<c_void>(),
            (&mut bias as *mut u64).cast::<c_void>(),
        ];
        let (kernel, grid) = match dtype {
            DType::Q4_K => (self.fn_gemm_q4k, [rows.div_ceil(16) as u32, 1, 1]),
            DType::Q5_K => (self.fn_gemm_q5k, [rows.div_ceil(4) as u32, batch, 1]),
            DType::Q6_K => (self.fn_gemm_q6k, [rows.div_ceil(4) as u32, 1, 1]),
            DType::Q8_0 => (self.fn_q8, [rows.div_ceil(4) as u32, batch, 1]),
            _ => return false,
        };
        let mut params = [std::ptr::null_mut(); 7];
        params[..6].copy_from_slice(&gp);
        params[6] = (&mut batch as *mut u32).cast();
        let len = if matches!(dtype, DType::Q4_K | DType::Q6_K) { 7 } else { 6 };
        unsafe { self.launch_grid(kernel, grid, 128, &mut params[..len]) }
    }

    fn launch_elementwise(&self, f: CuFunction, a: CuDevicePtr, b: CuDevicePtr, n: u32) -> bool {
        let mut aa = a;
        let mut bb = b;
        let mut nn = n;
        let mut params = [
            (&mut aa as *mut u64).cast::<c_void>(),
            (&mut bb as *mut u64).cast::<c_void>(),
            (&mut nn as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(f, n.div_ceil(256), 256, &mut params) }
    }

    pub fn launch_add_residual(&self, x: CuDevicePtr, y: CuDevicePtr, n: u32) -> bool {
        self.launch_elementwise(self.fn_add_residual, x, y, n)
    }

    pub fn launch_add_bias(&self, x: CuDevicePtr, bias: CuDevicePtr, n: u32) -> bool {
        self.launch_elementwise(self.fn_add_bias, x, bias, n)
    }

    pub fn launch_silu_mul(&self, gate: CuDevicePtr, up: CuDevicePtr, n: u32) -> bool {
        self.launch_elementwise(self.fn_silu_mul, gate, up, n)
    }

    pub(crate) fn launch_silu_mul_q8_1(
        &self,
        dst: CuDevicePtr,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        n: u32,
    ) -> bool {
        if n == 0 || !n.is_multiple_of(32) {
            return false;
        }
        let mut dev = [dst, gate, up];
        let mut blocks = n / 32;
        let mut params = [
            (&mut dev[0] as *mut u64).cast(),
            (&mut dev[1] as *mut u64).cast(),
            (&mut dev[2] as *mut u64).cast(),
            (&mut blocks as *mut u32).cast(),
        ];
        unsafe { self.launch(self.fn_silu_mul_q8, blocks, 32, &mut params) }
    }

    pub fn launch_gelu(&self, x: CuDevicePtr, n: u32) -> bool {
        let mut xx = x;
        let mut nn = n;
        let mut params = [
            (&mut xx as *mut u64).cast::<c_void>(),
            (&mut nn as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_gelu, n.div_ceil(256), 256, &mut params) }
    }

    pub(crate) fn launch_copy_heads(
        &self,
        out: CuDevicePtr,
        input: CuDevicePtr,
        width: u32,
        stride: u32,
        offset: u32,
        rows: u32,
    ) -> bool {
        self.launch_mixed(self.fn_copy_heads, (width * rows).div_ceil(128), 128,
            [out, input], [width, stride, offset, rows])
    }

    pub(crate) fn launch_attention_gate(
        &self,
        out: CuDevicePtr,
        query_gate: CuDevicePtr,
        width: u32,
        heads: u32,
    ) -> bool {
        self.launch_mixed(self.fn_attention_gate, (width * heads).div_ceil(128), 128,
            [out, query_gate], [width, heads])
    }

    pub(crate) fn launch_delta(
        &self,
        mixed: CuDevicePtr,
        beta_alpha: CuDevicePtr,
        out: CuDevicePtr,
        conv: CuDevicePtr,
        conv_state: CuDevicePtr,
        state: CuDevicePtr,
        params: CuDevicePtr,
        norm: CuDevicePtr,
        step: CuDevicePtr,
        start: u32,
        batch: u32,
        dk: u32,
        heads: u32,
        groups: u32,
        taps: u32,
        eps: f32,
    ) -> bool {
        let qk = groups * dk;
        let inner = heads * dk;
        let channels = 2 * qk + inner;
        let stride = channels + inner;
        self.launch_mixed(self.fn_delta_conv, channels.div_ceil(128), 128,
            [mixed, conv, conv_state, step], [start, batch, channels, stride, taps])
            && self.launch_mixed(self.fn_delta_l2, batch * groups * 2, 32,
                [mixed], [dk, groups * 2, stride, eps.to_bits()])
            && self.launch_mixed(self.fn_delta_update, heads * dk.div_ceil(16), 128,
                [mixed, beta_alpha, out, state, params, step], [start, batch, dk, heads, groups, stride])
            && self.launch_mixed(self.fn_delta_gate, heads * batch, 32,
                [out, mixed + u64::from(channels) * 4, norm], [dk, heads, stride, eps.to_bits()])
    }

    fn launch_mixed<const A: usize, const B: usize>(
        &self,
        function: CuFunction,
        grid: u32,
        block: u32,
        mut pointers: [CuDevicePtr; A],
        mut scalars: [u32; B],
    ) -> bool {
        let mut args = [std::ptr::null_mut(); 16];
        args[..A].copy_from_slice(&pointers.each_mut().map(|p| (p as *mut u64).cast()));
        args[A..A+B].copy_from_slice(&scalars.each_mut().map(|p| (p as *mut u32).cast()));
        unsafe { self.launch(function, grid, block, &mut args[..A+B]) }
    }

    pub fn launch_rmsnorm(&self, out: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, n: u32, eps: f32) -> bool {
        self.launch_mixed(self.fn_rmsnorm, 1, 32, [out, x, w], [n, eps.to_bits(), 0])
    }

    pub(crate) fn launch_qk_norm(&self, x: CuDevicePtr, w: CuDevicePtr, hd: u32, eps: f32, heads: u32) -> bool {
        w == 0 || self.launch_mixed(self.fn_rmsnorm, heads, 32, [x, x, w], [hd, eps.to_bits(), 0])
    }

    pub(crate) fn launch_norm_add(
        &self, out: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, n: u32, eps: f32, rows: u32,
    ) -> bool {
        if w == 0 {
            self.launch_add_residual(out, x, n * rows)
        } else {
            self.launch_mixed(self.fn_rmsnorm, rows, 128, [out, x, w], [n, eps.to_bits(), 1])
        }
    }

    pub(crate) fn launch_rmsnorm_f16(
        &self,
        mut out: CuDevicePtr,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut n: u32,
        mut eps: f32,
        batch: u32,
    ) -> bool {
        let mut params = [
            (&mut out as *mut u64).cast(),
            (&mut x as *mut u64).cast(),
            (&mut w as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        unsafe { self.launch(self.fn_rmsnorm_f16, batch, 128, &mut params) }
    }

    pub fn launch_rmsnorm_q8_1(
        &self,
        out: CuDevicePtr,
        q8: CuDevicePtr,
        x: CuDevicePtr,
        w: CuDevicePtr,
        n: u32,
        eps: f32,
        batch: u32,
    ) -> bool {
        if n == 0 || !n.is_multiple_of(32) || batch == 0 {
            return false;
        }
        let mut oo = out;
        let mut qq = q8;
        let mut xx = x;
        let mut ww = w;
        let mut nn = n;
        let mut ee = eps;
        let mut params = [
            (&mut oo as *mut u64).cast::<c_void>(),
            (&mut qq as *mut u64).cast::<c_void>(),
            (&mut xx as *mut u64).cast::<c_void>(),
            (&mut ww as *mut u64).cast::<c_void>(),
            (&mut nn as *mut u32).cast::<c_void>(),
            (&mut ee as *mut f32).cast::<c_void>(),
        ];
        // An in-place normalization needs one CTA to finish reading the row
        // before any warp starts overwriting it.
        let tiles = if x == out {
            1
        } else {
            n.div_ceil(128).min(65_535)
        };
        unsafe { self.launch_grid(self.fn_rmsnorm_q8, [batch, tiles, 1], 128, &mut params) }
    }

    pub fn launch_rope_batch(&self, v: CuDevicePtr, cos: CuDevicePtr, sin: CuDevicePtr, nh: u32, hd: u32, half: u32, neox: bool, start: u32, batch: u32) -> bool {
        if half == 0 || batch == 0 {
            return true;
        }
        let mut vv = v;
        let mut cc = cos;
        let mut ss = sin;
        let mut nhn = nh;
        let mut hdd = hd;
        let mut hh = half;
        let mut nx = u32::from(neox);
        let mut st = start;
        let mut bb = batch;
        let mut params = [
            (&mut vv as *mut u64).cast::<c_void>(),
            (&mut cc as *mut u64).cast::<c_void>(),
            (&mut ss as *mut u64).cast::<c_void>(),
            (&mut nhn as *mut u32).cast::<c_void>(),
            (&mut hdd as *mut u32).cast::<c_void>(),
            (&mut hh as *mut u32).cast::<c_void>(),
            (&mut nx as *mut u32).cast::<c_void>(),
            (&mut st as *mut u32).cast::<c_void>(),
            (&mut bb as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_rope_batch, nh * batch, half.max(32), &mut params) }
    }

    pub fn launch_kv_write_batch_f16(&self, kc: CuDevicePtr, vc: CuDevicePtr, ki: CuDevicePtr, vi: CuDevicePtr, layer: u32, start: u32, nhkv: u32, ms: u32, hd: u32, batch: u32) -> bool {
        if batch == 0 {
            return true;
        }
        let mut a = [kc, vc, ki, vi];
        let mut l = layer;
        let mut st = start;
        let mut nk = nhkv;
        let mut m = ms;
        let mut h = hd;
        let mut bb = batch;
        let mut params = [
            (&mut a[0] as *mut u64).cast::<c_void>(),
            (&mut a[1] as *mut u64).cast::<c_void>(),
            (&mut a[2] as *mut u64).cast::<c_void>(),
            (&mut a[3] as *mut u64).cast::<c_void>(),
            (&mut l as *mut u32).cast::<c_void>(),
            (&mut st as *mut u32).cast::<c_void>(),
            (&mut nk as *mut u32).cast::<c_void>(),
            (&mut m as *mut u32).cast::<c_void>(),
            (&mut h as *mut u32).cast::<c_void>(),
            (&mut bb as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_kv_write_batch_f16, nhkv * batch, hd.max(32), &mut params) }
    }

    pub(crate) fn launch_rope_kv_write_f16(
        &self,
        qkv: [CuDevicePtr; 3],
        cache: [CuDevicePtr; 2],
        rope: [CuDevicePtr; 2],
        step: CuDevicePtr,
        pos: u32,
        layer: u32,
        nh: u32,
        nkv: u32,
        hd: u32,
        max_seq: u32,
        half: u32,
        rope_max: u32,
        neox: bool,
    ) -> bool {
        self.launch_rope_kv_write(
            qkv, cache, rope, step, pos, layer, nh, nkv, hd, max_seq, half, rope_max, neox, 0, 1,
        )
    }

    pub(crate) fn launch_rope_kv_write_batch_f16(
        &self, qkv: [CuDevicePtr; 3], rope: [CuDevicePtr; 2], slots: CuDevicePtr,
        layer: u32, nh: u32, nkv: u32, hd: u32, max_seq: u32, half: u32, neox: bool, batch: u32,
    ) -> bool {
        self.launch_rope_kv_write(
            qkv, [0; 2], rope, 0, 0, layer, nh, nkv, hd, max_seq, half, max_seq, neox, slots, batch,
        )
    }

    fn launch_rope_kv_write(
        &self, qkv: [CuDevicePtr; 3], cache: [CuDevicePtr; 2], rope: [CuDevicePtr; 2],
        step: CuDevicePtr, pos: u32, layer: u32, nh: u32, nkv: u32, hd: u32,
        max_seq: u32, half: u32, rope_max: u32, neox: bool, mut slots: CuDevicePtr, batch: u32,
    ) -> bool {
        let [q, k, v] = qkv;
        let [kc, vc] = cache;
        let [cos, sin] = rope;
        let mut wide = [q, k, v, kc, vc, cos, sin, step];
        let mut narrow = [
            pos,
            layer,
            nh,
            nkv,
            hd,
            max_seq,
            half,
            rope_max,
            u32::from(neox),
        ];
        let mut params = [std::ptr::null_mut(); 18];
        params[..8].copy_from_slice(&wide.each_mut().map(|p| (p as *mut u64).cast()));
        params[8..17].copy_from_slice(&narrow.each_mut().map(|p| (p as *mut u32).cast()));
        params[17] = (&mut slots as *mut u64).cast();
        unsafe { self.launch_grid(self.fn_rope_kv_write, [nh + nkv, batch, 1], hd.max(32), &mut params) }
    }

    pub fn launch_flash_decode_f16(
        &self,
        out: CuDevicePtr,
        q: CuDevicePtr,
        kc: CuDevicePtr,
        vc: CuDevicePtr,
        layer: u32,
        start: u32,
        seq: u32,
        nh: u32,
        nhkv: u32,
        ms: u32,
        hd: u32,
        scale: f32,
    ) -> bool {
        self.launch_flash_decode_step_f16(
            out, q, kc, vc, layer, start, seq, nh, nhkv, ms, hd, scale, 0, 0, 0,
        )
    }

    pub(crate) fn launch_flash_decode_step_f16(
        &self,
        out: CuDevicePtr,
        q: CuDevicePtr,
        kc: CuDevicePtr,
        vc: CuDevicePtr,
        layer: u32,
        start: u32,
        seq: u32,
        nh: u32,
        nhkv: u32,
        ms: u32,
        hd: u32,
        scale: f32,
        step: CuDevicePtr,
        window: u32,
        q8: CuDevicePtr,
    ) -> bool {
        if hd == 256 {
            return self.launch_flash_batch_f16(
                out, q, [kc, vc], layer, seq.saturating_sub(1), nh, nhkv, ms, hd, scale, 1, window, 0, step,
            );
        }
        let mut o = out;
        let mut qq = q;
        let mut k = kc;
        let mut v = vc;
        let mut l = layer;
        let mut st = start;
        let mut sq = seq;
        let mut n = nh;
        let mut nk = nhkv;
        let mut m = ms;
        let mut h = hd;
        let mut sc = scale * std::f32::consts::LOG2_E;
        let mut state = step;
        let mut win = window;
        let mut qq8 = q8;
        let mut params = [
            (&mut o as *mut u64).cast::<c_void>(),
            (&mut qq as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast::<c_void>(),
            (&mut v as *mut u64).cast::<c_void>(),
            (&mut l as *mut u32).cast::<c_void>(),
            (&mut st as *mut u32).cast::<c_void>(),
            (&mut sq as *mut u32).cast::<c_void>(),
            (&mut n as *mut u32).cast::<c_void>(),
            (&mut nk as *mut u32).cast::<c_void>(),
            (&mut m as *mut u32).cast::<c_void>(),
            (&mut h as *mut u32).cast::<c_void>(),
            (&mut sc as *mut f32).cast::<c_void>(),
            (&mut state as *mut u64).cast(),
            (&mut win as *mut u32).cast(),
            (&mut qq8 as *mut u64).cast(),
        ];
        unsafe { self.launch(self.fn_flash_decode_f16, nh, 512, &mut params) }
    }

    pub fn launch_flash_prefill_f16(&self, out: CuDevicePtr, q: CuDevicePtr, kc: CuDevicePtr, vc: CuDevicePtr, layer: u32, start: u32, nh: u32, nhkv: u32, ms: u32, hd: u32, scale: f32, batch: u32, window: u32) -> bool {
        if batch == 0 {
            return true;
        }
        if let Some(kernels) = self.tensor_cores.as_ref().filter(|_| matches!(hd, 64 | 128 | 256)) {
            let mut wide = [out, q, kc, vc];
            let mut narrow = [
                layer, start, nh, nhkv, ms, hd,
                (scale * std::f32::consts::LOG2_E).to_bits(), window, batch,
            ];
            let mut params = [std::ptr::null_mut(); 13];
            params[..4].copy_from_slice(&wide.each_mut().map(|p| (p as *mut u64).cast()));
            params[4..].copy_from_slice(&narrow.each_mut().map(|p| (p as *mut u32).cast()));
            return unsafe {
                self.launch_grid_shared(
                    kernels.flash_prefill,
                    [nh, batch.div_ceil(32), hd.div_ceil(128)],
                    64,
                    32 * (2 * hd + hd.min(128)) * 2,
                    &mut params,
                )
            };
        }
        self.launch_flash_batch_f16(out, q, [kc, vc], layer, start, nh, nhkv, ms, hd, scale, batch, window, 0, 0)
    }

    pub(crate) fn launch_flash_decode_batch_f16(
        &self, out: CuDevicePtr, q: CuDevicePtr, slots: CuDevicePtr, layer: u32,
        nh: u32, nhkv: u32, ms: u32, hd: u32, scale: f32, batch: u32, window: u32,
    ) -> bool {
        self.launch_flash_batch_f16(out, q, [0; 2], layer, 0, nh, nhkv, ms, hd, scale, batch, window, slots, 0)
    }

    fn launch_flash_batch_f16(
        &self, out: CuDevicePtr, q: CuDevicePtr, cache: [CuDevicePtr; 2], layer: u32,
        start: u32, nh: u32, nhkv: u32, ms: u32, hd: u32, scale: f32, batch: u32,
        window: u32, mut slots: CuDevicePtr, mut step: CuDevicePtr,
    ) -> bool {
        if batch == 0 {
            return true;
        }
        let mut wide = [out, q, cache[0], cache[1]];
        let mut narrow = [layer, start, nh, nhkv, ms, hd, (scale * std::f32::consts::LOG2_E).to_bits(), window];
        let mut params = [std::ptr::null_mut(); 14];
        params[..4].copy_from_slice(&wide.each_mut().map(|p| (p as *mut u64).cast()));
        params[4..12].copy_from_slice(&narrow.each_mut().map(|p| (p as *mut u32).cast()));
        params[12] = (&mut slots as *mut u64).cast();
        params[13] = (&mut step as *mut u64).cast();
        unsafe { self.launch(self.fn_flash_decode_batch_f16, nh * batch, 256, &mut params) }
    }

    pub fn launch_silu_mul_batch(&self, gate_up: CuDevicePtr, n: u32, batch: u32) -> bool {
        if n == 0 || batch == 0 {
            return false;
        }
        let mut gg = gate_up;
        let mut nn = n;
        let mut bb = batch;
        let mut params = [
            (&mut gg as *mut u64).cast::<c_void>(),
            (&mut nn as *mut u32).cast::<c_void>(),
            (&mut bb as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_silu_mul_batch, (n * batch).div_ceil(256), 256, &mut params) }
    }

    pub fn launch_rope(&self, v: CuDevicePtr, cos: CuDevicePtr, sin: CuDevicePtr, nh: u32, hd: u32, half: u32, neox: bool) -> bool {
        if half == 0 {
            return true;
        }
        let mut vv = v;
        let mut cc = cos;
        let mut ss = sin;
        let mut nhn = nh;
        let mut hdd = hd;
        let mut hh = half;
        let mut nx = u32::from(neox);
        let mut params = [
            (&mut vv as *mut u64).cast::<c_void>(),
            (&mut cc as *mut u64).cast::<c_void>(),
            (&mut ss as *mut u64).cast::<c_void>(),
            (&mut nhn as *mut u32).cast::<c_void>(),
            (&mut hdd as *mut u32).cast::<c_void>(),
            (&mut hh as *mut u32).cast::<c_void>(),
            (&mut nx as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_rope, nh, half.max(32), &mut params) }
    }

    pub(crate) fn evict_kv(
        &self,
        cache: [CuDevicePtr; 2],
        lanes: usize,
        head_dim: usize,
        stride: usize,
        victim: usize,
        end: usize,
    ) -> bool {
        let [mut k, mut v] = cache;
        let (mut lanes, mut head_dim, mut stride, mut victim, mut end) = (
            lanes as u32,
            head_dim as u32,
            stride as u32,
            victim as u32,
            end as u32,
        );
        let mut params = [
            (&mut k as *mut u64).cast(),
            (&mut v as *mut u64).cast(),
            (&mut lanes as *mut u32).cast(),
            (&mut head_dim as *mut u32).cast(),
            (&mut stride as *mut u32).cast(),
            (&mut victim as *mut u32).cast(),
            (&mut end as *mut u32).cast(),
        ];
        unsafe { self.launch(self.fn_kv_evict, lanes.div_ceil(128), 128, &mut params) }
    }

    pub fn launch_kv_write(&self, kc: CuDevicePtr, vc: CuDevicePtr, ki: CuDevicePtr, vi: CuDevicePtr, layer: u32, pos: u32, nhkv: u32, ms: u32, hd: u32) -> bool {
        let mut a = [kc, vc, ki, vi];
        let mut l = layer;
        let mut p = pos;
        let mut nk = nhkv;
        let mut m = ms;
        let mut h = hd;
        let mut params = [
            (&mut a[0] as *mut u64).cast::<c_void>(),
            (&mut a[1] as *mut u64).cast::<c_void>(),
            (&mut a[2] as *mut u64).cast::<c_void>(),
            (&mut a[3] as *mut u64).cast::<c_void>(),
            (&mut l as *mut u32).cast::<c_void>(),
            (&mut p as *mut u32).cast::<c_void>(),
            (&mut nk as *mut u32).cast::<c_void>(),
            (&mut m as *mut u32).cast::<c_void>(),
            (&mut h as *mut u32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_kv_write, nhkv, hd.max(32), &mut params) }
    }

    pub fn launch_flash_decode(&self, out: CuDevicePtr, q: CuDevicePtr, kc: CuDevicePtr, vc: CuDevicePtr, layer: u32, start: u32, seq: u32, nh: u32, nhkv: u32, ms: u32, hd: u32, scale: f32) -> bool {
        let mut o = out;
        let mut qq = q;
        let mut k = kc;
        let mut v = vc;
        let mut l = layer;
        let mut st = start;
        let mut sq = seq;
        let mut n = nh;
        let mut nk = nhkv;
        let mut m = ms;
        let mut h = hd;
        let mut sc = scale * std::f32::consts::LOG2_E;
        let mut params = [
            (&mut o as *mut u64).cast::<c_void>(),
            (&mut qq as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast::<c_void>(),
            (&mut v as *mut u64).cast::<c_void>(),
            (&mut l as *mut u32).cast::<c_void>(),
            (&mut st as *mut u32).cast::<c_void>(),
            (&mut sq as *mut u32).cast::<c_void>(),
            (&mut n as *mut u32).cast::<c_void>(),
            (&mut nk as *mut u32).cast::<c_void>(),
            (&mut m as *mut u32).cast::<c_void>(),
            (&mut h as *mut u32).cast::<c_void>(),
            (&mut sc as *mut f32).cast::<c_void>(),
        ];
        unsafe { self.launch(self.fn_flash_decode, nh, 32, &mut params) }
    }

    pub fn launch_embed(
        &self,
        out: CuDevicePtr,
        w: CuDevicePtr,
        dtype: DType,
        token: u32,
        cols: u32,
        scale: f32,
    ) -> bool {
        self.launch_embed_step(out, w, dtype, token, cols, scale, 0)
    }

    pub(crate) fn launch_embed_step(
        &self,
        out: CuDevicePtr,
        w: CuDevicePtr,
        dtype: DType,
        token: u32,
        cols: u32,
        scale: f32,
        step: CuDevicePtr,
    ) -> bool {
        self.launch_embed_rows(out, w, dtype, token, cols, scale, step, 24, 1)
    }

    pub(crate) fn launch_embed_batch(
        &self, out: CuDevicePtr, w: CuDevicePtr, dtype: DType, cols: u32,
        slots: CuDevicePtr, batch: u32,
    ) -> bool {
        self.launch_embed_rows(out, w, dtype, 0, cols, 1.0, slots, 24, batch)
    }

    pub(crate) fn launch_embed_prefill(
        &self, out: CuDevicePtr, w: CuDevicePtr, dtype: DType, cols: u32,
        device_ids: CuDevicePtr, ids: &[u32],
    ) -> bool {
        unsafe {
            // The previous chunk may still be reading this workspace on the inference stream.
            (self.fns.stream_sync)(self.stream) == CUDA_SUCCESS
                && self.copy_to_device(device_ids, ids.as_ptr().cast(), std::mem::size_of_val(ids))
                && self.launch_embed_rows(out, w, dtype, 0, cols, 1.0, device_ids, 4, ids.len() as u32)
        }
    }

    fn launch_embed_rows(
        &self, out: CuDevicePtr, w: CuDevicePtr, dtype: DType, token: u32,
        cols: u32, scale: f32, step: CuDevicePtr, mut step_stride: u32, batch: u32,
    ) -> bool {
        let f = match dtype {
            DType::F32 => self.fn_embed_f32,
            DType::F16 => self.fn_embed_f16,
            DType::Q8_0 => self.fn_embed_q8,
            DType::Q4_0 => self.fn_embed_q4,
            DType::Q4_K => self.fn_embed_q4k,
            DType::Q5_K => self.fn_embed_q5k,
            DType::Q6_K => self.fn_embed_q6k,
            DType::Q4_1 => self.fn_embed_q41,
            DType::Q5_0 => self.fn_embed_q50,
            DType::Q5_1 => self.fn_embed_q51,
            DType::Q2_K => self.fn_embed_q2k,
            DType::Q3_K => self.fn_embed_q3k,
            DType::IQ4_NL => self.fn_embed_iq4nl,
            DType::IQ4_XS => self.fn_embed_iq4xs,
            DType::MXFP4 => self.fn_embed_mxfp4,
            DType::TQ1_0 => self.fn_embed_tq10,
            DType::TQ2_0 => self.fn_embed_tq20,
            _ => return false,
        };
        let mut oo = out;
        let mut ww = w;
        let mut t = token;
        let mut c = cols;
        let mut sc = scale;
        let mut state = step;
        let mut params = [
            (&mut oo as *mut u64).cast::<c_void>(),
            (&mut ww as *mut u64).cast::<c_void>(),
            (&mut t as *mut u32).cast::<c_void>(),
            (&mut c as *mut u32).cast::<c_void>(),
            (&mut sc as *mut f32).cast::<c_void>(),
            (&mut state as *mut u64).cast(),
            (&mut step_stride as *mut u32).cast(),
        ];
        unsafe { self.launch_grid(f, [cols.div_ceil(256), batch, 1], 256, &mut params) }
    }

    pub(crate) fn argmax_bytes(n: usize) -> usize {
        8 + n.div_ceil(1024) * 8
    }

    pub(crate) fn launch_argmax(&self, out: CuDevicePtr, logits: CuDevicePtr, n: u32) -> bool {
        self.launch_argmax_batch(out, out + 8, logits, n, 1)
    }

    pub(crate) fn launch_argmax_batch(
        &self, id: CuDevicePtr, scratch: CuDevicePtr, logits: CuDevicePtr, n: u32, batch: u32,
    ) -> bool {
        unsafe {
            let tiles = n.div_ceil(1024);
            self.launch_argmax_pass(scratch, logits, n, [tiles, batch, 1], 0, tiles)
                && self.launch_argmax_pass(id, scratch, tiles, [1, batch, 1], 1, tiles)
        }
    }

    pub(crate) fn read_tokens(&self, dst: &mut [u32], from: CuDevicePtr) -> bool {
        unsafe {
            (self.fns.stream_sync)(self.stream) == CUDA_SUCCESS
                && self.fns.dtoh(dst.as_mut_ptr().cast(), from, std::mem::size_of_val(dst)) == CUDA_SUCCESS
        }
    }

    unsafe fn launch_argmax_pass(
        &self,
        mut out: CuDevicePtr,
        mut input: CuDevicePtr,
        mut n: u32,
        grid: [u32; 3],
        mut final_pass: u32,
        mut tiles: u32,
    ) -> bool {
        let mut params = [
            (&mut out as *mut u64).cast(),
            (&mut input as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut final_pass as *mut u32).cast(),
            (&mut tiles as *mut u32).cast(),
        ];
        self.launch_grid(self.fn_argmax, grid, 256, &mut params)
    }

    pub fn finish_argmax(&self, out_id: CuDevicePtr, logits: CuDevicePtr, n: u32) -> Option<u32> {
        if !unsafe { self.launch_argmax_pass(out_id, logits, n, [1, 1, 1], 2, 0) } {
            return None;
        }
        self.read_token(out_id)
    }

    pub(crate) fn read_token(&self, out: CuDevicePtr) -> Option<u32> {
        unsafe {
            let mut best = 0u32;
            if (self.fns.stream_sync)(self.stream) != CUDA_SUCCESS
                || self.fns.dtoh((&mut best as *mut u32).cast(), out, 4) != CUDA_SUCCESS
            {
                return None;
            }
            Some(best)
        }
    }

    pub(crate) fn upload_hidden(&self, dst: CuDevicePtr, src: &[f32]) -> bool {
        unsafe {
            (self.fns.ctx_set)(self.ctx);
            self.synchronize()
                && self.copy_to_device(dst, src.as_ptr().cast(), std::mem::size_of_val(src))
        }
    }

    pub fn finish_logits(&self, dst: &mut [f32], logits: CuDevicePtr) -> bool {
        unsafe {
            (self.fns.ctx_sync)() == CUDA_SUCCESS
                && self.fns.dtoh(dst.as_mut_ptr().cast(), logits, dst.len() * 4) == CUDA_SUCCESS
        }
    }

    pub fn synchronize(&self) -> bool {
        unsafe { (self.fns.ctx_sync)() == CUDA_SUCCESS }
    }

    pub fn try_matmul_vec(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> bool {
        let dtype = w.dtype();
        let rows = w.rows();
        let cols = w.cols();
        if !Self::supports_dtype(dtype) || out.len() < rows || x.len() < cols || rows == 0 || cols == 0 {
            return false;
        }
        if matches!(dtype, DType::Q8_0 | DType::Q4_0) && !cols.is_multiple_of(32) {
            return false;
        }
        if matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K) && !cols.is_multiple_of(256) {
            return false;
        }
        let Some(d_w) = self.get_or_upload_weight(w) else {
            return false;
        };
        let x_bytes = cols * 4;
        let need_x = x_bytes + cols.div_ceil(32) * 40;
        let out_bytes = rows * 4;
        if self.d_x_cap < need_x {
            if self.d_x != 0 {
                self.free_dev(self.d_x, self.d_x_cap);
                self.d_x = 0;
                self.d_x_cap = 0;
            }
            let Some(ptr) = self.alloc_dev(need_x) else {
                return false;
            };
            self.d_x = ptr;
            self.d_x_cap = need_x;
        }
        if self.d_out_cap < out_bytes {
            if self.d_out != 0 {
                self.free_dev(self.d_out, self.d_out_cap);
                self.d_out = 0;
                self.d_out_cap = 0;
            }
            let Some(ptr) = self.alloc_dev(out_bytes) else {
                return false;
            };
            self.d_out = ptr;
            self.d_out_cap = out_bytes;
        }
        unsafe {
            if (self.fns.ctx_set)(self.ctx) != CUDA_SUCCESS {
                return false;
            }
            if !self.copy_to_device(self.d_x, x.as_ptr().cast(), x_bytes) {
                return false;
            }
            let use_q8 = Self::gemv_uses_q8(dtype);
            let d_xq8 = self.d_x + x_bytes as u64;
            if use_q8 && !self.launch_quantize_q8_1(d_xq8, self.d_x, cols as u32) {
                return false;
            }
            if !self.launch_gemv_dev(self.d_out, d_w, dtype, rows, cols, self.d_x, d_xq8, 0) {
                return false;
            }
            if (self.fns.ctx_sync)() != CUDA_SUCCESS
                || self.fns.dtoh(out.as_mut_ptr().cast(), self.d_out, out_bytes) != CUDA_SUCCESS
            {
                return false;
            }
        }
        if let Some(b) = bias {
            for (o, bb) in out[..rows].iter_mut().zip(b.iter()) {
                *o += *bb;
            }
        }
        true
    }
}

pub(crate) struct CudaProfile {
    pos: usize,
    failed: bool,
    stream: CuStream,
    record: unsafe extern "system" fn(*mut c_void, CuStream) -> i32,
    elapsed: unsafe extern "system" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
    destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    sync: unsafe extern "system" fn(CuStream) -> i32,
    events: Vec<*mut c_void>,
    marks: Vec<&'static str>,
    wall: std::time::Instant,
}

impl CudaBackend {
    pub(crate) fn decode_profile(&self, pos: usize, event_count: usize) -> Option<CudaProfile> {
        std::env::var_os("VORTEX_CUDA_PROFILE")?;
        self.stream_profile(pos, event_count)
    }

    pub(crate) fn prefill_profile(&self, pos: usize, event_count: usize) -> Option<CudaProfile> {
        std::env::var_os("VORTEX_CUDA_PROFILE_PREFILL")?;
        self.stream_profile(pos, event_count)
    }

    fn stream_profile(&self, pos: usize, event_count: usize) -> Option<CudaProfile> {
        let create = unsafe {
            self._lib
                .sym::<unsafe extern "system" fn(*mut *mut c_void, u32) -> i32>(b"cuEventCreate\0")
        }?;
        let mut p = CudaProfile {
            pos,
            failed: false,
            stream: self.stream,
            record: unsafe { self._lib.sym(b"cuEventRecord\0") }?,
            elapsed: unsafe { self._lib.sym(b"cuEventElapsedTime\0") }?,
            destroy: unsafe { self._lib.sym(b"cuEventDestroy_v2\0") }?,
            sync: self.fns.stream_sync,
            events: Vec::with_capacity(event_count),
            marks: Vec::with_capacity(event_count),
            wall: std::time::Instant::now(),
        };
        for _ in 0..event_count {
            let mut event = std::ptr::null_mut();
            if unsafe { create(&mut event, 0) } != 0 {
                return None;
            }
            p.events.push(event);
        }
        p.wall = std::time::Instant::now();
        p.mark("start");
        Some(p)
    }
}
impl CudaProfile {
    pub(crate) fn mark(&mut self, name: &'static str) {
        if self.failed
            || self.marks.len() == self.events.len()
            || unsafe { (self.record)(self.events[self.marks.len()], self.stream) } != CUDA_SUCCESS
        {
            self.failed = true;
        } else {
            self.marks.push(name);
        }
    }
    pub(crate) fn report(&self) {
        if self.failed || unsafe { (self.sync)(self.stream) } != CUDA_SUCCESS {
            return;
        }
        let wall = self.wall.elapsed().as_secs_f64() * 1e6;
        let mut totals = std::collections::BTreeMap::new();
        let mut gpu = 0.0;
        for (i, &mark) in self.marks.iter().enumerate().skip(1) {
            let mut ms = 0.;
            if unsafe { (self.elapsed)(&mut ms, self.events[i - 1], self.events[i]) }
                != CUDA_SUCCESS
            {
                return;
            }
            let us = ms as f64 * 1000.;
            gpu += us;
            *totals.entry(mark).or_insert(0.) += us;
        }
        eprintln!(
            "CUDA pos={} wall={wall:.2} us gpu={gpu:.2} us wall-gpu={:.2} us {totals:.2?}",
            self.pos,
            wall - gpu,
        );
    }
}
impl Drop for CudaProfile {
    fn drop(&mut self) {
        for &e in &self.events {
            unsafe { (self.destroy)(e) };
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            if !self.ctx.is_null() {
                (self.fns.ctx_set)(self.ctx);
                if let Some(graphs) = self.batch_decode_graphs.get_mut().take() {
                    graphs.destroy(&self.fns, self.stream);
                }
                if let Some(graph) = self.decode_graph.take() {
                    graph.destroy(&self.fns, self.stream);
                }
                for (_, p) in self.weights.drain() {
                    self.fns.free(p);
                }
                if self.d_x != 0 {
                    self.fns.free(self.d_x);
                }
                if self.d_out != 0 {
                    self.fns.free(self.d_out);
                }
                if !self.stream.is_null() {
                    (self.fns.stream_destroy)(self.stream);
                }
                if let Some(kernels) = self.tensor_cores.take() {
                    (self.fns.mod_unload)(kernels.module);
                }
                if !self.ops_mod.is_null() {
                    (self.fns.mod_unload)(self.ops_mod);
                }
                if !self.gemv_mod.is_null() {
                    (self.fns.mod_unload)(self.gemv_mod);
                }
                (self.fns.ctx_destroy)(self.ctx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequantize_row;

    fn sample(i: usize, seed: usize) -> f32 {
        (((i * 89 + i / 7 + seed * 43) % 257) as f32 - 128.0) / 128.0
    }

    fn test_cuda() -> Option<CudaBackend> {
        let cuda = CudaBackend::try_init();
        assert!(
            cuda.is_some() || std::env::var_os("VORTEX_CUDA_TEST_MMA").is_none(),
            "CUDA backend required"
        );
        cuda
    }

    fn download_q8(cuda: &CudaBackend, ptr: CuDevicePtr, count: usize) -> Vec<u8> {
        let mut bytes = vec![0; count / 32 * 40];
        assert!(cuda.synchronize());
        assert_eq!(
            unsafe { cuda.fns.dtoh(bytes.as_mut_ptr().cast(), ptr, bytes.len()) },
            CUDA_SUCCESS
        );
        bytes
    }

    fn check_q8(bytes: &[u8], expected: &[f32]) {
        for (data, values) in bytes.as_chunks::<40>().0.iter().zip(expected.as_chunks::<32>().0) {
            let d = f32::from_le_bytes(data[..4].try_into().unwrap());
            let sum = f32::from_le_bytes(data[4..8].try_into().unwrap());
            let max = values.iter().map(|x| x.abs()).fold(0.0, f32::max);
            assert!((d - max / 127.0).abs() <= 2e-7);
            let mut codes_sum = 0;
            for (code, value) in data[8..].iter().zip(values) {
                let code = *code as i8;
                codes_sum += i32::from(code);
                assert!((f32::from(code) * d - value).abs() <= d * 0.5002 + 3e-6);
            }
            assert!((codes_sum as f32 * d - sum).abs() <= 5e-6);
        }
    }

    #[test]
    fn decode_rmsnorm_q8_matches_cpu() {
        let Some(mut cuda) = test_cuda() else { return };
        const EPS: f32 = 1e-6;
        let mut max_error = 0.0f32;
        for (n, batch, in_place) in [(32, 1, false), (160, 2, true), (1536, 3, false)] {
            let input: Vec<_> = (0..n * batch)
                .map(|i| {
                    if i < n && batch > 1 {
                        0.0
                    } else {
                        sample(i, 0)
                    }
                })
                .collect();
            let weights: Vec<_> = (0..n).map(|i| sample(i, 3)).collect();
            let x = cuda.upload_f32_vec(&input).unwrap();
            let w = cuda.upload_f32_vec(&weights).unwrap();
            let out = if in_place {
                x
            } else {
                cuda.alloc_dev(n * batch * 4).unwrap()
            };
            let q8 = cuda.alloc_dev(n * batch / 32 * 40).unwrap();
            assert!(cuda.launch_rmsnorm_q8_1(out, q8, x, w, n as u32, EPS, batch as u32));
            let mut actual = vec![0.0; n * batch];
            assert!(cuda.finish_logits(&mut actual, out));
            let mut expected = Vec::with_capacity(actual.len());
            for values in input.chunks_exact(n) {
                let ms = values.iter().map(|x| x * x).sum::<f32>() / n as f32;
                expected.extend(
                    values
                        .iter()
                        .zip(&weights)
                        .map(|(x, w)| x * (ms + EPS).sqrt().recip() * w),
                );
            }
            for (got, want) in actual.iter().zip(&expected) {
                let err = (got - want).abs();
                max_error = max_error.max(err);
                assert!(err <= 2e-6, "{got} vs {want}");
            }
            check_q8(&download_q8(&cuda, q8, n * batch), &expected);
        }
        eprintln!("RMSNorm vs CPU max absolute error = {max_error:.8}");
    }

    fn quantized_weights(dtype: DType, rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        use crate::quant::f32_to_f16_scalar;
        let mut weights: Vec<_> = (0..rows * dtype.row_bytes(cols))
            .map(|i| ((i * 149 + i / 11 + seed * 13) & 255) as u8)
            .collect();
        let scale = f32_to_f16_scalar(0.008).to_le_bytes();
        let min = f32_to_f16_scalar(0.001).to_le_bytes();
        for block in weights.chunks_exact_mut(dtype.type_bytes()) {
            match dtype {
                DType::Q4_K | DType::Q5_K => block[..4].copy_from_slice(&[0x31, 0x14, 0x1d, 0x10]),
                DType::Q6_K => block[208..210].copy_from_slice(&[0xb1, 0x0c]),
                DType::Q8_0 | DType::Q5_0 | DType::IQ4_NL | DType::IQ4_XS => {
                    block[..2].copy_from_slice(&scale)
                }
                DType::Q4_1 | DType::Q5_1 => {
                    block[..2].copy_from_slice(&scale);
                    block[2..4].copy_from_slice(&min);
                }
                DType::Q2_K => {
                    block[80..82].copy_from_slice(&scale);
                    block[82..84].copy_from_slice(&min);
                }
                DType::Q3_K => block[108..110].copy_from_slice(&scale),
                DType::MXFP4 => block[0] = 127,
                DType::TQ1_0 => block[52..54].copy_from_slice(&scale),
                DType::TQ2_0 => block[64..66].copy_from_slice(&scale),
                _ => unreachable!(),
            }
        }
        weights
    }

    fn lattice_input(cols: usize) -> Vec<f32> {
        (0..cols)
            .map(|i| {
                let lane = i % 32;
                let code = if lane == 0 {
                    127
                } else if lane == 1 {
                    -127
                } else {
                    ((i * 37 + i / 32 * 19 + 11) % 255) as i32 - 127
                };
                code as f32 / 127.0
            })
            .collect()
    }

    fn max_abs_error(actual: &[f32], reference: &[f32]) -> f32 {
        actual
            .iter()
            .zip(reference)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0f32, |m, err| {
                if m.is_nan() || err.is_nan() {
                    f32::NAN
                } else {
                    m.max(err)
                }
            })
    }

    #[test]
    fn extra_quantized_gemv_matches_cpu() {
        use crate::backend::CpuBackend;
        use crate::types::TensorMeta;
        use std::sync::Arc;

        let Some(mut cuda) = test_cuda() else { return };
        let formats = [
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q2_K,
            DType::Q3_K,
            DType::IQ4_NL,
            DType::IQ4_XS,
            DType::MXFP4,
            DType::TQ1_0,
            DType::TQ2_0,
        ];
        let mut cpu = CpuBackend::new(1);
        let mut keepalive = Vec::new();
        for (rows, cols) in [(64usize, 256usize), (128, 512)] {
            let input = lattice_input(cols);
            let bias: Vec<_> = (0..rows)
                .map(|i| if i % 2 == 0 { 0.125 } else { -0.375 })
                .collect();
            for (fi, dtype) in formats.into_iter().enumerate() {
                let weights = quantized_weights(dtype, rows, cols, 91 + fi + rows);
                let bytes = weights.len();
                let weights = Arc::new(weights);
                keepalive.push(weights.clone());
                let tensor = TensorView::new(
                    TensorMeta {
                        name: dtype.name().into(),
                        dims: vec![cols as u64, rows as u64],
                        dtype,
                        offset: 0,
                    },
                    weights,
                    0,
                    bytes,
                );
                let mut reference = vec![f32::NAN; rows];
                cpu.matmul_vec(&mut reference, &tensor, &input, Some(&bias))
                    .unwrap();
                let mut actual = vec![f32::NAN; rows];
                assert!(
                    cuda.try_matmul_vec(&mut actual, &tensor, &input, Some(&bias)),
                    "{} CUDA dispatch failed",
                    dtype.name()
                );
                let max_error = max_abs_error(&actual, &reference);
                if max_error >= 1e-3 {
                    eprintln!(
                        "CUDA {} {rows}x{cols} mismatch actual={:?} reference={:?}",
                        dtype.name(),
                        &actual[..4],
                        &reference[..4]
                    );
                }
                assert!(
                    max_error < 1e-3,
                    "CUDA {} {rows}x{cols}: max_abs_err {max_error}",
                    dtype.name()
                );

                let batch = 4usize;
                let token_scales = [1.0, 0.5, 2.0, 0.25];
                let batch_input: Vec<_> = token_scales
                    .into_iter()
                    .flat_map(|scale| input.iter().map(move |&v| v * scale))
                    .collect();
                let mut batch_reference = vec![f32::NAN; batch * rows];
                for (token, x) in batch_input.chunks_exact(cols).enumerate() {
                    cpu.matmul_vec(
                        &mut batch_reference[token * rows..(token + 1) * rows],
                        &tensor,
                        x,
                        Some(&bias),
                    )
                    .unwrap();
                }
                let d_w = cuda.get_or_upload_weight(&tensor).unwrap();
                let d_x = cuda.upload_f32_vec(&batch_input).unwrap();
                let d_bias = cuda.upload_f32_vec(&bias).unwrap();
                let d_out = cuda.alloc_dev(batch * rows * size_of::<f32>()).unwrap();
                let q8 = cuda
                    .alloc_dev(batch * (cols / 32) * 40)
                    .unwrap();
                assert!(cuda.launch_quantize_q8_1_batch(q8, d_x, cols as u32, batch as u32));
                assert!(cuda.launch_dp4a_gemm(
                    d_out,
                    d_w,
                    dtype,
                    rows,
                    cols,
                    q8,
                    d_bias,
                    batch as u32
                ));
                let mut batch_actual = vec![f32::NAN; batch * rows];
                unsafe {
                    assert_eq!((cuda.fns.ctx_sync)(), CUDA_SUCCESS);
                    assert_eq!(
                        cuda.fns.dtoh(
                            batch_actual.as_mut_ptr().cast(),
                            d_out,
                            batch_actual.len() * size_of::<f32>()
                        ),
                        CUDA_SUCCESS
                    );
                }
                let batch_error = max_abs_error(&batch_actual, &batch_reference);
                assert!(
                    batch_error < 1e-3,
                    "CUDA batch {} {rows}x{cols}: max_abs_err {batch_error}",
                    dtype.name()
                );

                let d_embed = cuda.alloc_dev(cols * size_of::<f32>()).unwrap();
                assert!(cuda.launch_embed(d_embed, d_w, dtype, 1, cols as u32, 1.0));
                let mut embedded = vec![f32::NAN; cols];
                assert!(cuda.finish_logits(&mut embedded, d_embed));
                let mut expected_embed = vec![0.0; cols];
                let row_bytes = dtype.row_bytes(cols);
                dequantize_row(
                    dtype,
                    &tensor.data()[row_bytes..2 * row_bytes],
                    &mut expected_embed,
                )
                .unwrap();
                let embed_error = max_abs_error(&embedded, &expected_embed);
                assert!(
                    embed_error < 1e-6,
                    "CUDA embed {} {rows}x{cols}: max_abs_err {embed_error}",
                    dtype.name()
                );
                eprintln!(
                    "CUDA {} {rows}x{cols} max_abs_err {max_error:.8} batch {batch_error:.8} embed {embed_error:.8}",
                    dtype.name()
                );
            }
        }
    }

    #[test]
    fn decode_fused_qkv_matches_cpu() {
        use crate::types::TensorMeta;
        use std::sync::Arc;
        let Some(mut cuda) = test_cuda() else { return };
        let rows = [37, 7, 7];
        let mut max_error = 0.0f32;
        for cols in [256, 768, 1536, 8960] {
            let input: Vec<_> = (0..cols).map(|i| sample(i, 2)).collect();
            let x = cuda.upload_f32_vec(&input).unwrap();
            let q8 = cuda.alloc_dev(cols / 32 * 40).unwrap();
            assert!(cuda.launch_quantize_q8_1(q8, x, cols as u32));
            let q8_bytes = download_q8(&cuda, q8, cols);
            check_q8(&q8_bytes, &input);
            let quantized_input: Vec<_> = q8_bytes
                .as_chunks::<40>().0.iter()
                .flat_map(|block| {
                    let d = f32::from_le_bytes(block[..4].try_into().unwrap());
                    block[8..].iter().map(move |&code| (code as i8) as f32 * d)
                })
                .collect();

            for dtypes in [
                [DType::Q4_K; 3],
                [DType::Q4_K, DType::Q6_K, DType::Q6_K],
                [DType::Q5_K, DType::Q4_K, DType::Q6_K],
                [DType::Q5_K; 3],
            ] {
                let tensors = std::array::from_fn(|i| {
                    let bytes = quantized_weights(dtypes[i], rows[i], cols, i);
                    let len = bytes.len();
                    TensorView::new(
                        TensorMeta {
                            name: String::new(),
                            dims: vec![cols as u64, rows[i] as u64],
                            dtype: dtypes[i],
                            offset: 0,
                        },
                        Arc::new(bytes),
                        0,
                        len,
                    )
                });
                let weights = tensors.each_ref().map(|w| {
                    let ptr = cuda.alloc_dev(w.n_bytes()).unwrap();
                    assert!(cuda.htod_bytes(ptr, w.data()));
                    ptr
                });
                let out = rows.map(|n| cuda.alloc_dev(n * 4).unwrap());
                let biases = rows.map(|n| (0..n).map(|i| sample(i, 4)).collect::<Vec<_>>());
                let b = biases.each_ref().map(|v| cuda.upload_f32_vec(v).unwrap());
                assert!(CudaBackend::qkv_k_compatible(tensors.each_ref(), weights));
                assert!(cuda.launch_qkv_k(out, weights, b, tensors.each_ref(), q8));
                for i in 0..3 {
                    let mut fused = vec![0.0; rows[i]];
                    assert!(cuda.finish_logits(&mut fused, out[i]));
                    assert!(cuda.launch_gemv_dev(
                        out[i], weights[i], dtypes[i], rows[i], cols, x, q8, b[i]
                    ));
                    let mut single = vec![0.0; rows[i]];
                    assert!(cuda.finish_logits(&mut single, out[i]));
                    let mut dequantized = vec![0.0; cols];
                    for (r, bytes) in tensors[i]
                        .data()
                        .chunks_exact(tensors[i].row_bytes())
                        .enumerate()
                    {
                        dequantize_row(dtypes[i], bytes, &mut dequantized).unwrap();
                        let expected = dequantized
                            .iter()
                            .zip(&quantized_input)
                            .map(|(&w, &x)| f64::from(w) * f64::from(x))
                            .sum::<f64>() as f32
                            + biases[i][r];
                        for got in [fused[r], single[r]] {
                            let err = (got - expected).abs();
                            max_error = max_error.max(err);
                            assert!(err <= 3e-4 + expected.abs() * 2e-6, "{got} vs {expected}");
                        }
                    }
                }
            }
        }
        eprintln!("QKV/GEMV vs CPU max absolute error = {max_error:.8}");
    }

    #[test]
    fn decode_q8_gemv_matches_cpu() {
        let Some(mut cuda) = test_cuda() else { return };
        let dtype = DType::Q8_0;
        let mut max_error = 0.0f32;
        for (rows, cols) in [(5, 160), (1537, 1536)] {
            let input: Vec<_> = (0..cols).map(|i| sample(i, 2)).collect();
            let weights = quantized_weights(dtype, rows, cols, 0);
            let x = cuda.upload_f32_vec(&input).unwrap();
            let q8 = cuda.alloc_dev(cols / 32 * 40).unwrap();
            let w = cuda.alloc_dev(weights.len()).unwrap();
            let bias: Vec<_> = (0..rows).map(|i| sample(i, 4)).collect();
            let out = cuda.upload_f32_vec(&bias).unwrap();
            assert!(cuda.htod_bytes(w, &weights));
            assert!(cuda.launch_quantize_q8_1(q8, x, cols as u32));
            let q8_bytes = download_q8(&cuda, q8, cols);
            let quantized: Vec<_> = q8_bytes
                .as_chunks::<40>()
                .0
                .iter()
                .flat_map(|block| {
                    let d = f32::from_le_bytes(block[..4].try_into().unwrap());
                    block[8..].iter().map(move |&q| f32::from(q as i8) * d)
                })
                .collect();
            assert!(cuda.launch_gemv_dev(out, w, dtype, rows, cols, x, q8, out));
            let mut actual = vec![0.0; rows];
            assert!(cuda.finish_logits(&mut actual, out));
            let mut decoded = vec![0.0; cols];
            for (row, raw) in weights.chunks_exact(dtype.row_bytes(cols)).enumerate() {
                dequantize_row(dtype, raw, &mut decoded).unwrap();
                let dot: f32 = decoded.iter().zip(&quantized).map(|(w, x)| w * x).sum();
                let expected = dot + bias[row];
                let error = (actual[row] - expected).abs();
                max_error = max_error.max(error);
                assert!(
                    error < 1e-4,
                    "{rows}x{cols} row {row}: {} vs {expected}",
                    actual[row]
                );
            }
        }
        eprintln!("Q8_0 GEMV with residual vs CPU max absolute error = {max_error:.8}");
    }


    #[test]
    fn decode_q5k_embed_and_prefill_match_cpu() {
        let Some(mut cuda) = test_cuda() else { return };
        let rows = 5;
        let cols = 512;
        let weights = quantized_weights(DType::Q5_K, rows, cols, 9);
        let w = cuda.alloc_dev(weights.len()).unwrap();
        assert!(cuda.htod_bytes(w, &weights));

        let embedded = cuda.alloc_dev(cols * 4).unwrap();
        assert!(cuda.launch_embed(embedded, w, DType::Q5_K, 2, cols as u32, 1.0));
        let mut actual_embed = vec![0.0; cols];
        assert!(cuda.finish_logits(&mut actual_embed, embedded));
        let mut expected_embed = vec![0.0; cols];
        dequantize_row(DType::Q5_K, &weights[2 * DType::Q5_K.row_bytes(cols)..3 * DType::Q5_K.row_bytes(cols)], &mut expected_embed).unwrap();
        let embed_err = actual_embed.iter().zip(&expected_embed).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        assert!(embed_err < 1e-6, "q5_k embed max error {embed_err}");

        let input: Vec<_> = (0..cols).map(|i| sample(i, 12)).collect();
        let x = cuda.upload_f32_vec(&input).unwrap();
        let q8_stride = cols / 32 * 40;
        let q8 = cuda.alloc_dev(q8_stride * 8).unwrap();
        assert!(cuda.htod_bytes(q8, &vec![0; q8_stride * 8]));
        assert!(cuda.launch_quantize_q8_1(q8, x, cols as u32));
        let out = cuda.alloc_dev(rows * 8 * 4).unwrap();
        assert!(cuda.launch_gemm8_dev(out, w, DType::Q5_K, rows, cols, x, q8, 0));
        let mut batch = vec![0.0; rows * 8];
        assert!(cuda.finish_logits(&mut batch, out));
        let q8_bytes = download_q8(&cuda, q8, cols);
        let quantized_input: Vec<_> = q8_bytes.as_chunks::<40>().0.iter().flat_map(|block| {
            let d = f32::from_le_bytes(block[..4].try_into().unwrap());
            block[8..].iter().map(move |&code| (code as i8) as f32 * d)
        }).collect();
        let mut dequantized = vec![0.0; cols];
        let mut max_error = 0.0f32;
        for (r, bytes) in weights.chunks_exact(DType::Q5_K.row_bytes(cols)).take(rows).enumerate() {
            dequantize_row(DType::Q5_K, bytes, &mut dequantized).unwrap();
            let expected = dequantized.iter().zip(&quantized_input).map(|(&w,&x)| f64::from(w)*f64::from(x)).sum::<f64>() as f32;
            let err = (batch[r] - expected).abs();
            max_error = max_error.max(err);
            assert!(err < 3e-4 + expected.abs() * 2e-6, "row {r}: {} vs {expected}", batch[r]);
        }
        eprintln!("Q5_K embed/prefill max errors = {embed_err:.8}/{max_error:.8}");
    }

    #[test]
    fn flash_decode_fp16_q8_matches_cpu() {
        use crate::quant::{f16_to_f32_scalar, f32_to_f16_scalar};
        let Some(mut cuda) = test_cuda() else { return };
        let (heads, kv_heads, max_seq) = (4, 2, 192);
        let mut max_error = 0.0f32;
        for head_dim in [64, 128] {
            let q: Vec<_> = (0..heads * head_dim).map(|i| sample(i, 1)).collect();
            let length = kv_heads * max_seq * head_dim;
            let k: Vec<_> = (0..length)
                .map(|i| f32_to_f16_scalar(sample(i, 2)))
                .collect();
            let v: Vec<_> = (0..length)
                .map(|i| f32_to_f16_scalar(sample(i, 3)))
                .collect();
            let d_q = cuda.upload_f32_vec(&q).unwrap();
            let [d_k, d_v] = [&k, &v].map(|data| {
                let ptr = cuda.alloc_dev(data.len() * 2).unwrap();
                let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                assert!(cuda.htod_bytes(ptr, &bytes));
                ptr
            });
            let out = cuda.alloc_dev(q.len() * 4).unwrap();
            let q8 = cuda.alloc_dev(q.len() / 32 * 40).unwrap();
            let step = cuda.alloc_dev(8).unwrap();
            let scale = (head_dim as f32).sqrt().recip();
            for (seq, window, use_step) in [(1u32, 0, false), (128, 0, true), (181, 51, true)] {
                let start = if window == 0 { 0 } else { seq - window };
                let state = if use_step {
                    let mut bytes = [0; 8];
                    bytes[4..8].copy_from_slice(&(seq - 1).to_le_bytes());
                    assert!(cuda.htod_bytes(step, &bytes));
                    step
                } else {
                    0
                };
                assert!(cuda.launch_flash_decode_step_f16(
                    out,
                    d_q,
                    d_k,
                    d_v,
                    0,
                    if use_step { 0 } else { start },
                    if use_step { 1 } else { seq },
                    heads as u32,
                    kv_heads as u32,
                    max_seq as u32,
                    head_dim as u32,
                    scale,
                    state,
                    window,
                    q8,
                ));
                let mut actual = vec![0.0; q.len()];
                assert!(cuda.finish_logits(&mut actual, out));
                let mut expected = vec![0.0; actual.len()];
                for h in 0..heads {
                    let kv_head = h / (heads / kv_heads);
                    let q = &q[h * head_dim..(h + 1) * head_dim];
                    let kv_offset = |pos| (kv_head * max_seq + pos) * head_dim;
                    let scores: Vec<_> = (start as usize..seq as usize)
                        .map(|pos| {
                            q.iter()
                                .zip(&k[kv_offset(pos)..])
                                .map(|(&q, &k)| q * f16_to_f32_scalar(k))
                                .sum::<f32>()
                                * scale
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let probs: Vec<_> = scores.iter().map(|&s| (s - max).exp()).collect();
                    let sum = probs.iter().sum::<f32>();
                    for (i, prob) in probs.iter().enumerate() {
                        let pos = start as usize + i;
                        for j in 0..head_dim {
                            expected[h * head_dim + j] +=
                                prob / sum * f16_to_f32_scalar(v[kv_offset(pos) + j]);
                        }
                    }
                }
                for (got, want) in actual.iter().zip(&expected) {
                    let err = (got - want).abs();
                    max_error = max_error.max(err);
                    assert!(
                        err <= 2e-6,
                        "head dim {head_dim}, seq {seq}: {got} vs {want}"
                    );
                }
                check_q8(&download_q8(&cuda, q8, q.len()), &expected);
            }
        }
        eprintln!("Flash decode vs CPU max absolute error = {max_error:.8}");
    }

    #[test]
    fn flash_prefill_tiled_matches_cpu() {
        use crate::quant::{f16_to_f32_scalar, f32_to_f16_scalar};

        let Some(mut cuda) = test_cuda() else { return };
        let mut max_error = 0.0f32;
        for (hd, nh, nhkv) in [(64, 12, 2), (128, 16, 8), (128, 16, 1), (256, 8, 2), (96, 12, 2)] {
            let ms = 587;
            let layer = 1;
            let scale = (hd as f32).sqrt().recip();
            let cache_len = (layer + 1) * nhkv * ms * hd;
            let make_cache = |seed| {
                (0..cache_len)
                    .map(|i| f32_to_f16_scalar(sample(i, seed)))
                    .collect::<Vec<_>>()
            };
            let k = make_cache(4);
            let v = make_cache(7);
            let [d_k, d_v] = [&k, &v].map(|cache| {
                let bytes: Vec<_> = cache.iter().flat_map(|x| x.to_le_bytes()).collect();
                let ptr = cuda.alloc_dev(bytes.len()).unwrap();
                assert!(cuda.htod_bytes(ptr, &bytes));
                ptr
            });
            let k: Vec<_> = k.into_iter().map(f16_to_f32_scalar).collect();
            let v: Vec<_> = v.into_iter().map(f16_to_f32_scalar).collect();
            let query: Vec<_> = (0..512 * nh * hd).map(|i| 3.0 * sample(i, 11)).collect();
            let d_q = cuda.upload_f32_vec(&query).unwrap();
            let d_out = cuda.alloc_dev(query.len() * 4).unwrap();
            let cases: &[(usize, usize, usize)] = if hd == 96 {
                &[(65, 19, 33)]
            } else {
                &[(64, 0, 0), (65, 19, 1), (256, 37, 67), (257, 19, 0), (512, 75, 113)]
            };
            for &(batch, start, window) in cases {
                assert!(cuda.launch_flash_prefill_f16(
                    d_out, d_q, d_k, d_v, layer as u32, start as u32, nh as u32, nhkv as u32,
                    ms as u32, hd as u32, scale, batch as u32, window as u32,
                ));
                let mut output = vec![0.0; batch * nh * hd];
                assert!(cuda.finish_logits(&mut output, d_out));
                let mut scores = Vec::with_capacity(ms);
                let mut expected = vec![0.0; hd];
                for (token, (q, actual)) in query.chunks_exact(nh * hd)
                    .zip(output.chunks_exact(nh * hd)).enumerate()
                {
                    let end = start + token + 1;
                    let begin = if window == 0 { 0 } else { end.saturating_sub(window) };
                    for (head, (q, actual)) in q.chunks_exact(hd).zip(actual.chunks_exact(hd)).enumerate() {
                        let kv_head = layer * nhkv + head / (nh / nhkv);
                        let begin = (kv_head * ms + begin) * hd;
                        let end = (kv_head * ms + end) * hd;
                        scores.clear();
                        scores.extend(k[begin..end].chunks_exact(hd).map(|k| {
                            q.iter().zip(k).map(|(q, k)| q * k).sum::<f32>() * scale
                        }));
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0;
                        expected.fill(0.0);
                        for (score, v) in scores.iter().zip(v[begin..end].chunks_exact(hd)) {
                            let p = (score - max).exp();
                            sum += p;
                            for (o, v) in expected.iter_mut().zip(v) {
                                *o += p * v;
                            }
                        }
                        for (&got, want) in actual.iter().zip(&expected) {
                            let error = (got - want / sum).abs();
                            max_error = max_error.max(error);
                            assert!(error < 2e-3, "hd={hd}, batch={batch}, token={token}, head={head}: error={error}");
                        }
                    }
                }
            }
            for ptr in [d_q, d_out] {
                cuda.free_dev(ptr, query.len() * 4);
            }
            for ptr in [d_k, d_v] {
                cuda.free_dev(ptr, cache_len * 2);
            }
        }
        eprintln!("Flash prefill vs CPU max absolute error = {max_error:.6}");
    }

    #[test]
    fn tensor_core_gemm_matches_cpu() {
        let Some(mut cuda) = CudaBackend::try_init().filter(|cuda| cuda.tensor_cores.is_some())
        else {
            assert!(
                std::env::var_os("VORTEX_CUDA_TEST_MMA").is_none(),
                "Tensor Core CUDA backend required"
            );
            return;
        };
        check_tensor_core_gemm(&mut cuda, 32, 256, &[32, 64]);
        check_tensor_core_gemm(&mut cuda, 65, 256, &[32, 64]);
        check_tensor_core_gemm(&mut cuda, 35, 512, &[1, 5, 16, 31, 32, 33, 63, 64]);
        check_tensor_core_gemm(&mut cuda, 35, 4096, &[5, 64]);
        check_tensor_core_gemm(&mut cuda, 4101, 256, &[32, 64, 129]);
        check_tensor_core_gemm(&mut cuda, 35, 256, &[65, 127, 128, 129, 256, 512]);
        check_tensor_core_gemm(&mut cuda, 35, 4096, &[65, 128, 256, 512]);
    }

    fn check_tensor_core_gemm(
        cuda: &mut CudaBackend,
        rows: usize,
        cols: usize,
        token_counts: &[u32],
    ) {
        let (stride, capacity) = (cols + 256, *token_counts.iter().max().unwrap() as usize);
        let input: Vec<f32> = (0..capacity * stride)
            .map(|i| (((i * 89 + i / 7) % 257) as f32 - 128.0) / 128.0)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|i| i as f32 / 64.0).collect();
        let d_input = cuda.upload_f32_vec(&input).unwrap();
        let d_half = cuda.alloc_dev(cols * capacity * 2).unwrap();
        assert!(cuda.cast_tensor_input(
            d_half,
            d_input,
            cols as u32,
            stride as u32,
            capacity as u32
        ));
        let d_bias = cuda.upload_f32_vec(&bias).unwrap();
        let d_out = cuda.alloc_dev(rows * capacity * 4).unwrap();
        let scratch_bytes = cuda.tensor_gemm_scratch_bytes(rows, cols, capacity);
        let scratch = if scratch_bytes > 0 {
            cuda.alloc_dev(scratch_bytes).unwrap()
        } else {
            0
        };
        let mut row = vec![0.0; cols];
        for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::Q8_0] {
            assert!(CudaBackend::supports_prefill_matrix(dtype, cols, true));
            let row_bytes = dtype.row_bytes(cols);
            let weights = quantized_weights(dtype, rows, cols, 0);
            let d_weights = cuda.alloc_dev(weights.len()).unwrap();
            assert!(cuda.htod_bytes(d_weights, &weights));
            let packed = cuda
                .alloc_dev(CudaBackend::tensor_weight_bytes(dtype, rows, cols))
                .unwrap();
            assert!(cuda.pack_tensor_weight(packed, d_weights, dtype, rows as u32, cols as u32));
            let rolling = (rows > 64).then(|| {
                let bytes = CudaBackend::tensor_weight_bytes(dtype, if rows < 128 { 64 } else { 2048 }, cols);
                (cuda.alloc_dev(bytes).unwrap(), bytes)
            });
            let mut expected = vec![0.0; rows * capacity];
            for (r, weights) in weights.chunks_exact(row_bytes).enumerate() {
                dequantize_row(dtype, weights, &mut row).unwrap();
                for t in 0..capacity {
                    let dot = row
                        .iter()
                        .zip(&input[t * stride..])
                        .map(|(w, x)| w * x)
                        .sum::<f32>();
                    expected[t * rows + r] = dot;
                }
            }
            let residual: Vec<f32> = (0..rows * capacity).map(|i| sample(i, 10)).collect();
            let residual_bytes =
                unsafe { std::slice::from_raw_parts(residual.as_ptr().cast(), residual.len() * 4) };
            let mut max_error = 0.0f32;
            for &tokens in token_counts {
                let scratch = if tokens >= 128 { 0 } else { scratch };
                for (bias_ptr, add_residual) in [(0, false), (d_bias, false), (0, true)] {
                    if add_residual {
                        assert!(cuda.htod_bytes(d_out, residual_bytes));
                    }
                    assert!(cuda.launch_tensor_gemm(
                        d_out, scratch, packed, dtype, rows as u32, cols as u32,
                        d_half, tokens, bias_ptr, add_residual,
                    ));
                    let mut actual = vec![0.0; rows * tokens as usize];
                    assert!(cuda.finish_logits(&mut actual, d_out));
                    if let Some(rolling) = rolling {
                        if add_residual {
                            assert!(cuda.htod_bytes(d_out, residual_bytes));
                        }
                        assert!(cuda.launch_tensor_gemm_with_pack(
                            d_out, scratch, 0, Some(rolling), d_weights, dtype, rows as u32, cols as u32,
                            d_half, tokens, bias_ptr, add_residual,
                        ));
                        let mut unpacked = vec![0.0; actual.len()];
                        assert!(cuda.finish_logits(&mut unpacked, d_out));
                        assert_eq!(actual, unpacked, "{dtype:?}, {rows}x{cols}, {tokens} tokens");
                    }
                    for (i, (got, expected)) in actual.into_iter().zip(&expected).enumerate() {
                        let want = expected + if add_residual {
                            residual[i]
                        } else if bias_ptr != 0 {
                            bias[i % rows]
                        } else {
                            0.0
                        };
                        let error = (got - want).abs();
                        max_error = max_error.max(error);
                        // Q5_K and Q6_K also round their dequantized values to FP16.
                        // Their rounding error grows more on long K reductions.
                        let tolerance = if matches!(dtype, DType::Q5_K | DType::Q6_K)
                            && cols > 512 && tokens > 64
                        {
                            0.02
                        } else {
                            0.012
                        };
                        assert!(
                            error <= tolerance + want.abs() * 0.001,
                            "{dtype:?}, {tokens} tokens, output {i}: {got} vs {want}",
                        );
                    }
                }
            }
            eprintln!(
                "{dtype:?} Tensor Core {rows}x{cols} vs CPU max absolute error = {max_error:.6}"
            );
        }
    }
}
