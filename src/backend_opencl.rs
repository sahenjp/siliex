// Kernel launches use explicit buffer addresses, dimensions, and strides.
#![allow(clippy::too_many_arguments)]

use crate::dynlib::DynLib;
use crate::types::{DType, TensorView};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};

type ClInt = i32;
type ClUint = u32;
type ClUlong = u64;
type ClPlatform = *mut c_void;
type ClDevice = *mut c_void;
type ClContext = *mut c_void;
type ClQueue = *mut c_void;
type ClMem = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClEvent = *mut c_void;
type ClGetEventProfilingInfo =
    unsafe extern "system" fn(ClEvent, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
type ClReleaseEvent = unsafe extern "system" fn(ClEvent) -> ClInt;

type ClGetPlatformIDs = unsafe extern "system" fn(ClUint, *mut ClPlatform, *mut ClUint) -> ClInt;
type ClGetDeviceIDs =
    unsafe extern "system" fn(ClPlatform, ClUlong, ClUint, *mut ClDevice, *mut ClUint) -> ClInt;
type ClGetKernelWorkGroupInfo =
    unsafe extern "system" fn(ClKernel, ClDevice, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
type ClGetDeviceInfo =
    unsafe extern "system" fn(ClDevice, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
type ClCreateContext = unsafe extern "system" fn(
    *const c_void,
    ClUint,
    *const ClDevice,
    *mut c_void,
    *mut c_void,
    *mut ClInt,
) -> ClContext;
type ClReleaseContext = unsafe extern "system" fn(ClContext) -> ClInt;
type ClCreateCommandQueue =
    unsafe extern "system" fn(ClContext, ClDevice, ClUlong, *mut ClInt) -> ClQueue;
type ClReleaseCommandQueue = unsafe extern "system" fn(ClQueue) -> ClInt;
type ClCreateBuffer =
    unsafe extern "system" fn(ClContext, ClUlong, usize, *mut c_void, *mut ClInt) -> ClMem;
type ClReleaseMemObject = unsafe extern "system" fn(ClMem) -> ClInt;
type ClCreateProgramWithSource = unsafe extern "system" fn(
    ClContext,
    ClUint,
    *const *const c_char,
    *const usize,
    *mut ClInt,
) -> ClProgram;
type ClBuildProgram = unsafe extern "system" fn(
    ClProgram,
    ClUint,
    *const ClDevice,
    *const c_char,
    *mut c_void,
    *mut c_void,
) -> ClInt;
type ClGetProgramBuildInfo =
    unsafe extern "system" fn(ClProgram, ClDevice, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
type ClReleaseProgram = unsafe extern "system" fn(ClProgram) -> ClInt;
type ClCreateKernel = unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel;
type ClReleaseKernel = unsafe extern "system" fn(ClKernel) -> ClInt;
type ClSetKernelArg = unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt;
type ClEnqueueWriteBuffer = unsafe extern "system" fn(
    ClQueue,
    ClMem,
    ClUint,
    usize,
    usize,
    *const c_void,
    ClUint,
    *const c_void,
    *mut c_void,
) -> ClInt;
type ClEnqueueReadBuffer = unsafe extern "system" fn(
    ClQueue,
    ClMem,
    ClUint,
    usize,
    usize,
    *mut c_void,
    ClUint,
    *const c_void,
    *mut c_void,
) -> ClInt;
type ClEnqueueMigrateMemObjects = unsafe extern "system" fn(
    ClQueue,
    ClUint,
    *const ClMem,
    ClUlong,
    ClUint,
    *const ClEvent,
    *mut ClEvent,
) -> ClInt;

type ClEnqueueNDRangeKernel = unsafe extern "system" fn(
    ClQueue,
    ClKernel,
    ClUint,
    *const usize,
    *const usize,
    *const usize,
    ClUint,
    *const c_void,
    *mut c_void,
) -> ClInt;

const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1;
const CL_PROFILING_COMMAND_START: u32 = 0x1282;
const CL_PROFILING_COMMAND_END: u32 = 0x1283;

type ProfileTimes = HashMap<usize, (usize, u64)>;

#[derive(Default)]
struct Profile {
    prefill: bool,
    pending: Vec<(ClKernel, ClEvent)>,
    prefill_times: ProfileTimes,
    decode_times: ProfileTimes,
}

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_MEM_READ_WRITE: u64 = 1 << 0;
const CL_MEM_WRITE_ONLY: u64 = 1 << 1;
const CL_MEM_READ_ONLY: u64 = 1 << 2;
const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;
const CL_DEVICE_MAX_WORK_ITEM_SIZES: u32 = 0x1005;
const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
const CL_DEVICE_MAX_WORK_GROUP_SIZE: u32 = 0x1004;
const CL_DEVICE_MAX_MEM_ALLOC_SIZE: u32 = 0x1010;
const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
const CL_DEVICE_LOCAL_MEM_SIZE: u32 = 0x1023;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DEVICE_VENDOR: u32 = 0x102C;
const CL_DEVICE_WAVEFRONT_WIDTH_AMD: u32 = 0x4043;
const CL_KERNEL_WORK_GROUP_SIZE: u32 = 0x11B0;
const CL_KERNEL_LOCAL_MEM_SIZE: u32 = 0x11B2;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;

const MATRIX_WORKGROUP: usize = 64;
const MATRIX_LANES: usize = 8;
const PREFILL_TILE: usize = 8;
const GEMM_WG: usize = 64;
const GEMM_ROWS: usize = 32;
const GEMM_TOKENS: usize = 64;
const GEMM_K: usize = 32;
const KERNEL_UNAVAILABLE: usize = usize::MAX;
pub(crate) const PREFILL_BATCH: usize = GEMM_TOKENS;
pub(crate) const Q8_1_BYTES: usize = 40;
pub(crate) const ARGMAX_GROUPS: usize = 128;
const CONTEXT_PART: usize = 32;
const DECODE_CONTEXT: usize = 192;

macro_rules! kernels {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy)]
        enum Kernel { $($variant),+ }

        const KERNELS: &[(Kernel, &[u8])] = &[
            $((Kernel::$variant, concat!($name, "\0").as_bytes())),+
        ];
    };
}

kernels! {
    GemvF32 => "gemv_f32",
    GemvF16 => "gemv_f16",
    GemvQ8 => "gemv_q8_0",
    GemvQ4 => "gemv_q4_0",
    GemvQ4k => "gemv_q4_k",
    GemvQ5k => "gemv_q5k_f32",
    GemvQ6k => "gemv_q6_k",
    GemvQ41 => "gemv_q4_1",
    GemvQ50 => "gemv_q5_0",
    GemvQ51 => "gemv_q5_1",
    GemvQ2k => "gemv_q2_k",
    GemvQ3k => "gemv_q3_k",
    GemvIq4nl => "gemv_iq4_nl",
    GemvIq4xs => "gemv_iq4_xs",
    GemvMxfp4 => "gemv_mxfp4",
    GemvTq10 => "gemv_tq1_0",
    GemvTq20 => "gemv_tq2_0",
    EmbedF32 => "embed_f32",
    EmbedF16 => "embed_f16",
    EmbedQ8 => "embed_q8_0",
    EmbedQ4 => "embed_q4_0",
    EmbedQ4k => "embed_q4_k",
    EmbedQ5k => "embed_q5_k",
    EmbedQ6k => "embed_q6_k",
    EmbedQ41 => "embed_q4_1",
    EmbedQ50 => "embed_q5_0",
    EmbedQ51 => "embed_q5_1",
    EmbedQ2k => "embed_q2_k",
    EmbedQ3k => "embed_q3_k",
    EmbedIq4nl => "embed_iq4_nl",
    EmbedIq4xs => "embed_iq4_xs",
    EmbedMxfp4 => "embed_mxfp4",
    EmbedTq10 => "embed_tq1_0",
    EmbedTq20 => "embed_tq2_0",
    Quantize => "quantize_q8_1_f32",
    RmsnormHeads => "rmsnorm_qk_heads_f32",
    SplitQkv => "split_qkv_f32",
    Rmsnorm => "rmsnorm_q8_1_f32",
    Layernorm => "layernorm_q8_1_f32",
    AddPos => "add_pos_emb_f32",
    Gelu => "gelu_q8_1_f32",
    Silu => "silu_mul_q8_1_f32",
    Q4k => "project_q4k",
    Q5k => "gemv_q5_k",
    Q6k => "project_q6k",
    Q8 => "project_q8",
    Q4kBatch => "project_q4k_batch",
    Q5kBatch => "project_q5k_batch",
    Q6kBatch => "project_q6k_batch",
    Q8Batch => "project_q8_batch",
    Q41 => "project_q4_1",
    Q50 => "project_q5_0",
    Q51 => "project_q5_1",
    Q2k => "project_q2_k",
    Q3k => "project_q3_k",
    Iq4nl => "project_iq4_nl",
    Iq4xs => "project_iq4_xs",
    Mxfp4 => "project_mxfp4",
    Tq10 => "project_tq1_0",
    Tq20 => "project_tq2_0",
    Q4kGemm => "gemm_q4k_tiled",
    Q5kGemm => "gemm_q5k_tiled",
    Q8Gemm => "gemm_q8_tiled",
    Q6kGemm => "gemm_q6k_tiled",
    GemmMerge => "gemm_merge",
    Q4kGemv => "gemv_q4k_resident",
    Q6kGemv => "gemv_q6k_resident",
    QkvGemv => "gemv_qkv_k",
    Float => "project_float",
    KvEvict => "kv_cache_evict_f16",
    RopeKv => "rope_kv_write_batch",
    Flash => "flash_prefill_f16",
    FlashDecode => "flash_decode_f16",
    FlashMerge => "flash_merge_f16",
    ArgmaxPartial => "argmax_partial_f32",
    ArgmaxFinish => "argmax_finish_f32",
}

impl Kernel {
    fn is_optional(self) -> bool {
        matches!(
            self,
            Self::Q4kGemm
                | Self::Q5kGemm
                | Self::Q8Gemm
                | Self::Q6kGemm
                | Self::Q4kGemv
                | Self::Q6kGemv
                | Self::QkvGemv
                | Self::FlashDecode
        )
    }

    fn local_size(self, wg: usize) -> usize {
        match self {
            Self::Q4k
            | Self::Q5k
            | Self::Q6k
            | Self::Q8
            | Self::Q4kBatch
            | Self::Q5kBatch
            | Self::Q6kBatch
            | Self::Q8Batch
            | Self::Q4kGemv
            | Self::Q6kGemv
            | Self::QkvGemv => wg.min(MATRIX_WORKGROUP),
            Self::Q4kGemm | Self::Q5kGemm | Self::Q6kGemm | Self::Q8Gemm => GEMM_WG,
            Self::EmbedF32
            | Self::EmbedF16
            | Self::EmbedQ8
            | Self::EmbedQ4
            | Self::EmbedQ4k
            | Self::EmbedQ5k
            | Self::EmbedQ6k
            | Self::Quantize
            | Self::Silu
            | Self::RopeKv
            | Self::FlashMerge => wg.min(32),
            _ => wg,
        }
    }
}

#[derive(Clone, Copy)]
enum Arg<'a> {
    Mem(usize),
    U32(u32),
    F32(f32),
    Local(usize),
    Tokens(&'a [u32; 16]),
}

pub struct OpenClBackend {
    _lib: DynLib,
    ctx: ClContext,
    queue: ClQueue,
    prog: ClProgram,
    kernels: Vec<ClKernel>,
    kernel_local_mem: Vec<usize>,
    device_name: String,
    total_mem: usize,
    max_alloc: usize,
    vram_budget: usize,
    used_vram: usize,
    workgroup_size: usize,
    local_mem: usize,
    compute_units: usize,
    weights: HashMap<usize, ClMem>,
    resident_allocs: Vec<(ClMem, usize)>,
    d_x: ClMem,
    d_out: ClMem,
    d_x_cap: usize,
    d_out_cap: usize,
    profile: Option<RefCell<Profile>>,
    fns: OpenClFns,
}

// OpenCL handles have no host-thread affinity. Exclusive access serializes
// kernel argument updates and enqueueing.
unsafe impl Send for OpenClBackend {}

struct OpenClFns {
    get_platform_ids: ClGetPlatformIDs,
    get_device_ids: ClGetDeviceIDs,
    get_device_info: ClGetDeviceInfo,
    get_kernel_info: ClGetKernelWorkGroupInfo,
    create_context: ClCreateContext,
    release_context: ClReleaseContext,
    create_queue: ClCreateCommandQueue,
    release_queue: ClReleaseCommandQueue,
    create_buffer: ClCreateBuffer,
    release_mem: ClReleaseMemObject,
    create_program: ClCreateProgramWithSource,
    build_program: ClBuildProgram,
    get_program_build_info: ClGetProgramBuildInfo,
    release_program: ClReleaseProgram,
    create_kernel: ClCreateKernel,
    release_kernel: ClReleaseKernel,
    set_arg: ClSetKernelArg,
    write_buffer: ClEnqueueWriteBuffer,
    read_buffer: ClEnqueueReadBuffer,
    ndrange: ClEnqueueNDRangeKernel,
    finish: unsafe extern "system" fn(ClQueue) -> ClInt,
    migrate: ClEnqueueMigrateMemObjects,
    get_event_time: ClGetEventProfilingInfo,
    release_event: ClReleaseEvent,
}

struct OpenClDevice {
    dev: ClDevice,
    name: String,
    total_mem: usize,
    max_alloc: usize,
    max_workgroup: usize,
    amd_wave: Option<usize>,
    local_mem: usize,
    compute_units: usize,
}

struct DeviceRuntime {
    ctx: ClContext,
    queue: ClQueue,
    prog: ClProgram,
    kernels: Vec<ClKernel>,
    kernel_local_mem: Vec<usize>,
    workgroup_size: usize,
}

fn floor_power_of_two(n: usize) -> usize {
    let mut p = 1usize;
    while p <= n / 2 {
        p *= 2;
    }
    if n == 0 {
        0
    } else {
        p
    }
}

fn choose_workgroup(max_workgroup: usize, local_mem: usize) -> usize {
    if max_workgroup == 0 {
        return 0;
    }
    // Attention stages 128 query floats plus 7 floats per lane. The
    // matrix tile reserves PREFILL_TILE floats per matrix lane.
    let available = local_mem.saturating_sub(128 * size_of::<f32>());
    let limit = available / (7 * size_of::<f32>());
    floor_power_of_two(
        max_workgroup
            .min(128)
            .min(limit)
            .min(local_mem / (PREFILL_TILE * 4)),
    )
}

impl OpenClBackend {
    pub fn try_init() -> Option<Self> {
        #[cfg(windows)]
        let names = &[c"OpenCL.dll"];
        #[cfg(target_os = "macos")]
        let names = &[c"/System/Library/Frameworks/OpenCL.framework/OpenCL"];
        #[cfg(all(unix, not(target_os = "macos")))]
        let names = &[c"libOpenCL.so.1", c"libOpenCL.so"];
        #[cfg(not(any(unix, windows)))]
        let names = &[];
        let lib = DynLib::open(names)?;
        macro_rules! sym {
            ($t:ty, $n:literal) => {
                unsafe { lib.sym::<$t>(concat!($n, "\0").as_bytes()) }?
            };
        }
        let fns = OpenClFns {
            get_platform_ids: sym!(ClGetPlatformIDs, "clGetPlatformIDs"),
            get_device_ids: sym!(ClGetDeviceIDs, "clGetDeviceIDs"),
            get_device_info: sym!(ClGetDeviceInfo, "clGetDeviceInfo"),
            get_kernel_info: sym!(ClGetKernelWorkGroupInfo, "clGetKernelWorkGroupInfo"),
            create_context: sym!(ClCreateContext, "clCreateContext"),
            release_context: sym!(ClReleaseContext, "clReleaseContext"),
            create_queue: sym!(ClCreateCommandQueue, "clCreateCommandQueue"),
            release_queue: sym!(ClReleaseCommandQueue, "clReleaseCommandQueue"),
            create_buffer: sym!(ClCreateBuffer, "clCreateBuffer"),
            release_mem: sym!(ClReleaseMemObject, "clReleaseMemObject"),
            create_program: sym!(ClCreateProgramWithSource, "clCreateProgramWithSource"),
            build_program: sym!(ClBuildProgram, "clBuildProgram"),
            get_program_build_info: sym!(ClGetProgramBuildInfo, "clGetProgramBuildInfo"),
            release_program: sym!(ClReleaseProgram, "clReleaseProgram"),
            create_kernel: sym!(ClCreateKernel, "clCreateKernel"),
            release_kernel: sym!(ClReleaseKernel, "clReleaseKernel"),
            set_arg: sym!(ClSetKernelArg, "clSetKernelArg"),
            write_buffer: sym!(ClEnqueueWriteBuffer, "clEnqueueWriteBuffer"),
            read_buffer: sym!(ClEnqueueReadBuffer, "clEnqueueReadBuffer"),
            ndrange: sym!(ClEnqueueNDRangeKernel, "clEnqueueNDRangeKernel"),
            finish: sym!(unsafe extern "system" fn(ClQueue) -> ClInt, "clFinish"),
            migrate: sym!(ClEnqueueMigrateMemObjects, "clEnqueueMigrateMemObjects"),
            get_event_time: sym!(ClGetEventProfilingInfo, "clGetEventProfilingInfo"),
            release_event: sym!(ClReleaseEvent, "clReleaseEvent"),
        };
        let profiling = std::env::var_os("SILIEX_OPENCL_PROFILE").is_some_and(|v| v == "1");
        unsafe {
            let mut devices = Self::enumerate_devices(&fns);
            if devices.is_empty() {
                return None;
            }
            if let Ok(sel) = std::env::var("SILIEX_OPENCL_DEVICE") {
                let needle = sel.trim().to_ascii_lowercase();
                if !needle.is_empty() {
                    let selected = needle
                        .parse::<usize>()
                        .ok()
                        .filter(|&i| i < devices.len())
                        .or_else(|| {
                            devices
                                .iter()
                                .position(|d| d.name.to_ascii_lowercase().contains(&needle))
                        });
                    if let Some(i) = selected {
                        devices.swap(0, i);
                    }
                }
            }
            for info in devices {
                if let Some(rt) = Self::init_device(&info, &fns, profiling) {
                    return Some(Self {
                        device_name: info.name,
                        total_mem: info.total_mem,
                        max_alloc: info.max_alloc,
                        vram_budget: info.total_mem.saturating_mul(7) / 10,
                        used_vram: 0,
                        workgroup_size: rt.workgroup_size,
                        local_mem: info.local_mem,
                        compute_units: info.compute_units,
                        kernels: rt.kernels,
                        kernel_local_mem: rt.kernel_local_mem,
                        weights: HashMap::new(),
                        resident_allocs: Vec::new(),
                        d_x: std::ptr::null_mut(),
                        d_out: std::ptr::null_mut(),
                        d_x_cap: 0,
                        d_out_cap: 0,
                        _lib: lib,
                        ctx: rt.ctx,
                        queue: rt.queue,
                        prog: rt.prog,
                        profile: profiling.then(RefCell::default),
                        fns,
                    });
                }
            }
            None
        }
    }

    unsafe fn enumerate_devices(fns: &OpenClFns) -> Vec<OpenClDevice> {
        let mut out = Vec::new();
        let mut nplat = 0u32;
        if (fns.get_platform_ids)(0, std::ptr::null_mut(), &mut nplat) != CL_SUCCESS || nplat == 0 {
            return out;
        }
        let mut plats = vec![std::ptr::null_mut::<c_void>(); nplat as usize];
        if (fns.get_platform_ids)(nplat, plats.as_mut_ptr(), std::ptr::null_mut()) != CL_SUCCESS {
            return out;
        }
        for platform in plats {
            let mut ndev = 0u32;
            if (fns.get_device_ids)(
                platform,
                CL_DEVICE_TYPE_GPU,
                0,
                std::ptr::null_mut(),
                &mut ndev,
            ) != CL_SUCCESS
                || ndev == 0
            {
                continue;
            }
            let mut devs = vec![std::ptr::null_mut::<c_void>(); ndev as usize];
            if (fns.get_device_ids)(
                platform,
                CL_DEVICE_TYPE_GPU,
                ndev,
                devs.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CL_SUCCESS
            {
                continue;
            }
            for dev in devs {
                if dev.is_null() {
                    continue;
                }
                let name = Self::device_string(fns, dev, CL_DEVICE_NAME)
                    .unwrap_or_else(|| "unknown OpenCL GPU".into());
                let vendor = Self::device_string(fns, dev, CL_DEVICE_VENDOR)
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let amd_wave = ["amd", "advanced micro devices", "mesa", "rusticl"]
                    .iter()
                    .any(|marker| vendor.contains(marker))
                    .then(|| {
                        let rdna = [
                            "gfx10", "gfx11", "gfx12", "rdna", "rx 5", "rx 6", "rx 7", "rx 9",
                        ];
                        let name = name.to_ascii_lowercase();
                        Self::device_u32(fns, dev, CL_DEVICE_WAVEFRONT_WIDTH_AMD)
                            .filter(|wave| matches!(wave, 32 | 64))
                            .map_or_else(
                                || {
                                    if rdna.iter().any(|marker| name.contains(marker)) {
                                        32
                                    } else {
                                        64
                                    }
                                },
                                |wave| wave as usize,
                            )
                    });
                let total_mem =
                    Self::device_u64(fns, dev, CL_DEVICE_GLOBAL_MEM_SIZE).unwrap_or(0) as usize;
                let max_workgroup = Self::device_usize(fns, dev, CL_DEVICE_MAX_WORK_GROUP_SIZE)
                    .unwrap_or(0)
                    .min(Self::max_work_item_size(fns, dev).unwrap_or(0));
                let local_mem =
                    Self::device_u64(fns, dev, CL_DEVICE_LOCAL_MEM_SIZE).unwrap_or(0) as usize;
                out.push(OpenClDevice {
                    dev,
                    name,
                    total_mem,
                    max_alloc: Self::device_u64(fns, dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE)
                        .and_then(|size| usize::try_from(size).ok())
                        .unwrap_or(total_mem),
                    max_workgroup,
                    amd_wave,
                    local_mem,
                    compute_units: Self::device_u32(fns, dev, CL_DEVICE_MAX_COMPUTE_UNITS)
                        .unwrap_or(1) as usize,
                });
            }
        }
        out
    }

    unsafe fn device_string(fns: &OpenClFns, dev: ClDevice, param: ClUint) -> Option<String> {
        let mut len = 0usize;
        if (fns.get_device_info)(dev, param, 0, std::ptr::null_mut(), &mut len) != CL_SUCCESS
            || len == 0
        {
            return None;
        }
        let mut buf = vec![0u8; len];
        if (fns.get_device_info)(
            dev,
            param,
            len,
            buf.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        ) != CL_SUCCESS
        {
            return None;
        }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        Some(String::from_utf8_lossy(&buf[..end]).into_owned())
    }

    unsafe fn max_work_item_size(fns: &OpenClFns, dev: ClDevice) -> Option<usize> {
        let mut bytes = 0;
        if (fns.get_device_info)(
            dev,
            CL_DEVICE_MAX_WORK_ITEM_SIZES,
            0,
            std::ptr::null_mut(),
            &mut bytes,
        ) != CL_SUCCESS
            || bytes < size_of::<usize>()
        {
            return None;
        }
        let mut sizes = vec![0usize; bytes.div_ceil(size_of::<usize>())];
        if (fns.get_device_info)(
            dev,
            CL_DEVICE_MAX_WORK_ITEM_SIZES,
            bytes,
            sizes.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        ) != CL_SUCCESS
        {
            return None;
        }
        sizes.first().copied()
    }

    unsafe fn device_u32(fns: &OpenClFns, dev: ClDevice, param: ClUint) -> Option<u32> {
        let mut val = 0u32;
        let status = (fns.get_device_info)(
            dev,
            param,
            size_of_val(&val),
            (&mut val as *mut u32).cast(),
            std::ptr::null_mut(),
        );
        (status == CL_SUCCESS).then_some(val)
    }

    unsafe fn device_u64(fns: &OpenClFns, dev: ClDevice, param: ClUint) -> Option<u64> {
        let mut v = 0u64;
        if (fns.get_device_info)(
            dev,
            param,
            std::mem::size_of::<u64>(),
            (&mut v as *mut u64).cast(),
            std::ptr::null_mut(),
        ) == CL_SUCCESS
        {
            Some(v)
        } else {
            None
        }
    }

    unsafe fn device_usize(fns: &OpenClFns, dev: ClDevice, param: ClUint) -> Option<usize> {
        let mut v = 0usize;
        if (fns.get_device_info)(
            dev,
            param,
            std::mem::size_of::<usize>(),
            (&mut v as *mut usize).cast(),
            std::ptr::null_mut(),
        ) == CL_SUCCESS
        {
            Some(v)
        } else {
            None
        }
    }

    unsafe fn init_device(
        info: &OpenClDevice,
        fns: &OpenClFns,
        profiling: bool,
    ) -> Option<DeviceRuntime> {
        let target = info
            .amd_wave
            .map_or(info.max_workgroup, |wave| info.max_workgroup.min(2 * wave));
        let mut workgroup_size = choose_workgroup(target, info.local_mem);
        if workgroup_size == 0 {
            return None;
        }
        let mut err = 0i32;
        let ctx = (fns.create_context)(
            std::ptr::null(),
            1,
            &info.dev,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut err,
        );
        if err != CL_SUCCESS || ctx.is_null() {
            return None;
        }
        let queue_flags = if profiling {
            CL_QUEUE_PROFILING_ENABLE
        } else {
            0
        };
        let queue = (fns.create_queue)(ctx, info.dev, queue_flags, &mut err);
        if err != CL_SUCCESS || queue.is_null() {
            (fns.release_context)(ctx);
            return None;
        }
        while workgroup_size > 0 {
            let Some((prog, kernels)) =
                Self::build_kernels(ctx, info, fns, workgroup_size, info.amd_wave).or_else(|| {
                    info.amd_wave
                        .and_then(|_| Self::build_kernels(ctx, info, fns, workgroup_size, None))
                })
            else {
                workgroup_size /= 2;
                continue;
            };
            let kernel_local_mem: Option<Vec<_>> = kernels
                .iter()
                .zip(KERNELS)
                .map(|(&k, &(id, _))| Self::kernel_local_mem(fns, k, info, id, workgroup_size))
                .collect();
            if let Some(kernel_local_mem) = kernel_local_mem {
                return Some(DeviceRuntime {
                    ctx,
                    queue,
                    prog,
                    kernels,
                    kernel_local_mem,
                    workgroup_size,
                });
            }
            for k in kernels.into_iter().filter(|k| !k.is_null()) {
                (fns.release_kernel)(k);
            }
            (fns.release_program)(prog);
            workgroup_size /= 2;
        }
        (fns.release_queue)(queue);
        (fns.release_context)(ctx);
        None
    }

    unsafe fn kernel_local_mem(
        fns: &OpenClFns,
        k: ClKernel,
        info: &OpenClDevice,
        id: Kernel,
        wg: usize,
    ) -> Option<usize> {
        if k.is_null() {
            return Some(KERNEL_UNAVAILABLE);
        }
        let mut max = 0usize;
        let mut local = 0u64;
        if (fns.get_kernel_info)(
            k,
            info.dev,
            CL_KERNEL_WORK_GROUP_SIZE,
            size_of_val(&max),
            (&mut max as *mut usize).cast(),
            std::ptr::null_mut(),
        ) != CL_SUCCESS
            || (fns.get_kernel_info)(
                k,
                info.dev,
                CL_KERNEL_LOCAL_MEM_SIZE,
                size_of_val(&local),
                (&mut local as *mut u64).cast(),
                std::ptr::null_mut(),
            ) != CL_SUCCESS
        {
            return id.is_optional().then_some(KERNEL_UNAVAILABLE);
        }
        let extra = match id {
            Kernel::Q4k
            | Kernel::Q5k
            | Kernel::Q6k
            | Kernel::Q8
            | Kernel::Q4kBatch
            | Kernel::Q5kBatch
            | Kernel::Q6kBatch
            | Kernel::Q8Batch
            | Kernel::Q4kGemv
            | Kernel::Q6kGemv
            | Kernel::QkvGemv => size_of::<f32>(),
            _ => 0,
        };
        let local = usize::try_from(local).ok()?;
        if id.local_size(wg) <= max && local.saturating_add(extra) <= info.local_mem {
            Some(local)
        } else {
            id.is_optional().then_some(KERNEL_UNAVAILABLE)
        }
    }

    unsafe fn build_kernels(
        ctx: ClContext,
        info: &OpenClDevice,
        fns: &OpenClFns,
        workgroup_size: usize,
        amd_wave: Option<usize>,
    ) -> Option<(ClProgram, Vec<ClKernel>)> {
        let mut err = 0;
        let src = include_str!("opencl_kernels.cl");
        let sp = src.as_ptr() as *const c_char;
        let sl = src.len();
        let prog = (fns.create_program)(ctx, 1, &sp, &sl, &mut err);
        if err != CL_SUCCESS || prog.is_null() {
            return None;
        }
        // Some embedded implementations reject kernels with static local
        // arrays that exceed the device budget, even if never enqueued.
        let gemm = workgroup_size >= GEMM_WG
            && info.local_mem >= (GEMM_ROWS + GEMM_TOKENS) * GEMM_K * size_of::<f32>();
        let decode = workgroup_size >= 64
            && info.local_mem >= (272 + 5 * (DECODE_CONTEXT + workgroup_size)) * size_of::<f32>();
        let tuning = amd_wave.map_or_else(String::new, |wave| {
            format!("-cl-fast-relaxed-math -DAMD_WAVE_SIZE={wave}")
        });
        let Ok(opts) = CString::new(format!(
            "\
            -cl-std=CL1.2 -cl-mad-enable -cl-no-signed-zeros \
            -DWG_SIZE={workgroup_size} -DMAT_WG={} -DMATRIX_LANES={MATRIX_LANES} \
            -DPREFILL_TILE={PREFILL_TILE} -DCONTEXT_PART={CONTEXT_PART} \
            -DENABLE_TILED_GEMM={} -DGEMM_ROWS={GEMM_ROWS} -DGEMM_TOKENS={GEMM_TOKENS} -DGEMM_K={GEMM_K} \
            -DENABLE_FLASH_DECODE={} -DDECODE_CONTEXT={DECODE_CONTEXT} {tuning}",
            workgroup_size.min(MATRIX_WORKGROUP), u8::from(gemm), u8::from(decode),
        )) else {
            (fns.release_program)(prog);
            return None;
        };
        if (fns.build_program)(
            prog,
            1,
            &info.dev,
            opts.as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ) != CL_SUCCESS
        {
            let mut log_len = 0usize;
            (fns.get_program_build_info)(
                prog,
                info.dev,
                CL_PROGRAM_BUILD_LOG,
                0,
                std::ptr::null_mut(),
                &mut log_len,
            );
            if log_len > 1 {
                let mut log = vec![0u8; log_len];
                (fns.get_program_build_info)(
                    prog,
                    info.dev,
                    CL_PROGRAM_BUILD_LOG,
                    log_len,
                    log.as_mut_ptr().cast(),
                    std::ptr::null_mut(),
                );
                eprintln!(
                    "[opencl] kernel build failed on {}: {}",
                    info.name,
                    String::from_utf8_lossy(&log)
                );
            }
            (fns.release_program)(prog);
            return None;
        }
        let mut kernels: Vec<ClKernel> = Vec::with_capacity(KERNELS.len());
        for &(id, name) in KERNELS {
            if (!gemm
                && matches!(
                    id,
                    Kernel::Q4kGemm | Kernel::Q5kGemm | Kernel::Q6kGemm | Kernel::Q8Gemm
                ))
                || (!decode && matches!(id, Kernel::FlashDecode))
            {
                kernels.push(std::ptr::null_mut());
                continue;
            }
            let k = (fns.create_kernel)(prog, name.as_ptr().cast(), &mut err);
            if err != CL_SUCCESS || k.is_null() {
                for &k in kernels.iter().filter(|k| !k.is_null()) {
                    (fns.release_kernel)(k);
                }
                (fns.release_program)(prog);
                return None;
            }
            kernels.push(k);
        }
        Some((prog, kernels))
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }
    pub fn total_mem_bytes(&self) -> usize {
        self.total_mem
    }

    pub fn uses_quantized_activation(dtype: DType) -> bool {
        Self::extra_project_kernel(dtype).is_some()
            || matches!(dtype, DType::Q8_0 | DType::Q4_K | DType::Q5_K | DType::Q6_K)
    }

    fn extra_gemv_kernel(dtype: DType) -> Option<Kernel> {
        match dtype {
            DType::Q4_1 => Some(Kernel::GemvQ41),
            DType::Q5_0 => Some(Kernel::GemvQ50),
            DType::Q5_1 => Some(Kernel::GemvQ51),
            DType::Q2_K => Some(Kernel::GemvQ2k),
            DType::Q3_K => Some(Kernel::GemvQ3k),
            DType::IQ4_NL => Some(Kernel::GemvIq4nl),
            DType::IQ4_XS => Some(Kernel::GemvIq4xs),
            DType::MXFP4 => Some(Kernel::GemvMxfp4),
            DType::TQ1_0 => Some(Kernel::GemvTq10),
            DType::TQ2_0 => Some(Kernel::GemvTq20),
            _ => None,
        }
    }

    fn extra_project_kernel(dtype: DType) -> Option<Kernel> {
        match dtype {
            DType::Q4_1 => Some(Kernel::Q41),
            DType::Q5_0 => Some(Kernel::Q50),
            DType::Q5_1 => Some(Kernel::Q51),
            DType::Q2_K => Some(Kernel::Q2k),
            DType::Q3_K => Some(Kernel::Q3k),
            DType::IQ4_NL => Some(Kernel::Iq4nl),
            DType::IQ4_XS => Some(Kernel::Iq4xs),
            DType::MXFP4 => Some(Kernel::Mxfp4),
            DType::TQ1_0 => Some(Kernel::Tq10),
            DType::TQ2_0 => Some(Kernel::Tq20),
            _ => None,
        }
    }

    pub fn supports_dtype(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::F32
                | DType::F16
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

    unsafe fn ensure_buffer(&mut self, is_input: bool, bytes: usize, flags: u64) -> bool {
        let (mem, cap) = if is_input {
            (&mut self.d_x, &mut self.d_x_cap)
        } else {
            (&mut self.d_out, &mut self.d_out_cap)
        };
        if *cap >= bytes && !mem.is_null() {
            return true;
        }
        let bytes = bytes.max(16);
        if self.used_vram.saturating_add(bytes) > self.vram_budget {
            return false;
        }
        let mut err = 0;
        let new_mem =
            (self.fns.create_buffer)(self.ctx, flags, bytes, std::ptr::null_mut(), &mut err);
        if err != CL_SUCCESS || new_mem.is_null() {
            return false;
        }
        if !mem.is_null() {
            (self.fns.release_mem)(*mem);
        }
        self.used_vram = self.used_vram.saturating_sub(*cap) + bytes;
        *mem = new_mem;
        *cap = bytes;
        true
    }

    pub(crate) fn set_vram_limit(&mut self, limit: usize) {
        self.vram_budget = self.vram_budget.min(limit);
    }

    pub(crate) fn vram_used(&self) -> usize {
        self.used_vram
    }

    pub(crate) fn available_vram(&self) -> usize {
        self.vram_budget.saturating_sub(self.used_vram)
    }

    pub(crate) fn max_alloc_bytes(&self) -> usize {
        self.max_alloc
    }

    pub(crate) fn reset_resident(&mut self) {
        self.release_resident_since(0);
        for (_, mem) in self.weights.drain() {
            unsafe { (self.fns.release_mem)(mem) };
        }
        self.used_vram = self.d_x_cap + self.d_out_cap;
    }

    pub fn alloc_dev(&mut self, bytes: usize) -> Option<usize> {
        if self.used_vram.saturating_add(bytes) > self.vram_budget {
            return None;
        }
        unsafe {
            let mut err = 0;
            let mem = (self.fns.create_buffer)(
                self.ctx,
                CL_MEM_READ_WRITE,
                bytes.max(16),
                std::ptr::null_mut(),
                &mut err,
            );
            if err != CL_SUCCESS || mem.is_null() {
                return None;
            }
            self.resident_allocs.push((mem, bytes));
            self.used_vram = self.used_vram.saturating_add(bytes);
            Some(mem as usize)
        }
    }

    pub fn resident_checkpoint(&self) -> usize {
        self.resident_allocs.len()
    }

    pub fn release_resident_since(&mut self, checkpoint: usize) {
        for (mem, bytes) in self.resident_allocs.drain(checkpoint..) {
            unsafe { (self.fns.release_mem)(mem) };
            self.used_vram -= bytes;
        }
    }

    pub fn upload_f32_vec(&mut self, v: &[f32]) -> Option<usize> {
        if v.is_empty() {
            return Some(0);
        }
        let mem = self.alloc_dev(v.len() * 4)? as ClMem;
        unsafe {
            if (self.fns.write_buffer)(
                self.queue,
                mem,
                1,
                0,
                v.len() * 4,
                v.as_ptr().cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) != CL_SUCCESS
            {
                return None;
            }
        }
        Some(mem as usize)
    }

    pub fn evict_weight(&mut self, w: &TensorView) {
        let key = w.data().as_ptr() as usize;
        let bytes = w.rows().saturating_mul(w.dtype().row_bytes(w.cols()));
        if let Some(mem) = self.weights.remove(&key) {
            // Queued kernels retain the buffer until they finish using it.
            unsafe { (self.fns.release_mem)(mem) };
            self.used_vram = self.used_vram.saturating_sub(bytes);
        }
    }

    pub fn get_or_upload_weight(&mut self, w: &TensorView) -> Option<usize> {
        let dtype = w.dtype();
        if !Self::supports_dtype(dtype) {
            return None;
        }
        let bytes = w.rows().checked_mul(dtype.row_bytes(w.cols()))?;
        if bytes == 0 || w.data().len() < bytes {
            return None;
        }
        unsafe {
            let key = w.data().as_ptr() as usize;
            if let Some(&mem) = self.weights.get(&key) {
                return Some(mem as usize);
            }
            if self.used_vram.saturating_add(bytes) > self.vram_budget {
                return None;
            }
            let mut err = 0;
            let mem = (self.fns.create_buffer)(
                self.ctx,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                bytes,
                w.data().as_ptr() as *mut c_void,
                &mut err,
            );
            if err != CL_SUCCESS || mem.is_null() {
                return None;
            }
            self.weights.insert(key, mem);
            self.used_vram = self.used_vram.saturating_add(bytes);
            Some(mem as usize)
        }
    }

    fn dispatch(&self, id: Kernel, work_items: usize, local: usize, args: &[Arg<'_>]) -> bool {
        let k = self.kernels[id as usize];
        unsafe {
            for (i, arg) in args.iter().enumerate() {
                let set = |bytes, ptr| (self.fns.set_arg)(k, i as u32, bytes, ptr) == CL_SUCCESS;
                let ok = match *arg {
                    Arg::Mem(v) => {
                        let mem = v as ClMem;
                        set(size_of::<ClMem>(), (&mem as *const ClMem).cast())
                    }
                    Arg::U32(v) => set(size_of::<u32>(), (&v as *const u32).cast()),
                    Arg::F32(v) => set(size_of::<f32>(), (&v as *const f32).cast()),
                    Arg::Local(bytes) => set(bytes, std::ptr::null()),
                    Arg::Tokens(tokens) => set(size_of_val(tokens), tokens.as_ptr().cast()),
                };
                if !ok {
                    return false;
                }
            }
            self.enqueue(k, work_items, local)
        }
    }

    unsafe fn enqueue(&self, k: ClKernel, total: usize, local: usize) -> bool {
        if total == 0 || local == 0 {
            return false;
        }
        let global = total.div_ceil(local) * local;
        let mut event = std::ptr::null_mut::<c_void>();
        let event_out = if self.profile.is_some() {
            (&mut event as *mut ClEvent).cast()
        } else {
            std::ptr::null_mut()
        };
        let ok = (self.fns.ndrange)(
            self.queue,
            k,
            1,
            std::ptr::null(),
            &global,
            &local,
            0,
            std::ptr::null(),
            event_out,
        ) == CL_SUCCESS;
        if !event.is_null() {
            if let Some(profile) = &self.profile {
                profile.borrow_mut().pending.push((k, event));
            }
        }
        ok
    }

    pub fn profile_prefill(&self, prefill: bool) {
        if let Some(profile) = &self.profile {
            profile.borrow_mut().prefill = prefill;
        }
    }

    pub fn finish_queue(&self) {
        unsafe { (self.fns.finish)(self.queue) };
        self.collect_profile();
    }

    fn collect_profile(&self) {
        if let Some(profile) = &self.profile {
            let mut profile = profile.borrow_mut();
            let Profile {
                prefill,
                pending,
                prefill_times,
                decode_times,
            } = &mut *profile;
            let times = if *prefill {
                prefill_times
            } else {
                decode_times
            };
            for (kernel, event) in pending.drain(..) {
                let read_time = |kind| unsafe {
                    let mut ns = 0u64;
                    (self.fns.get_event_time)(
                        event,
                        kind,
                        size_of::<u64>(),
                        (&mut ns as *mut u64).cast(),
                        std::ptr::null_mut(),
                    );
                    ns
                };
                let start = read_time(CL_PROFILING_COMMAND_START);
                let end = read_time(CL_PROFILING_COMMAND_END);
                unsafe { (self.fns.release_event)(event) };
                if start != 0 && end >= start {
                    let entry = times.entry(kernel as usize).or_default();
                    entry.0 += 1;
                    entry.1 += end - start;
                }
            }
        }
    }

    /// Make resident weights available before the first token. A driver may
    /// implement CL_MEM_COPY_HOST_PTR with a host-side copy until first use.
    pub fn migrate_resident(&self) {
        self.try_migrate_resident();
    }

    pub(crate) fn try_migrate_resident(&self) -> bool {
        let objects: Vec<_> = self
            .weights
            .values()
            .copied()
            .chain(self.resident_allocs.iter().map(|&(mem, _)| mem))
            .collect();
        unsafe {
            (self.fns.migrate)(
                self.queue,
                objects.len() as u32,
                objects.as_ptr(),
                0,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) == CL_SUCCESS
                && (self.fns.finish)(self.queue) == CL_SUCCESS
        }
    }

    pub fn upload_weight_pair(&mut self, a: &TensorView, b: &TensorView) -> Option<usize> {
        if a.dtype() != b.dtype() || a.cols() != b.cols() || a.rows() != b.rows() {
            return None;
        }
        let bytes = a.rows().checked_mul(a.dtype().row_bytes(a.cols()))?;
        let size = bytes.checked_mul(2)?;
        let a = a.data().get(..bytes)?;
        let b = b.data().get(..bytes)?;
        if self.used_vram.saturating_add(size) > self.vram_budget {
            return None;
        }
        let mut pair = Vec::new();
        pair.try_reserve_exact(size).ok()?;
        pair.extend_from_slice(a);
        pair.extend_from_slice(b);
        let checkpoint = self.resident_checkpoint();
        let mem = self.alloc_dev(size)?;
        let ok = unsafe {
            (self.fns.write_buffer)(
                self.queue,
                mem as ClMem,
                1,
                0,
                size,
                pair.as_ptr().cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) == CL_SUCCESS
        };
        if !ok {
            self.release_resident_since(checkpoint);
        }
        ok.then_some(mem)
    }

    pub fn project(
        &self,
        out: usize,
        weight: usize,
        dtype: DType,
        rows: usize,
        cols: usize,
        x: usize,
        quant: usize,
        bias: usize,
        residual: usize,
        batch: usize,
        x_stride: usize,
        gemm_scratch: (usize, usize),
    ) -> bool {
        use Arg::*;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(dtype.block_size()) || batch == 0 {
            return false;
        }
        let common = [
            Mem(out),
            Mem(weight),
            Mem(x),
            Mem(bias),
            Mem(residual),
            U32(rows as u32),
            U32(cols as u32),
        ];
        if let Some(kernel) = Self::extra_project_kernel(dtype) {
            let local = self.workgroup_size;
            return self.dispatch(
                kernel,
                rows * batch * local,
                local,
                &[
                    Mem(out),
                    Mem(weight),
                    Mem(quant),
                    Mem(bias),
                    Mem(residual),
                    common[5],
                    common[6],
                    U32(batch as u32),
                ],
            );
        }
        let (single, tiled) = match dtype {
            DType::Q4_K => (Kernel::Q4k, Kernel::Q4kBatch),
            DType::Q5_K => (Kernel::Q5k, Kernel::Q5kBatch),
            DType::Q6_K => (Kernel::Q6k, Kernel::Q6kBatch),
            DType::Q8_0 => (Kernel::Q8, Kernel::Q8Batch),
            _ => {
                let kind = match dtype {
                    DType::F32 => 0,
                    DType::F16 => 1,
                    DType::Q4_0 => 2,
                    _ => return false,
                };
                let local = self.workgroup_size;
                return self.dispatch(
                    Kernel::Float,
                    rows * batch * local,
                    local,
                    &[
                        common[0],
                        common[1],
                        common[2],
                        common[3],
                        common[4],
                        common[5],
                        common[6],
                        U32(kind),
                        U32(x_stride as u32),
                    ],
                );
            }
        };
        let gemm = match dtype {
            DType::Q4_K => Some(Kernel::Q4kGemm),
            DType::Q5_K => Some(Kernel::Q5kGemm),
            DType::Q6_K => Some(Kernel::Q6kGemm),
            DType::Q8_0 => Some(Kernel::Q8Gemm),
            _ => None,
        };
        if let Some(gemm) = gemm
            .filter(|&id| batch >= 32 && self.kernel_local_mem[id as usize] != KERNEL_UNAVAILABLE)
        {
            let groups = rows.div_ceil(GEMM_ROWS) * batch.div_ceil(GEMM_TOKENS);
            let elems = rows * batch;
            let parts = (self.compute_units * 16)
                .div_ceil(groups)
                .max(1)
                .next_power_of_two()
                .min(8)
                .min((gemm_scratch.1 / size_of::<f32>() / elems).max(1));
            return self.dispatch(
                gemm,
                groups * parts * GEMM_WG,
                GEMM_WG,
                &[
                    Mem(out),
                    Mem(weight),
                    Mem(quant),
                    Mem(bias),
                    Mem(residual),
                    common[5],
                    common[6],
                    U32(batch as u32),
                    U32(parts as u32),
                    Mem(gemm_scratch.0),
                ],
            ) && (parts == 1
                || self.dispatch(
                    Kernel::GemmMerge,
                    elems,
                    self.workgroup_size,
                    &[
                        Mem(out),
                        Mem(gemm_scratch.0),
                        Mem(bias),
                        Mem(residual),
                        U32(rows as u32),
                        U32(elems as u32),
                        U32(parts as u32),
                    ],
                ));
        }
        let wg = single.local_size(self.workgroup_size);
        let rows_per_group = wg / wg.min(MATRIX_LANES);
        let gemv = match dtype {
            DType::Q4_K => Some(Kernel::Q4kGemv),
            DType::Q6_K => Some(Kernel::Q6kGemv),
            _ => None,
        };
        if let Some(gemv) = gemv.filter(|&id| batch == 1 && self.gemv_cache_fits(id, cols)) {
            return self.dispatch(
                gemv,
                rows.div_ceil(rows_per_group) * wg,
                wg,
                &[
                    Mem(out),
                    Mem(weight),
                    Mem(quant),
                    Mem(bias),
                    Mem(residual),
                    common[5],
                    common[6],
                    Local(cols / 32 * Q8_1_BYTES),
                ],
            );
        }
        let (kernel, tile) = if batch == 1 {
            (single, 1)
        } else {
            (tiled, PREFILL_TILE)
        };
        let groups = rows.div_ceil(rows_per_group) * batch.div_ceil(tile);
        let cache_bytes = tile.min(batch) * (cols / 32) * Q8_1_BYTES;
        let scratch = self.kernel_local_mem[kernel as usize];
        // Cap per-group staging to leave room for concurrent groups.
        let cache = cache_bytes <= self.local_mem.saturating_sub(scratch).min(8192);
        self.dispatch(
            kernel,
            groups * wg,
            wg,
            &[
                Mem(out),
                Mem(weight),
                Mem(quant),
                Mem(bias),
                Mem(residual),
                common[5],
                common[6],
                U32(batch as u32),
                U32(u32::from(cache)),
                Local(if cache { cache_bytes } else { size_of::<f32>() }),
            ],
        )
    }

    fn gemv_cache_fits(&self, kernel: Kernel, cols: usize) -> bool {
        cols / 32 * Q8_1_BYTES
            <= self
                .local_mem
                .saturating_sub(self.kernel_local_mem[kernel as usize])
    }

    pub fn project_qkv_k(
        &self,
        quant: usize,
        [q, k, v]: [(usize, usize, usize, &TensorView); 3],
    ) -> Option<bool> {
        use Arg::*;
        let cols = q.3.cols();
        let q_rows = q.3.rows();
        let kv_rows = k.3.rows();
        if cols == 0
            || cols % 256 != 0
            || q_rows == 0
            || kv_rows == 0
            || v.3.rows() != kv_rows
            || !self.gemv_cache_fits(Kernel::QkvGemv, cols)
        {
            return None;
        }
        let mut q6_mask = 0;
        for (i, (_, _, _, w)) in [q, k, v].into_iter().enumerate() {
            if w.cols() != cols {
                return None;
            }
            match w.dtype() {
                DType::Q4_K => (),
                DType::Q6_K => q6_mask |= 1 << i,
                _ => return None,
            }
        }
        let wg = Kernel::QkvGemv.local_size(self.workgroup_size);
        let rows_per_group = wg / wg.min(MATRIX_LANES);
        let groups = q_rows.div_ceil(rows_per_group) + 2 * kv_rows.div_ceil(rows_per_group);
        Some(self.dispatch(
            Kernel::QkvGemv,
            groups * wg,
            wg,
            &[
                Mem(quant),
                U32(cols as u32),
                Mem(q.0),
                Mem(q.1),
                Mem(q.2),
                Mem(k.0),
                Mem(k.1),
                Mem(k.2),
                Mem(v.0),
                Mem(v.1),
                Mem(v.2),
                U32(q_rows as u32),
                U32(kv_rows as u32),
                U32(q6_mask),
                Local(cols / 32 * Q8_1_BYTES),
            ],
        ))
    }

    pub fn launch_quantize(&self, out: usize, x: usize, n: usize, batch: usize) -> bool {
        use Arg::*;
        let blocks = batch * (n / 32);
        self.dispatch(
            Kernel::Quantize,
            blocks,
            self.workgroup_size.min(32),
            &[Mem(out), Mem(x), U32(blocks as u32)],
        )
    }

    pub fn launch_rmsnorm(
        &self,
        out: usize,
        quant: usize,
        x: usize,
        w: usize,
        n: usize,
        eps: f32,
        first: usize,
        batch: usize,
    ) -> bool {
        use Arg::*;
        let wg = self.workgroup_size;
        self.dispatch(
            Kernel::Rmsnorm,
            batch * wg,
            wg,
            &[
                Mem(out),
                Mem(quant),
                Mem(x),
                Mem(w),
                U32(n as u32),
                F32(eps),
                U32(first as u32),
            ],
        )
    }

    pub fn launch_layernorm(
        &self,
        out: usize,
        quant: usize,
        x: usize,
        w: usize,
        bias: usize,
        n: usize,
        eps: f32,
        first: usize,
        batch: usize,
    ) -> bool {
        use Arg::*;
        let wg = self.workgroup_size;
        self.dispatch(
            Kernel::Layernorm,
            batch * wg,
            wg,
            &[
                Mem(out),
                Mem(quant),
                Mem(x),
                Mem(w),
                Mem(bias),
                U32(n as u32),
                F32(eps),
                U32(first as u32),
            ],
        )
    }

    pub fn launch_add_pos_emb(
        &self,
        x: usize,
        pos: usize,
        cols: usize,
        batch: usize,
        base: usize,
    ) -> bool {
        use Arg::*;
        self.dispatch(
            Kernel::AddPos,
            batch * cols,
            self.workgroup_size,
            &[
                Mem(x),
                Mem(pos),
                U32(cols as u32),
                U32(batch as u32),
                U32(base as u32),
            ],
        )
    }

    pub fn launch_gelu_q8_1(&self, x: usize, quant: usize, n: usize, batch: usize) -> bool {
        use Arg::*;
        self.dispatch(
            Kernel::Gelu,
            batch * n.div_ceil(32),
            self.workgroup_size.min(32),
            &[Mem(x), Mem(quant), U32(n as u32), U32(batch as u32)],
        )
    }

    pub fn launch_qk_norm(
        &self,
        q: usize,
        q_norm: usize,
        k: usize,
        k_norm: usize,
        hd: usize,
        eps: f32,
        nh: usize,
        nhkv: usize,
    ) -> bool {
        use Arg::*;
        let wg = self.workgroup_size;
        (q_norm == 0 && k_norm == 0)
            || self.dispatch(
                Kernel::RmsnormHeads,
                (nh + nhkv) * wg,
                wg,
                &[
                    Mem(q),
                    Mem(q_norm),
                    Mem(k),
                    Mem(k_norm),
                    U32(nh as u32),
                    U32(hd as u32),
                    F32(eps),
                ],
            )
    }

    pub fn split_qkv(
        &self,
        [q, k, v]: [usize; 3],
        packed: usize,
        q_dim: usize,
        kv_dim: usize,
        batch: usize,
    ) -> bool {
        use Arg::*;
        self.dispatch(
            Kernel::SplitQkv,
            batch * (q_dim + 2 * kv_dim),
            self.workgroup_size,
            &[
                Mem(q),
                Mem(k),
                Mem(v),
                Mem(packed),
                U32(q_dim as u32),
                U32(kv_dim as u32),
                U32(batch as u32),
            ],
        )
    }

    pub fn launch_silu_mul(
        &self,
        gate: usize,
        up: usize,
        quant: usize,
        n: usize,
        batch: usize,
        packed: bool,
    ) -> bool {
        use Arg::*;
        self.dispatch(
            Kernel::Silu,
            batch * n.div_ceil(32),
            self.workgroup_size.min(32),
            &[
                Mem(gate),
                Mem(up),
                Mem(quant),
                U32(n as u32),
                U32(batch as u32),
                U32(packed as u32),
            ],
        )
    }

    pub fn launch_rope_kv_write(
        &self,
        q: usize,
        k: usize,
        v: usize,
        kc: usize,
        vc: usize,
        cos: usize,
        sin: usize,
        layer: usize,
        pos: usize,
        nh: usize,
        nhkv: usize,
        hd: usize,
        half: usize,
        neox: bool,
        max_seq: usize,
        batch: usize,
    ) -> bool {
        use Arg::*;
        self.dispatch(
            Kernel::RopeKv,
            batch * (nh + nhkv) * (hd - half),
            self.workgroup_size.min(32),
            &[
                Mem(q),
                Mem(k),
                Mem(v),
                Mem(kc),
                Mem(vc),
                Mem(cos),
                Mem(sin),
                U32(layer as u32),
                U32(pos as u32),
                U32(nh as u32),
                U32(nhkv as u32),
                U32(hd as u32),
                U32(half as u32),
                U32(neox as u32),
                U32(max_seq as u32),
                U32(batch as u32),
            ],
        )
    }

    pub(crate) fn evict_kv(
        &self,
        cache: [usize; 2],
        lanes: usize,
        head_dim: usize,
        stride: usize,
        victim: usize,
        end: usize,
    ) -> bool {
        use Arg::*;
        self.dispatch(
            Kernel::KvEvict,
            lanes.next_multiple_of(self.workgroup_size),
            self.workgroup_size,
            &[
                Mem(cache[0]),
                Mem(cache[1]),
                U32(lanes as u32),
                U32(head_dim as u32),
                U32(stride as u32),
                U32(victim as u32),
                U32(end as u32),
            ],
        )
    }

    pub fn flash_scratch_bytes(nh: usize, hd: usize, max_seq: usize, batch: usize) -> usize {
        batch * nh * (hd + 2) * max_seq.div_ceil(CONTEXT_PART) * size_of::<f32>()
    }

    pub fn launch_flash(
        &self,
        out: usize,
        quant: usize,
        partial: usize,
        q: usize,
        kc: usize,
        vc: usize,
        layer: usize,
        pos: usize,
        window: usize,
        nh: usize,
        nhkv: usize,
        max_seq: usize,
        hd: usize,
        scale: f32,
        batch: usize,
    ) -> bool {
        use Arg::*;
        let wg = self.workgroup_size;
        let context = if window == 0 {
            pos + batch
        } else {
            (pos + batch).min(window)
        };
        let decode = batch == 1
            && hd.is_multiple_of(4)
            && self.kernel_local_mem[Kernel::FlashDecode as usize] != KERNEL_UNAVAILABLE;
        let parts = if decode {
            context.div_ceil(DECODE_CONTEXT)
        } else if batch > 1 && context <= 2 * wg {
            1
        } else {
            context.div_ceil(CONTEXT_PART)
        };
        let fused = if hd.is_multiple_of(32) { quant } else { 0 };
        let launched = if decode {
            let value_parts = if parts == 1 && hd.is_multiple_of(64) {
                2
            } else {
                1
            };
            self.dispatch(
                Kernel::FlashDecode,
                nh * wg * parts * value_parts,
                wg,
                &[
                    Mem(out),
                    Mem(fused),
                    Mem(q),
                    Mem(kc),
                    Mem(vc),
                    U32(layer as u32),
                    U32(pos as u32),
                    U32(window as u32),
                    U32(nh as u32),
                    U32(nhkv as u32),
                    U32(max_seq as u32),
                    U32(hd as u32),
                    F32(scale * std::f32::consts::LOG2_E),
                    U32(parts as u32),
                    U32(value_parts as u32),
                    Mem(partial),
                ],
            )
        } else {
            self.dispatch(
                Kernel::Flash,
                batch * nh * wg * parts,
                wg,
                &[
                    Mem(out),
                    Mem(fused),
                    Mem(q),
                    Mem(kc),
                    Mem(vc),
                    U32(layer as u32),
                    U32(pos as u32),
                    U32(window as u32),
                    U32(nh as u32),
                    U32(nhkv as u32),
                    U32(max_seq as u32),
                    U32(hd as u32),
                    F32(scale * std::f32::consts::LOG2_E),
                    U32(parts as u32),
                    Mem(partial),
                ],
            )
        };
        if !launched {
            return false;
        }
        if parts > 1
            && !self.dispatch(
                Kernel::FlashMerge,
                batch * nh * hd.div_ceil(32),
                wg.min(32),
                &[
                    Mem(out),
                    Mem(fused),
                    Mem(partial),
                    U32(parts as u32),
                    U32((batch * nh) as u32),
                    U32(hd as u32),
                ],
            )
        {
            return false;
        }
        fused != 0 || quant == 0 || self.launch_quantize(quant, out, nh * hd, batch)
    }

    pub fn launch_embed(
        &self,
        out: usize,
        w: usize,
        dtype: DType,
        tokens: &[u32],
        cols: usize,
    ) -> bool {
        use Arg::*;
        if tokens.is_empty() || tokens.len() > PREFILL_BATCH {
            return false;
        }
        let k = match dtype {
            DType::F32 => Kernel::EmbedF32,
            DType::F16 => Kernel::EmbedF16,
            DType::Q8_0 => Kernel::EmbedQ8,
            DType::Q4_0 => Kernel::EmbedQ4,
            DType::Q4_K => Kernel::EmbedQ4k,
            DType::Q5_K => Kernel::EmbedQ5k,
            DType::Q6_K => Kernel::EmbedQ6k,
            DType::Q4_1 => Kernel::EmbedQ41,
            DType::Q5_0 => Kernel::EmbedQ50,
            DType::Q5_1 => Kernel::EmbedQ51,
            DType::Q2_K => Kernel::EmbedQ2k,
            DType::Q3_K => Kernel::EmbedQ3k,
            DType::IQ4_NL => Kernel::EmbedIq4nl,
            DType::IQ4_XS => Kernel::EmbedIq4xs,
            DType::MXFP4 => Kernel::EmbedMxfp4,
            DType::TQ1_0 => Kernel::EmbedTq10,
            DType::TQ2_0 => Kernel::EmbedTq20,
            _ => return false,
        };
        // Keep the argument footprint below the embedded profile limit.
        tokens.chunks(32).enumerate().all(|(chunk_index, chunk)| {
            let mut ids = [[0; 16]; 2];
            for (dst, src) in ids.iter_mut().zip(chunk.chunks(16)) {
                dst[..src.len()].copy_from_slice(src);
            }
            self.dispatch(
                k,
                cols * chunk.len(),
                self.workgroup_size.min(32),
                &[
                    Mem(out),
                    Mem(w),
                    Tokens(&ids[0]),
                    Tokens(&ids[1]),
                    U32(cols as u32),
                    U32(chunk.len() as u32),
                    U32((32 * chunk_index) as u32),
                ],
            )
        })
    }

    pub fn write_f32_buffer(&self, dst: usize, src: &[f32]) -> bool {
        unsafe {
            (self.fns.write_buffer)(
                self.queue,
                dst as ClMem,
                1,
                0,
                src.len() * 4,
                src.as_ptr().cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) == CL_SUCCESS
        }
    }

    pub fn finish_argmax(
        &self,
        out_id: usize,
        partial_ids: usize,
        partial_vals: usize,
        logits: usize,
        n: u32,
    ) -> Option<u32> {
        use Arg::*;
        let wg = self.workgroup_size;
        let groups = ARGMAX_GROUPS.min((n as usize).div_ceil(wg));
        if !self.dispatch(
            Kernel::ArgmaxPartial,
            groups * wg,
            wg,
            &[Mem(partial_ids), Mem(partial_vals), Mem(logits), U32(n)],
        ) || !self.dispatch(
            Kernel::ArgmaxFinish,
            wg,
            wg,
            &[
                Mem(out_id),
                Mem(partial_ids),
                Mem(partial_vals),
                U32(groups as u32),
            ],
        ) {
            return None;
        }
        unsafe {
            let mut best = 0u32;
            if (self.fns.read_buffer)(
                self.queue,
                out_id as ClMem,
                1,
                0,
                4,
                (&mut best as *mut u32).cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) != CL_SUCCESS
            {
                return None;
            }
            self.collect_profile();
            Some(best)
        }
    }

    pub fn finish_logits(&self, dst: &mut [f32], logits: usize) -> bool {
        unsafe {
            let ok = (self.fns.read_buffer)(
                self.queue,
                logits as ClMem,
                1,
                0,
                dst.len() * 4,
                dst.as_mut_ptr().cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) == CL_SUCCESS;
            self.collect_profile();
            ok
        }
    }

    pub fn try_matmul_vec(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> bool {
        let dtype = w.dtype();
        if !Self::supports_dtype(dtype) {
            return false;
        }
        let rows = w.rows();
        let cols = w.cols();
        if out.len() < rows
            || x.len() < cols
            || rows == 0
            || cols == 0
            || rows > u32::MAX as usize
            || cols > u32::MAX as usize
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
        let kern = match dtype {
            DType::F32 => Kernel::GemvF32,
            DType::F16 => Kernel::GemvF16,
            DType::Q8_0 => Kernel::GemvQ8,
            DType::Q4_0 => Kernel::GemvQ4,
            DType::Q4_K => Kernel::GemvQ4k,
            DType::Q5_K => Kernel::GemvQ5k,
            DType::Q6_K => Kernel::GemvQ6k,
            _ => match Self::extra_gemv_kernel(dtype) {
                Some(kernel) => kernel,
                None => return false,
            },
        };
        let Some(x_bytes) = cols.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(out_bytes) = rows.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let Some(d_w) = self.get_or_upload_weight(w) else {
            return false;
        };
        unsafe {
            if !self.ensure_buffer(true, x_bytes, CL_MEM_READ_ONLY)
                || !self.ensure_buffer(false, out_bytes, CL_MEM_WRITE_ONLY)
            {
                return false;
            }
            if (self.fns.write_buffer)(
                self.queue,
                self.d_x,
                0,
                0,
                x_bytes,
                x.as_ptr().cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) != CL_SUCCESS
            {
                return false;
            }
            if !self.dispatch(
                kern,
                rows * self.workgroup_size,
                self.workgroup_size,
                &[
                    Arg::Mem(self.d_out as usize),
                    Arg::Mem(d_w),
                    Arg::Mem(self.d_x as usize),
                    Arg::U32(rows as u32),
                    Arg::U32(cols as u32),
                ],
            ) || (self.fns.read_buffer)(
                self.queue,
                self.d_out,
                1,
                0,
                out_bytes,
                out.as_mut_ptr().cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) != CL_SUCCESS
            {
                // A failed dispatch or read can leave the host upload pending.
                self.finish_queue();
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

impl Drop for OpenClBackend {
    fn drop(&mut self) {
        if self.profile.is_some() {
            self.finish_queue();
        }
        unsafe {
            for (m, _) in self.resident_allocs.drain(..) {
                (self.fns.release_mem)(m);
            }
            for (_, m) in self.weights.drain() {
                (self.fns.release_mem)(m);
            }
            if !self.d_x.is_null() {
                (self.fns.release_mem)(self.d_x);
            }
            if !self.d_out.is_null() {
                (self.fns.release_mem)(self.d_out);
            }
            if let Some(profile) = &self.profile {
                let profile = profile.borrow();
                for (phase, times) in [
                    ("prefill", &profile.prefill_times),
                    ("decode", &profile.decode_times),
                ] {
                    let mut total = 0;
                    for (kernel, &(_, name)) in self.kernels.iter().zip(KERNELS) {
                        if let Some(&(count, ns)) = times.get(&(*kernel as usize)) {
                            total += ns;
                            let name = std::ffi::CStr::from_bytes_with_nul(name)
                                .map(|name| name.to_string_lossy())
                                .unwrap_or_default();
                            eprintln!(
                                "[opencl profile] {phase} {name} {count} calls {:.3} ms",
                                ns as f64 / 1e6
                            );
                        }
                    }
                    eprintln!(
                        "[opencl profile] {phase} device kernels {:.3} ms",
                        total as f64 / 1e6
                    );
                }
            }
            for k in self.kernels.drain(..) {
                if !k.is_null() {
                    (self.fns.release_kernel)(k);
                }
            }
            if !self.prog.is_null() {
                (self.fns.release_program)(self.prog);
            }
            if !self.queue.is_null() {
                (self.fns.release_queue)(self.queue);
            }
            if !self.ctx.is_null() {
                (self.fns.release_context)(self.ctx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequantize_row, f32_to_f16_scalar};
    use crate::types::TensorMeta;
    use std::sync::Arc;

    fn extra_quantized_weights(dtype: DType, rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let mut weights: Vec<_> = (0..rows * dtype.row_bytes(cols))
            .map(|i| ((i * 149 + i / 11 + seed * 13) & 255) as u8)
            .collect();
        let scale = f32_to_f16_scalar(0.008).to_le_bytes();
        let min = f32_to_f16_scalar(0.001).to_le_bytes();
        for block in weights.chunks_exact_mut(dtype.type_bytes()) {
            match dtype {
                DType::Q5_0 | DType::IQ4_NL | DType::IQ4_XS => block[..2].copy_from_slice(&scale),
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

        let Some(mut ocl) = OpenClBackend::try_init() else {
            eprintln!("Skipping OpenCL extra quantized GEMV check: no OpenCL GPU");
            return;
        };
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
                let weights = extra_quantized_weights(dtype, rows, cols, 171 + fi + rows);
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
                    ocl.try_matmul_vec(&mut actual, &tensor, &input, Some(&bias)),
                    "{} OpenCL dispatch failed",
                    dtype.name()
                );
                let max_error = max_abs_error(&actual, &reference);
                assert!(
                    max_error < 1e-3,
                    "OpenCL {} {rows}x{cols}: max_abs_err {max_error}",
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
                let d_w = ocl.get_or_upload_weight(&tensor).unwrap();
                let d_x = ocl.upload_f32_vec(&batch_input).unwrap();
                let d_bias = ocl.upload_f32_vec(&bias).unwrap();
                let d_out = ocl.alloc_dev(batch * rows * size_of::<f32>()).unwrap();
                let quant = ocl.alloc_dev(batch * (cols / 32) * Q8_1_BYTES).unwrap();
                assert!(ocl.launch_quantize(quant, d_x, cols, batch));
                assert!(ocl.project(
                    d_out,
                    d_w,
                    dtype,
                    rows,
                    cols,
                    d_x,
                    quant,
                    d_bias,
                    0,
                    batch,
                    cols,
                    (0, 0)
                ));
                let mut projected = vec![f32::NAN; batch * rows];
                assert!(ocl.finish_logits(&mut projected, d_out));
                let project_error = max_abs_error(&projected, &batch_reference);
                assert!(
                    project_error < 1e-3,
                    "OpenCL project {} {rows}x{cols}: max_abs_err {project_error}",
                    dtype.name()
                );

                let embedded = ocl.alloc_dev(cols * size_of::<f32>()).unwrap();
                assert!(ocl.launch_embed(embedded, d_w, dtype, &[1], cols));
                let mut embedded_host = vec![f32::NAN; cols];
                assert!(ocl.finish_logits(&mut embedded_host, embedded));
                let mut expected_embed = vec![0.0; cols];
                let row_bytes = dtype.row_bytes(cols);
                dequantize_row(
                    dtype,
                    &tensor.data()[row_bytes..2 * row_bytes],
                    &mut expected_embed,
                )
                .unwrap();
                let embed_error = max_abs_error(&embedded_host, &expected_embed);
                assert!(
                    embed_error < 1e-6,
                    "OpenCL embed {} {rows}x{cols}: max_abs_err {embed_error}",
                    dtype.name()
                );
                eprintln!(
                    "OpenCL {} {rows}x{cols} max_abs_err {max_error:.8} project {project_error:.8} embed {embed_error:.8}",
                    dtype.name()
                );
            }
        }
    }

    #[test]
    fn resident_quantized_projection_matches_reference() {
        let Some(mut ocl) = OpenClBackend::try_init() else {
            eprintln!("Skipping OpenCL projection check: no OpenCL GPU");
            return;
        };
        eprintln!("Checking projections on {}", ocl.device_name());
        let (rows, cols) = (17, 512);
        let mut rng = 1u32;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 24) as u8
        };
        let mut tensors = Vec::new();
        for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::Q8_0] {
            let row_bytes = dtype.row_bytes(cols);
            let mut bytes: Vec<u8> = (0..rows * row_bytes).map(|_| next()).collect();
            let scale = f32_to_f16_scalar(0.008).to_le_bytes();
            for block in bytes.chunks_exact_mut(dtype.type_bytes()) {
                match dtype {
                    DType::Q4_K | DType::Q5_K => {
                        block[..2].copy_from_slice(&scale);
                        block[2..4].copy_from_slice(&scale);
                    }
                    DType::Q6_K => block[208..210].copy_from_slice(&scale),
                    DType::Q8_0 => block[..2].copy_from_slice(&scale),
                    _ => unreachable!(),
                }
            }
            let mut weights = vec![0.0; rows * cols];
            for (src, row) in bytes
                .chunks_exact(row_bytes)
                .zip(weights.chunks_exact_mut(cols))
            {
                dequantize_row(dtype, src, row).unwrap();
            }
            let len = bytes.len();
            let tensor = TensorView::new(
                TensorMeta {
                    name: String::new(),
                    dims: vec![cols as u64, rows as u64],
                    dtype,
                    offset: 0,
                },
                Arc::new(bytes),
                0,
                len,
            );
            // Retain the backing while the pointer-keyed weight cache uses it.
            tensors.push(tensor);
            let tensor = tensors.last().unwrap();
            let w = ocl.get_or_upload_weight(tensor).unwrap();
            let embedded = ocl.alloc_dev(cols * size_of::<f32>()).unwrap();
            assert!(ocl.launch_embed(embedded, w, dtype, &[1], cols));
            ocl.evict_weight(tensor);
            let mut got_embed = vec![0.0; cols];
            assert!(ocl.finish_logits(&mut got_embed, embedded));
            for (got, want) in got_embed.iter().zip(&weights[cols..2 * cols]) {
                assert!(
                    (got - want).abs() < 1e-6,
                    "{dtype:?} embed: {got} vs {want}"
                );
            }
            let w = ocl.get_or_upload_weight(tensor).unwrap();
            let mut max_error = 0.0f32;
            for batch in [1, 9, 32, PREFILL_BATCH - 1, PREFILL_BATCH] {
                let x: Vec<f32> = (0..batch * cols)
                    .map(|_| (next() as f32 - 128.0) / 90.0)
                    .collect();
                let bias: Vec<f32> = (0..rows).map(|i| i as f32 * 0.03).collect();
                let dx = ocl.upload_f32_vec(&x).unwrap();
                let db = ocl.upload_f32_vec(&bias).unwrap();
                let out = ocl.upload_f32_vec(&vec![0.5; batch * rows]).unwrap();
                let quant = ocl.alloc_dev(batch * (cols / 32) * Q8_1_BYTES).unwrap();
                assert!(ocl.launch_quantize(quant, dx, cols, batch));
                let scratch_bytes = 8 * batch * rows * size_of::<f32>();
                let scratch = ocl.alloc_dev(scratch_bytes).unwrap();
                assert!(ocl.project(
                    out,
                    w,
                    dtype,
                    rows,
                    cols,
                    dx,
                    quant,
                    db,
                    out,
                    batch,
                    cols,
                    (scratch, scratch_bytes)
                ));
                let mut got = vec![0.0; batch * rows];
                assert!(ocl.finish_logits(&mut got, out));
                let mut blocks = vec![0u8; batch * (cols / 32) * Q8_1_BYTES];
                let read = unsafe {
                    (ocl.fns.read_buffer)(
                        ocl.queue,
                        quant as ClMem,
                        1,
                        0,
                        blocks.len(),
                        blocks.as_mut_ptr().cast(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    )
                };
                assert_eq!(read, CL_SUCCESS);
                let mut qx = Vec::with_capacity(x.len());
                for (raw, original) in blocks
                    .as_chunks::<Q8_1_BYTES>()
                    .0
                    .iter()
                    .zip(x.as_chunks::<32>().0)
                {
                    let d = f32::from_ne_bytes(raw[..4].try_into().unwrap());
                    let s = f32::from_ne_bytes(raw[4..8].try_into().unwrap());
                    let mut sum = 0i32;
                    for (&q, &original) in raw[8..].iter().zip(original) {
                        let q = q as i8 as i32;
                        let decoded = q as f32 * d;
                        assert!((decoded - original).abs() <= 0.5001 * d + 1e-6);
                        qx.push(decoded);
                        sum += q;
                    }
                    assert!((s - (sum as f32 * d)).abs() < 1e-6);
                }
                for (b, qx) in qx.chunks_exact(cols).enumerate() {
                    for (r, w) in weights.chunks_exact(cols).enumerate() {
                        let dot = w.iter().zip(qx).map(|(w, x)| w * x).sum::<f32>();
                        let expected = dot + bias[r] + 0.5;
                        let error = (got[b * rows + r] - expected).abs();
                        max_error = max_error.max(error);
                        assert!(
                            error < 0.00025 * (1.0 + expected.abs()),
                            "{dtype:?} batch {batch}, token {b}, row {r}: {error}"
                        );
                    }
                }
            }
            eprintln!("{dtype:?} OpenCL projection vs CPU max absolute error = {max_error:.8}");
        }

        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.13).sin()).collect();
        let input = ocl.upload_f32_vec(&x).unwrap();
        let quant = ocl.alloc_dev(cols / 32 * Q8_1_BYTES).unwrap();
        assert!(ocl.launch_quantize(quant, input, cols, 1));
        let [q, k, v] = [(0, 0.25), (0, -0.5), (1, 0.75)].map(|(i, bias)| {
            let w = &tensors[i];
            let weight = ocl.get_or_upload_weight(w).unwrap();
            let db = ocl.upload_f32_vec(&vec![bias; rows]).unwrap();
            (
                ocl.alloc_dev(rows * size_of::<f32>()).unwrap(),
                weight,
                db,
                w,
            )
        });
        if let Some(ok) = ocl.project_qkv_k(quant, [q, k, v]) {
            assert!(ok);
            for (out, weight, bias, tensor) in [q, k, v] {
                let reference = ocl.alloc_dev(rows * size_of::<f32>()).unwrap();
                assert!(ocl.project(
                    reference,
                    weight,
                    tensor.dtype(),
                    rows,
                    cols,
                    input,
                    quant,
                    bias,
                    0,
                    1,
                    cols,
                    (0, 0)
                ));
                let mut fused = vec![0.0; rows];
                let mut separate = vec![0.0; rows];
                assert!(ocl.finish_logits(&mut fused, out));
                assert!(ocl.finish_logits(&mut separate, reference));
                for (fused, separate) in fused.into_iter().zip(separate) {
                    assert!((fused - separate).abs() < 0.00001 * (1.0 + separate.abs()));
                }
            }
        }
    }

    #[test]
    fn split_attention_matches_causal_window_reference() {
        let Some(mut ocl) = OpenClBackend::try_init() else {
            eprintln!("Skipping OpenCL attention check: no OpenCL GPU");
            return;
        };
        eprintln!("Checking attention on {}", ocl.device_name());
        let heads = 2;
        for (hd, seq, window) in [(11, 145, 129), (128, 255, 231), (128, 31, 0)] {
            let q: Vec<f32> = (0..heads * hd).map(|i| (i as f32 * 0.13).sin()).collect();
            let k: Vec<f32> = (0..seq * hd).map(|i| (i as f32 * 0.19).sin()).collect();
            let v: Vec<f32> = (0..seq * hd).map(|i| (i as f32 * 0.23).cos()).collect();
            let dq = ocl.upload_f32_vec(&q.repeat(seq)).unwrap();
            let dk = ocl.upload_f32_vec(&k).unwrap();
            let dv = ocl.upload_f32_vec(&v).unwrap();
            let kc = ocl.alloc_dev(seq * hd * 2).unwrap();
            let vc = ocl.alloc_dev(seq * hd * 2).unwrap();
            assert!(ocl.launch_rope_kv_write(
                dq, dk, dv, kc, vc, 0, 0, 0, 0, heads, 1, hd, 0, false, seq, seq
            ));
            let out = ocl.alloc_dev(2 * q.len() * 4).unwrap();
            let quant_bytes = 2 * heads * (hd / 32) * Q8_1_BYTES;
            let quant = if hd % 32 == 0 {
                ocl.alloc_dev(quant_bytes).unwrap()
            } else {
                0
            };
            let scratch = ocl
                .alloc_dev(OpenClBackend::flash_scratch_bytes(heads, hd, seq, 2))
                .unwrap();
            let scale = 1.0 / (hd as f32).sqrt();
            let reference = if quant != 0 {
                ocl.alloc_dev(quant_bytes).unwrap()
            } else {
                0
            };
            let verify_quant = |batch| {
                if quant == 0 {
                    return;
                }
                let bytes = quant_bytes / 2 * batch;
                assert!(ocl.launch_quantize(reference, out, heads * hd, batch));
                let mut fused = vec![0.0; bytes / size_of::<f32>()];
                let mut separate = fused.clone();
                assert!(ocl.finish_logits(&mut fused, quant));
                assert!(ocl.finish_logits(&mut separate, reference));
                assert!(fused
                    .iter()
                    .zip(separate)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            };
            assert!(ocl.launch_flash(
                out,
                quant,
                scratch,
                dq,
                kc,
                vc,
                0,
                seq - 1,
                window,
                heads,
                1,
                seq,
                hd,
                scale,
                1
            ));
            let mut got = vec![0.0; q.len()];
            assert!(ocl.finish_logits(&mut got, out));
            verify_quant(1);
            assert!(ocl.launch_flash(
                out,
                quant,
                scratch,
                dq,
                kc,
                vc,
                0,
                seq - 2,
                window,
                heads,
                1,
                seq,
                hd,
                scale,
                2
            ));
            let mut batched = vec![0.0; 2 * q.len()];
            assert!(ocl.finish_logits(&mut batched, out));
            verify_quant(2);
            for (head, q) in q.chunks_exact(hd).enumerate() {
                let mut expected = vec![0.0; hd];
                let mut denom = 0.0;
                let first = if window == 0 {
                    0
                } else {
                    seq.saturating_sub(window)
                };
                for t in first..seq {
                    let score: f32 = q
                        .iter()
                        .zip(&k[t * hd..(t + 1) * hd])
                        .map(|(q, k)| q * k)
                        .sum();
                    let p = (score * scale).exp();
                    denom += p;
                    for (sum, v) in expected.iter_mut().zip(&v[t * hd..(t + 1) * hd]) {
                        *sum += p * v;
                    }
                }
                for (d, x) in expected.into_iter().enumerate() {
                    let i = head * hd + d;
                    assert!((got[i] - x / denom).abs() < 0.0005);
                    assert!((batched[heads * hd + i] - x / denom).abs() < 0.0005);
                }
            }
        }
    }
}
