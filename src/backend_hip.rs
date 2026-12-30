// Kernel launches use explicit buffer addresses, dimensions, and strides.
#![allow(clippy::too_many_arguments)]

use crate::dynlib::DynLib;
use crate::types::{err, DType, Result, SiliexError, TensorView};
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_void, CString};

type HipError = i32;
type HiprtcResult = i32;
type HipDevicePtr = usize;
type HipStream = *mut c_void;
type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HiprtcProgram = *mut c_void;

const HIP_SUCCESS: HipError = 0;
const HIPRTC_SUCCESS: HiprtcResult = 0;
const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const HIP_DEVICE_ATTRIBUTE_WARP_SIZE_MODERN: i32 = 87;
const HIP_DEVICE_ATTRIBUTE_WARP_SIZE_LEGACY: i32 = 9;
const Q8_1_BLOCK_BYTES: usize = 40;
const KERNEL_BLOCK: u32 = 256;

type HipInit = unsafe extern "system" fn(u32) -> HipError;
type HipGetDeviceCount = unsafe extern "system" fn(*mut i32) -> HipError;
type HipSetDevice = unsafe extern "system" fn(i32) -> HipError;
type HipDeviceGetName = unsafe extern "system" fn(*mut c_char, i32, i32) -> HipError;
type HipDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, i32) -> HipError;
type HipRuntimeGetVersion = unsafe extern "system" fn(*mut i32) -> HipError;
type HipGetDeviceProperties = unsafe extern "system" fn(*mut c_void, i32) -> HipError;
type HipMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> HipError;
type HipMalloc = unsafe extern "system" fn(*mut *mut c_void, usize) -> HipError;
type HipFree = unsafe extern "system" fn(*mut c_void) -> HipError;
type HipMemcpy = unsafe extern "system" fn(*mut c_void, *const c_void, usize, i32) -> HipError;
type HipDeviceSynchronize = unsafe extern "system" fn() -> HipError;
type HipStreamCreate = unsafe extern "system" fn(*mut HipStream) -> HipError;
type HipStreamDestroy = unsafe extern "system" fn(HipStream) -> HipError;
type HipStreamSynchronize = unsafe extern "system" fn(HipStream) -> HipError;
type HipModuleLoadData = unsafe extern "system" fn(*mut HipModule, *const c_void) -> HipError;
type HipModuleUnload = unsafe extern "system" fn(HipModule) -> HipError;
type HipModuleGetFunction =
    unsafe extern "system" fn(*mut HipFunction, HipModule, *const c_char) -> HipError;
type HipModuleLaunchKernel = unsafe extern "system" fn(
    HipFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    HipStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipError;

struct HipFns {
    init: HipInit,
    device_count: HipGetDeviceCount,
    set_device: HipSetDevice,
    device_name: HipDeviceGetName,
    device_attribute: HipDeviceGetAttribute,
    runtime_version: Option<HipRuntimeGetVersion>,
    props_r0600: Option<HipGetDeviceProperties>,
    props_r0000: Option<HipGetDeviceProperties>,
    props_unversioned: Option<HipGetDeviceProperties>,
    mem_info: HipMemGetInfo,
    malloc: HipMalloc,
    free: HipFree,
    memcpy: HipMemcpy,
    device_sync: HipDeviceSynchronize,
    stream_create: HipStreamCreate,
    stream_destroy: HipStreamDestroy,
    stream_sync: HipStreamSynchronize,
    module_load: HipModuleLoadData,
    module_unload: HipModuleUnload,
    module_fn: HipModuleGetFunction,
    launch: HipModuleLaunchKernel,
}

type HiprtcCreateProgram = unsafe extern "system" fn(
    *mut HiprtcProgram,
    *const c_char,
    *const c_char,
    i32,
    *const *const c_char,
    *const *const c_char,
) -> HiprtcResult;
type HiprtcCompileProgram =
    unsafe extern "system" fn(HiprtcProgram, i32, *const *const c_char) -> HiprtcResult;
type HiprtcGetCodeSize = unsafe extern "system" fn(HiprtcProgram, *mut usize) -> HiprtcResult;
type HiprtcGetCode = unsafe extern "system" fn(HiprtcProgram, *mut c_char) -> HiprtcResult;
type HiprtcDestroyProgram = unsafe extern "system" fn(*mut HiprtcProgram) -> HiprtcResult;
type HiprtcGetLogSize = unsafe extern "system" fn(HiprtcProgram, *mut usize) -> HiprtcResult;
type HiprtcGetLog = unsafe extern "system" fn(HiprtcProgram, *mut c_char) -> HiprtcResult;

struct HiprtcFns {
    create: HiprtcCreateProgram,
    compile: HiprtcCompileProgram,
    code_size: HiprtcGetCodeSize,
    code: HiprtcGetCode,
    destroy: HiprtcDestroyProgram,
    log_size: Option<HiprtcGetLogSize>,
    log: Option<HiprtcGetLog>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PropLayout {
    R0600,
    R0000,
}

impl PropLayout {
    fn total_mem_offset(self) -> usize {
        match self {
            Self::R0600 => 288,
            Self::R0000 => 256,
        }
    }
    fn warp_offset(self) -> usize {
        match self {
            Self::R0600 => 308,
            Self::R0000 => 276,
        }
    }
    fn arch_offset(self) -> usize {
        match self {
            Self::R0600 => 1160,
            Self::R0000 => 396,
        }
    }
}

#[repr(C, align(8))]
struct PropStorage([u8; 2048]);

impl PropStorage {
    fn new() -> Self {
        Self([0; 2048])
    }
    fn usize_at(&self, offset: usize) -> usize {
        self.0
            .get(offset..offset + 8)
            .and_then(|s| s.try_into().ok())
            .map(usize::from_le_bytes)
            .unwrap_or(0)
    }
    fn i32_at(&self, offset: usize) -> i32 {
        self.0
            .get(offset..offset + 4)
            .and_then(|s| s.try_into().ok())
            .map(i32::from_le_bytes)
            .unwrap_or(0)
    }
    fn string_at(&self, offset: usize) -> String {
        let bytes = self.0.get(offset..offset + 256).unwrap_or(&[]);
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
    }
}

const KERNEL_NAMES: &[&str] = &[
    "quantize_q8_1_f32",
    "gemv_q4_k",
    "gemv_q5_k",
    "gemv_q6_k",
    "gemv_q8_0",
    "gemv_q4_0",
    "gemv_f16",
    "gemv_f32",
    "gemm_q4_k_batch",
    "gemm_q6_k_batch",
    "gemm_q8_0_batch",
    "embed_f32",
    "embed_f16",
    "embed_q8_0",
    "embed_q4_0",
    "embed_q4_k",
    "embed_q5_k",
    "embed_q6_k",
    "rmsnorm_f32",
    "rmsnorm_per_head_f32",
    "rope_kv_write_f16",
    "flash_decode_f16",
    "silu_mul_f32",
    "add_residual_f32",
    "argmax_f32",
];

pub struct HipBackend {
    _hip: DynLib,
    _hiprtc: DynLib,
    fns: HipFns,
    device: i32,
    stream: HipStream,
    module: HipModule,
    kernels: HashMap<&'static str, HipFunction>,
    device_name: String,
    arch_name: String,
    wave_size: usize,
    total_mem: usize,
    vram_budget: usize,
    used_vram: usize,
    weights: HashMap<usize, (HipDevicePtr, usize)>,
    weight_order: VecDeque<usize>,
    resident_allocs: Vec<(HipDevicePtr, usize)>,
    d_x: HipDevicePtr,
    d_out: HipDevicePtr,
    d_x_cap: usize,
    d_out_cap: usize,
}

// HIP runtime handles are thread-safe for independent calls. Inference code
// serializes access through `&mut HipBackend`, matching CUDA/OpenCL ownership.
unsafe impl Send for HipBackend {}

impl HipBackend {
    pub fn try_new() -> Option<Self> {
        #[cfg(windows)]
        let hip_names = &[c"amdhip64.dll", c"amdhip64_7.dll", c"amdhip64_6.dll"];
        #[cfg(all(unix, not(target_os = "macos")))]
        let hip_names = &[
            c"libamdhip64.so.7",
            c"libamdhip64.so.6",
            c"libamdhip64.so.5",
            c"libamdhip64.so",
        ];
        #[cfg(not(any(windows, all(unix, not(target_os = "macos")))))]
        let hip_names = &[];
        #[cfg(windows)]
        let rtc_names = &[
            c"hiprtc0603.dll",
            c"hiprtc0602.dll",
            c"hiprtc0601.dll",
            c"hiprtc0600.dll",
            c"hiprtc.dll",
        ];
        #[cfg(all(unix, not(target_os = "macos")))]
        let rtc_names = &[
            c"libhiprtc.so.7",
            c"libhiprtc.so.6",
            c"libhiprtc.so.5",
            c"libhiprtc.so",
        ];
        #[cfg(not(any(windows, all(unix, not(target_os = "macos")))))]
        let rtc_names = &[];
        let hip = DynLib::open(hip_names)?;
        let rtc = DynLib::open(rtc_names)?;
        macro_rules! sym {
            ($lib:expr, $t:ty, $n:literal) => {
                unsafe { $lib.sym::<$t>(concat!($n, "\0").as_bytes()) }?
            };
        }
        macro_rules! opt_sym {
            ($lib:expr, $t:ty, $n:literal) => {
                unsafe { $lib.sym::<$t>(concat!($n, "\0").as_bytes()) }
            };
        }
        let fns = HipFns {
            init: sym!(hip, HipInit, "hipInit"),
            device_count: sym!(hip, HipGetDeviceCount, "hipGetDeviceCount"),
            set_device: sym!(hip, HipSetDevice, "hipSetDevice"),
            device_name: sym!(hip, HipDeviceGetName, "hipDeviceGetName"),
            device_attribute: sym!(hip, HipDeviceGetAttribute, "hipDeviceGetAttribute"),
            runtime_version: opt_sym!(hip, HipRuntimeGetVersion, "hipRuntimeGetVersion"),
            props_r0600: opt_sym!(hip, HipGetDeviceProperties, "hipGetDevicePropertiesR0600"),
            props_r0000: opt_sym!(hip, HipGetDeviceProperties, "hipGetDevicePropertiesR0000"),
            props_unversioned: opt_sym!(hip, HipGetDeviceProperties, "hipGetDeviceProperties"),
            mem_info: sym!(hip, HipMemGetInfo, "hipMemGetInfo"),
            malloc: sym!(hip, HipMalloc, "hipMalloc"),
            free: sym!(hip, HipFree, "hipFree"),
            memcpy: sym!(hip, HipMemcpy, "hipMemcpy"),
            device_sync: sym!(hip, HipDeviceSynchronize, "hipDeviceSynchronize"),
            stream_create: sym!(hip, HipStreamCreate, "hipStreamCreate"),
            stream_destroy: sym!(hip, HipStreamDestroy, "hipStreamDestroy"),
            stream_sync: sym!(hip, HipStreamSynchronize, "hipStreamSynchronize"),
            module_load: sym!(hip, HipModuleLoadData, "hipModuleLoadData"),
            module_unload: sym!(hip, HipModuleUnload, "hipModuleUnload"),
            module_fn: sym!(hip, HipModuleGetFunction, "hipModuleGetFunction"),
            launch: sym!(hip, HipModuleLaunchKernel, "hipModuleLaunchKernel"),
        };
        let rtc_fns = HiprtcFns {
            create: sym!(rtc, HiprtcCreateProgram, "hiprtcCreateProgram"),
            compile: sym!(rtc, HiprtcCompileProgram, "hiprtcCompileProgram"),
            code_size: sym!(rtc, HiprtcGetCodeSize, "hiprtcGetCodeSize"),
            code: sym!(rtc, HiprtcGetCode, "hiprtcGetCode"),
            destroy: sym!(rtc, HiprtcDestroyProgram, "hiprtcDestroyProgram"),
            log_size: opt_sym!(rtc, HiprtcGetLogSize, "hiprtcGetProgramLogSize"),
            log: opt_sym!(rtc, HiprtcGetLog, "hiprtcGetProgramLog"),
        };
        unsafe {
            if (fns.init)(0) != HIP_SUCCESS {
                return None;
            }
            let mut count = 0;
            if (fns.device_count)(&mut count) != HIP_SUCCESS || count <= 0 {
                return None;
            }
            let preferred = std::env::var("SILIEX_HIP_DEVICE")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .filter(|&i| i >= 0 && i < count);
            let mut order = Vec::with_capacity(count as usize);
            if let Some(first) = preferred {
                order.push(first);
            }
            order.extend((0..count).filter(|&d| Some(d) != preferred));
            let mut selected = None;
            for dev in order {
                if (fns.set_device)(dev) == HIP_SUCCESS {
                    if let Some(props) = Self::query_props(&fns, dev) {
                        selected = Some((dev, props));
                        break;
                    }
                }
            }
            let (device, (props, layout)) = selected?;
            if (fns.set_device)(device) != HIP_SUCCESS {
                return None;
            }
            let mut raw_name = [0 as c_char; 256];
            let device_name =
                if (fns.device_name)(raw_name.as_mut_ptr(), 256, device) == HIP_SUCCESS {
                    let bytes = raw_name.iter().map(|&c| c as u8).collect::<Vec<_>>();
                    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                    String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
                } else {
                    props.string_at(0)
                };
            let arch_name = props.string_at(layout.arch_offset());
            if arch_name.is_empty() {
                return None;
            }
            let mut total_mem = props.usize_at(layout.total_mem_offset());
            let (mut free_mem, mut info_total) = (0usize, 0usize);
            if (fns.mem_info)(&mut free_mem, &mut info_total) == HIP_SUCCESS {
                total_mem = total_mem.max(info_total);
            }
            if total_mem == 0 {
                return None;
            }
            let mut warp_attr = 0;
            let modern_attr = (fns.device_attribute)(
                &mut warp_attr,
                HIP_DEVICE_ATTRIBUTE_WARP_SIZE_MODERN,
                device,
            ) == HIP_SUCCESS;
            if !modern_attr || !matches!(warp_attr, 32 | 64) {
                warp_attr = 0;
                let legacy_attr = (fns.device_attribute)(
                    &mut warp_attr,
                    HIP_DEVICE_ATTRIBUTE_WARP_SIZE_LEGACY,
                    device,
                ) == HIP_SUCCESS;
                if !legacy_attr || !matches!(warp_attr, 32 | 64) {
                    warp_attr = props.i32_at(layout.warp_offset());
                }
            }
            let wave_size = if matches!(warp_attr, 32 | 64) {
                warp_attr as usize
            } else {
                wave_size_for_arch(&arch_name)
            };
            let mut stream = std::ptr::null_mut();
            if (fns.stream_create)(&mut stream) != HIP_SUCCESS {
                return None;
            }
            let Some((module, kernels)) =
                Self::compile_kernels(&fns, &rtc_fns, &arch_name, wave_size)
            else {
                (fns.stream_destroy)(stream);
                return None;
            };
            Some(Self {
                _hip: hip,
                _hiprtc: rtc,
                fns,
                device,
                stream,
                module,
                kernels,
                device_name,
                arch_name,
                wave_size,
                total_mem,
                vram_budget: total_mem.saturating_mul(7) / 10,
                used_vram: 0,
                weights: HashMap::new(),
                weight_order: VecDeque::new(),
                resident_allocs: Vec::new(),
                d_x: 0,
                d_out: 0,
                d_x_cap: 0,
                d_out_cap: 0,
            })
        }
    }

    pub fn try_init() -> Option<Self> {
        Self::try_new()
    }

    unsafe fn query_props(fns: &HipFns, device: i32) -> Option<(PropStorage, PropLayout)> {
        let mut props = PropStorage::new();
        if let Some(f) = fns.props_r0600 {
            if f((&mut props as *mut PropStorage).cast(), device) == HIP_SUCCESS {
                return Some((props, PropLayout::R0600));
            }
        }
        if let Some(f) = fns.props_r0000 {
            if f((&mut props as *mut PropStorage).cast(), device) == HIP_SUCCESS {
                return Some((props, PropLayout::R0000));
            }
        }
        let f = fns.props_unversioned?;
        if f((&mut props as *mut PropStorage).cast(), device) != HIP_SUCCESS {
            return None;
        }
        let mut version = 0;
        let modern = fns
            .runtime_version
            .is_some_and(|f| f(&mut version) == HIP_SUCCESS && version >= 60000);
        Some((
            props,
            if modern {
                PropLayout::R0600
            } else {
                PropLayout::R0000
            },
        ))
    }

    unsafe fn compile_kernels(
        fns: &HipFns,
        rtc: &HiprtcFns,
        arch: &str,
        wave_size: usize,
    ) -> Option<(HipModule, HashMap<&'static str, HipFunction>)> {
        let source = CString::new(include_str!("hip_kernels.cpp")).ok()?;
        let name = c"siliex_hip_kernels.cpp";
        let arch_opt = CString::new(format!("--gpu-architecture={arch}")).ok()?;
        let wave_opt = CString::new(format!("-DWAVE_SIZE={wave_size}")).ok()?;
        let sdot = if arch.starts_with("gfx9") {
            c"-DSILIEX_USE_SDOT4=1".as_ptr()
        } else {
            c"-DSILIEX_USE_SDOT4=0".as_ptr()
        };
        let opt2 = c"-O3";
        let stdopt = c"-std=c++17";
        let options = [
            arch_opt.as_ptr(),
            wave_opt.as_ptr(),
            sdot,
            opt2.as_ptr(),
            stdopt.as_ptr(),
        ];
        let mut program = std::ptr::null_mut();
        if (rtc.create)(
            &mut program,
            source.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        ) != HIPRTC_SUCCESS
        {
            return None;
        }
        let compile_rc = (rtc.compile)(program, options.len() as i32, options.as_ptr());
        if compile_rc != HIPRTC_SUCCESS {
            if std::env::var_os("SILIEX_HIP_DEBUG").is_some() {
                if let (Some(size_fn), Some(log_fn)) = (rtc.log_size, rtc.log) {
                    let mut size = 0usize;
                    if size_fn(program, &mut size) == HIPRTC_SUCCESS && size > 1 {
                        let mut log = vec![0u8; size];
                        if log_fn(program, log.as_mut_ptr().cast()) == HIPRTC_SUCCESS {
                            eprintln!(
                                "HIPRTC compile failed ({compile_rc}): {}",
                                String::from_utf8_lossy(&log)
                            );
                        }
                    }
                }
            }
            (rtc.destroy)(&mut program);
            return None;
        }
        let mut code_size = 0usize;
        if (rtc.code_size)(program, &mut code_size) != HIPRTC_SUCCESS || code_size == 0 {
            (rtc.destroy)(&mut program);
            return None;
        }
        let mut code = vec![0u8; code_size];
        if (rtc.code)(program, code.as_mut_ptr().cast()) != HIPRTC_SUCCESS {
            (rtc.destroy)(&mut program);
            return None;
        }
        (rtc.destroy)(&mut program);
        let mut module = std::ptr::null_mut();
        if (fns.module_load)(&mut module, code.as_ptr().cast()) != HIP_SUCCESS {
            return None;
        }
        let mut kernels = HashMap::with_capacity(KERNEL_NAMES.len());
        for &kernel in KERNEL_NAMES {
            let Ok(cname) = CString::new(kernel) else {
                (fns.module_unload)(module);
                return None;
            };
            let mut function = std::ptr::null_mut();
            if (fns.module_fn)(&mut function, module, cname.as_ptr()) != HIP_SUCCESS {
                (fns.module_unload)(module);
                return None;
            }
            kernels.insert(kernel, function);
        }
        Some((module, kernels))
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }
    pub fn arch_name(&self) -> &str {
        &self.arch_name
    }
    pub fn wave_size(&self) -> usize {
        self.wave_size
    }
    pub fn total_mem_bytes(&self) -> usize {
        self.total_mem
    }
    pub fn vram_budget_bytes(&self) -> usize {
        self.vram_budget
    }
    pub fn device_ordinal(&self) -> i32 {
        self.device
    }

    pub fn supports_dtype(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::F32
                | DType::F16
                | DType::Q8_0
                | DType::Q4_0
                | DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
        )
    }

    pub fn gemv_uses_q8(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::Q8_0 | DType::Q4_0 | DType::Q4_K | DType::Q5_K | DType::Q6_K
        )
    }

    pub fn optimal_block_size(&self, preferred: usize) -> usize {
        let wave = self.wave_size.max(1);
        preferred.max(wave).div_ceil(wave) * wave
    }

    pub(crate) fn set_vram_limit(&mut self, limit: usize) {
        self.vram_budget = self.vram_budget.min(limit);
    }

    pub(crate) fn vram_used(&self) -> usize {
        self.used_vram
    }

    pub fn available_vram(&self) -> usize {
        let budget = self.vram_budget.saturating_sub(self.used_vram);
        let (mut free, mut total) = (0usize, 0usize);
        unsafe {
            if self.use_device() && (self.fns.mem_info)(&mut free, &mut total) == HIP_SUCCESS {
                return budget.min(free.saturating_sub(64 * 1024 * 1024));
            }
        }
        budget
    }

    fn use_device(&self) -> bool {
        unsafe { (self.fns.set_device)(self.device) == HIP_SUCCESS }
    }

    pub fn alloc(&mut self, bytes: usize) -> Option<HipDevicePtr> {
        if bytes == 0 {
            return Some(0);
        }
        if self.used_vram.saturating_add(bytes) > self.vram_budget || !self.use_device() {
            return None;
        }
        let mut ptr = std::ptr::null_mut();
        if unsafe { (self.fns.malloc)(&mut ptr, bytes.max(16)) } != HIP_SUCCESS || ptr.is_null() {
            return None;
        }
        let ptr = ptr as usize;
        self.used_vram = self.used_vram.saturating_add(bytes);
        self.resident_allocs.push((ptr, bytes));
        Some(ptr)
    }

    pub fn alloc_dev(&mut self, bytes: usize) -> Option<HipDevicePtr> {
        self.alloc(bytes)
    }

    pub fn free(&mut self, ptr: HipDevicePtr, bytes: usize) {
        if ptr == 0 {
            return;
        }
        if unsafe { (self.fns.free)(ptr as *mut c_void) } == HIP_SUCCESS {
            self.used_vram = self.used_vram.saturating_sub(bytes);
            self.resident_allocs.retain(|&(p, _)| p != ptr);
        }
    }

    pub fn free_dev(&mut self, ptr: HipDevicePtr, bytes: usize) {
        self.free(ptr, bytes);
    }

    pub fn upload_bytes(&mut self, dst: HipDevicePtr, src: &[u8]) -> bool {
        if src.is_empty() {
            return true;
        }
        self.use_device()
            && unsafe {
                (self.fns.memcpy)(
                    dst as *mut c_void,
                    src.as_ptr().cast(),
                    src.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ) == HIP_SUCCESS
            }
    }

    pub fn download_bytes(&self, dst: &mut [u8], src: HipDevicePtr) -> bool {
        if dst.is_empty() {
            return true;
        }
        self.sync()
            && unsafe {
                (self.fns.memcpy)(
                    dst.as_mut_ptr().cast(),
                    src as *const c_void,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ) == HIP_SUCCESS
            }
    }

    pub fn upload(&mut self, data: &[u8]) -> Option<HipDevicePtr> {
        if data.is_empty() {
            return Some(0);
        }
        let ptr = self.alloc(data.len())?;
        if self.upload_bytes(ptr, data) {
            Some(ptr)
        } else {
            self.free(ptr, data.len());
            None
        }
    }

    pub fn download(&self, ptr: HipDevicePtr, dst: &mut [u8]) -> bool {
        self.download_bytes(dst, ptr)
    }

    pub fn sync(&self) -> bool {
        self.use_device() && unsafe { (self.fns.stream_sync)(self.stream) == HIP_SUCCESS }
    }

    pub fn synchronize(&self) -> bool {
        self.use_device() && unsafe { (self.fns.device_sync)() == HIP_SUCCESS }
    }

    fn kernel(&self, name: &str) -> Option<HipFunction> {
        self.kernels.get(name).copied().filter(|f| !f.is_null())
    }

    unsafe fn launch_kernel(
        &self,
        name: &str,
        grid: [u32; 3],
        block: u32,
        shared: u32,
        params: &mut [*mut c_void],
    ) -> bool {
        let Some(function) = self.kernel(name) else {
            return false;
        };
        self.use_device()
            && (self.fns.launch)(
                function,
                grid[0],
                grid[1],
                grid[2],
                block,
                1,
                1,
                shared,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == HIP_SUCCESS
    }

    fn make_weight_room(&mut self, bytes: usize) -> bool {
        if self.used_vram.saturating_add(bytes) <= self.vram_budget {
            return true;
        }
        while let Some(key) = self.weight_order.pop_front() {
            let Some((ptr, size)) = self.weights.remove(&key) else {
                continue;
            };
            self.free(ptr, size);
            if self.used_vram.saturating_add(bytes) <= self.vram_budget {
                return true;
            }
        }
        self.used_vram.saturating_add(bytes) <= self.vram_budget
    }

    pub(crate) fn evict_weight(&mut self, w: &TensorView) {
        let key = w.data().as_ptr() as usize;
        if let Some((ptr, bytes)) = self.weights.remove(&key) {
            self.weight_order.retain(|&entry| entry != key);
            self.free(ptr, bytes);
        }
    }

    pub fn get_or_upload_weight(&mut self, w: &TensorView) -> Option<HipDevicePtr> {
        let dtype = w.dtype();
        if !Self::supports_dtype(dtype) {
            return None;
        }
        let bytes = w.rows().checked_mul(dtype.row_bytes(w.cols()))?;
        if bytes == 0 || w.data().len() < bytes {
            return None;
        }
        let key = w.data().as_ptr() as usize;
        if let Some(&(ptr, _)) = self.weights.get(&key) {
            return Some(ptr);
        }
        if !self.make_weight_room(bytes) {
            return None;
        }
        let ptr = self.alloc(bytes)?;
        if !self.upload_bytes(ptr, &w.data()[..bytes]) {
            self.free(ptr, bytes);
            return None;
        }
        self.weights.insert(key, (ptr, bytes));
        self.weight_order.push_back(key);
        Some(ptr)
    }

    pub fn upload_f32_vec(&mut self, values: &[f32]) -> Option<HipDevicePtr> {
        let bytes = std::mem::size_of_val(values);
        let slice = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
        self.upload(slice)
    }

    pub fn launch_quantize(
        &self,
        dst: HipDevicePtr,
        src: HipDevicePtr,
        n: u32,
        batch: u32,
    ) -> bool {
        if n == 0 || !n.is_multiple_of(32) || batch == 0 {
            return false;
        }
        let mut d = dst;
        let mut s = src;
        let mut blocks = n / 32;
        let mut stride = n;
        let mut b = batch;
        let mut params = [
            (&mut d as *mut usize).cast::<c_void>(),
            (&mut s as *mut usize).cast::<c_void>(),
            (&mut blocks as *mut u32).cast::<c_void>(),
            (&mut stride as *mut u32).cast::<c_void>(),
            (&mut b as *mut u32).cast::<c_void>(),
        ];
        let total = blocks.saturating_mul(batch);
        unsafe {
            self.launch_kernel(
                "quantize_q8_1_f32",
                [total.div_ceil(128), 1, 1],
                128,
                0,
                &mut params,
            )
        }
    }

    pub fn launch_gemv_dev(
        &mut self,
        out: HipDevicePtr,
        weight: HipDevicePtr,
        dtype: DType,
        rows: usize,
        cols: usize,
        x: HipDevicePtr,
        xq8: HipDevicePtr,
        bias: HipDevicePtr,
        residual: HipDevicePtr,
    ) -> bool {
        if rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
            return false;
        }
        let kernel = match dtype {
            DType::F32 => "gemv_f32",
            DType::F16 => "gemv_f16",
            DType::Q8_0 if cols.is_multiple_of(32) => "gemv_q8_0",
            DType::Q4_0 if cols.is_multiple_of(32) => "gemv_q4_0",
            DType::Q4_K if cols.is_multiple_of(256) => "gemv_q4_k",
            DType::Q5_K if cols.is_multiple_of(256) => "gemv_q5_k",
            DType::Q6_K if cols.is_multiple_of(256) => "gemv_q6_k",
            _ => return false,
        };
        let input = if Self::gemv_uses_q8(dtype) { xq8 } else { x };
        let mut o = out;
        let mut w = weight;
        let mut xin = input;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = bias;
        let mut res = residual;
        let mut params = [
            (&mut o as *mut usize).cast::<c_void>(),
            (&mut w as *mut usize).cast::<c_void>(),
            (&mut xin as *mut usize).cast::<c_void>(),
            (&mut r as *mut u32).cast::<c_void>(),
            (&mut c as *mut u32).cast::<c_void>(),
            (&mut b as *mut usize).cast::<c_void>(),
            (&mut res as *mut usize).cast::<c_void>(),
        ];
        let block = self.optimal_block_size(KERNEL_BLOCK as usize).min(256) as u32;
        unsafe { self.launch_kernel(kernel, [rows as u32, 1, 1], block, 0, &mut params) }
    }

    pub fn launch_gemm_batch_dev(
        &mut self,
        out: HipDevicePtr,
        weight: HipDevicePtr,
        dtype: DType,
        rows: usize,
        cols: usize,
        xq8: HipDevicePtr,
        batch: usize,
        bias: HipDevicePtr,
        residual: HipDevicePtr,
    ) -> bool {
        let kernel = match dtype {
            DType::Q8_0 if cols.is_multiple_of(32) => "gemm_q8_0_batch",
            DType::Q4_K if cols.is_multiple_of(256) => "gemm_q4_k_batch",
            DType::Q6_K if cols.is_multiple_of(256) => "gemm_q6_k_batch",
            _ => return false,
        };
        if rows == 0
            || cols == 0
            || batch == 0
            || rows > u32::MAX as usize
            || cols > u32::MAX as usize
            || batch > u32::MAX as usize
        {
            return false;
        }
        let block = self.optimal_block_size(64) as u32;
        let mut o = out;
        let mut w = weight;
        let mut x = xq8;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut bias_ptr = bias;
        let mut res = residual;
        let mut params = [
            (&mut o as *mut usize).cast(),
            (&mut w as *mut usize).cast(),
            (&mut x as *mut usize).cast(),
            (&mut r as *mut u32).cast(),
            (&mut c as *mut u32).cast(),
            (&mut b as *mut u32).cast(),
            (&mut bias_ptr as *mut usize).cast(),
            (&mut res as *mut usize).cast(),
        ];
        unsafe {
            self.launch_kernel(
                kernel,
                [rows.div_ceil(block as usize) as u32, batch as u32, 1],
                block,
                0,
                &mut params,
            )
        }
    }

    pub fn launch_embed(
        &self,
        out: HipDevicePtr,
        weight: HipDevicePtr,
        dtype: DType,
        token: u32,
        cols: u32,
        scale: f32,
    ) -> bool {
        let kernel = match dtype {
            DType::F32 => "embed_f32",
            DType::F16 => "embed_f16",
            DType::Q8_0 => "embed_q8_0",
            DType::Q4_0 => "embed_q4_0",
            DType::Q4_K => "embed_q4_k",
            DType::Q5_K => "embed_q5_k",
            DType::Q6_K => "embed_q6_k",
            _ => return false,
        };
        let mut o = out;
        let mut w = weight;
        let mut t = token;
        let mut c = cols;
        let mut s = scale;
        let mut params = [
            (&mut o as *mut usize).cast(),
            (&mut w as *mut usize).cast(),
            (&mut t as *mut u32).cast(),
            (&mut c as *mut u32).cast(),
            (&mut s as *mut f32).cast(),
        ];
        unsafe { self.launch_kernel(kernel, [cols.div_ceil(256), 1, 1], 256, 0, &mut params) }
    }

    pub fn launch_rmsnorm(
        &self,
        out: HipDevicePtr,
        x: HipDevicePtr,
        weight: HipDevicePtr,
        n: u32,
        eps: f32,
    ) -> bool {
        let mut values = [out, x, weight];
        let mut nn = n;
        let mut ee = eps;
        let mut params = [
            (&mut values[0] as *mut usize).cast(),
            (&mut values[1] as *mut usize).cast(),
            (&mut values[2] as *mut usize).cast(),
            (&mut nn as *mut u32).cast(),
            (&mut ee as *mut f32).cast(),
        ];
        unsafe { self.launch_kernel("rmsnorm_f32", [1, 1, 1], 256, 0, &mut params) }
    }

    pub fn launch_rmsnorm_per_head(
        &self,
        x: HipDevicePtr,
        weight: HipDevicePtr,
        head_dim: u32,
        eps: f32,
        heads: u32,
    ) -> bool {
        let mut xx = x;
        let mut ww = weight;
        let mut hd = head_dim;
        let mut ee = eps;
        let mut params = [
            (&mut xx as *mut usize).cast(),
            (&mut ww as *mut usize).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut ee as *mut f32).cast(),
        ];
        unsafe { self.launch_kernel("rmsnorm_per_head_f32", [heads, 1, 1], 256, 0, &mut params) }
    }

    pub fn launch_silu_mul(&self, gate: HipDevicePtr, up: HipDevicePtr, n: u32) -> bool {
        let mut g = gate;
        let mut u = up;
        let mut nn = n;
        let mut params = [
            (&mut g as *mut usize).cast(),
            (&mut u as *mut usize).cast(),
            (&mut nn as *mut u32).cast(),
        ];
        unsafe { self.launch_kernel("silu_mul_f32", [n.div_ceil(256), 1, 1], 256, 0, &mut params) }
    }

    pub fn launch_add_residual(&self, x: HipDevicePtr, y: HipDevicePtr, n: u32) -> bool {
        let mut xx = x;
        let mut yy = y;
        let mut nn = n;
        let mut params = [
            (&mut xx as *mut usize).cast(),
            (&mut yy as *mut usize).cast(),
            (&mut nn as *mut u32).cast(),
        ];
        unsafe {
            self.launch_kernel(
                "add_residual_f32",
                [n.div_ceil(256), 1, 1],
                256,
                0,
                &mut params,
            )
        }
    }

    pub fn launch_argmax(&self, out: HipDevicePtr, logits: HipDevicePtr, n: u32) -> bool {
        let mut o = out;
        let mut x = logits;
        let mut nn = n;
        let mut final_pass = 1u32;
        let mut params = [
            (&mut o as *mut usize).cast(),
            (&mut x as *mut usize).cast(),
            (&mut nn as *mut u32).cast(),
            (&mut final_pass as *mut u32).cast(),
        ];
        unsafe { self.launch_kernel("argmax_f32", [1, 1, 1], 256, 0, &mut params) }
    }

    pub fn launch_rope_kv_write_f16(
        &self,
        q: HipDevicePtr,
        k: HipDevicePtr,
        v: HipDevicePtr,
        kc: HipDevicePtr,
        vc: HipDevicePtr,
        cos: HipDevicePtr,
        sin: HipDevicePtr,
        pos: u32,
        layer: u32,
        nh: u32,
        nkv: u32,
        hd: u32,
        max_seq: u32,
        half_rot: u32,
        neox: bool,
    ) -> bool {
        let mut wide = [q, k, v, kc, vc, cos, sin];
        let mut narrow = [pos, layer, nh, nkv, hd, max_seq, half_rot, u32::from(neox)];
        let mut params = [std::ptr::null_mut(); 15];
        params[..7].copy_from_slice(&wide.each_mut().map(|p| (p as *mut usize).cast()));
        params[7..].copy_from_slice(&narrow.each_mut().map(|p| (p as *mut u32).cast()));
        unsafe {
            self.launch_kernel(
                "rope_kv_write_f16",
                [nh + nkv, 1, 1],
                half_rot.max(self.wave_size as u32),
                0,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_flash_decode_f16(
        &self,
        out: HipDevicePtr,
        q: HipDevicePtr,
        kc: HipDevicePtr,
        vc: HipDevicePtr,
        layer: u32,
        start: u32,
        seq: u32,
        nh: u32,
        nkv: u32,
        ms: u32,
        hd: u32,
        scale: f32,
    ) -> bool {
        if hd == 0 || hd > 256 || nh == 0 || nkv == 0 || !nh.is_multiple_of(nkv) {
            return false;
        }
        let mut wide = [out, q, kc, vc];
        let mut narrow = [layer, start, seq, nh, nkv, ms, hd];
        let mut sc = scale;
        let mut params = [std::ptr::null_mut(); 12];
        params[..4].copy_from_slice(&wide.each_mut().map(|p| (p as *mut usize).cast()));
        params[4..11].copy_from_slice(&narrow.each_mut().map(|p| (p as *mut u32).cast()));
        params[11] = (&mut sc as *mut f32).cast();
        unsafe { self.launch_kernel("flash_decode_f16", [nh, 1, 1], 256, 0, &mut params) }
    }

    fn ensure_scratch(&mut self, x_bytes: usize, out_bytes: usize) -> bool {
        if self.d_x_cap < x_bytes {
            if self.d_x != 0 {
                self.free(self.d_x, self.d_x_cap);
                self.d_x = 0;
                self.d_x_cap = 0;
            }
            let Some(ptr) = self.alloc(x_bytes) else {
                return false;
            };
            self.d_x = ptr;
            self.d_x_cap = x_bytes;
        }
        if self.d_out_cap < out_bytes {
            if self.d_out != 0 {
                self.free(self.d_out, self.d_out_cap);
                self.d_out = 0;
                self.d_out_cap = 0;
            }
            let Some(ptr) = self.alloc(out_bytes) else {
                return false;
            };
            self.d_out = ptr;
            self.d_out_cap = out_bytes;
        }
        true
    }

    pub fn matvec(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<()> {
        let dtype = w.dtype();
        let rows = w.rows();
        let cols = w.cols();
        if !Self::supports_dtype(dtype)
            || rows == 0
            || cols == 0
            || out.len() < rows
            || x.len() < cols
        {
            return err(format!("bad HIP matvec shape for tensor {}", w.meta.name));
        }
        if matches!(dtype, DType::Q8_0 | DType::Q4_0) && !cols.is_multiple_of(32)
            || matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K) && !cols.is_multiple_of(256)
        {
            return err(format!("unaligned HIP matvec width for {}", dtype.name()));
        }
        let Some(d_w) = self.get_or_upload_weight(w) else {
            return err(format!("HIP weight upload failed for {}", w.meta.name));
        };
        let x_bytes = cols
            .checked_mul(4)
            .ok_or_else(|| SiliexError("HIP input size overflow".into()))?;
        let q8_bytes = cols
            .div_ceil(32)
            .checked_mul(Q8_1_BLOCK_BYTES)
            .ok_or_else(|| SiliexError("HIP q8 size overflow".into()))?;
        let x_alloc = x_bytes
            .checked_add(q8_bytes)
            .ok_or_else(|| SiliexError("HIP input allocation overflow".into()))?;
        let out_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| SiliexError("HIP output size overflow".into()))?;
        if !self.ensure_scratch(x_alloc, out_bytes) {
            return err("HIP scratch allocation failed");
        }
        let host_x = unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x_bytes) };
        if !self.upload_bytes(self.d_x, host_x) {
            return err("HIP input upload failed");
        }
        let xq = self.d_x + x_bytes;
        if Self::gemv_uses_q8(dtype) && !self.launch_quantize(xq, self.d_x, cols as u32, 1) {
            return err("HIP activation quantization failed");
        }
        let mut host_bias = None;
        let d_bias = if let Some(values) = bias.filter(|b| b.len() >= rows) {
            host_bias = self.upload_f32_vec(&values[..rows]);
            host_bias.unwrap_or(0)
        } else {
            0
        };
        if !self.launch_gemv_dev(self.d_out, d_w, dtype, rows, cols, self.d_x, xq, d_bias, 0) {
            if let Some(ptr) = host_bias {
                self.free(ptr, rows * 4);
            }
            return err("HIP GEMV launch failed");
        }
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), rows * 4) };
        let copied = self.download_bytes(bytes, self.d_out);
        if let Some(ptr) = host_bias {
            self.free(ptr, rows * 4);
        }
        if !copied {
            return err("HIP output download failed");
        }
        if host_bias.is_none() {
            if let Some(values) = bias {
                for (o, b) in out[..rows].iter_mut().zip(values.iter()) {
                    *o += *b;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn try_matmul_batch(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        batch: usize,
        bias: Option<&[f32]>,
    ) -> bool {
        let (rows, cols) = (w.rows(), w.cols());
        let aligned = match w.dtype() {
            DType::Q8_0 => cols % 32 == 0,
            DType::Q4_K | DType::Q6_K => cols % 256 == 0,
            _ => false,
        };
        if !aligned || rows == 0 || cols == 0 || !(2..=64).contains(&batch) {
            return false;
        }
        let Some(input) = cols.checked_mul(batch).and_then(|n| x.get(..n)) else {
            return false;
        };
        let Some(output) = rows.checked_mul(batch).and_then(|n| out.get_mut(..n)) else {
            return false;
        };
        let x_bytes = std::mem::size_of_val(input);
        let out_bytes = std::mem::size_of_val(output);
        let quant_bytes = cols / 32 * Q8_1_BLOCK_BYTES * batch;
        if !self.ensure_scratch(x_bytes + quant_bytes, out_bytes) {
            return false;
        }
        let Some(weight) = self.get_or_upload_weight(w) else {
            return false;
        };
        let quant = self.d_x + x_bytes;
        let host_input = unsafe { std::slice::from_raw_parts(input.as_ptr().cast(), x_bytes) };
        let host_output =
            unsafe { std::slice::from_raw_parts_mut(output.as_mut_ptr().cast(), out_bytes) };
        if !self.upload_bytes(self.d_x, host_input)
            || !self.launch_quantize(quant, self.d_x, cols as u32, batch as u32)
            || !self.launch_gemm_batch_dev(
                self.d_out,
                weight,
                w.dtype(),
                rows,
                cols,
                quant,
                batch,
                0,
                0,
            )
            || !self.download_bytes(host_output, self.d_out)
        {
            return false;
        }
        if let Some(bias) = bias {
            for row in output.chunks_exact_mut(rows) {
                for (value, bias) in row.iter_mut().zip(bias) {
                    *value += *bias;
                }
            }
        }
        true
    }

    pub fn try_matmul_vec(
        &mut self,
        out: &mut [f32],
        w: &TensorView,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> bool {
        self.matvec(out, w, x, bias).is_ok()
    }
}

impl Drop for HipBackend {
    fn drop(&mut self) {
        unsafe {
            (self.fns.set_device)(self.device);
            for (ptr, _) in self.resident_allocs.drain(..) {
                (self.fns.free)(ptr as *mut c_void);
            }
            self.weights.clear();
            self.weight_order.clear();
            if !self.module.is_null() {
                (self.fns.module_unload)(self.module);
            }
            if !self.stream.is_null() {
                (self.fns.stream_destroy)(self.stream);
            }
        }
    }
}

fn wave_size_for_arch(arch: &str) -> usize {
    if arch.starts_with("gfx9") || arch.starts_with("gfx8") {
        64
    } else {
        32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_contains_required_entry_points() {
        let source = include_str!("hip_kernels.cpp");
        for name in KERNEL_NAMES {
            assert!(source.contains(name), "missing kernel {name}");
        }
        assert!(source.contains("LDS bank conflicts"));
        assert!(source.contains("__builtin_amdgcn_sdot4"));
        assert!(source.contains("__shfl_down"));
    }

    #[test]
    fn wave_size_matches_amd_architecture_family() {
        assert_eq!(wave_size_for_arch("gfx1100"), 32);
        assert_eq!(wave_size_for_arch("gfx1030"), 32);
        assert_eq!(wave_size_for_arch("gfx1201"), 32);
        assert_eq!(wave_size_for_arch("gfx90a"), 64);
        assert_eq!(wave_size_for_arch("gfx942"), 64);
    }

    #[test]
    fn property_layout_offsets_are_abi_stable() {
        assert_eq!(PropLayout::R0600.total_mem_offset(), 288);
        assert_eq!(PropLayout::R0600.arch_offset(), 1160);
        assert_eq!(PropLayout::R0000.total_mem_offset(), 256);
        assert_eq!(PropLayout::R0000.arch_offset(), 396);
    }

    #[test]
    fn try_new_gracefully_handles_missing_hip() {
        let backend = HipBackend::try_new();
        if let Some(backend) = backend {
            assert!(!backend.device_name().is_empty());
            assert!(backend.arch_name().starts_with("gfx"));
            assert!(matches!(backend.wave_size(), 32 | 64));
            assert!(backend.vram_budget_bytes() > 0);
        }
    }
}
