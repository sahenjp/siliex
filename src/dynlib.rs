use std::ffi::{c_char, c_void, CStr};
use std::ptr::NonNull;

pub(crate) struct DynLib(NonNull<c_void>);

// The system loader supports symbol lookup and release from any thread.
// Shared ownership keeps the library loaded while a worker uses its symbols.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    pub(crate) fn open(names: &[&CStr]) -> Option<Self> {
        names
            .iter()
            .find_map(|name| NonNull::new(unsafe { platform::open(name.as_ptr()) }).map(Self))
    }

    /// The caller must use the symbol's actual function pointer type and ABI,
    /// and keep this library alive for as long as the pointer is used.
    pub(crate) unsafe fn sym<T: Copy>(&self, name: &[u8]) -> Option<T> {
        let name = CStr::from_bytes_with_nul(name).ok()?;
        let address = unsafe { platform::symbol(self.0.as_ptr(), name.as_ptr()) };
        if address.is_null() || size_of::<T>() != size_of::<*mut c_void>() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy(&address) })
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        unsafe { platform::close(self.0.as_ptr()) };
    }
}

#[cfg(unix)]
mod platform {
    use super::{c_char, c_void};
    use std::ffi::c_int;

    const RTLD_NOW: c_int = if cfg!(all(target_os = "android", target_pointer_width = "32")) {
        0
    } else if cfg!(target_os = "haiku") {
        1
    } else {
        2
    };
    const RTLD_LOCAL: c_int = if cfg!(target_vendor = "apple") {
        4
    } else if cfg!(any(target_os = "netbsd", target_os = "nto")) {
        0x200
    } else if cfg!(target_os = "aix") {
        0x80000
    } else {
        0
    };

    #[cfg_attr(
        any(
            all(target_os = "linux", not(target_env = "musl")),
            target_os = "android"
        ),
        link(name = "dl")
    )]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub(super) unsafe fn open(name: *const c_char) -> *mut c_void {
        unsafe { dlopen(name, RTLD_NOW | RTLD_LOCAL) }
    }

    pub(super) unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> *mut c_void {
        unsafe { dlsym(handle, name) }
    }

    pub(super) unsafe fn close(handle: *mut c_void) {
        unsafe { dlclose(handle) };
    }
}

#[cfg(windows)]
mod platform {
    use super::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(filename: *const c_char) -> *mut c_void;
        fn GetProcAddress(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn FreeLibrary(handle: *mut c_void) -> i32;
    }

    pub(super) unsafe fn open(name: *const c_char) -> *mut c_void {
        unsafe { LoadLibraryA(name) }
    }

    pub(super) unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> *mut c_void {
        unsafe { GetProcAddress(handle, name) }
    }

    pub(super) unsafe fn close(handle: *mut c_void) {
        unsafe { FreeLibrary(handle) };
    }
}

#[cfg(not(any(unix, windows)))]
mod platform {
    use super::{c_char, c_void};

    pub(super) unsafe fn open(_: *const c_char) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) unsafe fn symbol(_: *mut c_void, _: *const c_char) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) unsafe fn close(_: *mut c_void) {}
}
