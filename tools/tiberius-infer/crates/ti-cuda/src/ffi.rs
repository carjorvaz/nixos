use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::Path;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUmemGenericAllocationHandle = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: c_int = 19;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTREGISTER_READ_ONLY: c_uint = 0x08;
pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CUmemLocation {
    pub kind: c_int,
    pub id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CUmemAllocationFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAllocationProp {
    pub kind: c_int,
    pub requested_handle_types: c_int,
    pub location: CUmemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: CUmemAllocationFlags,
}

impl CUmemAllocationProp {
    pub fn device_pinned(dev: CUdevice) -> Self {
        Self {
            kind: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CUmemLocation {
                kind: CU_MEM_LOCATION_TYPE_DEVICE,
                id: dev,
            },
            win32_handle_meta_data: core::ptr::null_mut(),
            alloc_flags: CUmemAllocationFlags::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}

impl CUmemAccessDesc {
    pub fn device_rw(dev: CUdevice) -> Self {
        Self {
            location: CUmemLocation {
                kind: CU_MEM_LOCATION_TYPE_DEVICE,
                id: dev,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        }
    }
}

const RTLD_LAZY: c_int = 0x1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

pub const OS_PAGE_SIZE: usize = 4096;

pub fn os_mmap_anon_rw(len: usize) -> Result<*mut u8, String> {
    if len == 0 {
        return Err("cannot mmap zero bytes".to_string());
    }
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANONYMOUS: c_int = 0x20;
    #[cfg(not(target_os = "linux"))]
    const MAP_ANONYMOUS: c_int = 0x1000;
    let map_failed = usize::MAX as *mut c_void;
    // SAFETY: anonymous private rw mmap with kernel-chosen address and non-zero length.
    let ptr = unsafe {
        mmap(
            core::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr.is_null() || ptr == map_failed {
        return Err(format!("mmap anonymous rw failed for {len} bytes"));
    }
    Ok(ptr as *mut u8)
}

// SAFETY: ptr..ptr+len must be a valid mapping returned by os_mmap_anon_rw and no longer registered or referenced.
pub unsafe fn os_munmap(ptr: *mut u8, len: usize) -> c_int {
    munmap(ptr as *mut c_void, len)
}

pub fn os_mbind_preferred(ptr: *mut u8, len: usize, node: u32) -> bool {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        if ptr.is_null() || len == 0 || node >= 64 {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        const SYS_MBIND: isize = 237;
        #[cfg(target_arch = "aarch64")]
        const SYS_MBIND: isize = 235;
        const MPOL_PREFERRED: c_int = 1;
        extern "C" {
            fn syscall(num: isize, ...) -> isize;
        }
        let start = (ptr as usize) & !(OS_PAGE_SIZE - 1);
        let Some(raw_end) = (ptr as usize).checked_add(len) else {
            return false;
        };
        let end = (raw_end + (OS_PAGE_SIZE - 1)) & !(OS_PAGE_SIZE - 1);
        if end <= start {
            return false;
        }
        let nodemask: usize = 1usize << (node as usize);
        let maxnode: usize = 64;
        let flags: c_uint = 0;
        // SAFETY: start..end is a page-aligned anonymous mmap and nodemask points to a valid usize bitmask.
        let rc = unsafe {
            syscall(
                SYS_MBIND,
                start as *mut c_void,
                end - start,
                MPOL_PREFERRED,
                &nodemask as *const usize,
                maxnode,
                flags,
            )
        };
        rc == 0
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (ptr, len, node);
        false
    }
}

pub struct LibCuda {
    handle: *mut c_void,
    pub cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_ctx_create: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cu_ctx_destroy: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cu_module_get_function:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cu_mem_host_register:
        Option<unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult>,
    pub cu_mem_host_unregister: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    pub cu_mem_host_get_device_pointer:
        Option<unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult>,
    pub cu_memset_d8_async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cu_memcpy_htod_async:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtod_async:
        unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult>,
    pub cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_wait_event: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_event_create: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cu_event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cu_event_query: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_synchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cu_stream_begin_capture: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    pub cu_stream_end_capture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cu_graph_instantiate: unsafe extern "C" fn(
        *mut CUgraphExec,
        CUgraph,
        *mut CUgraphNode,
        *mut c_char,
        usize,
    ) -> CUresult,
    pub cu_graph_launch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_exec_destroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub cu_graph_destroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cu_func_set_attribute: Option<unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult>,
    pub cu_stream_create_with_priority:
        Option<unsafe extern "C" fn(*mut CUstream, c_uint, c_int) -> CUresult>,
    pub cu_ctx_get_stream_priority_range:
        Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> CUresult>,
    pub cu_mem_get_allocation_granularity:
        Option<unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, c_int) -> CUresult>,
    pub cu_mem_address_reserve: Option<
        unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult,
    >,
    pub cu_mem_address_free: Option<unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult>,
    pub cu_mem_create: Option<
        unsafe extern "C" fn(
            *mut CUmemGenericAllocationHandle,
            usize,
            *const CUmemAllocationProp,
            u64,
        ) -> CUresult,
    >,
    pub cu_mem_release: Option<unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult>,
    pub cu_mem_map: Option<
        unsafe extern "C" fn(
            CUdeviceptr,
            usize,
            usize,
            CUmemGenericAllocationHandle,
            u64,
        ) -> CUresult,
    >,
    pub cu_mem_unmap: Option<unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult>,
    pub cu_mem_set_access:
        Option<unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult>,
    pub cu_get_error_string: Option<unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult>,
}

// SAFETY: LibCuda stores an immutable dlopen handle and function pointers safe to share across threads.
unsafe impl Send for LibCuda {}
// SAFETY: LibCuda stores an immutable dlopen handle and function pointers safe to share across threads.
unsafe impl Sync for LibCuda {}

impl Drop for LibCuda {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: self.handle was returned by dlopen and is closed once on Drop.
            unsafe { dlclose(self.handle) };
        }
    }
}

// SAFETY: Caller must provide a valid dlopen handle and ensure symbol type matches T.
unsafe fn load_sym<T>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    let p = dlsym(handle, name.as_ptr());
    if p.is_null() {
        return Err(format!("missing libcuda symbol: {}", name.to_string_lossy()));
    }
    Ok(core::mem::transmute_copy(&p))
}

impl LibCuda {
    pub fn load() -> Result<Self, String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("CUDA_DRIVER_LIB") {
            if !p.is_empty() {
                candidates.push(p);
            }
        }
        candidates.extend([
            "libcuda.so.1".to_string(),
            "libcuda.so".to_string(),
        ]);
        if let Ok(ldp) = std::env::var("LD_LIBRARY_PATH") {
            for dir in ldp.split(':').filter(|d| !d.is_empty()) {
                let p = Path::new(dir).join("libcuda.so.1");
                if p.exists() {
                    candidates.push(p.to_string_lossy().into_owned());
                }
            }
        }
        candidates.push("/run/opengl-driver/lib/libcuda.so.1".to_string());
        for var in ["CUDA_HOME", "CUDA_PATH", "TI_CUDA_HOME"] {
            if let Ok(home) = std::env::var(var) {
                if home.is_empty() {
                    continue;
                }
                for sub in ["lib64/libcuda.so.1", "lib/libcuda.so.1"] {
                    let p = Path::new(&home).join(sub);
                    if p.exists() {
                        candidates.push(p.to_string_lossy().into_owned());
                    }
                }
            }
        }
        candidates.push("/usr/lib/x86_64-linux-gnu/libcuda.so.1".to_string());

        let mut handle = core::ptr::null_mut();
        for c in &candidates {
            let Ok(cs) = CString::new(c.as_str()) else {
                continue;
            };
            let h = unsafe { dlopen(cs.as_ptr(), RTLD_LAZY) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
        if handle.is_null() {
            return Err("could not dlopen libcuda.so.1 (set CUDA_DRIVER_LIB if non-standard)"
                .to_string());
        }

        unsafe {
            let res = (|| -> Result<Self, String> {
                let err_p = dlsym(handle, c"cuGetErrorString".as_ptr());
                let cu_get_error_string = if err_p.is_null() {
                    None
                } else {
                    Some(core::mem::transmute_copy(&err_p))
                };
                let mem_info_p = dlsym(handle, c"cuMemGetInfo_v2".as_ptr());
                let cu_mem_get_info = if mem_info_p.is_null() {
                    None
                } else {
                    Some(core::mem::transmute_copy(&mem_info_p))
                };
                let host_reg_p = dlsym(handle, c"cuMemHostRegister_v2".as_ptr());
                let cu_mem_host_register = if host_reg_p.is_null() {
                    None
                } else {
                    Some(core::mem::transmute_copy(&host_reg_p))
                };
                let host_unreg_p = dlsym(handle, c"cuMemHostUnregister".as_ptr());
                let cu_mem_host_unregister = if host_unreg_p.is_null() {
                    None
                } else {
                    Some(core::mem::transmute_copy(&host_unreg_p))
                };
                let host_dptr_p = dlsym(handle, c"cuMemHostGetDevicePointer_v2".as_ptr());
                let cu_mem_host_get_device_pointer = if host_dptr_p.is_null() {
                    None
                } else {
                    Some(core::mem::transmute_copy(&host_dptr_p))
                };
                macro_rules! opt_sym {
                    ($name:literal) => {{
                        let p = dlsym(handle, $name.as_ptr());
                        if p.is_null() {
                            None
                        } else {
                            Some(core::mem::transmute_copy(&p))
                        }
                    }};
                }
                let cu_func_set_attribute = opt_sym!(c"cuFuncSetAttribute");
                let cu_stream_create_with_priority = opt_sym!(c"cuStreamCreateWithPriority");
                let cu_ctx_get_stream_priority_range = opt_sym!(c"cuCtxGetStreamPriorityRange");
                let cu_mem_get_allocation_granularity =
                    opt_sym!(c"cuMemGetAllocationGranularity");
                let cu_mem_address_reserve = opt_sym!(c"cuMemAddressReserve");
                let cu_mem_address_free = opt_sym!(c"cuMemAddressFree");
                let cu_mem_create = opt_sym!(c"cuMemCreate");
                let cu_mem_release = opt_sym!(c"cuMemRelease");
                let cu_mem_map = opt_sym!(c"cuMemMap");
                let cu_mem_unmap = opt_sym!(c"cuMemUnmap");
                let cu_mem_set_access = opt_sym!(c"cuMemSetAccess");
                Ok(Self {
                    handle,
                    cu_init: load_sym(handle, c"cuInit")?,
                    cu_driver_get_version: load_sym(handle, c"cuDriverGetVersion")?,
                    cu_device_get_count: load_sym(handle, c"cuDeviceGetCount")?,
                    cu_device_get: load_sym(handle, c"cuDeviceGet")?,
                    cu_device_get_name: load_sym(handle, c"cuDeviceGetName")?,
                    cu_device_get_attribute: load_sym(handle, c"cuDeviceGetAttribute")?,
                    cu_ctx_create: load_sym(handle, c"cuCtxCreate_v2")?,
                    cu_ctx_set_current: load_sym(handle, c"cuCtxSetCurrent")?,
                    cu_ctx_destroy: load_sym(handle, c"cuCtxDestroy_v2")?,
                    cu_module_load_data: load_sym(handle, c"cuModuleLoadData")?,
                    cu_module_unload: load_sym(handle, c"cuModuleUnload")?,
                    cu_module_get_function: load_sym(handle, c"cuModuleGetFunction")?,
                    cu_mem_alloc: load_sym(handle, c"cuMemAlloc_v2")?,
                    cu_mem_free: load_sym(handle, c"cuMemFree_v2")?,
                    cu_mem_host_alloc: load_sym(handle, c"cuMemHostAlloc")?,
                    cu_mem_free_host: load_sym(handle, c"cuMemFreeHost")?,
                    cu_mem_host_register,
                    cu_mem_host_unregister,
                    cu_mem_host_get_device_pointer,
                    cu_memset_d8_async: load_sym(handle, c"cuMemsetD8Async")?,
                    cu_memcpy_htod_async: load_sym(handle, c"cuMemcpyHtoDAsync_v2")?,
                    cu_memcpy_dtoh_async: load_sym(handle, c"cuMemcpyDtoHAsync_v2")?,
                    cu_memcpy_dtod_async: load_sym(handle, c"cuMemcpyDtoDAsync_v2")?,
                    cu_mem_get_info,
                    cu_stream_create: load_sym(handle, c"cuStreamCreate")?,
                    cu_stream_destroy: load_sym(handle, c"cuStreamDestroy_v2")?,
                    cu_stream_synchronize: load_sym(handle, c"cuStreamSynchronize")?,
                    cu_stream_wait_event: load_sym(handle, c"cuStreamWaitEvent")?,
                    cu_launch_kernel: load_sym(handle, c"cuLaunchKernel")?,
                    cu_event_create: load_sym(handle, c"cuEventCreate")?,
                    cu_event_destroy: load_sym(handle, c"cuEventDestroy_v2")?,
                    cu_event_record: load_sym(handle, c"cuEventRecord")?,
                    cu_event_query: load_sym(handle, c"cuEventQuery")?,
                    cu_event_synchronize: load_sym(handle, c"cuEventSynchronize")?,
                    cu_event_elapsed_time: load_sym(handle, c"cuEventElapsedTime")?,
                    cu_stream_begin_capture: load_sym(handle, c"cuStreamBeginCapture_v2")?,
                    cu_stream_end_capture: load_sym(handle, c"cuStreamEndCapture")?,
                    cu_graph_instantiate: load_sym(handle, c"cuGraphInstantiate_v2")?,
                    cu_graph_launch: load_sym(handle, c"cuGraphLaunch")?,
                    cu_graph_exec_destroy: load_sym(handle, c"cuGraphExecDestroy")?,
                    cu_graph_destroy: load_sym(handle, c"cuGraphDestroy")?,
                    cu_func_set_attribute,
                    cu_stream_create_with_priority,
                    cu_ctx_get_stream_priority_range,
                    cu_mem_get_allocation_granularity,
                    cu_mem_address_reserve,
                    cu_mem_address_free,
                    cu_mem_create,
                    cu_mem_release,
                    cu_mem_map,
                    cu_mem_unmap,
                    cu_mem_set_access,
                    cu_get_error_string,
                })
            })();
            if res.is_err() {
                dlclose(handle);
            }
            res
        }
    }

    pub fn check(&self, rc: CUresult, op: &str) -> Result<(), String> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        if let Some(f) = self.cu_get_error_string {
            let mut p: *const c_char = core::ptr::null();
            unsafe {
                if f(rc, &mut p) == CUDA_SUCCESS && !p.is_null() {
                    let s = CStr::from_ptr(p).to_string_lossy();
                    return Err(format!("{op} failed (CUresult={rc}): {s}"));
                }
            }
        }
        Err(format!("{op} failed (CUresult={rc})"))
    }
}
