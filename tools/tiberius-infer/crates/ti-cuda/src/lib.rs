pub mod cublas;
pub mod ffi;

pub use cublas::{CublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::Arc;

use ffi::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec,
    CUmemAccessDesc, CUmemAllocationProp, CUmemGenericAllocationHandle, CUmodule, CUstream,
    LibCuda, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_MEMHOSTALLOC_DEVICEMAP,
    CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_NON_BLOCKING,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm75TargetProfile {
    pub compute_cap_major: u32,
    pub compute_cap_minor: u32,
    pub vram_mib: u32,
    pub shared_mem_per_sm_bytes: u32,
    pub dp4a_tile_smem_bytes: u32,
}

pub const TIBERIUS_SM75: Sm75TargetProfile = Sm75TargetProfile {
    compute_cap_major: 7,
    compute_cap_minor: 5,
    vram_mib: 22_528,
    shared_mem_per_sm_bytes: 65_536,
    dp4a_tile_smem_bytes: 17_920,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeJobDesc {
    pub expert_id: u32,
    pub n_rows: u32,
    pub k_cols: u32,
    pub block_offset: u32,
}

pub const NVCC_SM75_FLAGS: &[&str] = &[
    "-O3",
    "-arch=sm_75",
    "-std=c++17",
    "--use_fast_math",
    "-lineinfo",
];

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub driver_version: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sms: i32,
    pub smem_per_sm: i32,
}

pub struct CudaContext {
    lib: Arc<LibCuda>,
    dev: CUdevice,
    ctx: CUcontext,
}

impl CudaContext {
    pub fn new(ordinal: i32) -> Result<Self, String> {
        let lib = Arc::new(LibCuda::load()?);
        lib.check(unsafe { (lib.cu_init)(0) }, "cuInit")?;
        let mut count: c_int = 0;
        lib.check(unsafe { (lib.cu_device_get_count)(&mut count) }, "cuDeviceGetCount")?;
        if ordinal < 0 || ordinal >= count {
            return Err(format!("CUDA device ordinal {ordinal} out of range (count={count})"));
        }
        let mut dev: CUdevice = 0;
        lib.check(unsafe { (lib.cu_device_get)(&mut dev, ordinal) }, "cuDeviceGet")?;
        let mut ctx: CUcontext = core::ptr::null_mut();
        lib.check(unsafe { (lib.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate_v2")?;
        Ok(Self { lib, dev, ctx })
    }

    pub fn device_info(&self, ordinal: i32) -> Result<DeviceInfo, String> {
        let mut driver_version: c_int = 0;
        self.lib.check(
            unsafe { (self.lib.cu_driver_get_version)(&mut driver_version) },
            "cuDriverGetVersion",
        )?;
        let mut name_buf = [0u8; 128];
        self.lib.check(
            unsafe {
                (self.lib.cu_device_get_name)(
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len() as c_int,
                    self.dev,
                )
            },
            "cuDeviceGetName",
        )?;
        let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();
        let attr = |a: c_int| -> Result<i32, String> {
            let mut v: c_int = 0;
            self.lib.check(
                unsafe { (self.lib.cu_device_get_attribute)(&mut v, a, self.dev) },
                "cuDeviceGetAttribute",
            )?;
            Ok(v)
        };
        Ok(DeviceInfo {
            ordinal,
            name,
            driver_version,
            cc_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            cc_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            sms: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            smem_per_sm: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?,
        })
    }

    pub fn load_ptx(&self, ptx_nul_terminated: &[u8]) -> Result<CudaModule, String> {
        let mut owned;
        let ptr = if ptx_nul_terminated.last() == Some(&0) {
            ptx_nul_terminated.as_ptr()
        } else {
            owned = Vec::with_capacity(ptx_nul_terminated.len() + 1);
            owned.extend_from_slice(ptx_nul_terminated);
            owned.push(0);
            owned.as_ptr()
        };
        let mut module: CUmodule = core::ptr::null_mut();
        self.lib.check(
            unsafe { (self.lib.cu_module_load_data)(&mut module, ptr as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(CudaModule {
            lib: Arc::clone(&self.lib),
            module,
        })
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<CudaBuffer, String> {
        let mut dptr: CUdeviceptr = 0;
        self.lib.check(
            unsafe { (self.lib.cu_mem_alloc)(&mut dptr, bytes.max(4)) },
            "cuMemAlloc_v2",
        )?;
        Ok(CudaBuffer {
            lib: Arc::clone(&self.lib),
            dptr,
            bytes,
        })
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        if let Some(f) = self.lib.cu_mem_get_info {
            self.lib
                .check(unsafe { f(&mut free, &mut total) }, "cuMemGetInfo_v2")?;
            Ok((free, total))
        } else {
            Err("cuMemGetInfo_v2 not available".to_string())
        }
    }

    pub fn alloc_pinned_bytes(&self, bytes: usize) -> Result<CudaPinnedBuffer, String> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        let alloc_bytes = bytes.max(4);
        self.lib.check(
            unsafe { (self.lib.cu_mem_host_alloc)(&mut ptr, alloc_bytes, 0) },
            "cuMemHostAlloc",
        )?;
        Ok(CudaPinnedBuffer {
            lib: Arc::clone(&self.lib),
            ptr: ptr as *mut u8,
            bytes: alloc_bytes,
        })
    }

    pub fn alloc_mapped_pinned_bytes(&self, bytes: usize) -> Result<CudaMappedPinnedBuffer, String> {
        self.set_current()?;
        let dptr_fn = self
            .lib
            .cu_mem_host_get_device_pointer
            .ok_or_else(|| "cuMemHostGetDevicePointer_v2 unavailable in libcuda".to_string())?;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        self.lib.check(
            unsafe { (self.lib.cu_mem_host_alloc)(&mut ptr, alloc_bytes, CU_MEMHOSTALLOC_DEVICEMAP) },
            "cuMemHostAlloc(DEVICEMAP)",
        )?;
        let mut dptr: CUdeviceptr = 0;
        let rc = unsafe { dptr_fn(&mut dptr, ptr, 0) };
        if rc != CUDA_SUCCESS || dptr == 0 {
            unsafe {
                (self.lib.cu_mem_free_host)(ptr);
            }
            self.lib.check(rc, "cuMemHostGetDevicePointer_v2")?;
            return Err("cuMemHostGetDevicePointer_v2 returned null device pointer".to_string());
        }
        Ok(CudaMappedPinnedBuffer {
            lib: Arc::clone(&self.lib),
            ptr: ptr as *mut u8,
            dptr,
            bytes: alloc_bytes,
        })
    }

    pub fn new_stream(&self) -> Result<CudaStream, String> {
        let mut stream: CUstream = core::ptr::null_mut();
        self.lib.check(
            unsafe { (self.lib.cu_stream_create)(&mut stream, 0) },
            "cuStreamCreate",
        )?;
        Ok(CudaStream {
            lib: Arc::clone(&self.lib),
            stream,
        })
    }

    pub fn new_stream_low_priority(&self) -> Result<CudaStream, String> {
        self.set_current()?;
        if let (Some(get_range), Some(create_prio)) = (
            self.lib.cu_ctx_get_stream_priority_range,
            self.lib.cu_stream_create_with_priority,
        ) {
            let mut least: c_int = 0;
            let mut greatest: c_int = 0;
            if unsafe { get_range(&mut least, &mut greatest) } == CUDA_SUCCESS {
                let mut stream: CUstream = core::ptr::null_mut();
                if unsafe { create_prio(&mut stream, CU_STREAM_NON_BLOCKING, least) } == CUDA_SUCCESS
                {
                    return Ok(CudaStream {
                        lib: Arc::clone(&self.lib),
                        stream,
                    });
                }
            }
        }
        self.new_stream()
    }

    pub fn set_current(&self) -> Result<(), String> {
        self.lib.check(
            unsafe { (self.lib.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )
    }

    pub fn new_event(&self) -> Result<CudaEvent, String> {
        let mut ev: CUevent = core::ptr::null_mut();
        self.lib.check(
            unsafe { (self.lib.cu_event_create)(&mut ev, 0) },
            "cuEventCreate",
        )?;
        Ok(CudaEvent {
            lib: Arc::clone(&self.lib),
            ev,
        })
    }
}

// SAFETY: CUDA driver handles are safe to transfer across threads when externally synchronized.
unsafe impl Send for CudaContext {}
// SAFETY: CUDA module handles belong to the context and may move with synchronized ownership.
unsafe impl Send for CudaModule {}
// SAFETY: CUDA function handles are immutable pointers into their owning module.
unsafe impl Send for CudaFunction {}
// SAFETY: CUDA stream handles are safe to transfer across threads with exclusive ownership.
unsafe impl Send for CudaStream {}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                (self.lib.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

pub struct CudaBuffer {
    lib: Arc<LibCuda>,
    dptr: CUdeviceptr,
    bytes: usize,
}

impl CudaBuffer {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn upload_async<T>(&self, src: &[T], stream: &CudaStream) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(src);
        assert!(nbytes <= self.bytes);
        self.lib.check(
            unsafe {
                (self.lib.cu_memcpy_htod_async)(
                    self.dptr,
                    src.as_ptr() as *const c_void,
                    nbytes,
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    pub fn download_async<T>(&self, dst: &mut [T], stream: &CudaStream) -> Result<(), String> {
        self.download_at_async(0, dst, stream)
    }

    pub fn upload_at_async<T>(
        &self,
        byte_offset: usize,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(src);
        assert!(byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        self.lib.check(
            unsafe {
                (self.lib.cu_memcpy_htod_async)(
                    self.dptr + byte_offset as u64,
                    src.as_ptr() as *const c_void,
                    nbytes,
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    pub fn upload_at_async_raw(
        &self,
        byte_offset: usize,
        host_ptr: *const u8,
        len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(byte_offset.checked_add(len).is_some_and(|end| end <= self.bytes));
        assert!(len == 0 || !host_ptr.is_null());
        if len == 0 {
            return Ok(());
        }
        self.lib.check(
            unsafe {
                (self.lib.cu_memcpy_htod_async)(
                    self.dptr + byte_offset as u64,
                    host_ptr as *const c_void,
                    len,
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    pub fn download_at_async<T>(
        &self,
        byte_offset: usize,
        dst: &mut [T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let nbytes = core::mem::size_of_val(dst);
        assert!(byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        self.lib.check(
            unsafe {
                (self.lib.cu_memcpy_dtoh_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.dptr + byte_offset as u64,
                    nbytes,
                    stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )
    }

    pub fn copy_from_dev_async(
        &self,
        dst_byte_offset: usize,
        src_dptr: CUdeviceptr,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(dst_byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        self.lib.check(
            unsafe {
                (self.lib.cu_memcpy_dtod_async)(
                    self.dptr + dst_byte_offset as u64,
                    src_dptr,
                    nbytes,
                    stream.raw(),
                )
            },
            "cuMemcpyDtoDAsync_v2",
        )
    }

    pub fn memset_zero_async(
        &self,
        byte_offset: usize,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(byte_offset.checked_add(nbytes).is_some_and(|end| end <= self.bytes));
        if nbytes == 0 {
            return Ok(());
        }
        self.lib.check(
            unsafe {
                (self.lib.cu_memset_d8_async)(self.dptr + byte_offset as u64, 0, nbytes, stream.raw())
            },
            "cuMemsetD8Async",
        )
    }
}

pub struct CudaPinnedBuffer {
    lib: Arc<LibCuda>,
    ptr: *mut u8,
    bytes: usize,
}

// SAFETY: CudaPinnedBuffer owns exclusive cuMemHostAlloc memory valid until Drop.
unsafe impl Send for CudaPinnedBuffer {}
// SAFETY: Shared immutable access to pinned host memory is thread-safe.
unsafe impl Sync for CudaPinnedBuffer {}

impl CudaPinnedBuffer {
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for CudaPinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.lib.cu_mem_free_host)(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct CudaMappedPinnedBuffer {
    lib: Arc<LibCuda>,
    ptr: *mut u8,
    dptr: CUdeviceptr,
    bytes: usize,
}

// SAFETY: CudaMappedPinnedBuffer owns exclusive mapped pinned host memory valid until Drop.
unsafe impl Send for CudaMappedPinnedBuffer {}
// SAFETY: Shared access to mapped pinned pointers is externally synchronized across CPU and GPU.
unsafe impl Sync for CudaMappedPinnedBuffer {}

impl CudaMappedPinnedBuffer {
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr..ptr+bytes is owned mapped pinned memory valid for &self lifetime.
        unsafe { core::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr..ptr+bytes is exclusively owned mapped pinned memory valid for &mut self lifetime.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for CudaMappedPinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.lib.cu_mem_free_host)(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct CudaVmmChunk {
    lib: Arc<LibCuda>,
    handle: CUmemGenericAllocationHandle,
    bytes: usize,
}

// SAFETY: CudaVmmChunk owns a unique CUmemGenericAllocationHandle released once on Drop.
unsafe impl Send for CudaVmmChunk {}

impl CudaVmmChunk {
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for CudaVmmChunk {
    fn drop(&mut self) {
        if self.handle != 0 {
            if let Some(rel) = self.lib.cu_mem_release {
                // SAFETY: handle was allocated by cuMemCreate and is unmapped before Drop.
                unsafe {
                    let _ = rel(self.handle);
                }
            }
        }
    }
}

pub struct CudaVmmRange {
    lib: Arc<LibCuda>,
    dev: CUdevice,
    base: CUdeviceptr,
    granularity: usize,
    total_chunks: usize,
    mapped: Vec<CudaVmmChunk>,
}

// SAFETY: CudaVmmRange owns a unique reserved VA range and mapped VMM chunks freed on Drop.
unsafe impl Send for CudaVmmRange {}

impl CudaVmmRange {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.base
    }

    #[inline]
    pub fn granularity(&self) -> usize {
        self.granularity
    }

    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.total_chunks * self.granularity
    }

    #[inline]
    pub fn mapped_chunks(&self) -> usize {
        self.mapped.len()
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.mapped.len() * self.granularity
    }

    #[inline]
    pub fn capacity_chunks(&self) -> usize {
        self.total_chunks
    }

    pub fn map_chunk(&mut self, chunk: CudaVmmChunk) -> Result<(), (CudaVmmChunk, String)> {
        if self.mapped.len() >= self.total_chunks {
            return Err((chunk, "CudaVmmRange reserved VA capacity exhausted".to_string()));
        }
        if chunk.bytes != self.granularity {
            return Err((chunk, "CudaVmmChunk granularity mismatch".to_string()));
        }
        let (Some(map_fn), Some(acc_fn)) = (self.lib.cu_mem_map, self.lib.cu_mem_set_access) else {
            return Err((chunk, "CUDA VMM symbols unavailable".to_string()));
        };
        let va = self.base + (self.mapped.len() * self.granularity) as u64;
        // SAFETY: va is granularity-aligned inside reserved range and chunk.handle is a valid allocation.
        let rc_map = unsafe { map_fn(va, self.granularity, 0, chunk.handle, 0) };
        if rc_map != CUDA_SUCCESS {
            let err = self.lib.check(rc_map, "cuMemMap").unwrap_err();
            return Err((chunk, err));
        }
        let desc = CUmemAccessDesc::device_rw(self.dev);
        // SAFETY: va..va+granularity was just mapped and desc points to valid CUmemAccessDesc.
        let rc_acc = unsafe { acc_fn(va, self.granularity, &desc, 1) };
        if rc_acc != CUDA_SUCCESS {
            if let Some(unmap_fn) = self.lib.cu_mem_unmap {
                // SAFETY: Roll back mapping after cuMemSetAccess failure.
                unsafe {
                    let _ = unmap_fn(va, self.granularity);
                }
            }
            let err = self.lib.check(rc_acc, "cuMemSetAccess").unwrap_err();
            return Err((chunk, err));
        }
        self.mapped.push(chunk);
        Ok(())
    }

    pub fn unmap_pop(&mut self) -> Result<Option<CudaVmmChunk>, String> {
        let Some(chunk) = self.mapped.pop() else {
            return Ok(None);
        };
        let unmap_fn = self
            .lib
            .cu_mem_unmap
            .ok_or_else(|| "cuMemUnmap unavailable".to_string())?;
        let va = self.base + (self.mapped.len() * self.granularity) as u64;
        // SAFETY: va..va+granularity is currently mapped by this CudaVmmRange.
        let rc = unsafe { unmap_fn(va, self.granularity) };
        self.lib.check(rc, "cuMemUnmap")?;
        Ok(Some(chunk))
    }
}

impl Drop for CudaVmmRange {
    fn drop(&mut self) {
        if self.base != 0 {
            if let Some(unmap_fn) = self.lib.cu_mem_unmap {
                let n = self.mapped.len();
                if n > 0 {
                    // SAFETY: Mapped tail spans base..base + n * granularity.
                    unsafe {
                        let _ = unmap_fn(self.base, n * self.granularity);
                    }
                }
            }
            self.mapped.clear();
            if let Some(free_fn) = self.lib.cu_mem_address_free {
                // SAFETY: base..base+reserved_bytes was reserved by cuMemAddressReserve and is unmapped.
                unsafe {
                    let _ = free_fn(self.base, self.total_chunks * self.granularity);
                }
            }
            self.base = 0;
        }
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.dptr != 0 {
            unsafe {
                (self.lib.cu_mem_free)(self.dptr);
            }
        }
    }
}

pub struct CudaModule {
    lib: Arc<LibCuda>,
    module: CUmodule,
}

impl CudaModule {
    pub fn function(&self, name: &str) -> Result<CudaFunction, String> {
        let cname = CString::new(name).map_err(|_| "NUL in kernel name".to_string())?;
        let mut func: CUfunction = core::ptr::null_mut();
        self.lib.check(
            unsafe { (self.lib.cu_module_get_function)(&mut func, self.module, cname.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(CudaFunction {
            lib: Arc::clone(&self.lib),
            func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                (self.lib.cu_module_unload)(self.module);
            }
        }
    }
}

#[derive(Clone)]
pub struct CudaFunction {
    lib: Arc<LibCuda>,
    func: CUfunction,
}

impl CudaFunction {
    pub fn set_max_dynamic_shared_bytes(&self, bytes: usize) -> Result<(), String> {
        let set_attr = self
            .lib
            .cu_func_set_attribute
            .ok_or_else(|| "cuFuncSetAttribute unavailable in libcuda".to_string())?;
        // SAFETY: self.func is a valid CUfunction and attribute id is CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
        let rc = unsafe {
            set_attr(
                self.func,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as c_int,
            )
        };
        self.lib.check(rc, "cuFuncSetAttribute(MAX_DYNAMIC_SHARED)")
    }

    // SAFETY: Caller must ensure params match the exact CUDA kernel ABI and pointers remain valid.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        assert!(grid.0 > 0 && grid.1 > 0 && grid.2 > 0);
        assert!(block.0 > 0 && block.1 > 0 && block.2 > 0);
        assert!(block.0.saturating_mul(block.1).saturating_mul(block.2) <= 1024);
        assert!(smem_bytes <= TIBERIUS_SM75.shared_mem_per_sm_bytes);
        let rc = (self.lib.cu_launch_kernel)(
            self.func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            smem_bytes,
            stream.raw(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        self.lib.check(rc, "cuLaunchKernel")
    }
}

pub struct CudaStream {
    lib: Arc<LibCuda>,
    stream: CUstream,
}

impl CudaStream {
    #[inline]
    pub fn raw(&self) -> CUstream {
        self.stream
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.lib.check(
            unsafe { (self.lib.cu_stream_synchronize)(self.stream) },
            "cuStreamSynchronize",
        )
    }

    pub fn wait_event(&self, ev: &CudaEvent) -> Result<(), String> {
        self.lib.check(
            unsafe { (self.lib.cu_stream_wait_event)(self.stream, ev.ev, 0) },
            "cuStreamWaitEvent",
        )
    }

    // SAFETY: dst_dptr must reference >= len valid mapped device bytes and host_ptr >= len valid readable host bytes.
    pub unsafe fn copy_htod_raw_async(
        &self,
        dst_dptr: CUdeviceptr,
        host_ptr: *const u8,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        self.lib.check(
            (self.lib.cu_memcpy_htod_async)(dst_dptr, host_ptr as *const c_void, len, self.stream),
            "cuMemcpyHtoDAsync_v2",
        )
    }

    // SAFETY: dst_dptr and src_dptr must reference >= len valid non-overlapping mapped device bytes.
    pub unsafe fn copy_dtod_raw_async(
        &self,
        dst_dptr: CUdeviceptr,
        src_dptr: CUdeviceptr,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        self.lib.check(
            (self.lib.cu_memcpy_dtod_async)(dst_dptr, src_dptr, len, self.stream),
            "cuMemcpyDtoDAsync_v2",
        )
    }

    // SAFETY: dst_dptr must reference >= len valid mapped device bytes.
    pub unsafe fn memset_d8_raw_async(
        &self,
        dst_dptr: CUdeviceptr,
        val: u8,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        self.lib.check(
            (self.lib.cu_memset_d8_async)(dst_dptr, val, len, self.stream),
            "cuMemsetD8Async",
        )
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        self.lib.check(
            unsafe {
                (self.lib.cu_stream_begin_capture)(self.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            },
            "cuStreamBeginCapture_v2",
        )
    }

    pub fn end_capture_instantiate(&self) -> Result<CudaGraphExec, String> {
        let mut graph: CUgraph = core::ptr::null_mut();
        self.lib.check(
            unsafe { (self.lib.cu_stream_end_capture)(self.stream, &mut graph) },
            "cuStreamEndCapture",
        )?;
        let mut exec: CUgraphExec = core::ptr::null_mut();
        let rc = unsafe {
            (self.lib.cu_graph_instantiate)(
                &mut exec,
                graph,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                0,
            )
        };
        unsafe { (self.lib.cu_graph_destroy)(graph) };
        self.lib.check(rc, "cuGraphInstantiate_v2")?;
        Ok(CudaGraphExec {
            lib: Arc::clone(&self.lib),
            exec,
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                (self.lib.cu_stream_destroy)(self.stream);
            }
        }
    }
}

pub struct CudaGraphExec {
    lib: Arc<LibCuda>,
    exec: CUgraphExec,
}

// SAFETY: CudaGraphExec owns a unique CUgraphExec destroyed once on Drop.
unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<(), String> {
        self.lib.check(
            unsafe { (self.lib.cu_graph_launch)(self.exec, stream.raw()) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                (self.lib.cu_graph_exec_destroy)(self.exec);
            }
        }
    }
}

pub struct CudaEvent {
    lib: Arc<LibCuda>,
    ev: CUevent,
}

// SAFETY: CudaEvent owns a unique CUevent destroyed once on Drop.
unsafe impl Send for CudaEvent {}

impl CudaEvent {
    pub fn record(&self, stream: &CudaStream) -> Result<(), String> {
        self.lib.check(
            unsafe { (self.lib.cu_event_record)(self.ev, stream.raw()) },
            "cuEventRecord",
        )
    }

    pub fn query(&self) -> Result<bool, String> {
        let rc = unsafe { (self.lib.cu_event_query)(self.ev) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            self.lib.check(rc, "cuEventQuery").map(|_| false)
        }
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.lib.check(
            unsafe { (self.lib.cu_event_synchronize)(self.ev) },
            "cuEventSynchronize",
        )
    }

    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        self.lib.check(
            unsafe { (self.lib.cu_event_elapsed_time)(&mut ms, start.ev, self.ev) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.ev.is_null() {
            unsafe {
                (self.lib.cu_event_destroy)(self.ev);
            }
        }
    }
}

pub struct CudaHostRegistration {
    lib: Arc<LibCuda>,
    ptr: *mut c_void,
}

// SAFETY: CudaHostRegistration owns a unique host memory registration unregistered on Drop.
unsafe impl Send for CudaHostRegistration {}
// SAFETY: CudaHostRegistration holds an immutable pointer unregistered only in Drop.
unsafe impl Sync for CudaHostRegistration {}

impl Drop for CudaHostRegistration {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(unreg) = self.lib.cu_mem_host_unregister {
                unsafe {
                    let _ = unreg(self.ptr);
                }
            }
        }
    }
}

pub struct MappedHostBuf {
    _reg: CudaHostRegistration,
    dptr: CUdeviceptr,
    bytes: usize,
}

impl MappedHostBuf {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

pub struct HostMappedMmap {
    mapped: Option<MappedHostBuf>,
    ptr: *mut u8,
    aligned_len: usize,
    bytes: usize,
    dptr: CUdeviceptr,
    numa_bound: bool,
}

// SAFETY: HostMappedMmap owns an exclusive anonymous mmap and CUDA DEVICEMAP registration freed in Drop.
unsafe impl Send for HostMappedMmap {}
// SAFETY: Shared immutable access to HostMappedMmap pointers and metadata is thread-safe.
unsafe impl Sync for HostMappedMmap {}

impl HostMappedMmap {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn numa_bound(&self) -> bool {
        self.numa_bound
    }
}

impl Drop for HostMappedMmap {
    fn drop(&mut self) {
        drop(self.mapped.take());
        if !self.ptr.is_null() && self.aligned_len > 0 {
            // SAFETY: self.mapped has been unregistered above; ptr/aligned_len were returned by os_mmap_anon_rw.
            unsafe {
                let _ = ffi::os_munmap(self.ptr, self.aligned_len);
            }
        }
    }
}

impl CudaContext {
    pub fn can_map_host_memory(&self) -> Result<bool, String> {
        let mut v: c_int = 0;
        // SAFETY: self.dev is a valid CUdevice handle for this context.
        let rc = unsafe {
            (self.lib.cu_device_get_attribute)(
                &mut v,
                CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
                self.dev,
            )
        };
        self.lib.check(rc, "cuDeviceGetAttribute")?;
        Ok(v != 0)
    }

    pub fn register_host_memory(
        &self,
        ptr: *mut u8,
        bytes: usize,
    ) -> Result<CudaHostRegistration, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot register null or empty host range".to_string());
        }
        self.set_current()?;
        let reg = self
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        let rc = unsafe { reg(ptr as *mut c_void, bytes, 0) };
        self.lib.check(rc, "cuMemHostRegister_v2")?;
        Ok(CudaHostRegistration {
            lib: Arc::clone(&self.lib),
            ptr: ptr as *mut c_void,
        })
    }

    pub fn register_host_memory_ro(
        &self,
        ptr: *mut u8,
        bytes: usize,
    ) -> Result<CudaHostRegistration, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot register null or empty host range".to_string());
        }
        self.set_current()?;
        let reg = self
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        // SAFETY: Caller guarantees ptr..ptr+bytes remains valid until CudaHostRegistration is dropped.
        let mut rc = unsafe { reg(ptr as *mut c_void, bytes, CU_MEMHOSTREGISTER_READ_ONLY) };
        if rc != CUDA_SUCCESS {
            // SAFETY: Fallback to default flags when driver rejects READ_ONLY registration.
            rc = unsafe { reg(ptr as *mut c_void, bytes, 0) };
        }
        self.lib.check(rc, "cuMemHostRegister_v2(READ_ONLY)")?;
        Ok(CudaHostRegistration {
            lib: Arc::clone(&self.lib),
            ptr: ptr as *mut c_void,
        })
    }

    pub fn register_host_memory_portable(
        &self,
        ptr: *mut u8,
        bytes: usize,
        read_only: bool,
    ) -> Result<CudaHostRegistration, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot register null or empty host range".to_string());
        }
        self.set_current()?;
        let reg = self
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        let primary = if read_only {
            CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_READ_ONLY
        } else {
            CU_MEMHOSTREGISTER_PORTABLE
        };
        // SAFETY: Caller guarantees ptr..ptr+bytes remains valid until CudaHostRegistration is dropped.
        let mut rc = unsafe { reg(ptr as *mut c_void, bytes, primary) };
        if rc != CUDA_SUCCESS && read_only {
            // SAFETY: Retry with CU_MEMHOSTREGISTER_PORTABLE when driver rejects READ_ONLY flag.
            rc = unsafe { reg(ptr as *mut c_void, bytes, CU_MEMHOSTREGISTER_PORTABLE) };
        }
        if rc != CUDA_SUCCESS {
            // SAFETY: Retry with default flags when driver rejects PORTABLE flag.
            rc = unsafe { reg(ptr as *mut c_void, bytes, 0) };
        }
        self.lib.check(rc, "cuMemHostRegister_v2(PORTABLE)")?;
        Ok(CudaHostRegistration {
            lib: Arc::clone(&self.lib),
            ptr: ptr as *mut c_void,
        })
    }

    pub fn vmm_granularity(&self) -> Result<Option<usize>, String> {
        self.set_current()?;
        let (Some(gran_fn), Some(_), Some(_), Some(_), Some(_), Some(_), Some(_), Some(_)) = (
            self.lib.cu_mem_get_allocation_granularity,
            self.lib.cu_mem_address_reserve,
            self.lib.cu_mem_address_free,
            self.lib.cu_mem_create,
            self.lib.cu_mem_release,
            self.lib.cu_mem_map,
            self.lib.cu_mem_unmap,
            self.lib.cu_mem_set_access,
        ) else {
            return Ok(None);
        };
        let mut supported: c_int = 0;
        // SAFETY: self.dev is a valid CUdevice for this context.
        let rc = unsafe {
            (self.lib.cu_device_get_attribute)(
                &mut supported,
                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                self.dev,
            )
        };
        if rc != CUDA_SUCCESS || supported == 0 {
            return Ok(None);
        }
        let prop = CUmemAllocationProp::device_pinned(self.dev);
        let mut gran: usize = 0;
        // SAFETY: prop is initialized for device pinned memory and gran is writable.
        let rc_g = unsafe { gran_fn(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) };
        if rc_g != CUDA_SUCCESS || gran == 0 {
            return Ok(None);
        }
        Ok(Some(gran))
    }

    pub fn create_vmm_chunk(&self, granularity: usize) -> Result<CudaVmmChunk, String> {
        self.set_current()?;
        let create_fn = self
            .lib
            .cu_mem_create
            .ok_or_else(|| "cuMemCreate unavailable in libcuda".to_string())?;
        let prop = CUmemAllocationProp::device_pinned(self.dev);
        let mut handle: CUmemGenericAllocationHandle = 0;
        // SAFETY: prop describes device pinned allocation of granularity bytes.
        let rc = unsafe { create_fn(&mut handle, granularity, &prop, 0) };
        self.lib.check(rc, "cuMemCreate")?;
        Ok(CudaVmmChunk {
            lib: Arc::clone(&self.lib),
            handle,
            bytes: granularity,
        })
    }

    pub fn reserve_vmm_range(&self, reserve_bytes: usize) -> Result<CudaVmmRange, String> {
        self.set_current()?;
        let gran = self
            .vmm_granularity()?
            .ok_or_else(|| "CUDA VMM not supported on this device/driver".to_string())?;
        let reserve_fn = self
            .lib
            .cu_mem_address_reserve
            .ok_or_else(|| "cuMemAddressReserve unavailable in libcuda".to_string())?;
        let total_chunks = reserve_bytes.max(gran).div_ceil(gran);
        let aligned = total_chunks
            .checked_mul(gran)
            .ok_or_else(|| "CudaVmmRange reserve overflow".to_string())?;
        let mut base: CUdeviceptr = 0;
        // SAFETY: aligned is a multiple of gran and base is writable.
        let rc = unsafe { reserve_fn(&mut base, aligned, 0, 0, 0) };
        self.lib.check(rc, "cuMemAddressReserve")?;
        Ok(CudaVmmRange {
            lib: Arc::clone(&self.lib),
            dev: self.dev,
            base,
            granularity: gran,
            total_chunks,
            mapped: Vec::with_capacity(total_chunks),
        })
    }

    pub fn register_host_memory_devicemap(
        &self,
        ptr: *mut u8,
        bytes: usize,
        read_only: bool,
    ) -> Result<MappedHostBuf, String> {
        if ptr.is_null() || bytes == 0 {
            return Err("cannot map null or empty host range".to_string());
        }
        self.set_current()?;
        if !self.can_map_host_memory()? {
            return Err("CUDA device does not support mapped host memory".to_string());
        }
        let reg_fn = self
            .lib
            .cu_mem_host_register
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable in libcuda".to_string())?;
        let dptr_fn = self
            .lib
            .cu_mem_host_get_device_pointer
            .ok_or_else(|| "cuMemHostGetDevicePointer_v2 unavailable in libcuda".to_string())?;
        let flags = if read_only {
            CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY
        } else {
            CU_MEMHOSTREGISTER_DEVICEMAP
        };
        // SAFETY: Caller guarantees ptr..ptr+bytes remains alive until MappedHostBuf is dropped.
        let mut rc = unsafe { reg_fn(ptr as *mut c_void, bytes, flags) };
        if rc != CUDA_SUCCESS && read_only {
            // SAFETY: Retry without CU_MEMHOSTREGISTER_READ_ONLY if driver/kernel rejects read-only mapping.
            rc = unsafe { reg_fn(ptr as *mut c_void, bytes, CU_MEMHOSTREGISTER_DEVICEMAP) };
        }
        self.lib.check(rc, "cuMemHostRegister_v2(DEVICEMAP)")?;
        let reg = CudaHostRegistration {
            lib: Arc::clone(&self.lib),
            ptr: ptr as *mut c_void,
        };
        let mut dptr: CUdeviceptr = 0;
        // SAFETY: reg successfully registered ptr with CU_MEMHOSTREGISTER_DEVICEMAP.
        let rc_ptr = unsafe { dptr_fn(&mut dptr, ptr as *mut c_void, 0) };
        self.lib.check(rc_ptr, "cuMemHostGetDevicePointer_v2")?;
        if dptr == 0 {
            return Err("cuMemHostGetDevicePointer_v2 returned null device pointer".to_string());
        }
        Ok(MappedHostBuf {
            _reg: reg,
            dptr,
            bytes,
        })
    }

    pub fn alloc_host_mapped_numa_preferred(
        &self,
        bytes: usize,
        prefer_node: Option<u32>,
    ) -> Result<HostMappedMmap, String> {
        let req = bytes.max(ffi::OS_PAGE_SIZE);
        let mask = ffi::OS_PAGE_SIZE - 1;
        let aligned_len = req
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or_else(|| format!("host mapped allocation size overflow: {bytes}"))?;
        let ptr = ffi::os_mmap_anon_rw(aligned_len)?;
        let numa_bound = match prefer_node {
            Some(node) => ffi::os_mbind_preferred(ptr, aligned_len, node),
            None => false,
        };
        match self.register_host_memory_devicemap(ptr, aligned_len, false) {
            Ok(mapped) => {
                let dptr = mapped.as_device_ptr();
                Ok(HostMappedMmap {
                    mapped: Some(mapped),
                    ptr,
                    aligned_len,
                    bytes,
                    dptr,
                    numa_bound,
                })
            }
            Err(e) => {
                // SAFETY: registration failed so ptr..ptr+aligned_len is unpinned and owned exclusively here.
                unsafe {
                    let _ = ffi::os_munmap(ptr, aligned_len);
                }
                Err(e)
            }
        }
    }
}
