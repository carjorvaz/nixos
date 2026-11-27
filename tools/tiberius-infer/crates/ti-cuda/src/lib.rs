//! `ti-cuda`: Thin `libcuda.so.1` PTX driver wrapper and `sm_75` (RTX 2080 Ti 22 GiB) kernels.
//!
//! Strictly targets `sm_75` (TU102): `hmma.m16n8k8` + `__dp4a`, <= 64 KB/SM SMEM, zero `sm_80`-only
//! (`m16n8k16`, `cp.async`, `bf16`) instructions.

pub mod cublas;
pub mod ffi;

pub use cublas::{CublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::Arc;

use ffi::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUmodule,
    CUstream, LibCuda, CUDA_ERROR_NOT_READY, CUDA_SUCCESS,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};

/// Hardware constants for `tiberius`'s RTX 2080 Ti 22 GiB (`sm_75`, TU102).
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

/// C-ABI job descriptor for coalesced MoE `__dp4a` GEMV/GEMM launches (`k_moe_dp4a_bench`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeJobDesc {
    pub expert_id: u32,
    pub n_rows: u32,
    pub k_cols: u32,
    pub block_offset: u32,
}

/// Recommended `nvcc` build flags for `tiberius` (`sm_75`, strictly avoiding `sm_80`-only PTX).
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

unsafe impl Send for CudaContext {}
unsafe impl Send for CudaModule {}
unsafe impl Send for CudaFunction {}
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
        assert!(byte_offset + nbytes <= self.bytes);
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
        assert!(byte_offset + len <= self.bytes);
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
        assert!(byte_offset + nbytes <= self.bytes);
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
        assert!(dst_byte_offset + nbytes <= self.bytes);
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
        assert!(byte_offset + nbytes <= self.bytes);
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

unsafe impl Send for CudaPinnedBuffer {}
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
    /// Launch kernel with raw argument pointer table (`params[i]` points to arg `i`).
    ///
    /// # Safety
    /// Caller must ensure `params` matches the exact C ABI signature of the CUDA kernel.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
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

/// RAII guard for host memory registered with `cuMemHostRegister_v2` (unregistered on Drop before `CudaContext`).
pub struct CudaHostRegistration {
    lib: Arc<LibCuda>,
    ptr: *mut c_void,
}

unsafe impl Send for CudaHostRegistration {}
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

impl CudaContext {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm75_occupancy_fits_three_ctas_per_sm() {
        let ctas_per_sm = TIBERIUS_SM75.shared_mem_per_sm_bytes / TIBERIUS_SM75.dp4a_tile_smem_bytes;
        assert!(
            ctas_per_sm >= 3,
            "expected >= 3 CTAs per SM in 64 KB/SM, got {ctas_per_sm}"
        );
    }

    #[test]
    fn moe_job_desc_layout() {
        assert_eq!(core::mem::size_of::<MoeJobDesc>(), 16);
        assert_eq!(core::mem::align_of::<MoeJobDesc>(), 4);
    }

    #[test]
    fn nvcc_flags_target_sm75_only() {
        assert!(NVCC_SM75_FLAGS.contains(&"-arch=sm_75"));
        assert!(!NVCC_SM75_FLAGS.iter().any(|f| f.contains("sm_80")));
    }
}
