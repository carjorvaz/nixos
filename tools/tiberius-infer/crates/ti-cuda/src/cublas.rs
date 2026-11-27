//! Zero-dependency dynamic `libcublas.so.12` Tensor Core GEMM wrapper (`cublasGemmEx`).
//!
//! Used for `sm_75` FP16×FP16→FP32 batched prefill (`M >= 16`) via `hmma.m16n8k8` Tensor Cores.
//! Gracefully returns `Err` when `libcublas.so.12` is unavailable (e.g. macOS or missing library),
//! allowing seamless fallback to `__dp4a` GEMV kernels.

use std::ffi::{c_char, c_int, c_longlong, c_void, CStr, CString};
use std::sync::Arc;

use crate::ffi::{CUdeviceptr, CUstream};
use crate::CudaStream;

pub type CublasHandleRaw = *mut c_void;
pub type CublasStatus = c_int;

pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUBLAS_TENSOR_OP_MATH: c_int = 1;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

const RTLD_LAZY: c_int = 0x1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub struct LibCublas {
    handle: *mut c_void,
    pub cublas_create: unsafe extern "C" fn(*mut CublasHandleRaw) -> CublasStatus,
    pub cublas_destroy: unsafe extern "C" fn(CublasHandleRaw) -> CublasStatus,
    pub cublas_set_stream: unsafe extern "C" fn(CublasHandleRaw, CUstream) -> CublasStatus,
    pub cublas_set_math_mode: unsafe extern "C" fn(CublasHandleRaw, c_int) -> CublasStatus,
    pub cublas_gemm_ex: unsafe extern "C" fn(
        CublasHandleRaw,
        c_int,         // transa
        c_int,         // transb
        c_int,         // m
        c_int,         // n
        c_int,         // k
        *const c_void, // alpha
        *const c_void, // A
        c_int,         // Atype
        c_int,         // lda
        *const c_void, // B
        c_int,         // Btype
        c_int,         // ldb
        *const c_void, // beta
        *mut c_void,   // C
        c_int,         // Ctype
        c_int,         // ldc
        c_int,         // computeType
        c_int,         // algo
    ) -> CublasStatus,
    pub cublas_gemm_strided_batched_ex: unsafe extern "C" fn(
        CublasHandleRaw,
        c_int,         // transa
        c_int,         // transb
        c_int,         // m
        c_int,         // n
        c_int,         // k
        *const c_void, // alpha
        *const c_void, // A
        c_int,         // Atype
        c_int,         // lda
        c_longlong,    // strideA
        *const c_void, // B
        c_int,         // Btype
        c_int,         // ldb
        c_longlong,    // strideB
        *const c_void, // beta
        *mut c_void,   // C
        c_int,         // Ctype
        c_int,         // ldc
        c_longlong,    // strideC
        c_int,         // batchCount
        c_int,         // computeType
        c_int,         // algo
    ) -> CublasStatus,
}

unsafe impl Send for LibCublas {}
unsafe impl Sync for LibCublas {}

impl Drop for LibCublas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    let p = dlsym(handle, name.as_ptr());
    if p.is_null() {
        return Err(format!("missing libcublas symbol: {}", name.to_string_lossy()));
    }
    Ok(core::mem::transmute_copy(&p))
}

impl LibCublas {
    pub fn load() -> Result<Self, String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("CUBLAS_LIB") {
            if !p.is_empty() {
                candidates.push(p);
            }
        }
        candidates.extend([
            "libcublas.so.12".to_string(),
            "libcublas.so".to_string(),
            "/run/opengl-driver/lib/libcublas.so.12".to_string(),
        ]);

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
            return Err("could not dlopen libcublas.so.12 (set CUBLAS_LIB or LD_LIBRARY_PATH)"
                .to_string());
        }

        unsafe {
            let res = (|| -> Result<Self, String> {
                Ok(Self {
                    handle,
                    cublas_create: load_sym(handle, c"cublasCreate_v2")?,
                    cublas_destroy: load_sym(handle, c"cublasDestroy_v2")?,
                    cublas_set_stream: load_sym(handle, c"cublasSetStream_v2")?,
                    cublas_set_math_mode: load_sym(handle, c"cublasSetMathMode")?,
                    cublas_gemm_ex: load_sym(handle, c"cublasGemmEx")?,
                    cublas_gemm_strided_batched_ex: load_sym(
                        handle,
                        c"cublasGemmStridedBatchedEx",
                    )?,
                })
            })();
            if res.is_err() {
                dlclose(handle);
            }
            res
        }
    }
}

/// RAII handle wrapping `cublasHandle_t` configured with `CUBLAS_TENSOR_OP_MATH`.
///
/// Must be dropped BEFORE the owning `CudaContext`.
pub struct CublasHandle {
    lib: Arc<LibCublas>,
    handle: CublasHandleRaw,
}

unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub fn new() -> Result<Self, String> {
        let lib = Arc::new(LibCublas::load()?);
        let mut handle: CublasHandleRaw = core::ptr::null_mut();
        let rc = unsafe { (lib.cublas_create)(&mut handle) };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasCreate_v2 failed: status={rc}"));
        }
        let mrc = unsafe { (lib.cublas_set_math_mode)(handle, CUBLAS_TENSOR_OP_MATH) };
        if mrc != CUBLAS_STATUS_SUCCESS {
            unsafe { (lib.cublas_destroy)(handle) };
            return Err(format!("cublasSetMathMode failed: status={mrc}"));
        }
        Ok(Self { lib, handle })
    }

    /// Compute row-major `Y[M, N] (F32) = X[M, K] (F16) @ W[N, K]^T (F16)` using `sm_75` Tensor Cores.
    pub fn gemm_f16_tn_f32(
        &self,
        w_f16: CUdeviceptr,
        x_f16: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let s_rc = unsafe { (self.lib.cublas_set_stream)(self.handle, stream.raw()) };
        if s_rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasSetStream_v2 failed: status={s_rc}"));
        }
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let rc = unsafe {
            (self.lib.cublas_gemm_ex)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha as *const f32 as *const c_void,
                w_f16 as usize as *const c_void,
                CUDA_R_16F,
                k as c_int,
                x_f16 as usize as *const c_void,
                CUDA_R_16F,
                k as c_int,
                &beta as *const f32 as *const c_void,
                y_f32 as usize as *mut c_void,
                CUDA_R_32F,
                n as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasGemmEx failed: status={rc}"));
        }
        Ok(())
    }

    /// Execute strided batched `cublasGemmStridedBatchedEx` with F32 accumulation (`CUBLAS_COMPUTE_32F`).
    ///
    /// Arguments follow column-major cuBLAS conventions (`stride_a == 0` broadcasts `A` across batches).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_f16_in(
        &self,
        transa: c_int,
        transb: c_int,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: CUdeviceptr,
        lda: usize,
        stride_a: i64,
        b: CUdeviceptr,
        ldb: usize,
        stride_b: i64,
        beta: f32,
        c: CUdeviceptr,
        c_type: c_int,
        ldc: usize,
        stride_c: i64,
        batch_count: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let s_rc = unsafe { (self.lib.cublas_set_stream)(self.handle, stream.raw()) };
        if s_rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasSetStream_v2 failed: status={s_rc}"));
        }
        let rc = unsafe {
            (self.lib.cublas_gemm_strided_batched_ex)(
                self.handle,
                transa,
                transb,
                m as c_int,
                n as c_int,
                k as c_int,
                &alpha as *const f32 as *const c_void,
                a as usize as *const c_void,
                CUDA_R_16F,
                lda as c_int,
                stride_a as c_longlong,
                b as usize as *const c_void,
                CUDA_R_16F,
                ldb as c_int,
                stride_b as c_longlong,
                &beta as *const f32 as *const c_void,
                c as usize as *mut c_void,
                c_type,
                ldc as c_int,
                stride_c as c_longlong,
                batch_count as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasGemmStridedBatchedEx failed: status={rc}"));
        }
        Ok(())
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.lib.cublas_destroy)(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cublas_abi_constants_and_graceful_load() {
        assert_eq!(CUBLAS_OP_N, 0);
        assert_eq!(CUBLAS_OP_T, 1);
        assert_eq!(CUDA_R_32F, 0);
        assert_eq!(CUDA_R_16F, 2);
        assert_eq!(CUBLAS_COMPUTE_32F, 68);
        // On macOS or systems without libcublas.so.12, loading returns a clear Err rather than panicking.
        let _ = LibCublas::load();
    }
}
