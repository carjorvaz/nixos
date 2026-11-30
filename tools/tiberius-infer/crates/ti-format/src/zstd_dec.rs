use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};

const RTLD_LAZY: c_int = 0x1;
const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
struct ZstdInBuffer {
    src: *const c_void,
    size: usize,
    pos: usize,
}

#[repr(C)]
struct ZstdOutBuffer {
    dst: *mut c_void,
    size: usize,
    pos: usize,
}

type FnCreateDCtx = unsafe extern "C" fn() -> *mut c_void;
type FnFreeDCtx = unsafe extern "C" fn(*mut c_void) -> usize;
type FnDecompressStream =
    unsafe extern "C" fn(*mut c_void, *mut ZstdOutBuffer, *mut ZstdInBuffer) -> usize;
type FnIsError = unsafe extern "C" fn(usize) -> c_uint;
type FnGetErrorName = unsafe extern "C" fn(usize) -> *const c_char;

struct LibZstd {
    handle: *mut c_void,
    create_dctx: FnCreateDCtx,
    free_dctx: FnFreeDCtx,
    decompress_stream: FnDecompressStream,
    is_error: FnIsError,
    get_error_name: FnGetErrorName,
}

impl Drop for LibZstd {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was returned by dlopen and is closed exactly once on drop.
            unsafe { dlclose(self.handle) };
        }
    }
}

struct DctxGuard<'a> {
    lib: &'a LibZstd,
    dctx: *mut c_void,
}

impl Drop for DctxGuard<'_> {
    fn drop(&mut self) {
        if !self.dctx.is_null() {
            // SAFETY: dctx was created by ZSTD_createDCtx and is freed once while lib is alive.
            unsafe { (self.lib.free_dctx)(self.dctx) };
        }
    }
}

impl LibZstd {
    fn load() -> Option<Self> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(custom) = std::env::var("ZSTD_LIB") {
            if !custom.is_empty() {
                candidates.push(custom);
            }
        }
        #[cfg(target_os = "macos")]
        candidates.extend([
            "libzstd.dylib".to_string(),
            "libzstd.1.dylib".to_string(),
            "/opt/homebrew/opt/zstd/lib/libzstd.dylib".to_string(),
            "/opt/homebrew/lib/libzstd.dylib".to_string(),
            "/usr/local/lib/libzstd.dylib".to_string(),
        ]);
        #[cfg(not(target_os = "macos"))]
        candidates.extend([
            "libzstd.so.1".to_string(),
            "libzstd.so".to_string(),
            "/run/current-system/sw/lib/libzstd.so.1".to_string(),
        ]);

        for path in &candidates {
            let Ok(cpath) = CString::new(path.as_str()) else {
                continue;
            };
            // SAFETY: cpath is a NUL-terminated library path passed to POSIX dlopen.
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
            if handle.is_null() {
                continue;
            }
            // SAFETY: handle is non-null from dlopen; all dlsym results are checked non-null before transmute to matching C ABI signatures.
            unsafe {
                let s_create = dlsym(handle, c"ZSTD_createDCtx".as_ptr());
                let s_free = dlsym(handle, c"ZSTD_freeDCtx".as_ptr());
                let s_dec = dlsym(handle, c"ZSTD_decompressStream".as_ptr());
                let s_err = dlsym(handle, c"ZSTD_isError".as_ptr());
                let s_name = dlsym(handle, c"ZSTD_getErrorName".as_ptr());
                if s_create.is_null()
                    || s_free.is_null()
                    || s_dec.is_null()
                    || s_err.is_null()
                    || s_name.is_null()
                {
                    dlclose(handle);
                    continue;
                }
                return Some(Self {
                    handle,
                    create_dctx: core::mem::transmute::<*mut c_void, FnCreateDCtx>(s_create),
                    free_dctx: core::mem::transmute::<*mut c_void, FnFreeDCtx>(s_free),
                    decompress_stream: core::mem::transmute::<*mut c_void, FnDecompressStream>(
                        s_dec,
                    ),
                    is_error: core::mem::transmute::<*mut c_void, FnIsError>(s_err),
                    get_error_name: core::mem::transmute::<*mut c_void, FnGetErrorName>(s_name),
                });
            }
        }
        None
    }

    fn decompress(&self, input: &[u8]) -> Result<Vec<u8>, String> {
        // SAFETY: create_dctx is a valid libzstd symbol resolved from an open handle.
        let dctx = unsafe { (self.create_dctx)() };
        if dctx.is_null() {
            return Err("ZSTD_createDCtx returned null".to_string());
        }
        let guard = DctxGuard { lib: self, dctx };
        let init_cap = input.len().saturating_mul(4).clamp(65536, 16 * 1024 * 1024);
        let mut out = Vec::with_capacity(init_cap);
        let mut chunk = vec![0u8; 1 << 20];
        let mut in_buf = ZstdInBuffer {
            src: input.as_ptr() as *const c_void,
            size: input.len(),
            pos: 0,
        };
        let mut last_ret = 0usize;
        while in_buf.pos < in_buf.size || last_ret > 0 {
            let mut out_buf = ZstdOutBuffer {
                dst: chunk.as_mut_ptr() as *mut c_void,
                size: chunk.len(),
                pos: 0,
            };
            // SAFETY: guard.dctx is valid, out_buf points to chunk, and in_buf points to input for the call duration.
            let ret = unsafe { (self.decompress_stream)(guard.dctx, &mut out_buf, &mut in_buf) };
            // SAFETY: is_error is a pure libzstd status check.
            if unsafe { (self.is_error)(ret) } != 0 {
                // SAFETY: ZSTD_getErrorName returns a static NUL-terminated C string.
                let msg = unsafe {
                    CStr::from_ptr((self.get_error_name)(ret))
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(format!("ZSTD_decompressStream failed: {msg}"));
            }
            if out.len().saturating_add(out_buf.pos) > MAX_DECOMPRESSED_BYTES {
                return Err(format!(
                    "ZSTD output exceeds {MAX_DECOMPRESSED_BYTES} byte limit"
                ));
            }
            out.extend_from_slice(&chunk[..out_buf.pos]);
            last_ret = ret;
            if out_buf.pos == 0 && in_buf.pos == in_buf.size && ret == 0 {
                break;
            }
            if out_buf.pos == 0 && in_buf.pos == in_buf.size && ret > 0 {
                return Err("truncated ZSTD frame in Section 0".to_string());
            }
        }
        Ok(out)
    }
}

pub fn decompress_via_cli(input: &[u8]) -> Result<Vec<u8>, String> {
    let bins = [
        "zstd",
        "/run/current-system/sw/bin/zstd",
        "/opt/homebrew/bin/zstd",
        "/usr/local/bin/zstd",
    ];
    let mut last_err = String::from("zstd binary not found in PATH");
    for bin in bins {
        let mut child = match Command::new(bin)
            .args(["-d", "-c", "--no-progress"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                last_err = format!("failed spawning {bin}: {e}");
                continue;
            }
        };

        let mut stdin = child.stdin.take();
        let mut stdout = child.stdout.take();
        let mut stderr = child.stderr.take();
        let mut out = Vec::new();
        let mut err_txt = String::new();

        let (write_res, read_err) = std::thread::scope(|s| {
            let writer = s.spawn(|| {
                if let Some(mut sin) = stdin.take() {
                    let r = sin.write_all(input);
                    drop(sin);
                    r
                } else {
                    Ok(())
                }
            });
            let err_reader = s.spawn(|| {
                if let Some(mut serr) = stderr.take() {
                    let _ = serr.read_to_string(&mut err_txt);
                }
            });
            let mut r_err: Option<String> = None;
            if let Some(mut sout) = stdout.take() {
                let mut limited = sout.by_ref().take((MAX_DECOMPRESSED_BYTES + 1) as u64);
                if let Err(e) = limited.read_to_end(&mut out) {
                    r_err = Some(format!("zstd stdout read failed: {e}"));
                } else if out.len() > MAX_DECOMPRESSED_BYTES {
                    r_err = Some(format!(
                        "zstd CLI output exceeds {MAX_DECOMPRESSED_BYTES} byte limit"
                    ));
                }
            }
            let w_res = match writer.join() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) => Err(e.to_string()),
                Err(_) => Err("zstd stdin writer panicked".to_string()),
            };
            let _ = err_reader.join();
            (w_res, r_err)
        });

        let status = child.wait().map_err(|e| format!("zstd wait failed: {e}"))?;
        if let Some(re) = read_err {
            return Err(re);
        }
        if status.success() && write_res.is_ok() {
            return Ok(out);
        }
        return Err(format!(
            "zstd exited with {status} (write={write_res:?}): {}",
            err_txt.trim()
        ));
    }
    Err(last_err)
}

pub fn decompress_zstd(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(lib) = LibZstd::load() {
        return lib.decompress(input);
    }
    decompress_via_cli(input)
}
