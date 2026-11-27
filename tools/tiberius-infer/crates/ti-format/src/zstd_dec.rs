//! ZSTD decompression for `.strata` Section 0 manifests without compile-time C library linking.
//!
//! Resolution order:
//! 1. Dynamic `dlopen` of `libzstd` (`libzstd.so.1` on Linux, `libzstd.dylib` / Homebrew on macOS)
//!    using `ZSTD_createDCtx` + `ZSTD_decompressStream` (handles both known and unknown content sizes).
//! 2. Subprocess fallback via `zstd -d -c` (useful on NixOS when `libzstd` is not on `LD_LIBRARY_PATH`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};

const RTLD_LAZY: c_int = 0x1;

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
            unsafe { dlclose(self.handle) };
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
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
            if handle.is_null() {
                continue;
            }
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
                    create_dctx: core::mem::transmute(s_create),
                    free_dctx: core::mem::transmute(s_free),
                    decompress_stream: core::mem::transmute(s_dec),
                    is_error: core::mem::transmute(s_err),
                    get_error_name: core::mem::transmute(s_name),
                });
            }
        }
        None
    }

    fn decompress(&self, input: &[u8]) -> Result<Vec<u8>, String> {
        let dctx = unsafe { (self.create_dctx)() };
        if dctx.is_null() {
            return Err("ZSTD_createDCtx returned null".to_string());
        }
        let mut out = Vec::with_capacity((input.len() * 4).max(65536));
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
            let ret = unsafe { (self.decompress_stream)(dctx, &mut out_buf, &mut in_buf) };
            if unsafe { (self.is_error)(ret) } != 0 {
                let msg = unsafe {
                    CStr::from_ptr((self.get_error_name)(ret))
                        .to_string_lossy()
                        .into_owned()
                };
                unsafe { (self.free_dctx)(dctx) };
                return Err(format!("ZSTD_decompressStream failed: {msg}"));
            }
            out.extend_from_slice(&chunk[..out_buf.pos]);
            last_ret = ret;
            if out_buf.pos == 0 && in_buf.pos == in_buf.size && ret == 0 {
                break;
            }
            if out_buf.pos == 0 && in_buf.pos == in_buf.size && ret > 0 {
                unsafe { (self.free_dctx)(dctx) };
                return Err("truncated ZSTD frame in Section 0".to_string());
            }
        }
        unsafe { (self.free_dctx)(dctx) };
        Ok(out)
    }
}

fn decompress_via_cli(input: &[u8]) -> Result<Vec<u8>, String> {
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

        // Drain stdout & stderr concurrently with feeding stdin so >64 KiB payloads never deadlock on pipes.
        let mut stdin = child.stdin.take();
        let mut stdout = child.stdout.take();
        let mut stderr = child.stderr.take();
        let mut out = Vec::new();
        let mut err_txt = String::new();
        let mut write_res: io::Result<()> = Ok(());

        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                if let Some(mut sin) = stdin.take() {
                    let r = sin.write_all(input);
                    drop(sin); // close write end -> EOF for zstd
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
            if let Some(mut sout) = stdout.take() {
                let _ = sout.read_to_end(&mut out);
            }
            write_res = writer.join().expect("zstd stdin writer panicked");
            let _ = err_reader.join();
        });

        let status = child.wait().map_err(|e| format!("zstd wait failed: {e}"))?;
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

/// Decompress a ZSTD-compressed `.strata` Section 0 payload.
pub fn decompress_zstd(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(lib) = LibZstd::load() {
        return lib.decompress(input);
    }
    decompress_via_cli(input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_decompress_handles_large_payload_without_pipe_deadlock() {
        // Compress a ~512 KiB pseudo-random JSON-like buffer via zstd CLI if present and verify
        // decompress_via_cli does not deadlock on the 64 KiB OS pipe buffer.
        let mut child = match Command::new("zstd")
            .args(["-1", "-c"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => {
                if let Ok(c) = Command::new("/opt/homebrew/bin/zstd")
                    .args(["-1", "-c"])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                {
                    c
                } else {
                    return;
                }
            }
        };
        let mut raw = Vec::with_capacity(512 * 1024);
        let mut st = 0x1234_5678_9abc_def0u64;
        for _ in 0..(512 * 1024 / 8) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            raw.extend_from_slice(&st.to_le_bytes());
        }
        let mut sin = child.stdin.take();
        let mut sout = child.stdout.take();
        let mut compressed = Vec::new();
        std::thread::scope(|s| {
            let w = s.spawn(|| {
                if let Some(mut p) = sin.take() {
                    let _ = p.write_all(&raw);
                    drop(p);
                }
            });
            if let Some(mut p) = sout.take() {
                let _ = p.read_to_end(&mut compressed);
            }
            let _ = w.join();
        });
        assert!(child.wait().unwrap().success());
        assert!(compressed.len() > 128 * 1024, "expected >128 KiB compressed frame");
        let got = decompress_via_cli(&compressed).expect("cli decompress >128 KiB");
        assert_eq!(got, raw);
    }
}
