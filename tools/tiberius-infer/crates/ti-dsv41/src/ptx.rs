use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

pub const DSV41_CUDA_SRC: &str = include_str!("../kernels/dsv41_sm75.cu");

static PTX_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn audit_ptx_sm75(ptx: &str) -> Result<(), String> {
    let target_ok = ptx.lines().any(|l| l.contains(".target sm_75"));
    if !target_ok {
        return Err("PTX missing `.target sm_75`".to_string());
    }
    for forbidden in [
        "cp.async",
        "m16n8k16",
        "mma.sync.aligned.m16n8k16",
        ".bf16",
        ".target sm_80",
        ".target sm_86",
        ".target sm_89",
        ".target sm_90",
    ] {
        if let Some((ln, line)) = ptx.lines().enumerate().find(|(_, l)| l.contains(forbidden)) {
            return Err(format!(
                "PTX contains forbidden non-sm_75 opcode/target `{forbidden}` at line {}: {}",
                ln + 1,
                line.trim()
            ));
        }
    }
    Ok(())
}

fn current_uid() -> u32 {
    #[cfg(unix)]
    {
        extern "C" {
            fn geteuid() -> u32;
        }
        // SAFETY: geteuid is a thread-safe POSIX syscall with no preconditions.
        unsafe { geteuid() }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

fn find_cuda_home() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "CUDA_PATH", "TI_CUDA_HOME"] {
        if let Ok(p) = std::env::var(var) {
            if !p.is_empty() && Path::new(&p).exists() {
                return Some(PathBuf::from(p));
            }
        }
    }
    None
}

fn find_nvcc() -> PathBuf {
    if let Ok(p) = std::env::var("CUDA_NVCC") {
        if !p.is_empty() && Path::new(&p).exists() {
            return PathBuf::from(p);
        }
    }
    if let Some(home) = find_cuda_home() {
        let p = home.join("bin/nvcc");
        if p.exists() {
            return p;
        }
    }
    PathBuf::from("nvcc")
}

fn ptx_cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir).join("ti-dsv41-ptx");
        }
    }
    let uid = current_uid();
    if let Ok(dir) = std::env::var("TMPDIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir).join(format!("ti-dsv41-ptx-{uid}"));
        }
    }
    std::env::temp_dir().join(format!("ti-dsv41-ptx-{uid}"))
}

fn read_and_audit_ptx_file(path: &Path) -> Result<Vec<u8>, String> {
    let s = std::fs::read_to_string(path)
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    audit_ptx_sm75(&s)?;
    let mut b = s.into_bytes();
    b.push(0);
    Ok(b)
}

pub fn load_or_compile_dsv41_ptx() -> Result<Vec<u8>, String> {
    if let Ok(path) = std::env::var("TI_DSV41_PTX_PATH") {
        if !path.is_empty() && Path::new(&path).is_file() {
            return read_and_audit_ptx_file(Path::new(&path));
        }
    }
    if let Some(dir) = std::env::var_os("TI_PTX_DIR") {
        if !dir.is_empty() {
            let cand = PathBuf::from(dir).join("dsv41_sm75.ptx");
            if cand.is_file() {
                return read_and_audit_ptx_file(&cand);
            }
        }
    }
    if let Some(cand) = std::env::current_exe().ok().and_then(|p| {
        p.parent()
            .map(|b| b.join("../share/tiberius-infer/ptx/dsv41_sm75.ptx"))
    }) {
        if cand.is_file() {
            return read_and_audit_ptx_file(&cand);
        }
    }

    let cache_dir = ptx_cache_dir();
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("failed creating {}: {e}", cache_dir.display()))?;
    let cu_path = cache_dir.join("dsv41_sm75.cu");
    let ptx_path = cache_dir.join("dsv41_sm75.ptx");

    if let (Ok(prev_src), Ok(prev_ptx)) = (
        std::fs::read_to_string(&cu_path),
        std::fs::read_to_string(&ptx_path),
    ) {
        if prev_src == DSV41_CUDA_SRC && audit_ptx_sm75(&prev_ptx).is_ok() {
            let mut bytes = prev_ptx.into_bytes();
            bytes.push(0);
            return Ok(bytes);
        }
    }

    let pid = std::process::id();
    let seq = PTX_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_cu = cache_dir.join(format!("dsv41_sm75.{pid}.{seq}.tmp.cu"));
    let tmp_ptx = cache_dir.join(format!("dsv41_sm75.{pid}.{seq}.tmp.ptx"));

    std::fs::write(&tmp_cu, DSV41_CUDA_SRC)
        .map_err(|e| format!("failed writing {}: {e}", tmp_cu.display()))?;
    let nvcc = find_nvcc();
    let mut cmd = Command::new(&nvcc);
    cmd.args([
        "-O3",
        "-arch=sm_75",
        "-std=c++17",
        "--use_fast_math",
        "--ptx",
    ]);
    if let Some(home) = find_cuda_home() {
        let inc = home.join("include");
        if inc.exists() {
            cmd.arg("-I").arg(inc);
        }
    }
    let out = cmd
        .arg(&tmp_cu)
        .arg("-o")
        .arg(&tmp_ptx)
        .output()
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp_cu);
            let _ = std::fs::remove_file(&tmp_ptx);
            format!("failed invoking nvcc ({}): {e}", nvcc.display())
        })?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_cu);
        let _ = std::fs::remove_file(&tmp_ptx);
        return Err(format!(
            "nvcc sm_75 PTX compile failed (status={}):\n{}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    let ptx = std::fs::read_to_string(&tmp_ptx).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_cu);
        let _ = std::fs::remove_file(&tmp_ptx);
        format!("failed reading {}: {e}", tmp_ptx.display())
    })?;
    if let Err(err) = audit_ptx_sm75(&ptx) {
        let _ = std::fs::remove_file(&tmp_cu);
        let _ = std::fs::remove_file(&tmp_ptx);
        return Err(err);
    }

    if std::fs::rename(&tmp_ptx, &ptx_path).is_err() {
        let _ = std::fs::remove_file(&tmp_ptx);
    }
    if std::fs::rename(&tmp_cu, &cu_path).is_err() {
        let _ = std::fs::remove_file(&tmp_cu);
    }

    let mut bytes = ptx.into_bytes();
    bytes.push(0);
    Ok(bytes)
}
