//! Compile/load and audit `dsv41_sm75.cu` PTX strictly for TU102 (`sm_75`).

use std::path::{Path, PathBuf};
use std::process::Command;

pub const DSV41_CUDA_SRC: &str = include_str!("../kernels/dsv41_sm75.cu");

/// Reject `sm_80+` / native `bf16` / `cp.async` instructions so TU102 `sm_75` loads cleanly.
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

fn find_cuda_home() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "TI_CUDA_HOME"] {
        if let Ok(p) = std::env::var(var) {
            if !p.is_empty() && Path::new(&p).exists() {
                return Some(PathBuf::from(p));
            }
        }
    }
    for cand in [
        "/nix/store/bhb7nldz8p0c1mjcl01n9hhir7yhrawl-tiberius-infer-cuda-home",
        "/nix/store/5glpvgc33bgc54d3s7c13rmy79a0zfsd-cuda-12.9-merged",
    ] {
        if Path::new(cand).exists() {
            return Some(PathBuf::from(cand));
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
    let nix_candidate =
        "/nix/store/2d2w68zd5n5ppzzmlhas73iils031cpc-cuda12.9-cuda_nvcc-12.9.86/bin/nvcc";
    if Path::new(nix_candidate).exists() {
        return PathBuf::from(nix_candidate);
    }
    PathBuf::from("nvcc")
}

/// Load precompiled PTX (`TI_DSV41_PTX_PATH` or `$TI_PTX_DIR/dsv41_sm75.ptx`) or compile `dsv41_sm75.cu` via `nvcc` for `sm_75`.
pub fn load_or_compile_dsv41_ptx() -> Result<Vec<u8>, String> {
    if let Ok(path) = std::env::var("TI_DSV41_PTX_PATH") {
        if !path.is_empty() && Path::new(&path).exists() {
            let s = std::fs::read_to_string(&path)
                .map_err(|e| format!("failed reading TI_DSV41_PTX_PATH {path}: {e}"))?;
            audit_ptx_sm75(&s)?;
            let mut b = s.into_bytes();
            b.push(0);
            return Ok(b);
        }
    }
    if let Ok(dir) = std::env::var("TI_PTX_DIR") {
        if !dir.is_empty() {
            let cand = Path::new(&dir).join("dsv41_sm75.ptx");
            if cand.exists() {
                let s = std::fs::read_to_string(&cand)
                    .map_err(|e| format!("failed reading {}: {e}", cand.display()))?;
                audit_ptx_sm75(&s)?;
                let mut b = s.into_bytes();
                b.push(0);
                return Ok(b);
            }
        }
    }

    let tmp_dir = std::env::temp_dir().join("ti-dsv41-ptx");
    std::fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("failed creating {}: {e}", tmp_dir.display()))?;
    let cu_path = tmp_dir.join("dsv41_sm75.cu");
    let ptx_path = tmp_dir.join("dsv41_sm75.ptx");

    let need_compile = match (
        std::fs::read_to_string(&cu_path),
        std::fs::read_to_string(&ptx_path),
    ) {
        (Ok(prev_src), Ok(prev_ptx)) if prev_src == DSV41_CUDA_SRC && audit_ptx_sm75(&prev_ptx).is_ok() => {
            false
        }
        _ => true,
    };

    if need_compile {
        std::fs::write(&cu_path, DSV41_CUDA_SRC)
            .map_err(|e| format!("failed writing {}: {e}", cu_path.display()))?;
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
            .arg(&cu_path)
            .arg("-o")
            .arg(&ptx_path)
            .output()
            .map_err(|e| format!("failed invoking nvcc ({}): {e}", nvcc.display()))?;
        if !out.status.success() {
            return Err(format!(
                "nvcc sm_75 PTX compile failed (status={}):\n{}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }

    let ptx = std::fs::read_to_string(&ptx_path)
        .map_err(|e| format!("failed reading {}: {e}", ptx_path.display()))?;
    audit_ptx_sm75(&ptx)?;
    let mut bytes = ptx.into_bytes();
    bytes.push(0);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_auditor_accepts_sm75_and_rejects_sm80() {
        let ok = ".version 8.0\n.target sm_75\n.address_size 64\nld.global.f32 %f1, [%rd1];\n";
        assert!(audit_ptx_sm75(ok).is_ok());
        assert!(audit_ptx_sm75(".target sm_80\n").is_err());
        assert!(audit_ptx_sm75(".target sm_75\ncp.async.ca.shared.global [%r1], [%rd1], 16;\n").is_err());
        assert!(audit_ptx_sm75(".target sm_75\nmov.bf16 %rs1, %rs2;\n").is_err());
    }
}
