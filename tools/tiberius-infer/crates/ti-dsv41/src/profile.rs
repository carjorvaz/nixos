//! `TIEXPROF` v1 MoE routing profile persistence and per-layer VRAM ranking for `ti-dsv41`.
//!
//! Uses the exact same binary layout as `ti-hy4/src/profile.rs`:
//! - `8 B` magic `"TIEXPROF"`
//! - `u32` little-endian version (`1`)
//! - `u32` little-endian `n_layers` (`40` for `DeepSeek-V4.1-Flash`)
//! - `u32` little-endian `n_experts` (`256` for `DeepSeek-V4.1-Flash`)
//! - `n_layers * n_experts` `u64` little-endian activation counts (`[il * n_experts + eid]`).

use std::path::Path;

pub const TIEXPROF_MAGIC: [u8; 8] = *b"TIEXPROF";
pub const TIEXPROF_VERSION: u32 = 1;

/// Atomically save a `n_layers * n_experts` `u64` routing histogram (`magic = "TIEXPROF"`).
pub fn save_expert_profile(
    path: &Path,
    n_layers: usize,
    n_experts: usize,
    counts: &[u64],
) -> Result<(), String> {
    let expected = n_layers
        .checked_mul(n_experts)
        .ok_or_else(|| "profile dimensions overflow".to_string())?;
    if counts.len() != expected {
        return Err(format!(
            "expert profile length {} != {} ({n_layers} x {n_experts})",
            counts.len(),
            expected
        ));
    }
    let mut bytes = Vec::with_capacity(20 + expected * 8);
    bytes.extend_from_slice(&TIEXPROF_MAGIC);
    bytes.extend_from_slice(&TIEXPROF_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(n_layers as u32).to_le_bytes());
    bytes.extend_from_slice(&(n_experts as u32).to_le_bytes());
    for &c in counts {
        bytes.extend_from_slice(&c.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(())
}

/// Load and validate a `TIEXPROF` v1 routing histogram matching `(n_layers, n_experts)`.
pub fn load_expert_profile(
    path: &Path,
    expected_layers: usize,
    expected_experts: usize,
) -> Result<Vec<u64>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let expected_count = expected_layers
        .checked_mul(expected_experts)
        .ok_or_else(|| "profile dimensions overflow".to_string())?;
    let expected_len = 20 + expected_count * 8;
    if bytes.len() != expected_len {
        return Err(format!(
            "invalid TIEXPROF file {}: len {} != {} (expected {}x{})",
            path.display(),
            bytes.len(),
            expected_len,
            expected_layers,
            expected_experts
        ));
    }
    if bytes[0..8] != TIEXPROF_MAGIC {
        return Err(format!("invalid TIEXPROF magic in {}", path.display()));
    }
    let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let nl = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let ne = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    if ver != TIEXPROF_VERSION || nl != expected_layers || ne != expected_experts {
        return Err(format!(
            "unsupported TIEXPROF header ver={ver} layers={nl} experts={ne} (expected ver={TIEXPROF_VERSION} layers={expected_layers} experts={expected_experts})"
        ));
    }
    let mut counts = Vec::with_capacity(expected_count);
    for chunk in bytes[20..].chunks_exact(8) {
        counts.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(counts)
}

/// Rank all experts `0..n_experts` in `layer` by `(count desc, eid asc)`.
pub fn rank_layer_experts(counts: &[u64], layer: usize, n_experts: usize) -> Vec<usize> {
    let base = layer * n_experts;
    let mut ranked: Vec<(u64, usize)> = (0..n_experts)
        .map(|eid| (counts.get(base + eid).copied().unwrap_or(0), eid))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().map(|(_, eid)| eid).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsv41_tiexprof_save_load_and_rank() {
        let nl = 40usize;
        let ne = 256usize;
        let mut counts = vec![0u64; nl * ne];
        counts[0 * ne + 19] = 500;
        counts[0 * ne + 7] = 500; // tie -> lower eid (7) first
        counts[0 * ne + 200] = 1200;
        counts[39 * ne + 255] = 42;

        let path = std::env::temp_dir().join(format!("ti_dsv41_prof_{}.bin", std::process::id()));
        save_expert_profile(&path, nl, ne, &counts).unwrap();
        let loaded = load_expert_profile(&path, nl, ne).unwrap();
        assert_eq!(loaded, counts);
        assert!(load_expert_profile(&path, 41, 512).is_err());
        let _ = std::fs::remove_file(&path);

        let ranked0 = rank_layer_experts(&loaded, 0, ne);
        assert_eq!(&ranked0[..4], &[200, 7, 19, 0]);
        let ranked39 = rank_layer_experts(&loaded, 39, ne);
        assert_eq!(ranked39[0], 255);
    }
}
