use std::path::Path;

pub const TIEXPROF_MAGIC: [u8; 8] = *b"TIEXPROF";
pub const TIEXPROF_VERSION: u32 = 1;

pub fn save_expert_profile(
    path: &Path,
    n_layers: usize,
    n_experts: usize,
    counts: &[u64],
) -> Result<(), String> {
    if n_layers > u32::MAX as usize || n_experts > u32::MAX as usize {
        return Err(format!(
            "profile dimensions ({n_layers} x {n_experts}) exceed u32::MAX"
        ));
    }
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
    let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let nl = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let ne = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    if ver != TIEXPROF_VERSION || nl != expected_layers || ne != expected_experts {
        return Err(format!(
            "unsupported TIEXPROF header ver={ver} layers={nl} experts={ne} (expected ver={TIEXPROF_VERSION} layers={expected_layers} experts={expected_experts})"
        ));
    }
    let mut counts = Vec::with_capacity(expected_count);
    for chunk in bytes[20..].chunks_exact(8) {
        counts.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    Ok(counts)
}

pub fn rank_layer_experts(counts: &[u64], layer: usize, n_experts: usize) -> Vec<usize> {
    let Some(base) = layer.checked_mul(n_experts) else {
        return Vec::new();
    };
    let mut ranked: Vec<(u64, usize)> = (0..n_experts)
        .map(|eid| (counts.get(base + eid).copied().unwrap_or(0), eid))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().map(|(_, eid)| eid).collect()
}
