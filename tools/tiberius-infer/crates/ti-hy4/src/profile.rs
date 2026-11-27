//! Step-phase timing profiles (`StepProfile`) and `TIEXPROF` real-trace MoE routing profiles (`L3`).

use std::path::Path;

use ti_cpu::HY4_E;

pub const HY4_MOE_LAYERS: usize = 41;
pub const TIEXPROF_MAGIC: [u8; 8] = *b"TIEXPROF";
pub const TIEXPROF_VERSION: u32 = 1;

/// Per-step latency & residency counters emitted by `Hy4GpuRuntime::step_batch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepProfile {
    pub engram_us: u64,
    pub attn_router_us: u64,
    pub cpu_moe_us: u64,
    pub gpu_moe_us: u64,
    pub up_post_us: u64,
    pub head_us: u64,
    pub vram_hits: u64,
    pub cpu_misses: u64,
    pub vcache_slots: u64,
    pub vcache_promotes_total: u64,
}

impl StepProfile {
    pub fn add_assign(&mut self, other: &Self) {
        self.engram_us += other.engram_us;
        self.attn_router_us += other.attn_router_us;
        self.cpu_moe_us += other.cpu_moe_us;
        self.gpu_moe_us += other.gpu_moe_us;
        self.up_post_us += other.up_post_us;
        self.head_us += other.head_us;
        self.vram_hits += other.vram_hits;
        self.cpu_misses += other.cpu_misses;
        self.vcache_slots = other.vcache_slots;
        self.vcache_promotes_total = other.vcache_promotes_total;
    }

    pub fn vram_hit_ratio(&self) -> f64 {
        let tot = self.vram_hits + self.cpu_misses;
        if tot == 0 {
            0.0
        } else {
            self.vram_hits as f64 / tot as f64
        }
    }
}

/// Atomically save a `41 * 512` `u64` routing histogram (`magic = "TIEXPROF"`).
pub fn save_expert_profile(path: &Path, counts: &[u64]) -> Result<(), String> {
    if counts.len() != HY4_MOE_LAYERS * HY4_E {
        return Err(format!(
            "expert profile length {} != {}",
            counts.len(),
            HY4_MOE_LAYERS * HY4_E
        ));
    }
    let mut bytes = Vec::with_capacity(20 + counts.len() * 8);
    bytes.extend_from_slice(&TIEXPROF_MAGIC);
    bytes.extend_from_slice(&TIEXPROF_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(HY4_MOE_LAYERS as u32).to_le_bytes());
    bytes.extend_from_slice(&(HY4_E as u32).to_le_bytes());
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
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(())
}

/// Load and validate a `TIEXPROF` `41 * 512` `u64` routing profile.
pub fn load_expert_profile(path: &Path) -> Result<Vec<u64>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let expected_len = 20 + HY4_MOE_LAYERS * HY4_E * 8;
    if bytes.len() != expected_len {
        return Err(format!(
            "invalid TIEXPROF file {}: len {} != {}",
            path.display(),
            bytes.len(),
            expected_len
        ));
    }
    if bytes[0..8] != TIEXPROF_MAGIC {
        return Err(format!("invalid TIEXPROF magic in {}", path.display()));
    }
    let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let nl = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let ne = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    if ver != TIEXPROF_VERSION || nl != HY4_MOE_LAYERS || ne != HY4_E {
        return Err(format!(
            "unsupported TIEXPROF header ver={ver} layers={nl} experts={ne}"
        ));
    }
    let mut counts = Vec::with_capacity(HY4_MOE_LAYERS * HY4_E);
    for chunk in bytes[20..].chunks_exact(8) {
        counts.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(counts)
}

/// Globally rank `(ml, eid)` pairs by `(count desc, body_bytes asc, ml asc, eid asc)` for VRAM pinning.
pub fn rank_experts_by_profile(counts: &[u64], items: &[(usize, usize, usize)]) -> Vec<(usize, usize)> {
    let mut ranked: Vec<(u64, usize, usize, usize)> = items
        .iter()
        .map(|&(ml, eid, body_bytes)| {
            let idx = ml * HY4_E + eid;
            let c = counts.get(idx).copied().unwrap_or(0);
            (c, body_bytes, ml, eid)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    ranked.into_iter().map(|(_, _, ml, eid)| (ml, eid)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiexprof_save_load_and_ranking() {
        let mut counts = vec![0u64; HY4_MOE_LAYERS * HY4_E];
        counts[3 * HY4_E + 7] = 500;
        counts[10 * HY4_E + 2] = 500; // tie count -> smaller bytes wins
        counts[0 * HY4_E + 1] = 1200;

        let dir = std::env::temp_dir();
        let path = dir.join(format!("ti_exprof_test_{}.bin", std::process::id()));
        save_expert_profile(&path, &counts).unwrap();
        let loaded = load_expert_profile(&path).unwrap();
        assert_eq!(loaded, counts);

        // Corrupt magic rejected
        let mut bad = std::fs::read(&path).unwrap();
        bad[0] = b'X';
        let bad_path = dir.join(format!("ti_exprof_bad_{}.bin", std::process::id()));
        std::fs::write(&bad_path, &bad).unwrap();
        assert!(load_expert_profile(&bad_path).is_err());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&bad_path);

        let items = vec![
            (3, 7, 6_070_272),
            (10, 2, 4_005_888),
            (0, 1, 4_890_624),
            (5, 9, 3_121_152),
        ];
        let ranked = rank_experts_by_profile(&counts, &items);
        assert_eq!(ranked, vec![(0, 1), (10, 2), (3, 7), (5, 9)]);
    }
}
