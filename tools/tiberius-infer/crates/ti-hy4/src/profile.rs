use std::path::Path;

use ti_cpu::HY4_E;

pub const HY4_MOE_LAYERS: usize = 41;
pub const TIEXPROF_MAGIC: [u8; 8] = *b"TIEXPROF";
pub const TIEXPROF_VERSION: u32 = 1;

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
    let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let nl = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let ne = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    if ver != TIEXPROF_VERSION || nl != HY4_MOE_LAYERS || ne != HY4_E {
        return Err(format!(
            "unsupported TIEXPROF header ver={ver} layers={nl} experts={ne}"
        ));
    }
    let mut counts = Vec::with_capacity(HY4_MOE_LAYERS * HY4_E);
    for chunk in bytes[20..].chunks_exact(8) {
        counts.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    Ok(counts)
}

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
