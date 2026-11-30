pub const GDDR6_ROOFLINE_BPS: f64 = 706.9e9;
pub const DDR4_ROOFLINE_BPS: f64 = 70.7e9;
pub const PCIE_ROOFLINE_BPS: f64 = 12.26e9;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hy4PhaseTelemetry {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub steps: u64,
    pub gpu_trunk_us: u64,
    pub cpu_moe_us: u64,
    pub pcie_dma_us: u64,
    pub kv_attn_us: u64,
    pub engram_us: u64,
    pub dfly2_us: u64,
    pub other_us: u64,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vram_bytes_moved: u64,
    pub ddr4_bytes_moved: u64,
    pub pcie_bytes_moved: u64,
}

impl Hy4PhaseTelemetry {
    #[inline]
    pub fn total_us(&self) -> u64 {
        self.gpu_trunk_us
            .saturating_add(self.cpu_moe_us)
            .saturating_add(self.pcie_dma_us)
            .saturating_add(self.kv_attn_us)
            .saturating_add(self.engram_us)
            .saturating_add(self.dfly2_us)
            .saturating_add(self.other_us)
    }

    #[inline]
    pub fn add_assign(&mut self, other: &Self) {
        self.prefill_tokens = self.prefill_tokens.saturating_add(other.prefill_tokens);
        self.decode_tokens = self.decode_tokens.saturating_add(other.decode_tokens);
        self.steps = self.steps.saturating_add(other.steps);
        self.gpu_trunk_us = self.gpu_trunk_us.saturating_add(other.gpu_trunk_us);
        self.cpu_moe_us = self.cpu_moe_us.saturating_add(other.cpu_moe_us);
        self.pcie_dma_us = self.pcie_dma_us.saturating_add(other.pcie_dma_us);
        self.kv_attn_us = self.kv_attn_us.saturating_add(other.kv_attn_us);
        self.engram_us = self.engram_us.saturating_add(other.engram_us);
        self.dfly2_us = self.dfly2_us.saturating_add(other.dfly2_us);
        self.other_us = self.other_us.saturating_add(other.other_us);
        self.vcache_hits = self.vcache_hits.saturating_add(other.vcache_hits);
        self.vcache_misses = self.vcache_misses.saturating_add(other.vcache_misses);
        self.vram_bytes_moved = self.vram_bytes_moved.saturating_add(other.vram_bytes_moved);
        self.ddr4_bytes_moved = self.ddr4_bytes_moved.saturating_add(other.ddr4_bytes_moved);
        self.pcie_bytes_moved = self.pcie_bytes_moved.saturating_add(other.pcie_bytes_moved);
    }

    #[inline]
    pub fn vcache_hit_ratio(&self) -> f64 {
        let tot = self.vcache_hits.saturating_add(self.vcache_misses);
        if tot == 0 {
            0.0
        } else {
            self.vcache_hits as f64 / tot as f64
        }
    }

    #[inline]
    pub fn gddr6_roofline_util(&self) -> f64 {
        let gpu_us = self
            .gpu_trunk_us
            .saturating_add(self.kv_attn_us)
            .saturating_add(self.dfly2_us);
        if gpu_us == 0 || self.vram_bytes_moved == 0 {
            return 0.0;
        }
        let achieved_bps = (self.vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6);
        achieved_bps / GDDR6_ROOFLINE_BPS
    }

    #[inline]
    pub fn ddr4_roofline_util(&self) -> f64 {
        if self.cpu_moe_us == 0 || self.ddr4_bytes_moved == 0 {
            return 0.0;
        }
        let achieved_bps = (self.ddr4_bytes_moved as f64) / ((self.cpu_moe_us as f64) * 1e-6);
        achieved_bps / DDR4_ROOFLINE_BPS
    }

    #[inline]
    pub fn pcie_roofline_util(&self) -> f64 {
        if self.pcie_dma_us == 0 || self.pcie_bytes_moved == 0 {
            return 0.0;
        }
        let achieved_bps = (self.pcie_bytes_moved as f64) / ((self.pcie_dma_us as f64) * 1e-6);
        achieved_bps / PCIE_ROOFLINE_BPS
    }
}

#[inline]
pub(super) fn classify_step_tokens(
    m: usize,
    is_contig_prefill: bool,
    logit_rows_len: usize,
) -> (u64, u64) {
    if is_contig_prefill || logit_rows_len == 0 || (m > 1 && logit_rows_len == 1) {
        (m as u64, 0)
    } else if logit_rows_len >= m {
        (0, m as u64)
    } else {
        ((m - logit_rows_len) as u64, logit_rows_len as u64)
    }
}
