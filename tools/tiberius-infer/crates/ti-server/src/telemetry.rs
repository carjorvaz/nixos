use std::fmt::Write as _;
use std::sync::atomic::{fence, AtomicU64, Ordering};

use ti_dsv41::runtime::Dsv41PhaseTelemetry;
use ti_hy4::gpu_runtime::Hy4PhaseTelemetry;
use ti_hy4::Hy4GpuRuntime;
use ti_sched::MockModelRunner;

const MAX_SNAPSHOT_RETRIES: usize = 8;

#[inline]
pub fn sanitize_ratio(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineKind {
    #[default]
    Mock,
    Hy4,
    Dsv41,
}

impl EngineKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mock => "mock",
            Self::Hy4 => "hy4",
            Self::Dsv41 => "dsv41",
        }
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        match self {
            Self::Mock => 0,
            Self::Hy4 => 1,
            Self::Dsv41 => 2,
        }
    }

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Hy4,
            2 => Self::Dsv41,
            _ => Self::Mock,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseTelemetryData {
    pub engine: EngineKind,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub steps: u64,
    pub gpu_trunk_us: u64,
    pub cpu_moe_us: u64,
    pub pcie_dma_us: u64,
    pub kv_attn_us: u64,
    pub engram_us: u64,
    pub spec_draft_us: u64,
    pub spec_verify_us: u64,
    pub dfly2_us: u64,
    pub other_us: u64,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vram_bytes_moved: u64,
    pub ddr4_bytes_moved: u64,
    pub pcie_bytes_moved: u64,
    pub optane_dax_bytes_moved: u64,
    pub r4_hits: u64,
    pub r4_misses: u64,
    pub r4_cold_bypasses: u64,
    pub r4_evictions: u64,
    pub vcache_hit_ratio: f64,
    pub r4_hit_ratio: f64,
    pub gddr6_roofline_util: f64,
    pub ddr4_roofline_util: f64,
    pub pcie_roofline_util: f64,
    pub optane_dax_roofline_util: f64,
}

impl PhaseTelemetryData {
    #[inline]
    pub fn from_hy4(t: Hy4PhaseTelemetry) -> Self {
        Self {
            engine: EngineKind::Hy4,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: t.steps,
            gpu_trunk_us: t.gpu_trunk_us,
            cpu_moe_us: t.cpu_moe_us,
            pcie_dma_us: t.pcie_dma_us,
            kv_attn_us: t.kv_attn_us,
            engram_us: t.engram_us,
            spec_draft_us: 0,
            spec_verify_us: 0,
            dfly2_us: t.dfly2_us,
            other_us: t.other_us,
            vcache_hits: t.vcache_hits,
            vcache_misses: t.vcache_misses,
            vram_bytes_moved: t.vram_bytes_moved,
            ddr4_bytes_moved: t.ddr4_bytes_moved,
            pcie_bytes_moved: t.pcie_bytes_moved,
            optane_dax_bytes_moved: 0,
            r4_hits: 0,
            r4_misses: 0,
            r4_cold_bypasses: 0,
            r4_evictions: 0,
            vcache_hit_ratio: sanitize_ratio(t.vcache_hit_ratio()),
            r4_hit_ratio: 0.0,
            gddr6_roofline_util: sanitize_ratio(t.gddr6_roofline_util()),
            ddr4_roofline_util: sanitize_ratio(t.ddr4_roofline_util()),
            pcie_roofline_util: sanitize_ratio(t.pcie_roofline_util()),
            optane_dax_roofline_util: 0.0,
        }
    }

    #[inline]
    pub fn from_dsv41(t: Dsv41PhaseTelemetry) -> Self {
        Self {
            engine: EngineKind::Dsv41,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: t.steps,
            gpu_trunk_us: t.gpu_trunk_us,
            cpu_moe_us: t.cpu_moe_us,
            pcie_dma_us: t.pcie_dma_us,
            kv_attn_us: t.kv_attn_us,
            engram_us: t.engram_us,
            spec_draft_us: t.spec_draft_us,
            spec_verify_us: t.spec_verify_us,
            dfly2_us: 0,
            other_us: t.other_us,
            vcache_hits: t.vcache_hits,
            vcache_misses: t.vcache_misses,
            vram_bytes_moved: t.vram_bytes_moved,
            ddr4_bytes_moved: t.ddr4_bytes_moved,
            pcie_bytes_moved: t.pcie_bytes_moved,
            optane_dax_bytes_moved: t.optane_dax_bytes_moved,
            r4_hits: t.r4_hits,
            r4_misses: t.r4_misses,
            r4_cold_bypasses: t.r4_cold_bypasses,
            r4_evictions: t.r4_evictions,
            vcache_hit_ratio: sanitize_ratio(t.vcache_hit_ratio()),
            r4_hit_ratio: sanitize_ratio(t.r4_hit_ratio()),
            gddr6_roofline_util: sanitize_ratio(t.gddr6_roofline_util()),
            ddr4_roofline_util: sanitize_ratio(t.ddr4_roofline_util()),
            pcie_roofline_util: sanitize_ratio(t.pcie_roofline_util()),
            optane_dax_roofline_util: sanitize_ratio(t.optane_dax_roofline_util()),
        }
    }
}

pub trait PhaseMetricsSnapshot {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Mock
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData {
            engine: self.engine_kind(),
            ..PhaseTelemetryData::default()
        }
    }
}

impl PhaseMetricsSnapshot for MockModelRunner {}

impl PhaseMetricsSnapshot for Hy4GpuRuntime {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Hy4
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData::from_hy4(self.phase_telemetry())
    }
}

pub struct AtomicPhaseTelemetry {
    seq: AtomicU64,
    engine: AtomicU64,
    prefill_tokens: AtomicU64,
    decode_tokens: AtomicU64,
    steps: AtomicU64,
    gpu_trunk_us: AtomicU64,
    cpu_moe_us: AtomicU64,
    pcie_dma_us: AtomicU64,
    kv_attn_us: AtomicU64,
    engram_us: AtomicU64,
    spec_draft_us: AtomicU64,
    spec_verify_us: AtomicU64,
    dfly2_us: AtomicU64,
    other_us: AtomicU64,
    vcache_hits: AtomicU64,
    vcache_misses: AtomicU64,
    vram_bytes_moved: AtomicU64,
    ddr4_bytes_moved: AtomicU64,
    pcie_bytes_moved: AtomicU64,
    optane_dax_bytes_moved: AtomicU64,
    r4_hits: AtomicU64,
    r4_misses: AtomicU64,
    r4_cold_bypasses: AtomicU64,
    r4_evictions: AtomicU64,
    vcache_hit_ratio_bits: AtomicU64,
    r4_hit_ratio_bits: AtomicU64,
    gddr6_roofline_util_bits: AtomicU64,
    ddr4_roofline_util_bits: AtomicU64,
    pcie_roofline_util_bits: AtomicU64,
    optane_dax_roofline_util_bits: AtomicU64,
}

impl AtomicPhaseTelemetry {
    pub fn new(engine: EngineKind) -> Self {
        let zero_bits = 0.0f64.to_bits();
        Self {
            seq: AtomicU64::new(0),
            engine: AtomicU64::new(engine.as_u64()),
            prefill_tokens: AtomicU64::new(0),
            decode_tokens: AtomicU64::new(0),
            steps: AtomicU64::new(0),
            gpu_trunk_us: AtomicU64::new(0),
            cpu_moe_us: AtomicU64::new(0),
            pcie_dma_us: AtomicU64::new(0),
            kv_attn_us: AtomicU64::new(0),
            engram_us: AtomicU64::new(0),
            spec_draft_us: AtomicU64::new(0),
            spec_verify_us: AtomicU64::new(0),
            dfly2_us: AtomicU64::new(0),
            other_us: AtomicU64::new(0),
            vcache_hits: AtomicU64::new(0),
            vcache_misses: AtomicU64::new(0),
            vram_bytes_moved: AtomicU64::new(0),
            ddr4_bytes_moved: AtomicU64::new(0),
            pcie_bytes_moved: AtomicU64::new(0),
            optane_dax_bytes_moved: AtomicU64::new(0),
            r4_hits: AtomicU64::new(0),
            r4_misses: AtomicU64::new(0),
            r4_cold_bypasses: AtomicU64::new(0),
            r4_evictions: AtomicU64::new(0),
            vcache_hit_ratio_bits: AtomicU64::new(zero_bits),
            r4_hit_ratio_bits: AtomicU64::new(zero_bits),
            gddr6_roofline_util_bits: AtomicU64::new(zero_bits),
            ddr4_roofline_util_bits: AtomicU64::new(zero_bits),
            pcie_roofline_util_bits: AtomicU64::new(zero_bits),
            optane_dax_roofline_util_bits: AtomicU64::new(zero_bits),
        }
    }

    pub fn publish(&self, snap: &PhaseTelemetryData) {
        self.seq.fetch_add(1, Ordering::Release);
        fence(Ordering::Release);
        self.engine.store(snap.engine.as_u64(), Ordering::Relaxed);
        self.prefill_tokens
            .store(snap.prefill_tokens, Ordering::Relaxed);
        self.decode_tokens
            .store(snap.decode_tokens, Ordering::Relaxed);
        self.steps.store(snap.steps, Ordering::Relaxed);
        self.gpu_trunk_us.store(snap.gpu_trunk_us, Ordering::Relaxed);
        self.cpu_moe_us.store(snap.cpu_moe_us, Ordering::Relaxed);
        self.pcie_dma_us.store(snap.pcie_dma_us, Ordering::Relaxed);
        self.kv_attn_us.store(snap.kv_attn_us, Ordering::Relaxed);
        self.engram_us.store(snap.engram_us, Ordering::Relaxed);
        self.spec_draft_us
            .store(snap.spec_draft_us, Ordering::Relaxed);
        self.spec_verify_us
            .store(snap.spec_verify_us, Ordering::Relaxed);
        self.dfly2_us.store(snap.dfly2_us, Ordering::Relaxed);
        self.other_us.store(snap.other_us, Ordering::Relaxed);
        self.vcache_hits.store(snap.vcache_hits, Ordering::Relaxed);
        self.vcache_misses
            .store(snap.vcache_misses, Ordering::Relaxed);
        self.vram_bytes_moved
            .store(snap.vram_bytes_moved, Ordering::Relaxed);
        self.ddr4_bytes_moved
            .store(snap.ddr4_bytes_moved, Ordering::Relaxed);
        self.pcie_bytes_moved
            .store(snap.pcie_bytes_moved, Ordering::Relaxed);
        self.optane_dax_bytes_moved
            .store(snap.optane_dax_bytes_moved, Ordering::Relaxed);
        self.r4_hits.store(snap.r4_hits, Ordering::Relaxed);
        self.r4_misses.store(snap.r4_misses, Ordering::Relaxed);
        self.r4_cold_bypasses
            .store(snap.r4_cold_bypasses, Ordering::Relaxed);
        self.r4_evictions
            .store(snap.r4_evictions, Ordering::Relaxed);
        self.vcache_hit_ratio_bits.store(
            sanitize_ratio(snap.vcache_hit_ratio).to_bits(),
            Ordering::Relaxed,
        );
        self.r4_hit_ratio_bits.store(
            sanitize_ratio(snap.r4_hit_ratio).to_bits(),
            Ordering::Relaxed,
        );
        self.gddr6_roofline_util_bits.store(
            sanitize_ratio(snap.gddr6_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        self.ddr4_roofline_util_bits.store(
            sanitize_ratio(snap.ddr4_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        self.pcie_roofline_util_bits.store(
            sanitize_ratio(snap.pcie_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        self.optane_dax_roofline_util_bits.store(
            sanitize_ratio(snap.optane_dax_roofline_util).to_bits(),
            Ordering::Relaxed,
        );
        self.seq.fetch_add(1, Ordering::Release);
    }

    fn load_raw(&self) -> PhaseTelemetryData {
        PhaseTelemetryData {
            engine: EngineKind::from_u64(self.engine.load(Ordering::Relaxed)),
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            decode_tokens: self.decode_tokens.load(Ordering::Relaxed),
            steps: self.steps.load(Ordering::Relaxed),
            gpu_trunk_us: self.gpu_trunk_us.load(Ordering::Relaxed),
            cpu_moe_us: self.cpu_moe_us.load(Ordering::Relaxed),
            pcie_dma_us: self.pcie_dma_us.load(Ordering::Relaxed),
            kv_attn_us: self.kv_attn_us.load(Ordering::Relaxed),
            engram_us: self.engram_us.load(Ordering::Relaxed),
            spec_draft_us: self.spec_draft_us.load(Ordering::Relaxed),
            spec_verify_us: self.spec_verify_us.load(Ordering::Relaxed),
            dfly2_us: self.dfly2_us.load(Ordering::Relaxed),
            other_us: self.other_us.load(Ordering::Relaxed),
            vcache_hits: self.vcache_hits.load(Ordering::Relaxed),
            vcache_misses: self.vcache_misses.load(Ordering::Relaxed),
            vram_bytes_moved: self.vram_bytes_moved.load(Ordering::Relaxed),
            ddr4_bytes_moved: self.ddr4_bytes_moved.load(Ordering::Relaxed),
            pcie_bytes_moved: self.pcie_bytes_moved.load(Ordering::Relaxed),
            optane_dax_bytes_moved: self.optane_dax_bytes_moved.load(Ordering::Relaxed),
            r4_hits: self.r4_hits.load(Ordering::Relaxed),
            r4_misses: self.r4_misses.load(Ordering::Relaxed),
            r4_cold_bypasses: self.r4_cold_bypasses.load(Ordering::Relaxed),
            r4_evictions: self.r4_evictions.load(Ordering::Relaxed),
            vcache_hit_ratio: sanitize_ratio(f64::from_bits(
                self.vcache_hit_ratio_bits.load(Ordering::Relaxed),
            )),
            r4_hit_ratio: sanitize_ratio(f64::from_bits(
                self.r4_hit_ratio_bits.load(Ordering::Relaxed),
            )),
            gddr6_roofline_util: sanitize_ratio(f64::from_bits(
                self.gddr6_roofline_util_bits.load(Ordering::Relaxed),
            )),
            ddr4_roofline_util: sanitize_ratio(f64::from_bits(
                self.ddr4_roofline_util_bits.load(Ordering::Relaxed),
            )),
            pcie_roofline_util: sanitize_ratio(f64::from_bits(
                self.pcie_roofline_util_bits.load(Ordering::Relaxed),
            )),
            optane_dax_roofline_util: sanitize_ratio(f64::from_bits(
                self.optane_dax_roofline_util_bits.load(Ordering::Relaxed),
            )),
        }
    }

    pub fn load(&self) -> PhaseTelemetryData {
        for _ in 0..MAX_SNAPSHOT_RETRIES {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let snap = self.load_raw();
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return snap;
            }
        }
        self.load_raw()
    }
}

pub fn append_prometheus_roofline(
    out: &mut String,
    snap: &PhaseTelemetryData,
    actor_queue_depth: usize,
    actor_queue_capacity: usize,
    actor_rejected_total: u64,
) {
    let eng = snap.engine.as_str();
    let _ = writeln!(out, "# TYPE tiberius_infer_phase_us_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"gpu_trunk\"}} {}",
        snap.gpu_trunk_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"cpu_moe\"}} {}",
        snap.cpu_moe_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"pcie_dma\"}} {}",
        snap.pcie_dma_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"kv_attn\"}} {}",
        snap.kv_attn_us
    );
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"engram\"}} {}",
        snap.engram_us
    );
    match snap.engine {
        EngineKind::Hy4 => {
            let _ = writeln!(
                out,
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"dfly2\"}} {}",
                snap.dfly2_us
            );
        }
        EngineKind::Dsv41 => {
            let _ = writeln!(
                out,
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_draft\"}} {}",
                snap.spec_draft_us
            );
            let _ = writeln!(
                out,
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_verify\"}} {}",
                snap.spec_verify_us
            );
        }
        EngineKind::Mock => {}
    }
    let _ = writeln!(
        out,
        "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"other\"}} {}",
        snap.other_us
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_vcache_hit_ratio gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_vcache_hit_ratio{{engine=\"{eng}\"}} {:.6}",
        sanitize_ratio(snap.vcache_hit_ratio)
    );
    if snap.engine == EngineKind::Dsv41 {
        let _ = writeln!(out, "# TYPE tiberius_infer_r4_hit_ratio gauge");
        let _ = writeln!(
            out,
            "tiberius_infer_r4_hit_ratio{{engine=\"{eng}\"}} {:.6}",
            sanitize_ratio(snap.r4_hit_ratio)
        );
        let _ = writeln!(out, "# TYPE tiberius_infer_r4_events_total counter");
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"hit\"}} {}",
            snap.r4_hits
        );
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"miss\"}} {}",
            snap.r4_misses
        );
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"cold_bypass\"}} {}",
            snap.r4_cold_bypasses
        );
        let _ = writeln!(
            out,
            "tiberius_infer_r4_events_total{{engine=\"{eng}\",kind=\"eviction\"}} {}",
            snap.r4_evictions
        );
    }
    let _ = writeln!(out, "# TYPE tiberius_infer_roofline_util_ratio gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"gddr6\"}} {:.6}",
        sanitize_ratio(snap.gddr6_roofline_util)
    );
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"ddr4\"}} {:.6}",
        sanitize_ratio(snap.ddr4_roofline_util)
    );
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"pcie\"}} {:.6}",
        sanitize_ratio(snap.pcie_roofline_util)
    );
    let _ = writeln!(
        out,
        "tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"optane_dax\"}} {:.6}",
        sanitize_ratio(snap.optane_dax_roofline_util)
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_bytes_moved_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"gddr6\"}} {}",
        snap.vram_bytes_moved
    );
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"ddr4\"}} {}",
        snap.ddr4_bytes_moved
    );
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"pcie\"}} {}",
        snap.pcie_bytes_moved
    );
    let _ = writeln!(
        out,
        "tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"optane_dax\"}} {}",
        snap.optane_dax_bytes_moved
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_actor_queue_depth gauge");
    let _ = writeln!(out, "tiberius_infer_actor_queue_depth {actor_queue_depth}");
    let _ = writeln!(out, "# TYPE tiberius_infer_actor_queue_capacity gauge");
    let _ = writeln!(
        out,
        "tiberius_infer_actor_queue_capacity {actor_queue_capacity}"
    );
    let _ = writeln!(out, "# TYPE tiberius_infer_actor_rejected_total counter");
    let _ = writeln!(
        out,
        "tiberius_infer_actor_rejected_total {actor_rejected_total}"
    );
}
