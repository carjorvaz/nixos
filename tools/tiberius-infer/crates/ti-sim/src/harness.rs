use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub const DEFAULT_SEEDS: usize = 64;
pub const DEFAULT_TICKS: u64 = 256;
pub const BASE_SEED_OFFSET: u64 = 0x51A0_0000_0000_0000;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
pub static ENV_MUTEX: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimRng {
    state: u64,
}

impl SimRng {
    pub fn new(seed: u64) -> Self {
        let mixed = splitmix64(seed ^ 0x9E37_79B9_7F4A_7C15);
        Self {
            state: if mixed == 0 { 0xA076_1D64_78BD_642F } else { mixed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "SimRng::next_usize bound must be > 0");
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline]
    pub fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        assert!(lo <= hi_inclusive, "SimRng::range_usize invalid range");
        lo + self.next_usize(hi_inclusive - lo + 1)
    }

    #[inline]
    pub fn range_i32(&mut self, lo: i32, hi_inclusive: i32) -> i32 {
        assert!(lo <= hi_inclusive, "SimRng::range_i32 invalid range");
        let span = (hi_inclusive as i64 - lo as i64 + 1) as u64;
        (lo as i64 + (self.next_u64() % span) as i64) as i32
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        self.next_f64() as f32
    }

    #[inline]
    pub fn signed_f32(&mut self, scale: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * scale
    }

    #[inline]
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        assert!(den > 0, "SimRng::chance denominator must be > 0");
        (self.next_u64() % den) < num
    }

    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
            *b = self.next_u8();
        }
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    pub fn fork(&mut self, salt: u64) -> Self {
        let child_seed = self.next_u64() ^ splitmix64(salt);
        Self::new(child_seed)
    }
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Debug)]
pub struct ZipfSampler {
    cdf: Vec<f64>,
}

impl ZipfSampler {
    pub fn new(n: usize, alpha: f64) -> Self {
        assert!(n > 0, "ZipfSampler n must be > 0");
        let mut weights = Vec::with_capacity(n);
        let mut sum = 0.0f64;
        for i in 0..n {
            let w = 1.0 / ((i + 1) as f64).powf(alpha);
            sum += w;
            weights.push(sum);
        }
        let inv = 1.0 / sum;
        for v in &mut weights {
            *v *= inv;
        }
        if let Some(last) = weights.last_mut() {
            *last = 1.0;
        }
        Self { cdf: weights }
    }

    pub fn sample(&self, rng: &mut SimRng) -> usize {
        let u = rng.next_f64();
        let mut lo = 0usize;
        let mut hi = self.cdf.len() - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cdf[mid] < u {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimClock {
    tick: u64,
}

impl SimClock {
    pub fn new() -> Self {
        Self { tick: 0 }
    }

    #[inline]
    pub fn now(&self) -> u64 {
        self.tick
    }

    #[inline]
    pub fn step(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    #[inline]
    pub fn advance(&mut self, delta: u64) -> u64 {
        self.tick = self.tick.saturating_add(delta);
        self.tick
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FaultConfig {
    pub oom_pressure_pct: u8,
    pub cancel_pct: u8,
    pub reject_draft_pct: u8,
    pub corrupt_byte_pct: u8,
    pub missing_swa_snap_pct: u8,
    pub phase_shift_interval: u64,
}

impl FaultConfig {
    pub fn for_seed(seed: u64) -> Self {
        let mut r = SimRng::new(seed ^ 0xF00D_CAFE_1234_5678);
        Self {
            oom_pressure_pct: (r.range_usize(10, 80)) as u8,
            cancel_pct: (r.range_usize(5, 35)) as u8,
            reject_draft_pct: (r.range_usize(10, 90)) as u8,
            corrupt_byte_pct: (r.range_usize(5, 40)) as u8,
            missing_swa_snap_pct: (r.range_usize(0, 45)) as u8,
            phase_shift_interval: r.range_usize(16, 64) as u64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub seeds: Vec<u64>,
    pub ticks: u64,
    pub heavy_cap: usize,
    pub explicit_single_seed: bool,
}

impl SimConfig {
    pub fn from_env() -> Self {
        let ticks = std::env::var("TI_SIM_TICKS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_TICKS);

        if let Ok(raw) = std::env::var("TI_SIM_SEED") {
            if let Some(seed) = parse_seed_str(&raw) {
                return Self {
                    seeds: vec![seed],
                    ticks,
                    heavy_cap: 1,
                    explicit_single_seed: true,
                };
            }
        }

        let count = std::env::var("TI_SIM_SEEDS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_SEEDS);

        let base = std::env::var("TI_SIM_BASE_SEED")
            .ok()
            .and_then(|v| parse_seed_str(&v))
            .unwrap_or(BASE_SEED_OFFSET + 1);

        let stress = std::env::var("TI_SIM_STRESS")
            .ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let heavy_cap = if stress { count } else { count.min(4) };
        let seeds = (0..count).map(|i| base.wrapping_add(i as u64)).collect();
        Self {
            seeds,
            ticks,
            heavy_cap,
            explicit_single_seed: false,
        }
    }

    pub fn single_seed(seed: u64, ticks: u64) -> Self {
        Self {
            seeds: vec![seed],
            ticks: ticks.max(1),
            heavy_cap: 1,
            explicit_single_seed: true,
        }
    }

    pub fn multi_seed(base_seed: u64, count: usize, ticks: u64, stress: bool) -> Self {
        let n = count.max(1);
        let seeds = (0..n).map(|i| base_seed.wrapping_add(i as u64)).collect();
        Self {
            seeds,
            ticks: ticks.max(1),
            heavy_cap: if stress { n } else { n.min(4) },
            explicit_single_seed: false,
        }
    }

    pub fn heavy_seeds(&self) -> &[u64] {
        let n = self.seeds.len().min(self.heavy_cap.max(1));
        &self.seeds[..n]
    }
}

pub fn parse_seed_str(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

#[derive(Clone, Debug)]
pub struct SimFailure {
    pub suite: &'static str,
    pub scenario: &'static str,
    pub seed: u64,
    pub tick: u64,
    pub invariant: String,
    pub detail: String,
}

impl SimFailure {
    pub fn new(
        suite: &'static str,
        scenario: &'static str,
        seed: u64,
        tick: u64,
        invariant: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            suite,
            scenario,
            seed,
            tick,
            invariant: invariant.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for SimFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SIM_FAILURE suite={} scenario={} seed=0x{:016x} ({}) tick={} invariant=\"{}\" detail=\"{}\" repro=\"TI_SIM_SEED=0x{:016x} cargo test -p ti-sim -- --nocapture\" cli=\"ti-sim --suite {} --seed 0x{:016x}\"",
            self.suite,
            self.scenario,
            self.seed,
            self.seed,
            self.tick,
            self.invariant,
            self.detail,
            self.seed,
            self.suite,
            self.seed
        )
    }
}

impl std::error::Error for SimFailure {}

#[derive(Clone, Debug)]
pub struct SimReport {
    pub suite: &'static str,
    pub seeds_run: usize,
    pub ticks_total: u64,
    pub checks_passed: u64,
}

impl SimReport {
    pub fn new(suite: &'static str) -> Self {
        Self {
            suite,
            seeds_run: 0,
            ticks_total: 0,
            checks_passed: 0,
        }
    }

    pub fn merge(&mut self, other: &SimReport) {
        self.seeds_run = self.seeds_run.max(other.seeds_run);
        self.ticks_total += other.ticks_total;
        self.checks_passed += other.checks_passed;
    }
}

pub fn ulp_delta_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    let to_ordered = |x: f32| -> u32 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    };
    let oa = to_ordered(a);
    let ob = to_ordered(b);
    oa.abs_diff(ob)
}

pub fn check_close_f64(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    label: &str,
    got: f64,
    expected: f64,
    atol: f64,
    rtol: f64,
) -> Result<(), SimFailure> {
    if !got.is_finite() || !expected.is_finite() {
        return Err(SimFailure::new(
            suite,
            scenario,
            seed,
            tick,
            format!("{label}: non-finite value"),
            format!("got={got} expected={expected}"),
        ));
    }
    let abs_err = (got - expected).abs();
    let tol = atol + rtol * expected.abs();
    if abs_err > tol {
        let rel_err = abs_err / (expected.abs().max(1e-12));
        let ulp = ulp_delta_f32(got as f32, expected as f32);
        return Err(SimFailure::new(
            suite,
            scenario,
            seed,
            tick,
            format!("{label}: numeric divergence exceeds budget"),
            format!(
                "got={got:.8e} expected={expected:.8e} abs_err={abs_err:.3e} rel_err={rel_err:.3e} tol={tol:.3e} ulp_f32={ulp}"
            ),
        ));
    }
    Ok(())
}

pub fn check_close_f32(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    label: &str,
    got: f32,
    expected: f32,
    atol: f64,
    rtol: f64,
) -> Result<(), SimFailure> {
    check_close_f64(
        suite,
        scenario,
        seed,
        tick,
        label,
        got as f64,
        expected as f64,
        atol,
        rtol,
    )
}

pub fn check_invariant(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    cond: bool,
    invariant: &str,
    detail: impl FnOnce() -> String,
) -> Result<(), SimFailure> {
    if cond {
        Ok(())
    } else {
        Err(SimFailure::new(suite, scenario, seed, tick, invariant, detail()))
    }
}

pub struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    pub fn new(tag: &str, seed: u64, ext: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ti_sim_{tag}_{pid}_{seed:x}_{seq}.{ext}"));
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    pub fn new(tag: &str, seed: u64) -> Result<Self, String> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ti_sim_{tag}_{pid}_{seed:x}_{seq}"));
        std::fs::create_dir_all(&path).map_err(|e| format!("create_dir_all {:?}: {e}", path))?;
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
