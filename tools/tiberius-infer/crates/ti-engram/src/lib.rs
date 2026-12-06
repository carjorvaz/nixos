use std::path::Path;
use ti_format::{EngramCfg, MmapFile, StrataFile, StrataProfile};

pub const ENGRAM_MODULES: usize = 4;
pub const ENGRAM_COLS: usize = 16;
pub const ENGRAM_ROW_DIM: usize = 96;
pub const ENGRAM_ROW_BYTES: usize = 100;
pub const ENGRAM_ROWS_PER_PAGE: u64 = 40;
pub const ENGRAM_PAGE: u64 = 4096;
pub const ENGRAM_PARALLEL_MIN_ROWS: usize = 4096;
pub const ENGRAM_MAX_WORKERS: usize = 8;

#[inline]
pub fn engram_partition_range(n_rows: usize, tid: usize, n_workers: usize) -> (usize, usize) {
    assert!(n_workers > 0);
    assert!(tid < n_workers);
    let start = (n_rows * tid) / n_workers;
    let end = (n_rows * (tid + 1)) / n_workers;
    (start, end)
}

const EMPTY64: u64 = u64::MAX;
const PREFETCH_DIST: usize = 8;
const MAX_SEED_ROWS: usize = 1 << 26;

#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

#[inline]
fn prefetch_row_100(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: x86 _mm_prefetch is a non-faulting hint; caller bounds-checks row_id < max_row.
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(ptr as *const i8, _MM_HINT_T0);
        _mm_prefetch(ptr.add(64) as *const i8, _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

pub fn engram_hash(
    cfg: &EngramCfg,
    module: usize,
    tok: &[i32],
    t0: usize,
    t1: usize,
    row_ids: &mut [u64],
    valid: &mut [u8],
) {
    assert!(module < cfg.n_mod);
    assert!(t0 <= t1 && t1 <= tok.len());
    assert!(cfg.n_cols >= 2 * cfg.n_head);
    assert!(cfg.mult.len() >= (module + 1) * 3);
    assert!(cfg.primes.len() >= (module + 1) * cfg.n_cols);
    assert!(cfg.offs.len() >= (module + 1) * cfg.n_cols);
    let span = t1 - t0;
    assert_eq!(row_ids.len(), span * cfg.n_cols);
    assert_eq!(valid.len(), span * cfg.n_cols);

    let mu = &cfg.mult[module * 3..module * 3 + 3];
    let primes = &cfg.primes[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    let offs = &cfg.offs[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    for h in 0..cfg.n_head {
        assert!(primes[h] > 0 && primes[cfg.n_head + h] > 0);
    }
    let tm_len = cfg.token_map.len();
    let pad = (cfg.pad_cid as i64) as u64;

    let cid = |j: isize| -> i64 {
        if j < 0 {
            return -1;
        }
        let t = tok[j as usize];
        if t >= 0 && (t as usize) < tm_len {
            cfg.token_map[t as usize] as i64
        } else {
            -1
        }
    };

    for i in t0..t1 {
        let ii = i as isize;
        let c0 = cid(ii);
        let dead = c0 < 0;
        let c1 = cid(ii - 1);
        let c2 = cid(ii - 2);

        let u0 = if dead { pad } else { c0 as u64 };
        let u1 = if c1 < 0 { pad } else { c1 as u64 };
        let u2 = if c2 < 0 { pad } else { c2 as u64 };

        let r1 = u0.wrapping_mul(mu[0]) ^ u1.wrapping_mul(mu[1]);
        let r2 = r1 ^ u2.wrapping_mul(mu[2]);

        let base = (i - t0) * cfg.n_cols;
        let o = &mut row_ids[base..base + cfg.n_cols];
        let v = &mut valid[base..base + cfg.n_cols];
        for h in 0..cfg.n_head {
            o[h] = ((r1 % primes[h]) as i64 + offs[h]) as u64;
            o[cfg.n_head + h] =
                ((r2 % primes[cfg.n_head + h]) as i64 + offs[cfg.n_head + h]) as u64;
        }
        v.fill(if dead { 0 } else { 1 });
    }
}

pub fn engram_hash_batch(
    cfg: &EngramCfg,
    module: usize,
    tok_histories: &[&[i32]],
    positions: &[u32],
    row_ids: &mut [u64],
    valid: &mut [u8],
) {
    assert!(module < cfg.n_mod);
    assert!(cfg.n_cols >= 2 * cfg.n_head);
    assert!(cfg.mult.len() >= (module + 1) * 3);
    assert!(cfg.primes.len() >= (module + 1) * cfg.n_cols);
    assert!(cfg.offs.len() >= (module + 1) * cfg.n_cols);
    let m = tok_histories.len();
    assert_eq!(positions.len(), m);
    assert_eq!(row_ids.len(), m * cfg.n_cols);
    assert_eq!(valid.len(), m * cfg.n_cols);

    let mu = &cfg.mult[module * 3..module * 3 + 3];
    let primes = &cfg.primes[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    let offs = &cfg.offs[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    for h in 0..cfg.n_head {
        assert!(primes[h] > 0 && primes[cfg.n_head + h] > 0);
    }
    let tm_len = cfg.token_map.len();
    let pad = (cfg.pad_cid as i64) as u64;

    let cid = |tok: &[i32], j: isize| -> i64 {
        if j < 0 {
            return -1;
        }
        let t = tok[j as usize];
        if t >= 0 && (t as usize) < tm_len {
            cfg.token_map[t as usize] as i64
        } else {
            -1
        }
    };

    for i in 0..m {
        let tok = tok_histories[i];
        let pos = positions[i] as usize;
        assert!(pos < tok.len());
        let ii = pos as isize;
        let c0 = cid(tok, ii);
        let dead = c0 < 0;
        let c1 = cid(tok, ii - 1);
        let c2 = cid(tok, ii - 2);

        let u0 = if dead { pad } else { c0 as u64 };
        let u1 = if c1 < 0 { pad } else { c1 as u64 };
        let u2 = if c2 < 0 { pad } else { c2 as u64 };

        let r1 = u0.wrapping_mul(mu[0]) ^ u1.wrapping_mul(mu[1]);
        let r2 = r1 ^ u2.wrapping_mul(mu[2]);

        let base = i * cfg.n_cols;
        let o = &mut row_ids[base..base + cfg.n_cols];
        let v = &mut valid[base..base + cfg.n_cols];
        for h in 0..cfg.n_head {
            o[h] = ((r1 % primes[h]) as i64 + offs[h]) as u64;
            o[cfg.n_head + h] =
                ((r2 % primes[cfg.n_head + h]) as i64 + offs[cfg.n_head + h]) as u64;
        }
        v.fill(if dead { 0 } else { 1 });
    }
}

pub fn engram_hash_tree(
    cfg: &EngramCfg,
    module: usize,
    tok_prefix: &[i32],
    p0: usize,
    tree_tok: &[i32],
    tree_parent: &[i8],
    row_ids: &mut [u64],
    valid: &mut [u8],
) {
    assert!(module < cfg.n_mod);
    assert!(cfg.n_cols >= 2 * cfg.n_head);
    assert!(cfg.mult.len() >= (module + 1) * 3);
    assert!(cfg.primes.len() >= (module + 1) * cfg.n_cols);
    assert!(cfg.offs.len() >= (module + 1) * cfg.n_cols);
    assert_eq!(tree_tok.len(), tree_parent.len());
    let t_len = tree_tok.len();
    assert_eq!(row_ids.len(), t_len * cfg.n_cols);
    assert_eq!(valid.len(), t_len * cfg.n_cols);

    let mu = &cfg.mult[module * 3..module * 3 + 3];
    let primes = &cfg.primes[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    let offs = &cfg.offs[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    for h in 0..cfg.n_head {
        assert!(primes[h] > 0 && primes[cfg.n_head + h] > 0);
    }
    let tm_len = cfg.token_map.len();
    let pad = (cfg.pad_cid as i64) as u64;

    let map_tok = |t: i32| -> i64 {
        if t >= 0 && (t as usize) < tm_len {
            cfg.token_map[t as usize] as i64
        } else {
            -1
        }
    };
    let prefix_cid = |pos: isize| -> i64 {
        if pos >= 0 && (pos as usize) < tok_prefix.len() {
            map_tok(tok_prefix[pos as usize])
        } else {
            -1
        }
    };

    for i in 0..t_len {
        let c0 = map_tok(tree_tok[i]);
        let dead = c0 < 0;
        let p1 = tree_parent[i] as isize;
        let (c1, c2) = if p1 >= 0 {
            let p1u = p1 as usize;
            assert!(p1u < t_len);
            let p2 = tree_parent[p1u] as isize;
            let c2v = if p2 >= 0 {
                let p2u = p2 as usize;
                assert!(p2u < t_len);
                map_tok(tree_tok[p2u])
            } else {
                prefix_cid(p0 as isize - 1)
            };
            (map_tok(tree_tok[p1u]), c2v)
        } else {
            (prefix_cid(p0 as isize - 1), prefix_cid(p0 as isize - 2))
        };

        let u0 = if dead { pad } else { c0 as u64 };
        let u1 = if c1 < 0 { pad } else { c1 as u64 };
        let u2 = if c2 < 0 { pad } else { c2 as u64 };

        let r1 = u0.wrapping_mul(mu[0]) ^ u1.wrapping_mul(mu[1]);
        let r2 = r1 ^ u2.wrapping_mul(mu[2]);

        let base = i * cfg.n_cols;
        let o = &mut row_ids[base..base + cfg.n_cols];
        let v = &mut valid[base..base + cfg.n_cols];
        for h in 0..cfg.n_head {
            o[h] = ((r1 % primes[h]) as i64 + offs[h]) as u64;
            o[cfg.n_head + h] =
                ((r2 % primes[cfg.n_head + h]) as i64 + offs[cfg.n_head + h]) as u64;
        }
        v.fill(if dead { 0 } else { 1 });
    }
}

pub struct EngramSeedTable {
    n_rows: usize,
    data: Vec<u8>,
    tab_keys: Vec<u64>,
    tab_slots: Vec<u32>,
    mask: usize,
}

impl EngramSeedTable {
    pub fn parse(sec2: &[u8], expected_shard_sha256: &[u8; 32]) -> Result<Option<Self>, String> {
        if sec2.len() < 64 || &sec2[0..4] != b"ENGR" {
            return Ok(None);
        }
        let fmt = u32::from_le_bytes([sec2[4], sec2[5], sec2[6], sec2[7]]);
        let n_rows = u32::from_le_bytes([sec2[8], sec2[9], sec2[10], sec2[11]]) as usize;
        let row_bytes = u32::from_le_bytes([sec2[12], sec2[13], sec2[14], sec2[15]]) as usize;
        if fmt != 8 || row_bytes != ENGRAM_ROW_BYTES || n_rows == 0 {
            return Ok(None);
        }
        if n_rows > MAX_SEED_ROWS {
            return Err(format!("Section 2 ENGR n_rows {n_rows} exceeds max {MAX_SEED_ROWS}"));
        }
        if &sec2[16..48] != expected_shard_sha256 {
            return Err(
                "Section 2 ENGR seed SHA-256 does not match Engram shard Section 4 SHA-256"
                    .to_string(),
            );
        }
        let idx_bytes = n_rows
            .checked_mul(12)
            .ok_or_else(|| "Section 2 ENGR idx_bytes overflow".to_string())?;
        let data_off = 64usize
            .checked_add(idx_bytes)
            .and_then(|v| v.checked_add(63))
            .map(|v| (v / 64) * 64)
            .ok_or_else(|| "Section 2 ENGR data_off overflow".to_string())?;
        let data_bytes = n_rows
            .checked_mul(ENGRAM_ROW_BYTES)
            .ok_or_else(|| "Section 2 ENGR data_bytes overflow".to_string())?;
        let total_needed = data_off
            .checked_add(data_bytes)
            .ok_or_else(|| "Section 2 ENGR total size overflow".to_string())?;
        if total_needed > sec2.len() {
            return Err("Section 2 ENGR seed truncated".to_string());
        }

        let min_cap = n_rows
            .checked_mul(2)
            .ok_or_else(|| "Section 2 ENGR cap overflow".to_string())?;
        let mut cap = 1usize;
        while cap < min_cap {
            cap = cap
                .checked_shl(1)
                .ok_or_else(|| "Section 2 ENGR table capacity overflow".to_string())?;
        }
        let mask = cap - 1;
        let mut tab_keys = vec![EMPTY64; cap];
        let mut tab_slots = vec![0u32; cap];

        for i in 0..n_rows {
            let e = 64 + i * 12;
            let id = u64::from_le_bytes([
                sec2[e],
                sec2[e + 1],
                sec2[e + 2],
                sec2[e + 3],
                sec2[e + 4],
                sec2[e + 5],
                sec2[e + 6],
                sec2[e + 7],
            ]);
            let slot = u32::from_le_bytes([sec2[e + 8], sec2[e + 9], sec2[e + 10], sec2[e + 11]]);
            if (slot as usize) >= n_rows {
                return Err(format!(
                    "Section 2 ENGR seed entry {i} has slot {slot} >= n_rows {n_rows}"
                ));
            }
            if id == EMPTY64 {
                return Err(format!("Section 2 ENGR seed entry {i} uses reserved EMPTY64 key"));
            }
            let mut p = (mix64(id) as usize) & mask;
            while tab_keys[p] != EMPTY64 {
                p = (p + 1) & mask;
            }
            tab_keys[p] = id;
            tab_slots[p] = slot;
        }

        let data = sec2[data_off..data_off + data_bytes].to_vec();
        Ok(Some(Self {
            n_rows,
            data,
            tab_keys,
            tab_slots,
            mask,
        }))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n_rows
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_rows == 0
    }

    #[inline]
    pub fn lookup(&self, id: u64) -> Option<&[u8]> {
        if id == EMPTY64 {
            return None;
        }
        let mut p = (mix64(id) as usize) & self.mask;
        loop {
            let k = self.tab_keys[p];
            if k == EMPTY64 {
                return None;
            }
            if k == id {
                let slot = self.tab_slots[p] as usize;
                let off = slot * ENGRAM_ROW_BYTES;
                return Some(&self.data[off..off + ENGRAM_ROW_BYTES]);
            }
            p = (p + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FetchStats {
    pub lookups: usize,
    pub seed_hits: usize,
    pub fsdax_misses: usize,
}

#[inline]
pub fn dequant_engram_row_scalar(raw_100: &[u8], out_96: &mut [f32]) {
    assert_eq!(raw_100.len(), ENGRAM_ROW_BYTES);
    assert_eq!(out_96.len(), ENGRAM_ROW_DIM);
    let scale = f32::from_le_bytes([raw_100[0], raw_100[1], raw_100[2], raw_100[3]]);
    for k in 0..ENGRAM_ROW_DIM {
        out_96[k] = scale * ((raw_100[4 + k] as i8) as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
// SAFETY: Caller must guarantee avx512f+avx512bw support, raw_100 readable for 100 B, and out_96 writable for 96 f32s.
pub unsafe fn dequant_engram_row_avx512(raw_100: *const u8, out_96: *mut f32) {
    use core::arch::x86_64::*;
    let scale = f32::from_le_bytes(core::ptr::read_unaligned(raw_100 as *const [u8; 4]));
    let svec = _mm512_set1_ps(scale);
    let qs = raw_100.add(4);
    for chunk in 0..6 {
        let v16 = _mm_loadu_si128(qs.add(chunk * 16) as *const __m128i);
        let i32v = _mm512_cvtepi8_epi32(v16);
        let f32v = _mm512_mul_ps(_mm512_cvtepi32_ps(i32v), svec);
        _mm512_storeu_ps(out_96.add(chunk * 16), f32v);
    }
}

#[inline]
pub fn dequant_engram_row(raw_100: &[u8], out_96: &mut [f32]) {
    assert_eq!(raw_100.len(), ENGRAM_ROW_BYTES);
    assert_eq!(out_96.len(), ENGRAM_ROW_DIM);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            // SAFETY: CPU features verified above and slice lengths asserted == 100 / 96.
            unsafe {
                dequant_engram_row_avx512(raw_100.as_ptr(), out_96.as_mut_ptr());
            }
            return;
        }
    }
    dequant_engram_row_scalar(raw_100, out_96);
}

pub struct EngramReader {
    mmap: MmapFile,
    sec4_off: u64,
    total_pages: u64,
    max_row: u64,
    shard_sec4_sha256: [u8; 32],
    seed: Option<EngramSeedTable>,
}

impl EngramReader {
    pub fn open(shard_path: &Path, trunk_for_seed: Option<&StrataFile>) -> Result<Self, String> {
        let sf = StrataFile::open(shard_path)?;
        if sf.header().profile != StrataProfile::EngramShard {
            return Err(format!(
                "{} is {:?}, expected EngramShard",
                shard_path.display(),
                sf.header().profile
            ));
        }
        let sec4_off = sf.header().sections[4].file_offset;
        if sec4_off % ENGRAM_PAGE != 0 {
            return Err("Engram Section 4 file_offset is not 4 KiB aligned".to_string());
        }
        let shard_sec4_sha256 = sf.header().sections[4].sha256;
        let file_len = sf.file_len() as u64;
        if file_len < sec4_off {
            return Err("Engram file shorter than Section 4 offset".to_string());
        }
        let total_pages = (file_len - sec4_off) / ENGRAM_PAGE;
        let max_row = total_pages * ENGRAM_ROWS_PER_PAGE;

        let seed = if let Some(trunk) = trunk_for_seed {
            if trunk.header().engram_shard_sha256 != shard_sec4_sha256 {
                return Err(
                    "trunk header.engram_shard_sha256 does not match Engram shard sections[4].sha256"
                        .to_string(),
                );
            }
            let s2 = trunk.section_slice(2)?;
            EngramSeedTable::parse(s2, &shard_sec4_sha256)?
        } else {
            None
        };

        drop(sf);
        let mmap = MmapFile::open(shard_path)
            .map_err(|e| format!("failed re-mmaping {}: {e}", shard_path.display()))?;

        Ok(Self {
            mmap,
            sec4_off,
            total_pages,
            max_row,
            shard_sec4_sha256,
            seed,
        })
    }

    #[inline]
    pub fn total_pages(&self) -> u64 {
        self.total_pages
    }

    #[inline]
    pub fn max_row(&self) -> u64 {
        self.max_row
    }

    #[inline]
    pub fn shard_sec4_sha256(&self) -> &[u8; 32] {
        &self.shard_sec4_sha256
    }

    #[inline]
    pub fn seed_rows(&self) -> usize {
        self.seed.as_ref().map_or(0, |s| s.len())
    }

    #[inline]
    fn row_ptr_unchecked(&self, id: u64) -> *const u8 {
        debug_assert!(id < self.max_row);
        let page = id / ENGRAM_ROWS_PER_PAGE;
        let in_page = id % ENGRAM_ROWS_PER_PAGE;
        let byte_off =
            (self.sec4_off + page * ENGRAM_PAGE + in_page * ENGRAM_ROW_BYTES as u64) as usize;
        // SAFETY: id < max_row guarantees byte_off + ENGRAM_ROW_BYTES <= self.mmap.len().
        unsafe { self.mmap.as_ptr().add(byte_off) }
    }

    pub fn fetch_raw(&self, row_ids: &[u64], out: &mut [u8]) -> Result<FetchStats, String> {
        assert_eq!(out.len(), row_ids.len() * ENGRAM_ROW_BYTES);
        let mut stats = FetchStats {
            lookups: row_ids.len(),
            seed_hits: 0,
            fsdax_misses: 0,
        };
        let n = row_ids.len();
        let cold = PREFETCH_DIST.min(n);
        for &pf_id in &row_ids[..cold] {
            if pf_id < self.max_row {
                prefetch_row_100(self.row_ptr_unchecked(pf_id));
            }
        }
        for i in 0..n {
            if i + PREFETCH_DIST < n {
                let pf_id = row_ids[i + PREFETCH_DIST];
                if pf_id < self.max_row {
                    prefetch_row_100(self.row_ptr_unchecked(pf_id));
                }
            }
            let id = row_ids[i];
            if id >= self.max_row {
                return Err(format!("engram row id {id} >= max_row {}", self.max_row));
            }
            let dst = &mut out[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES];
            if let Some(seed) = &self.seed {
                if let Some(src) = seed.lookup(id) {
                    dst.copy_from_slice(src);
                    stats.seed_hits += 1;
                    continue;
                }
            }
            let src_ptr = self.row_ptr_unchecked(id);
            // SAFETY: id < max_row bounds src_ptr for ENGRAM_ROW_BYTES in read-only mmap disjoint from dst.
            unsafe {
                core::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), ENGRAM_ROW_BYTES);
            }
            stats.fsdax_misses += 1;
        }
        Ok(stats)
    }

    pub fn fetch_raw_range(
        &self,
        row_ids: &[u64],
        out: &mut [u8],
        start: usize,
        end: usize,
    ) -> Result<FetchStats, String> {
        assert!(start <= end && end <= row_ids.len());
        assert_eq!(out.len(), row_ids.len() * ENGRAM_ROW_BYTES);
        self.fetch_raw(
            &row_ids[start..end],
            &mut out[start * ENGRAM_ROW_BYTES..end * ENGRAM_ROW_BYTES],
        )
    }

    pub fn fetch_and_dequant_f32(
        &self,
        row_ids: &[u64],
        valid: &[u8],
        out_f32: &mut [f32],
    ) -> Result<FetchStats, String> {
        assert_eq!(row_ids.len(), valid.len());
        assert_eq!(out_f32.len(), row_ids.len() * ENGRAM_ROW_DIM);

        let mut stats = FetchStats {
            lookups: row_ids.len(),
            seed_hits: 0,
            fsdax_misses: 0,
        };
        let n = row_ids.len();
        let cold = PREFETCH_DIST.min(n);
        for k in 0..cold {
            if valid[k] != 0 {
                let pf_id = row_ids[k];
                if pf_id < self.max_row {
                    prefetch_row_100(self.row_ptr_unchecked(pf_id));
                }
            }
        }
        for i in 0..n {
            if i + PREFETCH_DIST < n && valid[i + PREFETCH_DIST] != 0 {
                let pf_id = row_ids[i + PREFETCH_DIST];
                if pf_id < self.max_row {
                    prefetch_row_100(self.row_ptr_unchecked(pf_id));
                }
            }
            let dst = &mut out_f32[i * ENGRAM_ROW_DIM..(i + 1) * ENGRAM_ROW_DIM];
            if valid[i] == 0 {
                dst.fill(0.0);
                continue;
            }
            let id = row_ids[i];
            if id >= self.max_row {
                return Err(format!("engram row id {id} >= max_row {}", self.max_row));
            }
            if let Some(seed) = &self.seed {
                if let Some(src) = seed.lookup(id) {
                    dequant_engram_row(src, dst);
                    stats.seed_hits += 1;
                    continue;
                }
            }
            let src_ptr = self.row_ptr_unchecked(id);
            // SAFETY: id < max_row bounds src_ptr for ENGRAM_ROW_BYTES inside live read-only mmap.
            let raw_slice = unsafe { core::slice::from_raw_parts(src_ptr, ENGRAM_ROW_BYTES) };
            dequant_engram_row(raw_slice, dst);
            stats.fsdax_misses += 1;
        }
        Ok(stats)
    }
}
