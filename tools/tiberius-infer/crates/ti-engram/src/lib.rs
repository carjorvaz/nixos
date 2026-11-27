//! `ti-engram`: Direct `MAP_SHARED` `fsdax` Optane Engram gather + Hy4-Flash n-gram hashing.
//!
//! Replaces Strata's `hy4_engram.cpp` `O_DIRECT` `pread` 4 KiB syscall path with:
//! 1. Exact Hy4-Flash bigram/trigram multiplicative-XOR hashing (`engram_hash`, `engram_hash_tree`),
//! 2. Section-2 `ENGR` open-addressing hot-row seed table (`mix64`),
//! 3. Zero-syscall `MAP_SHARED` `fsdax` 100-byte row gather (`_mm_prefetch` across both 64 B
//!    cachelines) + Q8 (`4 B f32 scale + 96 i8`) dequantization.

use std::path::Path;
use ti_format::{EngramCfg, MmapFile, StrataFile, StrataProfile};

pub const ENGRAM_MODULES: usize = 4;
pub const ENGRAM_COLS: usize = 16; // 8 bigram + 8 trigram heads
pub const ENGRAM_ROW_DIM: usize = 96;
pub const ENGRAM_ROW_BYTES: usize = 100; // 4 B f32 scale + 96 i8
pub const ENGRAM_ROWS_PER_PAGE: u64 = 40;
pub const ENGRAM_PAGE: u64 = 4096;

const EMPTY64: u64 = u64::MAX;
const PREFETCH_DIST: usize = 8;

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
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(ptr as *const i8, _MM_HINT_T0);
        _mm_prefetch(ptr.add(64) as *const i8, _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Bit-exact replica of `hy4::engram_hash` (`hy4_engram.cpp:155-181`).
///
/// `tok` is the full token sequence starting at position 0; computes row IDs for `t0..t1`.
/// `row_ids` and `valid` must each have length `(t1 - t0) * cfg.n_cols`.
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
    let span = t1 - t0;
    assert_eq!(row_ids.len(), span * cfg.n_cols);
    assert_eq!(valid.len(), span * cfg.n_cols);

    let mu = &cfg.mult[module * 3..module * 3 + 3];
    let primes = &cfg.primes[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    let offs = &cfg.offs[module * cfg.n_cols..(module + 1) * cfg.n_cols];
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

/// Bit-exact replica of `hy4::engram_hash_tree` (`hy4_engram.cpp:183-219`) for speculative tree verify.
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
    assert_eq!(tree_tok.len(), tree_parent.len());
    let t_len = tree_tok.len();
    assert_eq!(row_ids.len(), t_len * cfg.n_cols);
    assert_eq!(valid.len(), t_len * cfg.n_cols);

    let mu = &cfg.mult[module * 3..module * 3 + 3];
    let primes = &cfg.primes[module * cfg.n_cols..(module + 1) * cfg.n_cols];
    let offs = &cfg.offs[module * cfg.n_cols..(module + 1) * cfg.n_cols];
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
            let p2 = tree_parent[p1u] as isize;
            let c2v = if p2 >= 0 {
                map_tok(tree_tok[p2 as usize])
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

/// Section-2 `"ENGR"` hot-row seed table (`hy4_engram.cpp:462-491`).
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
        let fmt = u32::from_le_bytes(sec2[4..8].try_into().unwrap());
        let n_rows = u32::from_le_bytes(sec2[8..12].try_into().unwrap()) as usize;
        let row_bytes = u32::from_le_bytes(sec2[12..16].try_into().unwrap()) as usize;
        if fmt != 8 || row_bytes != ENGRAM_ROW_BYTES || n_rows == 0 {
            return Ok(None);
        }
        if &sec2[16..48] != expected_shard_sha256 {
            return Err(
                "Section 2 ENGR seed SHA-256 does not match Engram shard Section 4 SHA-256"
                    .to_string(),
            );
        }
        let idx_bytes = n_rows * 12;
        let data_off = ((64 + idx_bytes + 63) / 64) * 64;
        let data_bytes = n_rows * ENGRAM_ROW_BYTES;
        if data_off + data_bytes > sec2.len() {
            return Err("Section 2 ENGR seed truncated".to_string());
        }

        let mut cap = 1usize;
        while cap < n_rows * 2 {
            cap <<= 1;
        }
        let mask = cap - 1;
        let mut tab_keys = vec![EMPTY64; cap];
        let mut tab_slots = vec![0u32; cap];

        for i in 0..n_rows {
            let entry_off = 64 + i * 12;
            let id = u64::from_le_bytes(sec2[entry_off..entry_off + 8].try_into().unwrap());
            let slot = u32::from_le_bytes(sec2[entry_off + 8..entry_off + 12].try_into().unwrap());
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

/// Scalar Q8 dequantization of one 100-byte Engram row (`4B f32 scale + 96 i8`) into `out_96`.
#[inline]
pub fn dequant_engram_row_scalar(raw_100: &[u8], out_96: &mut [f32]) {
    debug_assert_eq!(raw_100.len(), ENGRAM_ROW_BYTES);
    debug_assert_eq!(out_96.len(), ENGRAM_ROW_DIM);
    let scale = f32::from_le_bytes([raw_100[0], raw_100[1], raw_100[2], raw_100[3]]);
    for k in 0..ENGRAM_ROW_DIM {
        out_96[k] = scale * ((raw_100[4 + k] as i8) as f32);
    }
}

/// Cascade Lake AVX-512 F+BW Q8 dequantization of one 100-byte Engram row into `out_96`.
///
/// # Safety
/// Caller must ensure `avx512f` and `avx512bw` are supported and slice lengths match `100` / `96`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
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
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            debug_assert_eq!(raw_100.len(), ENGRAM_ROW_BYTES);
            debug_assert_eq!(out_96.len(), ENGRAM_ROW_DIM);
            unsafe {
                dequant_engram_row_avx512(raw_100.as_ptr(), out_96.as_mut_ptr());
            }
            return;
        }
    }
    dequant_engram_row_scalar(raw_100, out_96);
}

/// Zero-syscall `MAP_SHARED` `fsdax` Optane reader for `Hy4-Flash-Engram-Q8.strata`.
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
        // Per hy4_engram.cpp:459-460: Section 4 byte_length in header holds page count, so derive from EOF.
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
        let page = id / ENGRAM_ROWS_PER_PAGE;
        let in_page = id % ENGRAM_ROWS_PER_PAGE;
        let byte_off = (self.sec4_off + page * ENGRAM_PAGE + in_page * ENGRAM_ROW_BYTES as u64) as usize;
        unsafe { self.mmap.as_ptr().add(byte_off) }
    }

    /// Gather raw 100-byte rows into `out` (`row_ids.len() * 100` bytes) via Section-2 seed or
    /// direct `MAP_SHARED` `fsdax` pointers with `_mm_prefetch` lookahead.
    pub fn fetch_raw(&self, row_ids: &[u64], out: &mut [u8]) -> Result<FetchStats, String> {
        assert_eq!(out.len(), row_ids.len() * ENGRAM_ROW_BYTES);
        let mut stats = FetchStats {
            lookups: row_ids.len(),
            seed_hits: 0,
            fsdax_misses: 0,
        };
        let n = row_ids.len();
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
            unsafe {
                core::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), ENGRAM_ROW_BYTES);
            }
            stats.fsdax_misses += 1;
        }
        Ok(stats)
    }

    /// Gather and directly dequantize `row_ids` into `out_f32` (`row_ids.len() * 96` floats),
    /// zeroing any slot where `valid[i] == 0`. Zero intermediate row bounce buffer!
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
            let raw_slice = unsafe { core::slice::from_raw_parts(src_ptr, ENGRAM_ROW_BYTES) };
            dequant_engram_row(raw_slice, dst);
            stats.fsdax_misses += 1;
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ti_format::{sha256::sha256, STRATA_MAGIC, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE};

    fn test_cfg() -> EngramCfg {
        EngramCfg {
            n_mod: 4,
            n_cols: 16,
            n_head: 8,
            n_gram: 3,
            pad_id: 2,
            pad_cid: 99,
            token_map: vec![10, 11, 99, 13, 14, -1],
            layers: vec![1, 11, 21, 31],
            mult: vec![3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41],
            primes: vec![17; 64],
            offs: (0..64).map(|i| (i as i64) * 20).collect(),
            total_rows: Some(1280),
            total_pages: Some(32),
            module_row_counts: vec![320; 4],
        }
    }

    #[test]
    fn engram_hash_matches_reference_formula_and_tree() {
        let cfg = test_cfg();
        let tok = [0, 3, 4, 5]; // token 5 maps to -1 (dead)
        let mut rids = vec![0u64; 4 * 16];
        let mut valid = vec![0u8; 4 * 16];
        engram_hash(&cfg, 0, &tok, 0, 4, &mut rids, &mut valid);

        // Position 0: u0=10, u1=pad(99), u2=pad(99)
        let r1_0 = 10u64.wrapping_mul(3) ^ 99u64.wrapping_mul(5);
        let r2_0 = r1_0 ^ 99u64.wrapping_mul(7);
        assert_eq!(rids[0], (r1_0 % 17) + 0);
        assert_eq!(rids[8], (r2_0 % 17) + 160);
        assert_eq!(valid[0], 1);

        // Position 3: token 5 -> dead -> valid == 0
        assert_eq!(valid[3 * 16], 0);

        // Tree hash for root=tok[2] at p0=2 (prefix [0, 3]) must match linear position 2
        let mut t_rids = vec![0u64; 16];
        let mut t_valid = vec![0u8; 16];
        engram_hash_tree(&cfg, 0, &tok[..2], 2, &[4], &[-1], &mut t_rids, &mut t_valid);
        assert_eq!(&t_rids[..16], &rids[2 * 16..3 * 16]);
        assert_eq!(&t_valid[..16], &valid[2 * 16..3 * 16]);
    }

    #[test]
    fn engram_reader_seed_hit_and_fsdax_miss_dequant_parity() {
        // Build a synthetic EngramShard with 2 Section-4 pages (80 rows) + a Trunk with Section-2 seed for row 42.
        let mut shard = vec![0u8; 3 * STRATA_PAGE_SIZE];
        shard[0..8].copy_from_slice(&STRATA_MAGIC);
        shard[12..14].copy_from_slice(&(StrataProfile::EngramShard as u16).to_le_bytes());
        shard[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());

        // Page 1..2 = Section 4 (offset 4096)
        for row in 0..80u64 {
            let page = row / ENGRAM_ROWS_PER_PAGE;
            let in_page = row % ENGRAM_ROWS_PER_PAGE;
            let off = STRATA_PAGE_SIZE + (page as usize) * STRATA_PAGE_SIZE + (in_page as usize) * ENGRAM_ROW_BYTES;
            let scale = 0.25f32 + (row as f32) * 0.01;
            shard[off..off + 4].copy_from_slice(&scale.to_le_bytes());
            for k in 0..ENGRAM_ROW_DIM {
                shard[off + 4 + k] = (((row as usize + k) % 100) as i8 - 50) as u8;
            }
        }
        let sec4_sha = sha256(&shard[STRATA_PAGE_SIZE..]);
        let s4_hdr = 0x10 + 4 * 64;
        shard[s4_hdr..s4_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        // Intentionally store page count (2) instead of byte length to test hy4_engram.cpp quirk!
        shard[s4_hdr + 8..s4_hdr + 16].copy_from_slice(&2u64.to_le_bytes());
        shard[s4_hdr + 16..s4_hdr + 48].copy_from_slice(&sec4_sha);

        // Build Trunk with Section 2 ENGR seed containing row 42
        let mut trunk = vec![0u8; 2 * STRATA_PAGE_SIZE];
        trunk[0..8].copy_from_slice(&STRATA_MAGIC);
        trunk[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
        trunk[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
        trunk[0x190..0x1B0].copy_from_slice(&sec4_sha);
        let s2_hdr = 0x10 + 2 * 64;
        trunk[s2_hdr..s2_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        trunk[s2_hdr + 8..s2_hdr + 16].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());

        let s2 = &mut trunk[STRATA_PAGE_SIZE..2 * STRATA_PAGE_SIZE];
        s2[0..4].copy_from_slice(b"ENGR");
        s2[4..8].copy_from_slice(&8u32.to_le_bytes());
        s2[8..12].copy_from_slice(&1u32.to_le_bytes());
        s2[12..16].copy_from_slice(&(ENGRAM_ROW_BYTES as u32).to_le_bytes());
        s2[16..48].copy_from_slice(&sec4_sha);
        s2[64..72].copy_from_slice(&42u64.to_le_bytes()); // row_id 42
        s2[72..76].copy_from_slice(&0u32.to_le_bytes());  // slot 0
        let data_off = ((64 + 12 + 63) / 64) * 64; // 128
        let r42_off = STRATA_PAGE_SIZE + STRATA_PAGE_SIZE + 2 * ENGRAM_ROW_BYTES;
        let r42_bytes = shard[r42_off..r42_off + ENGRAM_ROW_BYTES].to_vec();
        s2[data_off..data_off + ENGRAM_ROW_BYTES].copy_from_slice(&r42_bytes);

        let pid = std::process::id();
        let shard_path = std::env::temp_dir().join(format!("ti_engram_shard_{pid}.strata"));
        let trunk_path = std::env::temp_dir().join(format!("ti_engram_trunk_{pid}.strata"));
        std::fs::write(&shard_path, &shard).unwrap();
        std::fs::write(&trunk_path, &trunk).unwrap();

        let trunk_sf = StrataFile::open(&trunk_path).expect("open synthetic trunk");
        let reader = EngramReader::open(&shard_path, Some(&trunk_sf)).expect("open engram reader");
        assert_eq!(reader.total_pages(), 2);
        assert_eq!(reader.seed_rows(), 1);

        let query_ids = [42u64, 5u64, 79u64];
        let valid = [1u8, 1u8, 0u8];
        let mut out_f32 = vec![0.0f32; 3 * ENGRAM_ROW_DIM];
        let stats = reader
            .fetch_and_dequant_f32(&query_ids, &valid, &mut out_f32)
            .expect("fetch_and_dequant");
        assert_eq!(stats.seed_hits, 1);
        assert_eq!(stats.fsdax_misses, 1);

        let mut expected42 = vec![0.0f32; ENGRAM_ROW_DIM];
        dequant_engram_row_scalar(&r42_bytes, &mut expected42);
        assert_eq!(&out_f32[..ENGRAM_ROW_DIM], &expected42[..]);
        assert!(out_f32[2 * ENGRAM_ROW_DIM..].iter().all(|&v| v == 0.0));

        let _ = std::fs::remove_file(&shard_path);
        let _ = std::fs::remove_file(&trunk_path);
    }
}
