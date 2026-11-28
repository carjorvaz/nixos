//! `ti-format`: Zero-copy `MAP_SHARED` `mmap` reader for `.strata` v1.0 containers.
//!
//! Matches `Niko1221/Strata`'s `strata_reader.hpp` / `strata_reader.cpp` / `hy4_manifest.h` /
//! `hy4_engram.cpp` layout bit-for-bit:
//! - 4096-byte header frame (`STRATA\x00\x01`, flags/minor, profile, 6 × 64-byte section entries,
//!   `engram_shard_sha256` at `0x190`).
//! - Section 0: ZSTD-compressed JSON manifest (`Hy4Manifest`, `EngramCfg`, `TrunkTensor`).
//! - Section 2: Optional `ENGR` 64 MiB hot-row seed table (`format_id=8`, `row_bytes=100`).
//! - Section 3: `StrataExpertEntry` (`32 B` each; v1.1 `flags & 1` appends `u16` `vram_load_order`).
//! - Section 4: Expert bodies or Engram 4 KiB pages (runs to EOF on `EngramShard` profiles).

pub mod gguf;
pub mod json;
pub mod sha256;
pub mod zstd_dec;

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use json::{parse_json, JVal};

pub const STRATA_MAGIC: [u8; 8] = *b"STRATA\x00\x01";
pub const STRATA_PAGE_SIZE: usize = 4096;
pub const STRATA_NUM_SECTIONS: usize = 6;

const PROT_READ: c_int = 0x1;
const MAP_SHARED: c_int = 0x1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

/// Zero-copy `MAP_SHARED` read-only memory mapping over a `.strata` file.
pub struct MmapFile {
    _file: File,
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len_u64 = file.metadata()?.len();
        let len = usize::try_from(len_u64).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "file exceeds addressable usize range",
            )
        })?;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "cannot mmap empty .strata file",
            ));
        }
        let ptr = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            _file: file,
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn slice(&self, offset: u64, bytes: usize) -> Result<&[u8], String> {
        let off = usize::try_from(offset).map_err(|_| "offset overflows usize".to_string())?;
        let end = off
            .checked_add(bytes)
            .ok_or_else(|| "slice offset+len overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "out-of-bounds .strata read: off={off} bytes={bytes} file_len={}",
                self.len
            ));
        }
        Ok(unsafe { core::slice::from_raw_parts(self.ptr.add(off), bytes) })
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrataProfile {
    Tiered = 0,
    Unified = 1,
    EngramShard = 2,
    VisionShard = 3,
}

impl StrataProfile {
    fn from_u16(v: u16) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Tiered),
            1 => Ok(Self::Unified),
            2 => Ok(Self::EngramShard),
            3 => Ok(Self::VisionShard),
            other => Err(format!("unknown .strata profile {other}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrataSectionEntry {
    pub file_offset: u64,
    pub byte_length: u64,
    pub sha256: [u8; 32],
    pub section_id: u32,
    pub flags: u32,
    pub reserved: u64,
}

impl StrataSectionEntry {
    fn from_le_bytes(b: &[u8]) -> Self {
        Self {
            file_offset: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            byte_length: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            sha256: b[16..48].try_into().unwrap(),
            section_id: u32::from_le_bytes(b[48..52].try_into().unwrap()),
            flags: u32::from_le_bytes(b[52..56].try_into().unwrap()),
            reserved: u64::from_le_bytes(b[56..64].try_into().unwrap()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrataExpertEntry {
    pub expert_id: u16,
    pub gu_code_id: u8,
    pub dn_code_id: u8,
    pub cluster_id: u16,
    pub flags: u16,
    pub body_offset: u64,
    pub body_bytes: u32,
    pub dn_offset: u32,
    pub aux_offsets: [u32; 2],
}

impl StrataExpertEntry {
    fn from_le_bytes(b: &[u8]) -> Self {
        Self {
            expert_id: u16::from_le_bytes(b[0..2].try_into().unwrap()),
            gu_code_id: b[2],
            dn_code_id: b[3],
            cluster_id: u16::from_le_bytes(b[4..6].try_into().unwrap()),
            flags: u16::from_le_bytes(b[6..8].try_into().unwrap()),
            body_offset: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            body_bytes: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            dn_offset: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            aux_offsets: [
                u32::from_le_bytes(b[24..28].try_into().unwrap()),
                u32::from_le_bytes(b[28..32].try_into().unwrap()),
            ],
        }
    }
}

#[derive(Clone, Debug)]
pub struct StrataHeader {
    pub flags: u32,
    pub profile: StrataProfile,
    pub num_sections: u16,
    pub sections: [StrataSectionEntry; STRATA_NUM_SECTIONS],
    pub engram_shard_sha256: [u8; 32],
}

impl StrataHeader {
    pub fn format_minor(&self) -> u8 {
        (self.flags & 0xFF) as u8
    }

    pub fn parse(frame: &[u8]) -> Result<Self, String> {
        if frame.len() < STRATA_PAGE_SIZE {
            return Err("short read on .strata 4 KiB header frame".to_string());
        }
        if frame[0..8] != STRATA_MAGIC {
            return Err("invalid .strata magic (expected STRATA\\x00\\x01)".to_string());
        }
        let flags = u32::from_le_bytes(frame[8..12].try_into().unwrap());
        let profile = StrataProfile::from_u16(u16::from_le_bytes(frame[12..14].try_into().unwrap()))?;
        let num_sections = u16::from_le_bytes(frame[14..16].try_into().unwrap());
        if num_sections as usize != STRATA_NUM_SECTIONS {
            return Err(format!("unexpected .strata num_sections: {num_sections}"));
        }
        let mut sections = [StrataSectionEntry {
            file_offset: 0,
            byte_length: 0,
            sha256: [0; 32],
            section_id: 0,
            flags: 0,
            reserved: 0,
        }; STRATA_NUM_SECTIONS];
        for (i, sec) in sections.iter_mut().enumerate() {
            let off = 0x10 + i * 64;
            *sec = StrataSectionEntry::from_le_bytes(&frame[off..off + 64]);
            if sec.byte_length > 0 && (sec.file_offset % STRATA_PAGE_SIZE as u64) != 0 {
                return Err(format!("section {i} is not 4 KiB aligned"));
            }
        }
        let engram_shard_sha256: [u8; 32] = frame[0x190..0x1B0].try_into().unwrap();
        Ok(Self {
            flags,
            profile,
            num_sections,
            sections,
            engram_shard_sha256,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    S1_25,
    S1_5,
    S2K,
    S3K,
    S4K,
    S5K,
    S6K,
    S8K,
    Q8Row,
    F32,
    Sf4,
    Mx8,
    GgufRaw,
}

impl WeightFormat {
    pub fn from_str_code(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "Q8_ROW" => Ok(Self::Q8Row),
            "S1_25" => Ok(Self::S1_25),
            "S1_5" => Ok(Self::S1_5),
            "S2_K" => Ok(Self::S2K),
            "S3_K" => Ok(Self::S3K),
            "S4_K" => Ok(Self::S4K),
            "S5_K" => Ok(Self::S5K),
            "S6_K" => Ok(Self::S6K),
            "S8_K" => Ok(Self::S8K),
            "SF4" => Ok(Self::Sf4),
            "MX8" => Ok(Self::Mx8),
            "GGUF_RAW" => Ok(Self::GgufRaw),
            other => Err(format!("unknown weight format '{other}'")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrunkTensor {
    pub name: String,
    pub format: WeightFormat,
    pub shape: Vec<i64>,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Hy4Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub hc_mult: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub hc_mag: f32,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub qk_head: usize,
    pub v_head: usize,
    pub window: usize,
    pub kpool: usize,
    pub index_topk: usize,
    pub n_idx_head: usize,
    pub idx_dim: usize,
    pub swiglu_limit: f32,
    pub routed_scale: f32,
    pub n_experts: usize,
    pub top_k: usize,
    pub heads_sparse: usize,
    pub heads_swa: usize,
    pub theta_sparse: f64,
    pub theta_swa: f64,
    pub is_swa: Vec<bool>,
    pub bos: i32,
    pub eos: i32,
}

#[derive(Clone, Debug)]
pub struct EngramCfg {
    pub n_mod: usize,
    pub n_cols: usize,
    pub n_head: usize,
    pub n_gram: usize,
    pub pad_id: i64,
    pub pad_cid: i32,
    pub token_map: Vec<i32>,
    pub layers: Vec<i32>,
    pub mult: Vec<u64>,
    pub primes: Vec<u64>,
    pub offs: Vec<i64>,
    pub total_rows: Option<i64>,
    pub total_pages: Option<i64>,
    pub module_row_counts: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct Hy4Manifest {
    pub config: Hy4Config,
    pub engram: EngramCfg,
    pub trunk_tensors: HashMap<String, TrunkTensor>,
    pub chat_template: Option<String>,
    pub tokenizer_json: Option<String>,
}

/// Parse `engram_meta` from either a trunk `.strata` Section 0 JSON or an `EngramShard` root JSON.
pub fn parse_engram_cfg_json(json_bytes: &[u8]) -> Result<EngramCfg, String> {
    let root = parse_json(json_bytes, false)?;
    let em = root.get("engram_meta").unwrap_or(&root);
    parse_engram_cfg_val(em)
}

fn parse_engram_cfg_val(em: &JVal) -> Result<EngramCfg, String> {
    let n_gram = em.req("ple_ngram_size")?.as_i64()? as usize;
    let n_head = em.req("ple_heads_per_ngram")?.as_i64()? as usize;
    let n_cols = n_gram.saturating_sub(1) * n_head;
    let pad_id = em.req("engram_pad_id")?.as_i64()?;
    let layers_arr = em.req("ple_layers")?.as_arr()?;
    let mut layers = Vec::with_capacity(layers_arr.len());
    for v in layers_arr {
        layers.push(v.as_i64()? as i32);
    }
    let n_mod = layers.len();

    let tm_arr = em.req("engram_token_map")?.as_arr()?;
    let mut token_map = Vec::with_capacity(tm_arr.len());
    for v in tm_arr {
        token_map.push(v.as_i64()? as i32);
    }
    if pad_id < 0 || (pad_id as usize) >= token_map.len() {
        return Err(format!("engram_pad_id {pad_id} out of range"));
    }
    let pad_cid = token_map[pad_id as usize];

    let mult_arr = em.req("ple_layer_multipliers")?.as_arr()?;
    let mut mult = Vec::with_capacity(mult_arr.len());
    for v in mult_arr {
        mult.push(v.as_u64()?);
    }
    let primes_arr = em.req("ple_head_vocab_sizes")?.as_arr()?;
    let mut primes = Vec::with_capacity(primes_arr.len());
    for v in primes_arr {
        primes.push(v.as_u64()?);
    }
    let offs_arr = em.req("ple_head_offsets")?.as_arr()?;
    let mut offs = Vec::with_capacity(offs_arr.len());
    for v in offs_arr {
        offs.push(v.as_i64()?);
    }

    let total_rows = em.get("total_rows").and_then(|v| v.as_i64().ok());
    let total_pages = em.get("total_pages").and_then(|v| v.as_i64().ok());
    let mut module_row_counts = Vec::new();
    if let Some(mrc) = em.get("module_row_counts") {
        for v in mrc.as_arr()? {
            module_row_counts.push(v.as_i64()?);
        }
    }

    Ok(EngramCfg {
        n_mod,
        n_cols,
        n_head,
        n_gram,
        pad_id,
        pad_cid,
        token_map,
        layers,
        mult,
        primes,
        offs,
        total_rows,
        total_pages,
        module_row_counts,
    })
}

/// Parse the full `Hy4-Flash` Section 0 JSON manifest.
pub fn parse_hy4_manifest_json(
    json_bytes: &[u8],
    keep_tokenizer: bool,
) -> Result<Hy4Manifest, String> {
    let man = parse_json(json_bytes, keep_tokenizer)?;
    let tc = man.req("config")?.req("text_config")?;

    let n_layers = tc.req("num_hidden_layers")?.as_i64()? as usize;
    let lt = tc.req("layer_types")?.as_arr()?;
    if lt.len() != n_layers {
        return Err(format!(
            "layer_types len {} != num_hidden_layers {n_layers}",
            lt.len()
        ));
    }
    let mut is_swa = Vec::with_capacity(n_layers);
    for v in lt {
        is_swa.push(v.as_str()? == "sliding_attention");
    }

    let rp = tc.req("rope_parameters")?;
    let theta_sparse = rp
        .req("deepseek_sparse_attention")?
        .req("rope_theta")?
        .as_f64()?;
    let theta_swa = rp.req("sliding_attention")?.req("rope_theta")?.as_f64()?;

    let config = Hy4Config {
        n_layers,
        hidden: tc.req("hidden_size")?.as_i64()? as usize,
        hc_mult: tc.req("hc_mult")?.as_i64()? as usize,
        vocab: tc.req("vocab_size")?.as_i64()? as usize,
        rms_eps: tc.req("rms_norm_eps")?.as_f64()? as f32,
        hc_eps: tc.req("hc_eps")?.as_f64()? as f32,
        hc_mag: tc.req("hc_magnitude")?.as_f64()? as f32,
        q_lora: tc.req("q_lora_rank")?.as_i64()? as usize,
        kv_lora: tc.req("kv_lora_rank")?.as_i64()? as usize,
        qk_nope: tc.req("qk_nope_head_dim")?.as_i64()? as usize,
        qk_rope: tc.req("qk_rope_head_dim")?.as_i64()? as usize,
        qk_head: tc.req("qk_head_dim")?.as_i64()? as usize,
        v_head: tc.req("v_head_dim")?.as_i64()? as usize,
        window: tc.req("sliding_window")?.as_i64()? as usize,
        kpool: tc.req("compressed_indexer_compress_ratio")?.as_i64()? as usize,
        index_topk: tc.req("index_topk")?.as_i64()? as usize,
        n_idx_head: tc
            .req("compressed_indexer_num_attention_heads")?
            .as_i64()? as usize,
        idx_dim: tc.req("compressed_indexer_head_dim")?.as_i64()? as usize,
        swiglu_limit: tc.req("swiglu_limit")?.as_f64()? as f32,
        routed_scale: tc.req("routed_scaling_factor")?.as_f64()? as f32,
        n_experts: tc.req("n_routed_experts")?.as_i64()? as usize,
        top_k: tc.req("num_experts_per_tok")?.as_i64()? as usize,
        heads_sparse: tc.req("num_attention_heads")?.as_i64()? as usize,
        heads_swa: tc.req("swa_num_attention_heads")?.as_i64()? as usize,
        theta_sparse,
        theta_swa,
        is_swa,
        bos: tc.req("bos_token_id")?.as_i64()? as i32,
        eos: tc.req("eos_token_id")?.as_i64()? as i32,
    };

    let engram = parse_engram_cfg_val(man.req("engram_meta")?)?;

    let tt_arr = man.req("trunk_tensors")?.as_arr()?;
    let mut trunk_tensors = HashMap::with_capacity(tt_arr.len());
    for t in tt_arr {
        let name = t.req("name")?.as_str()?.to_string();
        let format = WeightFormat::from_str_code(t.req("format")?.as_str()?)?;
        let shape_arr = t.req("shape")?.as_arr()?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(d.as_i64()?);
        }
        let offset = t.req("offset")?.as_u64()?;
        let bytes = t.req("bytes")?.as_u64()?;
        trunk_tensors.insert(
            name.clone(),
            TrunkTensor {
                name,
                format,
                shape,
                offset,
                bytes,
            },
        );
    }

    let chat_template = if keep_tokenizer {
        man.get("chat_template")
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string)
    } else {
        None
    };
    let tokenizer_json = if keep_tokenizer {
        man.get("tokenizer_json")
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string)
    } else {
        None
    };

    Ok(Hy4Manifest {
        config,
        engram,
        trunk_tensors,
        chat_template,
        tokenizer_json,
    })
}

/// Zero-copy mmap-backed `.strata` v1.0 container.
pub struct StrataFile {
    mmap: MmapFile,
    header: StrataHeader,
    manifest_json: Vec<u8>,
    experts: Vec<StrataExpertEntry>,
    vram_load_order: Vec<u16>,
}

impl StrataFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path).map_err(|e| format!("failed opening {}: {e}", path.display()))?;
        let header = StrataHeader::parse(mmap.as_bytes())?;

        let s0_sec = header.sections[0];
        let manifest_json = if s0_sec.byte_length > 0 {
            let raw = mmap.slice(s0_sec.file_offset, s0_sec.byte_length as usize)?;
            zstd_dec::decompress_zstd(raw)?
        } else {
            Vec::new()
        };

        let mut experts = Vec::new();
        let mut vram_load_order = Vec::new();
        let s3_sec = header.sections[3];
        if s3_sec.byte_length > 0 {
            let s3 = mmap.slice(s3_sec.file_offset, s3_sec.byte_length as usize)?;
            let has_vram_order = (s3_sec.flags & 1) != 0;
            if has_vram_order {
                if s3.len() % 34 != 0 {
                    return Err(
                        "Section 3 v1.1 byte_length not a multiple of 34 B (32 B entry + 2 B order)"
                            .to_string(),
                    );
                }
                let n = s3.len() / 34;
                experts.reserve_exact(n);
                for i in 0..n {
                    experts.push(StrataExpertEntry::from_le_bytes(&s3[i * 32..(i + 1) * 32]));
                }
                let ord_off = n * 32;
                vram_load_order.reserve_exact(n);
                for i in 0..n {
                    let p = ord_off + i * 2;
                    vram_load_order.push(u16::from_le_bytes([s3[p], s3[p + 1]]));
                }
            } else {
                if s3.len() % 32 != 0 {
                    return Err("Section 3 byte_length not a multiple of 32 B".to_string());
                }
                let n = s3.len() / 32;
                experts.reserve_exact(n);
                for i in 0..n {
                    experts.push(StrataExpertEntry::from_le_bytes(&s3[i * 32..(i + 1) * 32]));
                }
            }
        }

        Ok(Self {
            mmap,
            header,
            manifest_json,
            experts,
            vram_load_order,
        })
    }

    #[inline]
    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    pub fn mmap(&self) -> &MmapFile {
        &self.mmap
    }

    #[inline]
    pub fn header(&self) -> &StrataHeader {
        &self.header
    }

    #[inline]
    pub fn manifest_json(&self) -> &[u8] {
        &self.manifest_json
    }

    #[inline]
    pub fn experts(&self) -> &[StrataExpertEntry] {
        &self.experts
    }

    #[inline]
    pub fn vram_load_order(&self) -> &[u16] {
        &self.vram_load_order
    }

    pub fn section_slice(&self, section_id: usize) -> Result<&[u8], String> {
        if section_id >= STRATA_NUM_SECTIONS {
            return Err(format!("invalid section_id {section_id}"));
        }
        let sec = self.header.sections[section_id];
        if sec.byte_length == 0 {
            return Ok(&[]);
        }
        self.mmap.slice(sec.file_offset, sec.byte_length as usize)
    }

    /// Compute SHA-256 of a section's actual payload and compare against header entry.
    /// Note: For `EngramShard` Section 4, `sections[4].byte_length` holds page count instead of bytes,
    /// so `verify_section_sha256` hashes from `file_offset` to EOF when `profile == EngramShard && section_id == 4`.
    pub fn verify_section_sha256(&self, section_id: usize) -> Result<([u8; 32], bool), String> {
        if section_id >= STRATA_NUM_SECTIONS {
            return Err(format!("invalid section_id {section_id}"));
        }
        let sec = self.header.sections[section_id];
        let bytes = if self.header.profile == StrataProfile::EngramShard && section_id == 4 {
            let off = sec.file_offset as usize;
            if off > self.mmap.len() {
                return Err("Section 4 file_offset beyond EOF".to_string());
            }
            &self.mmap.as_bytes()[off..]
        } else {
            self.section_slice(section_id)?
        };
        let digest = sha256::sha256(bytes);
        Ok((digest, digest == sec.sha256))
    }

    pub fn parse_hy4_manifest(&self, keep_tokenizer: bool) -> Result<Hy4Manifest, String> {
        parse_hy4_manifest_json(&self.manifest_json, keep_tokenizer)
    }

    pub fn parse_engram_cfg(&self) -> Result<EngramCfg, String> {
        parse_engram_cfg_json(&self.manifest_json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pre-compressed ZSTD frame of `{"hello":"strata"}` so tests do not require `zstd` CLI for compression.
    const TEST_ZSTD_FRAME: &[u8] = &[
        0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x91, 0x00, 0x00, 0x7b, 0x22, 0x68, 0x65, 0x6c, 0x6c,
        0x6f, 0x22, 0x3a, 0x22, 0x73, 0x74, 0x72, 0x61, 0x74, 0x61, 0x22, 0x7d, 0x9e, 0x99, 0xa6,
        0x87,
    ];

    #[test]
    fn parse_hy4_manifest_skips_tokenizer_when_requested() {
        let json = br#"{
            "config": {
                "text_config": {
                    "num_hidden_layers": 2,
                    "hidden_size": 3072,
                    "hc_mult": 4,
                    "vocab_size": 120832,
                    "rms_norm_eps": 1e-5,
                    "hc_eps": 1e-6,
                    "hc_magnitude": 2.0,
                    "q_lora_rank": 1024,
                    "kv_lora_rank": 512,
                    "qk_nope_head_dim": 192,
                    "qk_rope_head_dim": 64,
                    "qk_head_dim": 256,
                    "v_head_dim": 256,
                    "sliding_window": 512,
                    "compressed_indexer_compress_ratio": 4,
                    "index_topk": 2048,
                    "compressed_indexer_num_attention_heads": 16,
                    "compressed_indexer_head_dim": 128,
                    "swiglu_limit": 10.0,
                    "routed_scaling_factor": 3.998,
                    "n_routed_experts": 512,
                    "num_experts_per_tok": 16,
                    "num_attention_heads": 32,
                    "swa_num_attention_heads": 64,
                    "bos_token_id": 120000,
                    "eos_token_id": 120025,
                    "rope_parameters": {
                        "deepseek_sparse_attention": { "rope_theta": 10000000.0 },
                        "sliding_attention": { "rope_theta": 10000.0 }
                    },
                    "layer_types": ["sliding_attention", "deepseek_sparse_attention"]
                }
            },
            "engram_meta": {
                "ple_layers": [1],
                "ple_ngram_size": 3,
                "ple_heads_per_ngram": 8,
                "engram_pad_id": 1,
                "engram_token_map": [10, 11],
                "ple_layer_multipliers": [3, 5, 7],
                "ple_head_vocab_sizes": [17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17],
                "ple_head_offsets": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
            },
            "trunk_tensors": [
                { "name": "model.embed_tokens.weight", "format": "Q8_ROW", "shape": [120832, 3072], "offset": 0, "bytes": 4096 }
            ],
            "chat_template": "ignored-when-false",
            "tokenizer_json": "{\"huge\":\"skipped\"}"
        }"#;
        let m_fast = parse_hy4_manifest_json(json, false).expect("parse manifest without tokenizer");
        assert_eq!(m_fast.config.n_layers, 2);
        assert_eq!(m_fast.config.is_swa, vec![true, false]);
        assert_eq!(m_fast.engram.pad_cid, 11);
        assert_eq!(m_fast.trunk_tensors.len(), 1);
        assert!(m_fast.tokenizer_json.is_none());

        let m_full = parse_hy4_manifest_json(json, true).expect("parse manifest with tokenizer");
        assert_eq!(m_full.tokenizer_json.as_deref(), Some("{\"huge\":\"skipped\"}"));
    }

    #[test]
    fn zstd_decompress_and_json_roundtrip() {
        let dec = zstd_dec::decompress_zstd(TEST_ZSTD_FRAME).expect("zstd decompress should work");
        assert_eq!(dec, br#"{"hello":"strata"}"#);
        let j = parse_json(&dec, false).expect("parse json");
        assert_eq!(j.req("hello").unwrap().as_str().unwrap(), "strata");
    }

    #[test]
    fn parse_synthetic_strata_header_and_expert_dir() {
        let mut img = vec![0u8; 3 * STRATA_PAGE_SIZE];
        img[0..8].copy_from_slice(&STRATA_MAGIC);
        img[8..12].copy_from_slice(&1u32.to_le_bytes()); // flags minor=1
        img[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
        img[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());

        // Section 0 at page 1 (4096)
        let s0_len = TEST_ZSTD_FRAME.len();
        img[STRATA_PAGE_SIZE..STRATA_PAGE_SIZE + s0_len].copy_from_slice(TEST_ZSTD_FRAME);
        let s0_off = 0x10;
        img[s0_off..s0_off + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        img[s0_off + 8..s0_off + 16].copy_from_slice(&(s0_len as u64).to_le_bytes());

        // Section 3 (1 expert + vram_load_order, flags=1 -> 34 bytes) at page 2 (8192)
        let s3_off = 0x10 + 3 * 64;
        img[s3_off..s3_off + 8].copy_from_slice(&((2 * STRATA_PAGE_SIZE) as u64).to_le_bytes());
        img[s3_off + 8..s3_off + 16].copy_from_slice(&34u64.to_le_bytes());
        img[s3_off + 52..s3_off + 56].copy_from_slice(&1u32.to_le_bytes());
        let p2 = 2 * STRATA_PAGE_SIZE;
        img[p2..p2 + 2].copy_from_slice(&7u16.to_le_bytes()); // expert_id = 7
        img[p2 + 2] = 4; // gu_code_id = S4_K
        img[p2 + 3] = 4; // dn_code_id = S4_K
        img[p2 + 8..p2 + 16].copy_from_slice(&4096u64.to_le_bytes());
        img[p2 + 16..p2 + 20].copy_from_slice(&1024u32.to_le_bytes());
        img[p2 + 32..p2 + 34].copy_from_slice(&42u16.to_le_bytes()); // vram_load_order[0] = 42

        let mut engram_sha = [0u8; 32];
        engram_sha[0] = 0x17;
        engram_sha[31] = 0x74;
        img[0x190..0x1B0].copy_from_slice(&engram_sha);

        let mut path = std::env::temp_dir();
        path.push(format!("ti_format_test_{}.strata", std::process::id()));
        std::fs::write(&path, &img).unwrap();

        let sf = StrataFile::open(&path);
        let _ = std::fs::remove_file(&path);
        let sf = sf.expect("open synthetic strata");
        assert_eq!(sf.header().format_minor(), 1);
        assert_eq!(sf.header().profile, StrataProfile::Tiered);
        assert_eq!(sf.header().engram_shard_sha256, engram_sha);
        assert_eq!(sf.manifest_json(), br#"{"hello":"strata"}"#);
        assert_eq!(sf.experts().len(), 1);
        assert_eq!(sf.experts()[0].expert_id, 7);
        assert_eq!(sf.experts()[0].body_bytes, 1024);
        assert_eq!(sf.vram_load_order(), &[42]);
    }
}
