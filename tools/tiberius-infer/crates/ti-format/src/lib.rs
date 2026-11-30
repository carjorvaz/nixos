pub mod gguf;
pub mod json;
pub mod sha256;
pub mod zstd_dec;

use std::collections::BTreeMap;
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

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn read_arr32(b: &[u8], off: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&b[off..off + 32]);
    out
}

fn req_usize(obj: &JVal, key: &str) -> Result<usize, String> {
    let v = obj.req(key)?.as_i64()?;
    usize::try_from(v).map_err(|_| format!("manifest json: '{key}' negative or out of range ({v})"))
}

pub struct MmapFile {
    _file: File,
    ptr: *const u8,
    len: usize,
}

// SAFETY: MmapFile owns an immutable PROT_READ mapping backed by an open File and never mutates it.
unsafe impl Send for MmapFile {}
// SAFETY: Shared immutable reads into a PROT_READ mapping are safe across threads.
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
        // SAFETY: fd is open for reading and len > 0 matches file metadata length.
        let ptr = unsafe {
            mmap(core::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0)
        };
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
        // SAFETY: ptr is a valid non-null read-only mmap region of self.len bytes alive for &self.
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
        // SAFETY: off + bytes <= self.len was checked above against the live mapping length.
        Ok(unsafe { core::slice::from_raw_parts(self.ptr.add(off), bytes) })
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: ptr and len were returned by mmap and are unmapped exactly once on drop.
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
        assert!(b.len() >= 64);
        Self {
            file_offset: read_u64_le(b, 0),
            byte_length: read_u64_le(b, 8),
            sha256: read_arr32(b, 16),
            section_id: read_u32_le(b, 48),
            flags: read_u32_le(b, 52),
            reserved: read_u64_le(b, 56),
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
        assert!(b.len() >= 32);
        Self {
            expert_id: read_u16_le(b, 0),
            gu_code_id: b[2],
            dn_code_id: b[3],
            cluster_id: read_u16_le(b, 4),
            flags: read_u16_le(b, 6),
            body_offset: read_u64_le(b, 8),
            body_bytes: read_u32_le(b, 16),
            dn_offset: read_u32_le(b, 20),
            aux_offsets: [read_u32_le(b, 24), read_u32_le(b, 28)],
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
        let flags = read_u32_le(frame, 8);
        let profile = StrataProfile::from_u16(read_u16_le(frame, 12))?;
        let num_sections = read_u16_le(frame, 14);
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
        let engram_shard_sha256 = read_arr32(frame, 0x190);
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
    pub trunk_tensors: BTreeMap<String, TrunkTensor>,
    pub chat_template: Option<String>,
    pub tokenizer_json: Option<String>,
}

pub fn parse_engram_cfg_json(json_bytes: &[u8]) -> Result<EngramCfg, String> {
    let root = parse_json(json_bytes, false)?;
    let em = root.get("engram_meta").unwrap_or(&root);
    parse_engram_cfg_val(em)
}

fn parse_engram_cfg_val(em: &JVal) -> Result<EngramCfg, String> {
    let n_gram = req_usize(em, "ple_ngram_size")?;
    let n_head = req_usize(em, "ple_heads_per_ngram")?;
    let n_cols = n_gram.saturating_sub(1).saturating_mul(n_head);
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

pub fn parse_hy4_manifest_json(
    json_bytes: &[u8],
    keep_tokenizer: bool,
) -> Result<Hy4Manifest, String> {
    let man = parse_json(json_bytes, keep_tokenizer)?;
    let tc = man.req("config")?.req("text_config")?;

    let n_layers = req_usize(tc, "num_hidden_layers")?;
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
        hidden: req_usize(tc, "hidden_size")?,
        hc_mult: req_usize(tc, "hc_mult")?,
        vocab: req_usize(tc, "vocab_size")?,
        rms_eps: tc.req("rms_norm_eps")?.as_f64()? as f32,
        hc_eps: tc.req("hc_eps")?.as_f64()? as f32,
        hc_mag: tc.req("hc_magnitude")?.as_f64()? as f32,
        q_lora: req_usize(tc, "q_lora_rank")?,
        kv_lora: req_usize(tc, "kv_lora_rank")?,
        qk_nope: req_usize(tc, "qk_nope_head_dim")?,
        qk_rope: req_usize(tc, "qk_rope_head_dim")?,
        qk_head: req_usize(tc, "qk_head_dim")?,
        v_head: req_usize(tc, "v_head_dim")?,
        window: req_usize(tc, "sliding_window")?,
        kpool: req_usize(tc, "compressed_indexer_compress_ratio")?,
        index_topk: req_usize(tc, "index_topk")?,
        n_idx_head: req_usize(tc, "compressed_indexer_num_attention_heads")?,
        idx_dim: req_usize(tc, "compressed_indexer_head_dim")?,
        swiglu_limit: tc.req("swiglu_limit")?.as_f64()? as f32,
        routed_scale: tc.req("routed_scaling_factor")?.as_f64()? as f32,
        n_experts: req_usize(tc, "n_routed_experts")?,
        top_k: req_usize(tc, "num_experts_per_tok")?,
        heads_sparse: req_usize(tc, "num_attention_heads")?,
        heads_swa: req_usize(tc, "swa_num_attention_heads")?,
        theta_sparse,
        theta_swa,
        is_swa,
        bos: tc.req("bos_token_id")?.as_i64()? as i32,
        eos: tc.req("eos_token_id")?.as_i64()? as i32,
    };

    let engram = parse_engram_cfg_val(man.req("engram_meta")?)?;

    let tt_arr = man.req("trunk_tensors")?.as_arr()?;
    let mut trunk_tensors = BTreeMap::new();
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

pub struct StrataFile {
    mmap: MmapFile,
    header: StrataHeader,
    manifest_json: Vec<u8>,
    experts: Vec<StrataExpertEntry>,
    vram_load_order: Vec<u16>,
}

impl StrataFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)
            .map_err(|e| format!("failed opening {}: {e}", path.display()))?;
        let header = StrataHeader::parse(mmap.as_bytes())?;

        let s0_sec = header.sections[0];
        let manifest_json = if s0_sec.byte_length > 0 {
            let len = usize::try_from(s0_sec.byte_length)
                .map_err(|_| "Section 0 byte_length overflows usize".to_string())?;
            let raw = mmap.slice(s0_sec.file_offset, len)?;
            zstd_dec::decompress_zstd(raw)?
        } else {
            Vec::new()
        };

        let mut experts = Vec::new();
        let mut vram_load_order = Vec::new();
        let s3_sec = header.sections[3];
        if s3_sec.byte_length > 0 {
            let len = usize::try_from(s3_sec.byte_length)
                .map_err(|_| "Section 3 byte_length overflows usize".to_string())?;
            let s3 = mmap.slice(s3_sec.file_offset, len)?;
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
        let len = usize::try_from(sec.byte_length)
            .map_err(|_| format!("section {section_id} byte_length overflows usize"))?;
        self.mmap.slice(sec.file_offset, len)
    }

    pub fn verify_section_sha256(&self, section_id: usize) -> Result<([u8; 32], bool), String> {
        if section_id >= STRATA_NUM_SECTIONS {
            return Err(format!("invalid section_id {section_id}"));
        }
        let sec = self.header.sections[section_id];
        let bytes = if self.header.profile == StrataProfile::EngramShard && section_id == 4 {
            let off = usize::try_from(sec.file_offset)
                .map_err(|_| "Section 4 file_offset overflows usize".to_string())?;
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
