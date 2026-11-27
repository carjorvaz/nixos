//! `dfly2`: DFlash2 (`model.dfly_layers.*`, 87 tensors, 422.41 MiB) speculative draft decoder.
//!
//! Matches `Strata` (`hy4_dfly2.hip.h`) exactly:
//! - 5 draft decoder layers (`q_lora=1024`, `NH=32`, `inter=9216`, unclamped SwiGLU)
//! - Attends over target DSA KV caches at layers `[25, 29, 33, 37, 41]` (`0..anchor_pos-1`)
//!   plus causal draft KV rows (`anchor_pos..=anchor_pos+K`) through draft `kv_b_proj`
//! - `mtp_fusion` at slot 0 (`enorm` + `hnorm` -> `eh_proj` -> `* gate`)
//! - Autoregressive `hidden_correction` + `confidence_head` (`j = 1..=K`, `KMAX = 7`, `BMAX = 8`)

use std::collections::HashMap;

use ti_cuda::{CudaBuffer, CudaPinnedBuffer};
use ti_format::WeightFormat;

pub const DFLY_NUM_LAYERS: usize = 5;
pub const DFLY_TARGET_KV_LAYERS: [usize; DFLY_NUM_LAYERS] = [25, 29, 33, 37, 41];
pub const DFLY_NH: usize = 32;
pub const DFLY_Q_LORA: usize = 1024;
pub const DFLY_MLP_INTER: usize = 9216;
pub const DFLY_HIDDEN: usize = 3072;
pub const DFLY_MASK_ID: i32 = 120009;
pub const DFLY_KMAX: usize = 7;
pub const DFLY_BMAX: usize = 8;
pub const DFLY_DEFAULT_MAX_K: usize = 3;
pub const DFLY_TOPN_CANDS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DraftMode {
    #[default]
    Off,
    Dfly2,
}

impl DraftMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "dfly2" | "dflash2" => Ok(Self::Dfly2),
            other => Err(format!("unknown --draft mode '{other}' (expected off|dfly2)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Dfly2 => "dfly2",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DevTensorDesc {
    pub dev_ptr: u64,
    pub bytes: usize,
    pub format: WeightFormat,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy)]
pub struct DflyLayerDevHandles {
    pub input_norm_ptr: u64,
    pub post_attn_norm_ptr: u64,
    pub q_a: DevTensorDesc,
    pub q_a_norm_ptr: u64,
    pub q_b: DevTensorDesc,
    pub kv_a: DevTensorDesc,
    pub kv_a_norm_ptr: u64,
    pub kv_b: DevTensorDesc,
    pub kv_b_code: i32,
    pub linear_gate: DevTensorDesc,
    pub o_proj: DevTensorDesc,
    pub post_proj_norm_ptr: u64,
    pub sinks_ptr: u64,
    pub mlp_gate: DevTensorDesc,
    pub mlp_up: DevTensorDesc,
    pub mlp_down: DevTensorDesc,
}

pub struct DflyDevState {
    pub _d_weights: CudaBuffer,
    pub vram_bytes: usize,
    pub mtp_enorm_ptr: u64,
    pub mtp_hnorm_ptr: u64,
    pub mtp_eh_proj: DevTensorDesc,
    pub mtp_gate_ptr: u64,
    pub layers: [DflyLayerDevHandles; DFLY_NUM_LAYERS],
    pub final_norm_ptr: u64,
    pub hc_hidden_norm_ptr: u64,
    pub hc_embed_norm_ptr: u64,
    pub hc_gate: DevTensorDesc,
    pub hc_up: DevTensorDesc,
    pub hc_down: DevTensorDesc,
    pub conf_w_ptr: u64,
    pub conf_b_ptr: u64,

    // Scratchpads
    pub d_h: CudaBuffer,
    pub d_hf: CudaBuffer,
    pub d_hcin: CudaBuffer,
    pub d_ec: CudaBuffer,
    pub d_hcorr: CudaBuffer,
    pub d_draft_kv: CudaBuffer,
    pub d_draft_slots: CudaBuffer,
    pub d_conf: CudaBuffer,
    pub d_h_slots: CudaBuffer,
    pub has_hidden: Vec<bool>,

    // SWA speculative rollback backup (`n_swa_layers * DFLY_KMAX * slot_bytes`)
    pub d_swa_backup: CudaBuffer,
    pub d_swa_snap_slots: CudaBuffer,

    // L8 candidate shortlist buffers (`DFLY_KMAX * DFLY_TOPN_CANDS`)
    pub d_cand: CudaBuffer,
    pub d_cscore: CudaBuffer,
    pub h_cand: CudaPinnedBuffer,
    pub h_cscore: CudaPinnedBuffer,
}

pub fn dfly_tensor_candidates(layer_idx: usize, suffix: &str) -> [String; 2] {
    [
        format!("model.dfly_layers.{layer_idx}.{suffix}"),
        format!("model.dfly_layers.layers.{layer_idx}.{suffix}"),
    ]
}

pub fn resolve_dfly_tensor<'a, T: Copy>(
    map: &'a HashMap<String, T>,
    candidates: &[&str],
) -> Result<T, String> {
    for &c in candidates {
        if let Some(&v) = map.get(c) {
            return Ok(v);
        }
    }
    Err(format!(
        "missing DFly2 tensor (tried {:?})",
        candidates
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dfly2_constants_and_draft_mode_parse() {
        assert_eq!(DFLY_TARGET_KV_LAYERS, [25, 29, 33, 37, 41]);
        assert_eq!(DFLY_MASK_ID, 120009);
        assert_eq!(DFLY_KMAX, 7);
        assert_eq!(DFLY_BMAX, 8);
        assert_eq!(DraftMode::parse("off").unwrap(), DraftMode::Off);
        assert_eq!(DraftMode::parse("DFLY2").unwrap(), DraftMode::Dfly2);
        assert!(DraftMode::parse("invalid").is_err());
    }

    #[test]
    fn dfly2_tensor_resolution_handles_canonical_names() {
        let mut map = HashMap::new();
        map.insert("model.dfly_layers.0.input_layernorm.weight".to_string(), 42usize);
        let cands = dfly_tensor_candidates(0, "input_layernorm.weight");
        let refs = [cands[0].as_str(), cands[1].as_str()];
        assert_eq!(resolve_dfly_tensor(&map, &refs).unwrap(), 42);
    }
}
