use std::collections::BTreeMap;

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

    pub d_swa_backup: CudaBuffer,
    pub d_swa_snap_slots: CudaBuffer,

    pub d_cand: CudaBuffer,
    pub d_cscore: CudaBuffer,
    pub h_cand: CudaPinnedBuffer,
    pub h_cscore: CudaPinnedBuffer,
    pub h_conf: CudaPinnedBuffer,
}

pub fn dfly_tensor_candidates(layer_idx: usize, suffix: &str) -> [String; 2] {
    [
        format!("model.dfly_layers.{layer_idx}.{suffix}"),
        format!("model.dfly_layers.layers.{layer_idx}.{suffix}"),
    ]
}

pub fn dfly_should_accept_conf(conf: f32, threshold: f32) -> bool {
    if !threshold.is_finite() || threshold <= 0.0 {
        return true;
    }
    conf.is_finite() && conf >= threshold
}

pub fn resolve_dfly_tensor<'a, T: Copy>(
    map: &'a BTreeMap<String, T>,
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
