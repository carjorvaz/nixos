use std::collections::BTreeMap;

use ti_cuda::{CudaGraphExec, CudaStream};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecodeGraphKey {
    pub slot_id: usize,
    pub layer: usize,
    pub phase: u8,
    pub batch_m: usize,
}

pub const PHASE_GDN_AND_ROUTE: u8 = 1;
pub const PHASE_OUTPUT_HEAD: u8 = 2;
pub const PHASE_FULL_RESIDENT_STEP: u8 = 3;
pub const PHASE_QSA_PRE: u8 = 4;
pub const PHASE_QSA_POST: u8 = 5;
pub const PHASE_SHEXP: u8 = 6;
pub const PHASE_WHOLE_TOKEN_DOORBELL: u8 = 7;
pub const PHASE_FULL_RESIDENT_VERIFY: u8 = 8;
pub const PHASE_MTP_DRAFT: u8 = 9;
pub const PHASE_WHOLE_TOKEN_DOORBELL_MT: u8 = 10;
pub const PHASE_DFLASH2_DRAFT: u8 = 11;
pub const PHASE_SPEC_GDN_REPLAY: u8 = 12;
pub const PHASE_BATCH_SEGS_DOORBELL: u8 = 13;
pub const PHASE_BATCH_SEGS_FULL_RES: u8 = 14;
pub const PHASE_FLAG_SPEC_REPLAY: u8 = 0x40;
pub const PHASE_FLAG_DFLASH2_TAPS: u8 = 0x80;

pub struct DecodeGraphs {
    entries: BTreeMap<DecodeGraphKey, CudaGraphExec>,
}

impl Default for DecodeGraphs {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeGraphs {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn get(&self, key: &DecodeGraphKey) -> Option<&CudaGraphExec> {
        self.entries.get(key)
    }

    pub fn insert(&mut self, key: DecodeGraphKey, exec: CudaGraphExec) {
        self.entries.insert(key, exec);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn capture_and_run<F>(
        &mut self,
        key: DecodeGraphKey,
        stream: &CudaStream,
        mut record_fn: F,
    ) -> Result<(), String>
    where
        F: FnMut(&CudaStream) -> Result<(), String>,
    {
        if let Some(exec) = self.entries.get(&key) {
            return exec.launch(stream);
        }
        stream.begin_capture()?;
        if let Err(e) = record_fn(stream) {
            let _ = stream.end_capture_instantiate();
            return Err(e);
        }
        let exec = stream.end_capture_instantiate()?;
        exec.launch(stream)?;
        self.entries.insert(key, exec);
        Ok(())
    }
}
