use crate::harness::{SimConfig, SimFailure, SimReport};
use crate::{diff_cpu, diff_dsv41, diff_engram, diff_hy4, diff_qwen4, diff_roofline_cuda};

pub fn run(cfg: &SimConfig) -> Result<Vec<SimReport>, SimFailure> {
    let mut reports = Vec::with_capacity(6);
    reports.push(diff_cpu::run(cfg)?);
    reports.push(diff_dsv41::run(cfg)?);
    reports.push(diff_engram::run(cfg)?);
    reports.push(diff_hy4::run(cfg)?);
    reports.push(diff_qwen4::run(cfg)?);
    reports.push(diff_roofline_cuda::run(cfg)?);
    Ok(reports)
}
