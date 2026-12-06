#![forbid(unsafe_code)]

pub mod diff_cpu;
pub mod diff_dsv41;
pub mod diff_engram;
pub mod diff_hy4;
pub mod diff_qwen4;
pub mod diff_roofline_cuda;
pub mod diff_suite;
pub mod dsv41_dst;
pub mod harness;
pub mod kv_dst;
pub mod protocol_dst;
pub mod qwen4_dst;
pub mod sched_dst;

use harness::{SimConfig, SimFailure, SimReport};

pub const SUITE_NAMES: &[&str] = &[
    "all",
    "dst",
    "diff",
    "kv_dst",
    "sched_dst",
    "dsv41_dst",
    "qwen4_dst",
    "protocol_dst",
    "diff_suite",
    "diff_cpu",
    "diff_dsv41",
    "diff_engram",
    "diff_hy4",
    "diff_qwen4",
    "diff_roofline_cuda",
];

pub fn run_dst(cfg: &SimConfig) -> Result<Vec<SimReport>, SimFailure> {
    Ok(vec![
        kv_dst::run(cfg)?,
        sched_dst::run(cfg)?,
        dsv41_dst::run(cfg)?,
        qwen4_dst::run(cfg)?,
        protocol_dst::run(cfg)?,
    ])
}

pub fn run_suite(name: &str, cfg: &SimConfig) -> Result<Vec<SimReport>, SimFailure> {
    match name {
        "all" => {
            let mut out = run_dst(cfg)?;
            out.extend(diff_suite::run(cfg)?);
            Ok(out)
        }
        "dst" => run_dst(cfg),
        "diff" | "diff_suite" => diff_suite::run(cfg),
        "kv_dst" => Ok(vec![kv_dst::run(cfg)?]),
        "sched_dst" => Ok(vec![sched_dst::run(cfg)?]),
        "dsv41_dst" => Ok(vec![dsv41_dst::run(cfg)?]),
        "qwen4_dst" => Ok(vec![qwen4_dst::run(cfg)?]),
        "protocol_dst" => Ok(vec![protocol_dst::run(cfg)?]),
        "diff_cpu" => Ok(vec![diff_cpu::run(cfg)?]),
        "diff_dsv41" => Ok(vec![diff_dsv41::run(cfg)?]),
        "diff_engram" => Ok(vec![diff_engram::run(cfg)?]),
        "diff_hy4" => Ok(vec![diff_hy4::run(cfg)?]),
        "diff_qwen4" => Ok(vec![diff_qwen4::run(cfg)?]),
        "diff_roofline_cuda" => Ok(vec![diff_roofline_cuda::run(cfg)?]),
        other => Err(SimFailure::new(
            "ti_sim",
            "cli_dispatch",
            cfg.seeds.first().copied().unwrap_or(0),
            0,
            "unknown suite name",
            format!("unknown suite '{other}'; valid suites: {:?}", SUITE_NAMES),
        )),
    }
}
