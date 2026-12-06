#![forbid(unsafe_code)]

use ti_sim::harness::SimConfig;
use ti_sim::{diff_cpu, diff_dsv41, diff_engram, diff_hy4, diff_qwen4, diff_roofline_cuda};

#[test]
fn diff_cpu_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_cpu::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_dsv41_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_dsv41::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_engram_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_engram::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_hy4_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_hy4::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_roofline_cuda_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_roofline_cuda::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_qwen4_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_qwen4::run(&cfg) {
        panic!("{err}");
    }
}
