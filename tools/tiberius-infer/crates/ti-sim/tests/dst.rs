#![forbid(unsafe_code)]

use ti_sim::harness::SimConfig;
use ti_sim::{dsv41_dst, kv_dst, protocol_dst, qwen4_dst, sched_dst};

#[test]
fn dst_kv_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = kv_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_sched_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = sched_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_dsv41_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = dsv41_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_protocol_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = protocol_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_qwen4_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = qwen4_dst::run(&cfg) {
        panic!("{err}");
    }
}
