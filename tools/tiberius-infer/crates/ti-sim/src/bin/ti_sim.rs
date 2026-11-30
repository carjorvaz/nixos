#![forbid(unsafe_code)]

use std::process::ExitCode;

use ti_sim::harness::{parse_seed_str, SimConfig, BASE_SEED_OFFSET, DEFAULT_SEEDS, DEFAULT_TICKS};
use ti_sim::{run_suite, SUITE_NAMES};

fn print_usage() {
    println!("Usage: ti-sim [OPTIONS]");
    println!("  --suite <name>       Suite to run (default: all)");
    println!("  --seed <u64|0xhex>   Replay one exact seed deterministically");
    println!("  --seeds <N>          Number of seeds to run (default: {DEFAULT_SEEDS})");
    println!("  --base-seed <u64>    Starting seed for multi-seed runs");
    println!("  --ticks <N>          Virtual ticks per seed (default: {DEFAULT_TICKS})");
    println!("  --stress             Run heavyweight scenarios on all seeds");
    println!("  --list               List available suites");
    println!("  -h, --help           Show this help");
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut suite = String::from("all");
    let mut single_seed: Option<u64> = None;
    let mut seeds_count: Option<usize> = None;
    let mut base_seed: Option<u64> = None;
    let mut ticks: Option<u64> = None;
    let mut stress = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            "--list" => {
                for name in SUITE_NAMES {
                    println!("{name}");
                }
                return ExitCode::SUCCESS;
            }
            "--stress" => {
                stress = true;
                i += 1;
            }
            "--suite" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --suite");
                    return ExitCode::from(2);
                };
                suite = v.clone();
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --seed");
                    return ExitCode::from(2);
                };
                match parse_seed_str(v) {
                    Some(s) => single_seed = Some(s),
                    None => {
                        eprintln!("invalid --seed value: {v}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--seeds" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --seeds");
                    return ExitCode::from(2);
                };
                match v.parse::<usize>() {
                    Ok(n) if n > 0 => seeds_count = Some(n),
                    _ => {
                        eprintln!("invalid --seeds value: {v}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--base-seed" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --base-seed");
                    return ExitCode::from(2);
                };
                match parse_seed_str(v) {
                    Some(s) => base_seed = Some(s),
                    None => {
                        eprintln!("invalid --base-seed value: {v}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--ticks" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --ticks");
                    return ExitCode::from(2);
                };
                match v.parse::<u64>() {
                    Ok(n) if n > 0 => ticks = Some(n),
                    _ => {
                        eprintln!("invalid --ticks value: {v}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    let env_cfg = SimConfig::from_env();
    let cfg = if let Some(s) = single_seed {
        SimConfig::single_seed(s, ticks.unwrap_or(env_cfg.ticks))
    } else if seeds_count.is_some() || base_seed.is_some() || ticks.is_some() || stress {
        let b = base_seed.unwrap_or(BASE_SEED_OFFSET + 1);
        let n = seeds_count.unwrap_or(env_cfg.seeds.len());
        let t = ticks.unwrap_or(env_cfg.ticks);
        SimConfig::multi_seed(b, n, t, stress)
    } else {
        env_cfg
    };

    match run_suite(&suite, &cfg) {
        Ok(reports) => {
            let mut total_checks = 0u64;
            let mut total_ticks = 0u64;
            for r in &reports {
                total_checks += r.checks_passed;
                total_ticks += r.ticks_total;
                println!(
                    "PASS suite={} seeds={} ticks={} checks={}",
                    r.suite, r.seeds_run, r.ticks_total, r.checks_passed
                );
            }
            println!(
                "TI_SIM_OK suites={} seeds={} ticks={} checks={}",
                reports.len(),
                cfg.seeds.len(),
                total_ticks,
                total_checks
            );
            ExitCode::SUCCESS
        }
        Err(failure) => {
            eprintln!("{failure}");
            ExitCode::FAILURE
        }
    }
}
