//! Pinned throughput & parity benchmark for `sonora_gedk`.
//!
//! Default mode (no args): runs all 4 benchmarks and prints summary lines.
//! Single-round mode (`--bench <name>`): runs warmup + 1 measured round for `<name>`
//! and prints `RESULT <name> <ns_per_round> <ops_per_round> <ns_per_op>`.
//! Parity mode (`--parity`): runs all frozen oracle fixtures, verifies 0 ULP parity,
//! and prints `PARITY_FNV1A <hex16>`.

use std::env;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use sonora_gedk::{
    APM_FRAME_LEN, OOURA_FFT_SIZE, SonoraApm, ooura_128_batch, ooura_128_forward,
    ooura_128_inverse, process_apm_stream,
};

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "unaligned f32 bin {}", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn fnv1a_slice(mut h: u64, data: &[f32]) -> u64 {
    for &v in data {
        assert!(v.is_finite(), "non-finite output in parity check: {v}");
        let norm = if v == 0.0 { 0.0_f32 } else { v };
        for b in norm.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn verify_exact_0ulp(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{name}[{i}]: non-finite ({a} vs {e})"
        );
        if a != e {
            panic!(
                "{name}[{i}]: exceeded 0 ULP (actual={a:e} [0x{:08x}] vs expected={e:e} [0x{:08x}])",
                a.to_bits(),
                e.to_bits()
            );
        }
    }
}

fn run_parity_hash(oracle_root: &Path) -> u64 {
    let inputs = oracle_root.join("inputs");
    let golden = oracle_root.join("golden");
    let mut h: u64 = 0xcbf29ce484222325;

    let ooura_in = read_f32_bin(&inputs.join("ooura_128.f32.bin"));
    let ooura_fwd_exp = read_f32_bin(&golden.join("ooura_128_fwd.f32.bin"));
    let ooura_inv_exp = read_f32_bin(&golden.join("ooura_128_inv.f32.bin"));
    let mut fwd = vec![0.0_f32; ooura_in.len()];
    let mut inv = vec![0.0_f32; ooura_in.len()];
    ooura_128_batch(&ooura_in, &mut fwd, &mut inv);
    verify_exact_0ulp("ooura_128_fwd", &fwd, &ooura_fwd_exp);
    verify_exact_0ulp("ooura_128_inv", &inv, &ooura_inv_exp);
    h = fnv1a_slice(h, &fwd);
    h = fnv1a_slice(h, &inv);

    for name in ["apm_silence_32f", "apm_impulse_32f", "apm_aec3_ns_200f"] {
        let ren = read_f32_bin(&inputs.join(format!("{name}_render.f32.bin")));
        let cap = read_f32_bin(&inputs.join(format!("{name}_capture.f32.bin")));
        let exp = read_f32_bin(&golden.join(format!("{name}_out.f32.bin")));
        let mut out = vec![0.0_f32; cap.len()];
        process_apm_stream(&ren, &cap, &mut out);
        verify_exact_0ulp(name, &out, &exp);
        h = fnv1a_slice(h, &out);
    }

    h
}

fn percentile_ns(samples: &mut [u128], pct: f64) -> f64 {
    samples.sort_unstable();
    let idx = ((samples.len() - 1) as f64 * pct).round() as usize;
    samples[idx] as f64
}

fn report(name: &str, mut samples_ns: Vec<u128>, ops_per_round: usize) {
    let median_ns = percentile_ns(&mut samples_ns, 0.50);
    let p99_ns = percentile_ns(&mut samples_ns, 0.99);
    let per_op_ns = median_ns / ops_per_round as f64;
    let ops_per_s = 1e9 / per_op_ns;
    println!(
        "{name:24} | rounds={:3} | median={median_ns:10.1} ns/round | p99={p99_ns:10.1} ns/round | per_op={per_op_ns:8.1} ns | throughput={ops_per_s:10.1} frames/s",
        samples_ns.len()
    );
}

fn measure_ooura_fwd(ooura_in: &[f32], iters: usize) -> u128 {
    let ooura_frames = ooura_in.len() / OOURA_FFT_SIZE;
    let mut blk = [0.0f32; OOURA_FFT_SIZE];
    let t0 = Instant::now();
    for it in 0..iters {
        let f = it % ooura_frames;
        let s = f * OOURA_FFT_SIZE;
        blk.copy_from_slice(&ooura_in[s..s + OOURA_FFT_SIZE]);
        ooura_128_forward(black_box(&mut blk));
        black_box(&blk);
    }
    t0.elapsed().as_nanos()
}

fn measure_ooura_inv(ooura_in: &[f32], iters: usize) -> u128 {
    let ooura_frames = ooura_in.len() / OOURA_FFT_SIZE;
    let mut blk = [0.0f32; OOURA_FFT_SIZE];
    let t0 = Instant::now();
    for it in 0..iters {
        let f = it % ooura_frames;
        let s = f * OOURA_FFT_SIZE;
        blk.copy_from_slice(&ooura_in[s..s + OOURA_FFT_SIZE]);
        ooura_128_inverse(black_box(&mut blk));
        black_box(&blk);
    }
    t0.elapsed().as_nanos()
}

fn measure_ooura_fwd_inv(ooura_in: &[f32], iters: usize) -> u128 {
    let ooura_frames = ooura_in.len() / OOURA_FFT_SIZE;
    let mut blk = [0.0f32; OOURA_FFT_SIZE];
    let t0 = Instant::now();
    for it in 0..iters {
        let f = it % ooura_frames;
        let s = f * OOURA_FFT_SIZE;
        blk.copy_from_slice(&ooura_in[s..s + OOURA_FFT_SIZE]);
        ooura_128_forward(black_box(&mut blk));
        ooura_128_inverse(black_box(&mut blk));
        black_box(&blk);
    }
    t0.elapsed().as_nanos()
}

fn measure_apm_200f(apm: &mut SonoraApm, apm_render: &[f32], apm_capture: &[f32]) -> u128 {
    let apm_frames = apm_render.len() / APM_FRAME_LEN;
    let mut r_frame = [0.0f32; APM_FRAME_LEN];
    let mut c_frame = [0.0f32; APM_FRAME_LEN];
    let mut o_frame = [0.0f32; APM_FRAME_LEN];
    let t0 = Instant::now();
    for f in 0..apm_frames {
        let s = f * APM_FRAME_LEN;
        r_frame.copy_from_slice(&apm_render[s..s + APM_FRAME_LEN]);
        c_frame.copy_from_slice(&apm_capture[s..s + APM_FRAME_LEN]);
        apm.process_render_frame(black_box(&r_frame));
        apm.process_capture_frame(black_box(&c_frame), black_box(&mut o_frame));
        black_box(&o_frame);
    }
    t0.elapsed().as_nanos()
}

fn main() {
    let oracle_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle");
    let oracle_dir = oracle_root.join("inputs");
    let args: Vec<String> = env::args().collect();

    if args.iter().any(|a| a == "--parity") {
        let h = run_parity_hash(&oracle_root);
        println!("PARITY_FNV1A {h:016x}");
        return;
    }

    let ooura_in = read_f32_bin(&oracle_dir.join("ooura_128.f32.bin"));
    let apm_render = read_f32_bin(&oracle_dir.join("apm_aec3_ns_200f_render.f32.bin"));
    let apm_capture = read_f32_bin(&oracle_dir.join("apm_aec3_ns_200f_capture.f32.bin"));
    let apm_frames = apm_render.len() / APM_FRAME_LEN;

    if let Some(pos) = args.iter().position(|a| a == "--bench") {
        let name = args
            .get(pos + 1)
            .expect("--bench requires a benchmark name");
        let ooura_iters = 4096usize;
        match name.as_str() {
            "ooura_128_fwd" => {
                for _ in 0..8 {
                    black_box(measure_ooura_fwd(&ooura_in, ooura_iters));
                }
                let dt = measure_ooura_fwd(&ooura_in, ooura_iters);
                println!(
                    "RESULT {name} {dt} {ooura_iters} {:.6}",
                    dt as f64 / ooura_iters as f64
                );
            }
            "ooura_128_inv" => {
                for _ in 0..8 {
                    black_box(measure_ooura_inv(&ooura_in, ooura_iters));
                }
                let dt = measure_ooura_inv(&ooura_in, ooura_iters);
                println!(
                    "RESULT {name} {dt} {ooura_iters} {:.6}",
                    dt as f64 / ooura_iters as f64
                );
            }
            "ooura_128_fwd_inv" => {
                for _ in 0..8 {
                    black_box(measure_ooura_fwd_inv(&ooura_in, ooura_iters));
                }
                let dt = measure_ooura_fwd_inv(&ooura_in, ooura_iters);
                println!(
                    "RESULT {name} {dt} {ooura_iters} {:.6}",
                    dt as f64 / ooura_iters as f64
                );
            }
            "apm_aec3_ns_200f" => {
                let mut apm = SonoraApm::new_16khz_mono_aec3_ns_high();
                for _ in 0..3 {
                    black_box(measure_apm_200f(&mut apm, &apm_render, &apm_capture));
                }
                let dt = measure_apm_200f(&mut apm, &apm_render, &apm_capture);
                println!(
                    "RESULT {name} {dt} {apm_frames} {:.6}",
                    dt as f64 / apm_frames as f64
                );
            }
            other => panic!("unknown benchmark: {other}"),
        }
        return;
    }

    let ooura_iters = 512usize;
    let warmup = 15usize;
    let rounds = 61usize;

    {
        let mut samples = Vec::with_capacity(rounds);
        for r in 0..(warmup + rounds) {
            let dt = measure_ooura_fwd(&ooura_in, ooura_iters);
            if r >= warmup {
                samples.push(dt);
            }
        }
        report("ooura_128_fwd", samples, ooura_iters);
    }

    {
        let mut samples = Vec::with_capacity(rounds);
        for r in 0..(warmup + rounds) {
            let dt = measure_ooura_inv(&ooura_in, ooura_iters);
            if r >= warmup {
                samples.push(dt);
            }
        }
        report("ooura_128_inv", samples, ooura_iters);
    }

    {
        let mut samples = Vec::with_capacity(rounds);
        for r in 0..(warmup + rounds) {
            let dt = measure_ooura_fwd_inv(&ooura_in, ooura_iters);
            if r >= warmup {
                samples.push(dt);
            }
        }
        report("ooura_128_fwd_inv", samples, ooura_iters);
    }

    {
        let mut apm = SonoraApm::new_16khz_mono_aec3_ns_high();
        let apm_warmup = 5usize;
        let apm_rounds = 31usize;
        let mut samples = Vec::with_capacity(apm_rounds);
        for r in 0..(apm_warmup + apm_rounds) {
            let dt = measure_apm_200f(&mut apm, &apm_render, &apm_capture);
            if r >= apm_warmup {
                samples.push(dt);
            }
        }
        report("apm_aec3_ns_200f", samples, apm_frames);
    }
}
