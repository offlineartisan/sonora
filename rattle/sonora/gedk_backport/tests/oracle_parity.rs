use std::path::Path;

use sonora_gedk::{ooura_128_batch, process_apm_stream};

fn oracle_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "unaligned f32 bin {}", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn ulp_distance_f32(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let to_ordered = |x: f32| -> u32 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    };
    to_ordered(a).abs_diff(to_ordered(b))
}

fn check_parity(name: &str, actual: &[f32], golden: &[f32]) -> (f32, u32, usize) {
    assert_eq!(actual.len(), golden.len(), "{name}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_ulp = 0u32;
    let mut non_finite = 0usize;
    let mut first_diff = None;

    for (i, (&a, &g)) in actual.iter().zip(golden.iter()).enumerate() {
        if !a.is_finite() {
            non_finite += 1;
            continue;
        }
        let abs = (a - g).abs();
        let ulp = ulp_distance_f32(a, g);
        if abs > max_abs {
            max_abs = abs;
        }
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        if ulp > 0 && first_diff.is_none() {
            first_diff = Some((i, a, g, abs, ulp));
        }
    }

    println!(
        "[parity] {name}: len={} max_abs={max_abs:e} max_ulp={max_ulp} non_finite={non_finite}",
        actual.len()
    );
    if let Some((i, a, g, abs, ulp)) = first_diff {
        println!("         first diff at [{i}]: actual={a:e} golden={g:e} abs={abs:e} ulp={ulp}");
    }
    (max_abs, max_ulp, non_finite)
}

#[test]
fn parity_ooura_128() {
    let root = oracle_root();
    let input = read_f32_bin(&root.join("inputs/ooura_128.f32.bin"));
    let golden_fwd = read_f32_bin(&root.join("golden/ooura_128_fwd.f32.bin"));
    let golden_inv = read_f32_bin(&root.join("golden/ooura_128_inv.f32.bin"));

    let mut fwd = vec![0.0f32; input.len()];
    let mut inv = vec![0.0f32; input.len()];
    ooura_128_batch(&input, &mut fwd, &mut inv);

    let (fwd_abs, fwd_ulp, fwd_nf) = check_parity("ooura_128_fwd", &fwd, &golden_fwd);
    let (inv_abs, inv_ulp, inv_nf) = check_parity("ooura_128_inv", &inv, &golden_inv);

    assert_eq!(fwd_nf, 0);
    assert_eq!(inv_nf, 0);
    assert_eq!(
        fwd_ulp, 0,
        "ooura_128_fwd exceeded 0 ULP (max_abs={fwd_abs:e})"
    );
    assert_eq!(
        inv_ulp, 0,
        "ooura_128_inv exceeded 0 ULP (max_abs={inv_abs:e})"
    );
}

fn run_apm_case(name: &str) {
    let root = oracle_root();
    let render = read_f32_bin(&root.join(format!("inputs/{name}_render.f32.bin")));
    let capture = read_f32_bin(&root.join(format!("inputs/{name}_capture.f32.bin")));
    let golden = read_f32_bin(&root.join(format!("golden/{name}_out.f32.bin")));

    let mut out = vec![0.0f32; capture.len()];
    process_apm_stream(&render, &capture, &mut out);

    let (max_abs, max_ulp, non_finite) = check_parity(name, &out, &golden);
    assert_eq!(non_finite, 0);
    assert_eq!(
        max_ulp, 0,
        "{name} exceeded 0 ULP (max_abs={max_abs:e}, max_ulp={max_ulp})"
    );
}

#[test]
fn parity_apm_aec3_ns_200f() {
    run_apm_case("apm_aec3_ns_200f");
}

#[test]
fn parity_apm_silence_32f() {
    run_apm_case("apm_silence_32f");
}

#[test]
fn parity_apm_impulse_32f() {
    run_apm_case("apm_impulse_32f");
}
