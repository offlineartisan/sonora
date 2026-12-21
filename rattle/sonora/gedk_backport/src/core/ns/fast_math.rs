//! Fast math approximations for the noise suppressor.
//!
//! These are intentionally approximate — they trade precision for speed.
//! The specific approximation methods must match the C++ implementation
//! exactly for bit-reproducible noise suppression output.
//!
//! C++ source: `webrtc/modules/audio_processing/ns/fast_math.cc`

/// Fast log base 2 approximation using IEEE 754 float bit tricks.
///
/// Extracts the exponent from the float representation and uses it
/// as a rough log2 estimate. Accuracy is ~1% for typical inputs.
///
/// # Panics
///
/// Debug-asserts that `x > 0.0`.
fn fast_log2f(x: f32) -> f32 {
    debug_assert!(x > 0.0);
    // Reinterpret float bits as u32, convert to float, scale by 1/2^23,
    // and subtract bias to get approximate log2.
    let bits = x.to_bits();
    let out = bits as f32;
    out * 1.192_092_9e-7 - 126.942_695 // 1/2^23, bias
}

/// Fast square root approximation.
///
/// Currently delegates to `f32::sqrt()`.
pub(crate) fn sqrt_fast_approximation(f: f32) -> f32 {
    f.sqrt()
}

/// Fast natural log approximation: `ln(x) ≈ log2(x) * ln(2)`.
pub(crate) fn log_approximation(x: f32) -> f32 {
    use core::f32::consts::LN_2;
    fast_log2f(x) * LN_2
}

/// Batch natural log approximation.
pub(crate) fn log_approximation_batch(x: &[f32], y: &mut [f32]) {
    for (xi, yi) in x.iter().zip(y.iter_mut()) {
        *yi = log_approximation(*xi);
    }
}

/// Fast 2^x approximation.
///
/// Currently delegates to `f32::exp2()`.
pub(crate) fn pow2_approximation(p: f32) -> f32 {
    p.exp2()
}

/// Fast x^p approximation: `x^p = 2^(p * log2(x))`.
pub(crate) fn pow_approximation(x: f32, p: f32) -> f32 {
    pow2_approximation(p * fast_log2f(x))
}

/// Fast e^x approximation: `e^x = 10^(x * log10(e))`.
pub(crate) fn exp_approximation(x: f32) -> f32 {
    use core::f32::consts::LOG10_E;
    pow_approximation(10.0, x * LOG10_E)
}

/// Batch e^x approximation.
pub(crate) fn exp_approximation_batch(x: &[f32], y: &mut [f32]) {
    for (xi, yi) in x.iter().zip(y.iter_mut()) {
        *yi = exp_approximation(*xi);
    }
}

/// Batch e^(-x) approximation (sign-flipped exponent).
pub(crate) fn exp_approximation_sign_flip(x: &[f32], y: &mut [f32]) {
    for (xi, yi) in x.iter().zip(y.iter_mut()) {
        *yi = exp_approximation(-*xi);
    }
}
