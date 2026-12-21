//! Echo Return Loss (ERL) computation for the adaptive FIR filter.
//!
//! The ERL is the sum of the partition frequency responses (H2) across all
//! partitions.
//!
//! Ported from
//! `modules/audio_processing/aec3/adaptive_fir_filter_erl.h/cc`.

use crate::core::aec3::common::{FFT_LENGTH_BY_2, FFT_LENGTH_BY_2_PLUS_1};
use crate::core::simd::SimdBackend;

/// Computes the Echo Return Loss (ERL) from the partition frequency responses.
///
/// The ERL is the element-wise sum across all partitions: erl[k] = sum_p H2[p][k].
pub(crate) fn compute_erl(
    backend: SimdBackend,
    h2: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    erl: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
) {
    erl.fill(0.0);
    for h2_j in h2 {
        // Vectorized: elementwise accumulate for bins [0..64]
        backend.elementwise_accumulate(&h2_j[..FFT_LENGTH_BY_2], &mut erl[..FFT_LENGTH_BY_2]);
        // Scalar tail: bin 64 (Nyquist)
        erl[FFT_LENGTH_BY_2] += h2_j[FFT_LENGTH_BY_2];
    }
}
