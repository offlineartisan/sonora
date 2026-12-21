//! Circular buffer of power spectra.
//!
//! Ported from `modules/audio_processing/aec3/spectrum_buffer.h/cc`.

use crate::core::aec3::circular_buffer::RingIndex;
use crate::core::aec3::common::FFT_LENGTH_BY_2_PLUS_1;

/// Circular buffer of per-channel power spectra with read/write indices.
///
/// Each slot holds `num_channels` spectra, each `FFT_LENGTH_BY_2_PLUS_1` bins.
#[derive(Debug)]
pub(crate) struct SpectrumBuffer {
    pub index: RingIndex,
    /// `buffer[slot][channel]` — power spectrum array.
    pub buffer: Vec<Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>>,
    /// Contiguous mono ring buffer (`num_channels == 1`) for zero-pointer-chase SIMD sums.
    #[cfg(not(feature = "orig_baseline"))]
    pub mono_buffer: Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
}

impl SpectrumBuffer {
    pub(crate) fn new(size: usize, num_channels: usize) -> Self {
        Self {
            index: RingIndex::new(size),
            buffer: vec![vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; num_channels]; size],
            #[cfg(not(feature = "orig_baseline"))]
            mono_buffer: if num_channels == 1 {
                vec![[0.0f32; FFT_LENGTH_BY_2_PLUS_1]; size]
            } else {
                Vec::new()
            },
        }
    }
}
