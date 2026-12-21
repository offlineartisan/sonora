//! Circular buffer of `FftData` objects.
//!
//! Ported from `modules/audio_processing/aec3/fft_buffer.h/cc`.

use crate::core::aec3::circular_buffer::RingIndex;
#[cfg(not(feature = "orig_baseline"))]
use crate::core::aec3::common::FFT_LENGTH_BY_2_PLUS_1;
use crate::core::aec3::fft_data::FftData;

/// Circular buffer of per-channel `FftData` with read/write indices.
///
/// Each slot holds `num_channels` `FftData` structs.
#[derive(Debug)]
pub(crate) struct FftBuffer {
    pub index: RingIndex,
    /// `buffer[slot][channel]` — FFT data.
    pub buffer: Vec<Vec<FftData>>,
    /// Contiguous SoA mono mirror (`num_channels == 1`) eliminating double indirection.
    #[cfg(not(feature = "orig_baseline"))]
    pub mono_re: Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
    #[cfg(not(feature = "orig_baseline"))]
    pub mono_im: Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
}

impl FftBuffer {
    pub(crate) fn new(size: usize, num_channels: usize) -> Self {
        Self {
            index: RingIndex::new(size),
            buffer: vec![vec![FftData::default(); num_channels]; size],
            #[cfg(not(feature = "orig_baseline"))]
            mono_re: if num_channels == 1 {
                vec![[0.0; FFT_LENGTH_BY_2_PLUS_1]; size]
            } else {
                Vec::new()
            },
            #[cfg(not(feature = "orig_baseline"))]
            mono_im: if num_channels == 1 {
                vec![[0.0; FFT_LENGTH_BY_2_PLUS_1]; size]
            } else {
                Vec::new()
            },
        }
    }
}
