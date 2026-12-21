//! Push-based wrapper around [`SincResampler`].
//!
//! Port of WebRTC's `PushSincResampler` — converts the pull-based
//! [`SincResampler`] into a push API suitable for streaming audio.
//!
//! # How it works
//!
//! The caller provides a complete input buffer and gets resampled output.
//! Internally, the first call performs a priming pass to fill the sinc
//! kernel delay line, ensuring subsequent calls produce correct output
//! with minimal latency (half-kernel delay rather than full-frame delay).
//!
//! # Example
//!
//! ```ignore
//! use crate::core::common_audio::push_sinc_resampler::PushSincResampler;
//!
//! // 48kHz → 16kHz, 10ms frames
//! let mut resampler = PushSincResampler::new(480, 160);
//! let input = vec![0.0_f32; 480];
//! let mut output = vec![0.0_f32; 160];
//! resampler.resample(&input, &mut output);
//! ```

use std::mem;

use crate::core::common_audio::audio_util;
use crate::core::common_audio::sinc_resampler::{
    KERNEL_SIZE, SincResampler, SincResamplerCallback,
};

/// A [`SincResamplerCallback`] that reads from a slice, providing silence
/// on the first call to prime the delay line.
struct SliceCallback<'a> {
    source: &'a [f32],
    first_pass: bool,
}

impl SincResamplerCallback for SliceCallback<'_> {
    fn run(&mut self, frames: usize, destination: &mut [f32]) {
        if self.first_pass {
            destination[..frames].fill(0.0);
            self.first_pass = false;
            return;
        }
        assert_eq!(
            self.source.len(),
            frames,
            "callback requested {frames} frames but source has {}",
            self.source.len()
        );
        destination[..frames].copy_from_slice(&self.source[..frames]);
    }
}

/// Push-based single-channel resampler.
///
/// Wraps [`SincResampler`] with automatic priming and a push-style API.
#[derive(Debug)]
pub struct PushSincResampler {
    resampler: SincResampler,
    /// Reusable buffer for i16→f32 source conversion.
    source_float_buffer: Vec<f32>,
    /// Reusable buffer for f32 destination in i16 path.
    dest_float_buffer: Vec<f32>,
    destination_frames: usize,
    first_pass: bool,
}

impl PushSincResampler {
    /// Create a new push resampler.
    ///
    /// - `source_frames`: number of input frames per call (e.g. 480 for 10ms at 48kHz)
    /// - `destination_frames`: number of output frames per call
    ///
    /// The sample rate ratio is inferred from `source_frames / destination_frames`.
    pub fn new(source_frames: usize, destination_frames: usize) -> Self {
        assert!(source_frames > 0);
        assert!(destination_frames > 0);
        let ratio = source_frames as f64 / destination_frames as f64;
        Self {
            resampler: SincResampler::new(ratio, source_frames),
            source_float_buffer: vec![0.0; source_frames],
            dest_float_buffer: Vec::new(),
            destination_frames,
            first_pass: true,
        }
    }

    /// Resample `f32` audio. Returns the number of output frames written
    /// (always equal to `destination_frames`).
    ///
    /// # Panics
    ///
    /// - `source.len()` must equal the `source_frames` given at construction.
    /// - `destination.len()` must be at least `destination_frames`.
    pub fn resample(&mut self, source: &[f32], destination: &mut [f32]) -> usize {
        assert_eq!(source.len(), self.resampler.request_frames());
        assert!(destination.len() >= self.destination_frames);

        let mut cb = SliceCallback {
            source,
            first_pass: self.first_pass,
        };

        // On the first pass, prime the SincResampler buffer so that all later
        // calls result in exactly one callback. ChunkSize() is the exact
        // output count that triggers a single Run() for `source_frames` input.
        if self.first_pass {
            let chunk = self.resampler.chunk_size();
            self.resampler.resample(chunk, destination, &mut cb);
        }

        self.resampler
            .resample(self.destination_frames, destination, &mut cb);

        if self.first_pass {
            self.first_pass = false;
        }

        self.destination_frames
    }

    /// Resample `i16` audio. Internally converts to float, resamples, and
    /// converts back. Returns the number of output frames written.
    ///
    /// # Panics
    ///
    /// - `source.len()` must equal the `source_frames` given at construction.
    /// - `destination.len()` must be at least `destination_frames`.
    pub fn resample_i16(&mut self, source: &[i16], destination: &mut [i16]) -> usize {
        assert_eq!(source.len(), self.resampler.request_frames());
        assert!(destination.len() >= self.destination_frames);

        // Convert i16 → f32 into reusable buffer (no allocation).
        for (d, &s) in self.source_float_buffer.iter_mut().zip(source) {
            *d = s as f32;
        }

        // Take dest buffer out to avoid double-borrow of self.
        let mut dest_buf = mem::take(&mut self.dest_float_buffer);
        if dest_buf.len() < self.destination_frames {
            dest_buf.resize(self.destination_frames, 0.0);
        }

        // Take source buffer out too — resample borrows &mut self.
        let source_buf = mem::take(&mut self.source_float_buffer);
        self.resample(&source_buf, &mut dest_buf);
        self.source_float_buffer = source_buf;

        audio_util::float_s16_to_s16_slice(
            &dest_buf[..self.destination_frames],
            &mut destination[..self.destination_frames],
        );

        self.dest_float_buffer = dest_buf;
        self.destination_frames
    }

    /// Algorithmic delay in seconds due to the sinc kernel.
    pub fn algorithmic_delay_seconds(source_rate_hz: u32) -> f32 {
        1.0 / source_rate_hz as f32 * KERNEL_SIZE as f32 / 2.0
    }

    /// Number of destination frames per call.
    pub fn destination_frames(&self) -> usize {
        self.destination_frames
    }
}
