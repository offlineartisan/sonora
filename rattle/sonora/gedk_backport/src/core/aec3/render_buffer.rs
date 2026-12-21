//! Render buffer providing access to block, spectrum, and FFT data.
//!
//! Ported from `modules/audio_processing/aec3/render_buffer.h/cc`.

use crate::core::aec3::block::Block;
use crate::core::aec3::block_buffer::BlockBuffer;
use crate::core::aec3::common::FFT_LENGTH_BY_2_PLUS_1;
use crate::core::aec3::fft_buffer::FftBuffer;
use crate::core::aec3::fft_data::FftData;
use crate::core::aec3::spectrum_buffer::SpectrumBuffer;

/// Provides a view into the render data buffers for the echo remover.
///
/// The C++ version takes raw pointers to externally owned buffers. In Rust,
/// we use lifetime-annotated references.
pub(crate) struct RenderBuffer<'a> {
    block_buffer: &'a BlockBuffer,
    spectrum_buffer: &'a SpectrumBuffer,
    fft_buffer: &'a FftBuffer,
    render_activity: bool,
}

impl<'a> RenderBuffer<'a> {
    pub(crate) fn new(
        block_buffer: &'a BlockBuffer,
        spectrum_buffer: &'a SpectrumBuffer,
        fft_buffer: &'a FftBuffer,
    ) -> Self {
        debug_assert_eq!(block_buffer.buffer.len(), fft_buffer.buffer.len());
        debug_assert_eq!(spectrum_buffer.buffer.len(), fft_buffer.buffer.len());
        debug_assert_eq!(spectrum_buffer.index.read, fft_buffer.index.read);
        debug_assert_eq!(spectrum_buffer.index.write, fft_buffer.index.write);
        Self {
            block_buffer,
            spectrum_buffer,
            fft_buffer,
            render_activity: false,
        }
    }

    /// Get a block at the given offset from the read position.
    pub(crate) fn get_block(&self, buffer_offset_blocks: i32) -> &Block {
        let position = self
            .block_buffer
            .index
            .offset_index(self.block_buffer.index.read, buffer_offset_blocks);
        &self.block_buffer.buffer[position]
    }

    /// Get the per-channel spectra at the given offset from the read position.
    pub(crate) fn spectrum(&self, buffer_offset_ffts: i32) -> &[[f32; FFT_LENGTH_BY_2_PLUS_1]] {
        let position = self
            .spectrum_buffer
            .index
            .offset_index(self.spectrum_buffer.index.read, buffer_offset_ffts);
        &self.spectrum_buffer.buffer[position]
    }

    /// Returns the circular FFT buffer.
    pub(crate) fn get_fft_buffer(&self) -> &[Vec<FftData>] {
        &self.fft_buffer.buffer
    }

    /// Returns contiguous SoA mono FFT ring slices when `num_channels == 1`.
    #[cfg(not(feature = "orig_baseline"))]
    #[inline]
    pub(crate) fn get_mono_fft_buffers(
        &self,
    ) -> Option<(
        &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
        &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    )> {
        if !self.fft_buffer.mono_re.is_empty() {
            Some((&self.fft_buffer.mono_re, &self.fft_buffer.mono_im))
        } else {
            None
        }
    }

    /// Returns the current read position in the circular buffer.
    pub(crate) fn position(&self) -> usize {
        debug_assert_eq!(self.spectrum_buffer.index.read, self.fft_buffer.index.read);
        debug_assert_eq!(
            self.spectrum_buffer.index.write,
            self.fft_buffer.index.write
        );
        self.fft_buffer.index.read
    }

    /// Computes the sum of spectra for `num_spectra` consecutive FFTs
    /// starting from the read position.
    pub(crate) fn spectral_sum(&self, num_spectra: usize, x2: &mut [f32; FFT_LENGTH_BY_2_PLUS_1]) {
        #[cfg(all(feature = "rattle", not(feature = "orig_baseline")))]
        if crate::rattle::KernelSelector::use_opt() && !self.spectrum_buffer.mono_buffer.is_empty()
        {
            crate::rattle::aec3_spectral_sum_mono_ring_opt(
                &self.spectrum_buffer.mono_buffer,
                self.spectrum_buffer.index.read,
                num_spectra,
                x2,
            );
            return;
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
        if !self.spectrum_buffer.mono_buffer.is_empty() {
            static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *HAS_AVX2.get_or_init(|| is_x86_feature_detected!("avx2")) {
                // SAFETY: AVX2 support verified above.
                unsafe {
                    spectral_sum_mono_ring_avx2(
                        &self.spectrum_buffer.mono_buffer,
                        self.spectrum_buffer.index.read,
                        num_spectra,
                        x2,
                    );
                }
                return;
            }
        }
        x2.fill(0.0);
        let mut position = self.spectrum_buffer.index.read;
        for _ in 0..num_spectra {
            for channel_spectrum in &self.spectrum_buffer.buffer[position] {
                for (out, &val) in x2.iter_mut().zip(channel_spectrum.iter()) {
                    *out += val;
                }
            }
            position = self.spectrum_buffer.index.inc_index(position);
        }
    }

    /// Computes the sums of spectra for two different FFT counts.
    ///
    /// `num_spectra_shorter` must be <= `num_spectra_longer`. The shorter sum
    /// is computed first, then the longer sum continues from where the shorter
    /// left off (avoiding redundant accumulation).
    pub(crate) fn spectral_sums(
        &self,
        num_spectra_shorter: usize,
        num_spectra_longer: usize,
        x2_shorter: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
        x2_longer: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
    ) {
        debug_assert!(num_spectra_shorter <= num_spectra_longer);
        #[cfg(all(feature = "rattle", not(feature = "orig_baseline")))]
        if crate::rattle::KernelSelector::use_opt() && !self.spectrum_buffer.mono_buffer.is_empty()
        {
            crate::rattle::aec3_spectral_sum_mono_ring_opt(
                &self.spectrum_buffer.mono_buffer,
                self.spectrum_buffer.index.read,
                num_spectra_shorter,
                x2_shorter,
            );
            crate::rattle::aec3_spectral_sum_mono_ring_opt(
                &self.spectrum_buffer.mono_buffer,
                self.spectrum_buffer.index.read,
                num_spectra_longer,
                x2_longer,
            );
            return;
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
        if !self.spectrum_buffer.mono_buffer.is_empty() {
            static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *HAS_AVX2.get_or_init(|| is_x86_feature_detected!("avx2")) {
                // SAFETY: AVX2 support verified above.
                unsafe {
                    spectral_sum_mono_ring_avx2(
                        &self.spectrum_buffer.mono_buffer,
                        self.spectrum_buffer.index.read,
                        num_spectra_shorter,
                        x2_shorter,
                    );
                    spectral_sum_mono_ring_avx2(
                        &self.spectrum_buffer.mono_buffer,
                        self.spectrum_buffer.index.read,
                        num_spectra_longer,
                        x2_longer,
                    );
                }
                return;
            }
        }
        x2_shorter.fill(0.0);
        let mut position = self.spectrum_buffer.index.read;

        // Accumulate for the shorter range.
        for _ in 0..num_spectra_shorter {
            for channel_spectrum in &self.spectrum_buffer.buffer[position] {
                for (out, &val) in x2_shorter.iter_mut().zip(channel_spectrum.iter()) {
                    *out += val;
                }
            }
            position = self.spectrum_buffer.index.inc_index(position);
        }

        // Copy shorter into longer, then continue accumulating.
        x2_longer.copy_from_slice(x2_shorter);
        for _ in num_spectra_shorter..num_spectra_longer {
            for channel_spectrum in &self.spectrum_buffer.buffer[position] {
                for (out, &val) in x2_longer.iter_mut().zip(channel_spectrum.iter()) {
                    *out += val;
                }
            }
            position = self.spectrum_buffer.index.inc_index(position);
        }
    }

    /// Specifies the recent activity seen in the render signal.
    pub(crate) fn set_render_activity(&mut self, activity: bool) {
        self.render_activity = activity;
    }

    /// Returns the headroom between the write and read positions in the buffer.
    pub(crate) fn headroom(&self) -> usize {
        let size = self.fft_buffer.index.size;
        let write = self.fft_buffer.index.write;
        let read = self.fft_buffer.index.read;
        // The write and read indices are decreased over time. On a render
        // underrun they can meet, and then there is no headroom left.
        let headroom = if write <= read {
            read - write
        } else {
            size - write + read
        };
        debug_assert!(headroom < size);
        headroom
    }

    /// Returns a reference to the spectrum buffer.
    pub(crate) fn get_spectrum_buffer(&self) -> &SpectrumBuffer {
        self.spectrum_buffer
    }

    /// Returns a reference to the block buffer.
    pub(crate) fn get_block_buffer(&self) -> &BlockBuffer {
        self.block_buffer
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
#[target_feature(enable = "avx2")]
unsafe fn spectral_sum_mono_ring_avx2(
    spectra: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    pos: usize,
    num_spectra: usize,
    x2: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
) {
    use std::arch::x86_64::*;
    let ring_len = spectra.len();
    if ring_len == 0 {
        return;
    }
    let start_pos = if pos < ring_len { pos } else { 0 };
    unsafe {
        for blk in 0..8 {
            let off = blk * 8;
            let mut acc = _mm256_setzero_ps();
            let mut idx = start_pos;
            for _ in 0..num_spectra {
                acc = _mm256_add_ps(
                    acc,
                    _mm256_loadu_ps(spectra.get_unchecked(idx).as_ptr().add(off)),
                );
                idx += 1;
                if idx == ring_len {
                    idx = 0;
                }
            }
            _mm256_storeu_ps(x2.as_mut_ptr().add(off), acc);
        }
        let mut acc64 = 0.0_f32;
        let mut idx = start_pos;
        for _ in 0..num_spectra {
            acc64 += *spectra.get_unchecked(idx).get_unchecked(64);
            idx += 1;
            if idx == ring_len {
                idx = 0;
            }
        }
        x2[64] = acc64;
    }
}
