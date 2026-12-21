//! Frequency-domain adaptive FIR filter.
//!
//! Implements a partitioned frequency-domain adaptive filter used for echo
//! subtraction. The three critical inner functions (`compute_frequency_response`,
//! `adapt_partitions`, `apply_filter`) are implemented in scalar form.
//!
//! Ported from `modules/audio_processing/aec3/adaptive_fir_filter.h/cc`.

use crate::core::aec3::aec3_fft::Aec3Fft;
use crate::core::aec3::common::{
    FFT_LENGTH, FFT_LENGTH_BY_2, FFT_LENGTH_BY_2_PLUS_1, get_time_domain_length,
};
use crate::core::aec3::fft_data::FftData;
use crate::core::aec3::render_buffer::RenderBuffer;
use crate::core::simd::SimdBackend;

// ---------------------------------------------------------------------------
// Free functions — core NLMS operations on partitioned FftData
// ---------------------------------------------------------------------------

/// Computes and stores the frequency response (max power across channels)
/// for each partition.
pub(crate) fn compute_frequency_response(
    backend: SimdBackend,
    num_partitions: usize,
    h: &[Vec<FftData>],
    h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
) {
    for h2_p in h2.iter_mut() {
        h2_p.fill(0.0);
    }

    let num_render_channels = h[0].len();
    let mut power = [0.0f32; FFT_LENGTH_BY_2];
    let mut maxed = [0.0f32; FFT_LENGTH_BY_2];
    for (h_p, h2_p) in h[..num_partitions].iter().zip(h2.iter_mut()) {
        for h_p_ch in &h_p[..num_render_channels] {
            // Vectorized: power spectrum + elementwise max for bins [0..64]
            backend.power_spectrum(
                &h_p_ch.re[..FFT_LENGTH_BY_2],
                &h_p_ch.im[..FFT_LENGTH_BY_2],
                &mut power,
            );
            backend.elementwise_max(&h2_p[..FFT_LENGTH_BY_2], &power, &mut maxed);
            h2_p[..FFT_LENGTH_BY_2].copy_from_slice(&maxed);
            // Scalar tail: bin 64 (Nyquist)
            let t = h_p_ch.re[FFT_LENGTH_BY_2] * h_p_ch.re[FFT_LENGTH_BY_2]
                + h_p_ch.im[FFT_LENGTH_BY_2] * h_p_ch.im[FFT_LENGTH_BY_2];
            h2_p[FFT_LENGTH_BY_2] = h2_p[FFT_LENGTH_BY_2].max(t);
        }
    }
}

/// Adapts the filter partitions: H(t+1) = H(t) + G(t) * conj(X(t)).
pub(crate) fn adapt_partitions(
    backend: SimdBackend,
    render_buffer: &RenderBuffer<'_>,
    g: &FftData,
    num_partitions: usize,
    h: &mut [Vec<FftData>],
) {
    let render_buffer_data = render_buffer.get_fft_buffer();
    let mut index = render_buffer.position();
    let num_render_channels = render_buffer_data[index].len();
    for h_p in h[..num_partitions].iter_mut() {
        for (h_p_ch, x_p_ch) in h_p[..num_render_channels]
            .iter_mut()
            .zip(render_buffer_data[index].iter())
        {
            // Vectorized: conjugate complex multiply-accumulate for bins [0..64]
            backend.complex_multiply_accumulate(
                &x_p_ch.re[..FFT_LENGTH_BY_2],
                &x_p_ch.im[..FFT_LENGTH_BY_2],
                &g.re[..FFT_LENGTH_BY_2],
                &g.im[..FFT_LENGTH_BY_2],
                &mut h_p_ch.re[..FFT_LENGTH_BY_2],
                &mut h_p_ch.im[..FFT_LENGTH_BY_2],
            );
            // Scalar tail: bin 64 (Nyquist)
            let k = FFT_LENGTH_BY_2;
            h_p_ch.re[k] += x_p_ch.re[k] * g.re[k] + x_p_ch.im[k] * g.im[k];
            h_p_ch.im[k] += x_p_ch.re[k] * g.im[k] - x_p_ch.im[k] * g.re[k];
        }
        index = if index < render_buffer_data.len() - 1 {
            index + 1
        } else {
            0
        };
    }
}

/// Produces the filter output: S = sum_p H[p] * X[p].
pub(crate) fn apply_filter(
    backend: SimdBackend,
    render_buffer: &RenderBuffer<'_>,
    num_partitions: usize,
    h: &[Vec<FftData>],
    s: &mut FftData,
) {
    s.clear();

    let render_buffer_data = render_buffer.get_fft_buffer();
    let mut index = render_buffer.position();
    let num_render_channels = render_buffer_data[index].len();
    for h_p in h[..num_partitions].iter() {
        for (h_p_ch, x_p_ch) in h_p[..num_render_channels]
            .iter()
            .zip(render_buffer_data[index].iter())
        {
            // Vectorized: standard complex multiply-accumulate for bins [0..64]
            backend.complex_multiply_accumulate_standard(
                &x_p_ch.re[..FFT_LENGTH_BY_2],
                &x_p_ch.im[..FFT_LENGTH_BY_2],
                &h_p_ch.re[..FFT_LENGTH_BY_2],
                &h_p_ch.im[..FFT_LENGTH_BY_2],
                &mut s.re[..FFT_LENGTH_BY_2],
                &mut s.im[..FFT_LENGTH_BY_2],
            );
            // Scalar tail: bin 64 (Nyquist)
            let k = FFT_LENGTH_BY_2;
            s.re[k] += x_p_ch.re[k] * h_p_ch.re[k] - x_p_ch.im[k] * h_p_ch.im[k];
            s.im[k] += x_p_ch.re[k] * h_p_ch.im[k] + x_p_ch.im[k] * h_p_ch.re[k];
        }
        index = if index < render_buffer_data.len() - 1 {
            index + 1
        } else {
            0
        };
    }
}

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

/// Clears filter partitions in range [old_size, new_size).
/// When old_size >= new_size (filter shrinking), this is a no-op — matching
/// the C++ behaviour where the equivalent `for` loop simply does not execute.
fn zero_filter(old_size: usize, new_size: usize, h: &mut [Vec<FftData>]) {
    if old_size >= new_size {
        return;
    }
    for h_p in &mut h[old_size..new_size] {
        for ch_data in h_p {
            ch_data.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// AdaptiveFirFilter
// ---------------------------------------------------------------------------

/// Frequency-domain adaptive FIR filter with partitioned convolution.
#[derive(Debug)]
pub(crate) struct AdaptiveFirFilter {
    fft: Aec3Fft,
    backend: SimdBackend,
    num_render_channels: usize,
    max_size_partitions: usize,
    size_change_duration_blocks: i32,
    one_by_size_change_duration_blocks: f32,
    current_size_partitions: usize,
    target_size_partitions: usize,
    old_target_size_partitions: usize,
    size_change_counter: i32,
    h: Vec<Vec<FftData>>,
    #[cfg(not(feature = "orig_baseline"))]
    h_mono_re: Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
    #[cfg(not(feature = "orig_baseline"))]
    h_mono_im: Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>,
    partition_to_constrain: usize,
}

impl AdaptiveFirFilter {
    pub(crate) fn new(
        backend: SimdBackend,
        max_size_partitions: usize,
        initial_size_partitions: usize,
        size_change_duration_blocks: usize,
        num_render_channels: usize,
    ) -> Self {
        debug_assert!(max_size_partitions >= initial_size_partitions);
        debug_assert!(size_change_duration_blocks > 0);

        let mut h: Vec<Vec<FftData>> = (0..max_size_partitions)
            .map(|_| {
                (0..num_render_channels)
                    .map(|_| FftData::default())
                    .collect()
            })
            .collect();

        zero_filter(0, max_size_partitions, &mut h);

        let mut filter = Self {
            fft: Aec3Fft::new(),
            backend,
            num_render_channels,
            max_size_partitions,
            size_change_duration_blocks: size_change_duration_blocks as i32,
            one_by_size_change_duration_blocks: 1.0 / size_change_duration_blocks as f32,
            current_size_partitions: initial_size_partitions,
            target_size_partitions: initial_size_partitions,
            old_target_size_partitions: initial_size_partitions,
            size_change_counter: 0,
            h,
            #[cfg(not(feature = "orig_baseline"))]
            h_mono_re: if num_render_channels == 1 {
                vec![[0.0; FFT_LENGTH_BY_2_PLUS_1]; max_size_partitions]
            } else {
                Vec::new()
            },
            #[cfg(not(feature = "orig_baseline"))]
            h_mono_im: if num_render_channels == 1 {
                vec![[0.0; FFT_LENGTH_BY_2_PLUS_1]; max_size_partitions]
            } else {
                Vec::new()
            },
            partition_to_constrain: 0,
        };

        filter.set_size_partitions(initial_size_partitions, true);
        filter
    }

    /// Produces the output of the filter.
    pub(crate) fn filter(&self, render_buffer: &RenderBuffer<'_>, s: &mut FftData) {
        #[cfg(feature = "rattle")]
        {
            if crate::rattle::KernelSelector::use_opt() && self.num_render_channels == 1 {
                if let Some((x_re, x_im)) = render_buffer.get_mono_fft_buffers() {
                    crate::rattle::aec3_apply_filter_mono_ring_opt(
                        x_re,
                        x_im,
                        &self.h_mono_re,
                        &self.h_mono_im,
                        render_buffer.position(),
                        self.current_size_partitions,
                        &mut s.re,
                        &mut s.im,
                    );
                    return;
                }
            }
            if crate::rattle::KernelSelector::use_aec3_base() {
                s.clear();
                let render_buffer_data = render_buffer.get_fft_buffer();
                let mut index = render_buffer.position();
                let num_render_channels = render_buffer_data[index].len();
                for h_p in self.h[..self.current_size_partitions].iter() {
                    for (h_p_ch, x_p_ch) in h_p[..num_render_channels]
                        .iter()
                        .zip(render_buffer_data[index].iter())
                    {
                        crate::rattle::aec3_apply_filter_partition_base(
                            &x_p_ch.re, &x_p_ch.im, &h_p_ch.re, &h_p_ch.im, &mut s.re, &mut s.im,
                        );
                    }
                    index = if index < render_buffer_data.len() - 1 {
                        index + 1
                    } else {
                        0
                    };
                }
                return;
            }
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
        if self.backend == SimdBackend::Avx2 && self.num_render_channels == 1 {
            if let Some((x_re, x_im)) = render_buffer.get_mono_fft_buffers() {
                // SAFETY: `self.backend == SimdBackend::Avx2` guarantees AVX2 + FMA.
                unsafe {
                    apply_filter_mono_ring_avx2(
                        x_re,
                        x_im,
                        &self.h_mono_re,
                        &self.h_mono_im,
                        render_buffer.position(),
                        self.current_size_partitions,
                        &mut s.re,
                        &mut s.im,
                    );
                }
                return;
            }
        }
        apply_filter(
            self.backend,
            render_buffer,
            self.current_size_partitions,
            &self.h,
            s,
        );
    }

    /// Adapts the filter.
    pub(crate) fn adapt(&mut self, render_buffer: &RenderBuffer<'_>, g: &FftData) {
        self.adapt_and_update_size(render_buffer, g);
        self.constrain();
    }

    /// Adapts the filter and updates an externally stored impulse response
    /// estimate.
    pub(crate) fn adapt_with_impulse_response(
        &mut self,
        render_buffer: &RenderBuffer<'_>,
        g: &FftData,
        impulse_response: &mut Vec<f32>,
    ) {
        self.adapt_and_update_size(render_buffer, g);
        self.constrain_and_update_impulse_response(impulse_response);
    }

    /// Receives reports that known echo path changes have occurred.
    pub(crate) fn handle_echo_path_change(&mut self) {
        zero_filter(
            self.current_size_partitions,
            self.max_size_partitions,
            &mut self.h,
        );
        #[cfg(not(feature = "orig_baseline"))]
        self.zero_mono_range(self.current_size_partitions, self.max_size_partitions);
    }

    /// Returns the filter size in partitions.
    pub(crate) fn size_partitions(&self) -> usize {
        self.current_size_partitions
    }

    /// Sets the filter size.
    pub(crate) fn set_size_partitions(&mut self, size: usize, immediate_effect: bool) {
        self.target_size_partitions = size.min(self.max_size_partitions);
        if immediate_effect {
            let old_size = self.current_size_partitions;
            self.current_size_partitions = self.target_size_partitions;
            self.old_target_size_partitions = self.target_size_partitions;
            zero_filter(old_size, self.current_size_partitions, &mut self.h);
            #[cfg(not(feature = "orig_baseline"))]
            self.zero_mono_range(old_size, self.current_size_partitions);
            self.partition_to_constrain = self
                .partition_to_constrain
                .min(self.current_size_partitions.saturating_sub(1));
            self.size_change_counter = 0;
        } else {
            self.size_change_counter = self.size_change_duration_blocks;
        }
    }

    /// Computes the frequency responses for the filter partitions.
    pub(crate) fn compute_frequency_response(&self, h2: &mut Vec<[f32; FFT_LENGTH_BY_2_PLUS_1]>) {
        h2.resize(self.current_size_partitions, [0.0; FFT_LENGTH_BY_2_PLUS_1]);
        #[cfg(feature = "rattle")]
        {
            if crate::rattle::KernelSelector::use_opt() && self.num_render_channels == 1 {
                crate::rattle::aec3_compute_freq_response_mono_opt(
                    &self.h_mono_re,
                    &self.h_mono_im,
                    self.current_size_partitions,
                    h2,
                );
                return;
            }
            if crate::rattle::KernelSelector::use_aec3_base() {
                for h2_p in h2.iter_mut() {
                    h2_p.fill(0.0);
                }
                for (h_p, h2_p) in self.h[..self.current_size_partitions]
                    .iter()
                    .zip(h2.iter_mut())
                {
                    for h_p_ch in &h_p[..self.num_render_channels] {
                        crate::rattle::aec3_compute_freq_response_partition_base(
                            &h_p_ch.re, &h_p_ch.im, h2_p,
                        );
                    }
                }
                return;
            }
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
        if self.backend == SimdBackend::Avx2 && self.num_render_channels == 1 {
            // SAFETY: `self.backend == SimdBackend::Avx2` guarantees AVX2.
            unsafe {
                compute_frequency_response_mono_avx2(
                    &self.h_mono_re,
                    &self.h_mono_im,
                    self.current_size_partitions,
                    h2,
                );
            }
            return;
        }
        compute_frequency_response(self.backend, self.current_size_partitions, &self.h, h2);
    }

    /// Scales the filter impulse response and spectrum by a factor.
    pub(crate) fn scale_filter(&mut self, factor: f32) {
        for h_p in &mut self.h {
            for h_p_ch in h_p {
                for re in &mut h_p_ch.re {
                    *re *= factor;
                }
                for im in &mut h_p_ch.im {
                    *im *= factor;
                }
            }
        }
        #[cfg(not(feature = "orig_baseline"))]
        if self.num_render_channels == 1 {
            for re_p in &mut self.h_mono_re {
                for re in re_p.iter_mut() {
                    *re *= factor;
                }
            }
            for im_p in &mut self.h_mono_im {
                for im in im_p.iter_mut() {
                    *im *= factor;
                }
            }
        }
    }

    /// Sets the filter coefficients.
    pub(crate) fn set_filter(&mut self, num_partitions: usize, h: &[Vec<FftData>]) {
        let min_num_partitions = self.current_size_partitions.min(num_partitions);
        for (p, (self_h_p, h_p)) in self.h[..min_num_partitions]
            .iter_mut()
            .zip(h[..min_num_partitions].iter())
            .enumerate()
        {
            debug_assert_eq!(self_h_p.len(), h_p.len());
            for (self_h_p_ch, h_p_ch) in self_h_p[..self.num_render_channels]
                .iter_mut()
                .zip(h_p.iter())
            {
                self_h_p_ch.assign(h_p_ch);
            }
            #[cfg(not(feature = "orig_baseline"))]
            if self.num_render_channels == 1 {
                self.h_mono_re[p] = self_h_p[0].re;
                self.h_mono_im[p] = self_h_p[0].im;
            }
        }
    }

    #[cfg(not(feature = "orig_baseline"))]
    #[inline]
    fn uses_mono_h(&self) -> bool {
        if self.num_render_channels != 1 {
            return false;
        }
        #[cfg(feature = "rattle")]
        if crate::rattle::KernelSelector::use_aec3_base() {
            return false;
        }
        #[cfg(feature = "rattle")]
        if crate::rattle::KernelSelector::use_opt() {
            return true;
        }
        #[cfg(target_arch = "x86_64")]
        {
            self.backend == SimdBackend::Avx2
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Gets a reference to the filter coefficients.
    pub(crate) fn get_filter(&mut self) -> &[Vec<FftData>] {
        #[cfg(not(feature = "orig_baseline"))]
        if self.uses_mono_h() {
            self.sync_mono_to_h();
        }
        &self.h
    }

    #[cfg(not(feature = "orig_baseline"))]
    #[inline]
    fn zero_mono_range(&mut self, old_size: usize, new_size: usize) {
        if self.num_render_channels == 1 && old_size < new_size {
            for p in old_size..new_size {
                self.h_mono_re[p].fill(0.0);
                self.h_mono_im[p].fill(0.0);
            }
        }
    }

    #[cfg(not(feature = "orig_baseline"))]
    #[inline]
    fn sync_mono_to_h(&mut self) {
        if self.num_render_channels == 1 {
            for p in 0..self.current_size_partitions {
                self.h[p][0].re = self.h_mono_re[p];
                self.h[p][0].im = self.h_mono_im[p];
            }
        }
    }

    // --- Private methods ---

    fn adapt_and_update_size(&mut self, render_buffer: &RenderBuffer<'_>, g: &FftData) {
        self.update_size();
        #[cfg(feature = "rattle")]
        {
            if crate::rattle::KernelSelector::use_opt() && self.num_render_channels == 1 {
                if let Some((x_re, x_im)) = render_buffer.get_mono_fft_buffers() {
                    crate::rattle::aec3_adapt_partitions_mono_ring_opt(
                        x_re,
                        x_im,
                        &g.re,
                        &g.im,
                        render_buffer.position(),
                        self.current_size_partitions,
                        &mut self.h_mono_re,
                        &mut self.h_mono_im,
                    );
                    return;
                }
            }
            if crate::rattle::KernelSelector::use_aec3_base() {
                let render_buffer_data = render_buffer.get_fft_buffer();
                let mut index = render_buffer.position();
                let num_render_channels = render_buffer_data[index].len();
                for h_p in self.h[..self.current_size_partitions].iter_mut() {
                    for (h_p_ch, x_p_ch) in h_p[..num_render_channels]
                        .iter_mut()
                        .zip(render_buffer_data[index].iter())
                    {
                        crate::rattle::aec3_adapt_partition_base(
                            &x_p_ch.re,
                            &x_p_ch.im,
                            &g.re,
                            &g.im,
                            &mut h_p_ch.re,
                            &mut h_p_ch.im,
                        );
                    }
                    index = if index < render_buffer_data.len() - 1 {
                        index + 1
                    } else {
                        0
                    };
                }
                return;
            }
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
        if self.backend == SimdBackend::Avx2 && self.num_render_channels == 1 {
            if let Some((x_re, x_im)) = render_buffer.get_mono_fft_buffers() {
                // SAFETY: `self.backend == SimdBackend::Avx2` guarantees AVX2 + FMA.
                unsafe {
                    adapt_partitions_mono_ring_avx2(
                        x_re,
                        x_im,
                        &g.re,
                        &g.im,
                        render_buffer.position(),
                        self.current_size_partitions,
                        &mut self.h_mono_re,
                        &mut self.h_mono_im,
                    );
                }
                return;
            }
        }
        adapt_partitions(
            self.backend,
            render_buffer,
            g,
            self.current_size_partitions,
            &mut self.h,
        );
        #[cfg(not(feature = "orig_baseline"))]
        if self.num_render_channels == 1 {
            for p in 0..self.current_size_partitions {
                self.h_mono_re[p] = self.h[p][0].re;
                self.h_mono_im[p] = self.h[p][0].im;
            }
        }
    }

    fn update_size(&mut self) {
        let old_size = self.current_size_partitions;
        if self.size_change_counter > 0 {
            self.size_change_counter -= 1;

            let change_factor =
                self.size_change_counter as f32 * self.one_by_size_change_duration_blocks;

            self.current_size_partitions = (self.old_target_size_partitions as f32 * change_factor
                + self.target_size_partitions as f32 * (1.0 - change_factor))
                as usize;

            self.partition_to_constrain = self
                .partition_to_constrain
                .min(self.current_size_partitions.saturating_sub(1));
        } else {
            self.current_size_partitions = self.target_size_partitions;
            self.old_target_size_partitions = self.target_size_partitions;
        }
        zero_filter(old_size, self.current_size_partitions, &mut self.h);
        #[cfg(not(feature = "orig_baseline"))]
        self.zero_mono_range(old_size, self.current_size_partitions);
    }

    fn constrain(&mut self) {
        let p = self.partition_to_constrain;
        #[cfg(not(feature = "orig_baseline"))]
        if self.uses_mono_h() {
            self.h[p][0].re = self.h_mono_re[p];
            self.h[p][0].im = self.h_mono_im[p];
        }
        let mut h_td = [0.0f32; FFT_LENGTH];
        for ch in 0..self.num_render_channels {
            self.fft.ifft(&self.h[p][ch], &mut h_td);

            const SCALE: f32 = 1.0 / FFT_LENGTH_BY_2 as f32;
            for v in &mut h_td[..FFT_LENGTH_BY_2] {
                *v *= SCALE;
            }
            h_td[FFT_LENGTH_BY_2..].fill(0.0);

            self.fft.fft(&mut h_td, &mut self.h[p][ch]);
        }
        #[cfg(not(feature = "orig_baseline"))]
        if self.num_render_channels == 1 {
            self.h_mono_re[p] = self.h[p][0].re;
            self.h_mono_im[p] = self.h[p][0].im;
        }

        self.partition_to_constrain =
            if self.partition_to_constrain < self.current_size_partitions - 1 {
                self.partition_to_constrain + 1
            } else {
                0
            };
    }

    fn constrain_and_update_impulse_response(&mut self, impulse_response: &mut Vec<f32>) {
        impulse_response.resize(get_time_domain_length(self.current_size_partitions), 0.0);

        let p = self.partition_to_constrain;
        #[cfg(not(feature = "orig_baseline"))]
        if self.uses_mono_h() {
            self.h[p][0].re = self.h_mono_re[p];
            self.h[p][0].im = self.h_mono_im[p];
        }
        let ir_start = p * FFT_LENGTH_BY_2;
        let ir_end = ir_start + FFT_LENGTH_BY_2;
        impulse_response[ir_start..ir_end].fill(0.0);

        let mut h_td = [0.0f32; FFT_LENGTH];
        for ch in 0..self.num_render_channels {
            self.fft.ifft(&self.h[p][ch], &mut h_td);

            const SCALE: f32 = 1.0 / FFT_LENGTH_BY_2 as f32;
            for v in &mut h_td[..FFT_LENGTH_BY_2] {
                *v *= SCALE;
            }
            h_td[FFT_LENGTH_BY_2..].fill(0.0);

            if ch == 0 {
                impulse_response[ir_start..ir_end].copy_from_slice(&h_td[..FFT_LENGTH_BY_2]);
            } else {
                for (ir_val, &h_val) in impulse_response[ir_start..ir_end]
                    .iter_mut()
                    .zip(&h_td[..FFT_LENGTH_BY_2])
                {
                    if ir_val.abs() < h_val.abs() {
                        *ir_val = h_val;
                    }
                }
            }

            self.fft
                .fft(&mut h_td, &mut self.h[self.partition_to_constrain][ch]);
        }
        #[cfg(not(feature = "orig_baseline"))]
        if self.num_render_channels == 1 {
            let p = self.partition_to_constrain;
            self.h_mono_re[p] = self.h[p][0].re;
            self.h_mono_im[p] = self.h[p][0].im;
        }

        self.partition_to_constrain =
            if self.partition_to_constrain < self.current_size_partitions - 1 {
                self.partition_to_constrain + 1
            } else {
                0
            };
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_filter_mono_ring_avx2(
    x_re: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    x_im: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    h_re: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    h_im: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    pos: usize,
    num_partitions: usize,
    s_re: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
    s_im: &mut [f32; FFT_LENGTH_BY_2_PLUS_1],
) {
    use std::arch::x86_64::*;
    let ring_len = x_re.len();
    if ring_len == 0 {
        return;
    }
    let start_pos = if pos < ring_len { pos } else { 0 };
    unsafe {
        for blk in 0..8 {
            let off = blk * 8;
            let mut ar = _mm256_setzero_ps();
            let mut ai = _mm256_setzero_ps();
            let mut idx = start_pos;
            for p in 0..num_partitions {
                let xr = _mm256_loadu_ps(x_re.get_unchecked(idx).as_ptr().add(off));
                let xi = _mm256_loadu_ps(x_im.get_unchecked(idx).as_ptr().add(off));
                let hr = _mm256_loadu_ps(h_re.get_unchecked(p).as_ptr().add(off));
                let hi = _mm256_loadu_ps(h_im.get_unchecked(p).as_ptr().add(off));
                ar = _mm256_fmadd_ps(xr, hr, ar);
                ar = _mm256_fnmadd_ps(xi, hi, ar);
                ai = _mm256_fmadd_ps(xr, hi, ai);
                ai = _mm256_fmadd_ps(xi, hr, ai);
                idx += 1;
                if idx == ring_len {
                    idx = 0;
                }
            }
            _mm256_storeu_ps(s_re.as_mut_ptr().add(off), ar);
            _mm256_storeu_ps(s_im.as_mut_ptr().add(off), ai);
        }
        let mut ar64 = 0.0_f32;
        let mut ai64 = 0.0_f32;
        let mut idx = start_pos;
        for p in 0..num_partitions {
            let xr = *x_re.get_unchecked(idx).get_unchecked(64);
            let xi = *x_im.get_unchecked(idx).get_unchecked(64);
            let hr = *h_re.get_unchecked(p).get_unchecked(64);
            let hi = *h_im.get_unchecked(p).get_unchecked(64);
            ar64 += xr * hr - xi * hi;
            ai64 += xr * hi + xi * hr;
            idx += 1;
            if idx == ring_len {
                idx = 0;
            }
        }
        s_re[64] = ar64;
        s_im[64] = ai64;
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn adapt_partitions_mono_ring_avx2(
    x_re: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    x_im: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    g_re: &[f32; FFT_LENGTH_BY_2_PLUS_1],
    g_im: &[f32; FFT_LENGTH_BY_2_PLUS_1],
    pos: usize,
    num_partitions: usize,
    h_re: &mut [[f32; FFT_LENGTH_BY_2_PLUS_1]],
    h_im: &mut [[f32; FFT_LENGTH_BY_2_PLUS_1]],
) {
    use std::arch::x86_64::*;
    let ring_len = x_re.len();
    if ring_len == 0 {
        return;
    }
    let start_pos = if pos < ring_len { pos } else { 0 };
    unsafe {
        for blk in 0..8 {
            let off = blk * 8;
            let gr = _mm256_loadu_ps(g_re.as_ptr().add(off));
            let gi = _mm256_loadu_ps(g_im.as_ptr().add(off));
            let mut idx = start_pos;
            for p in 0..num_partitions {
                let xr = _mm256_loadu_ps(x_re.get_unchecked(idx).as_ptr().add(off));
                let xi = _mm256_loadu_ps(x_im.get_unchecked(idx).as_ptr().add(off));
                let mut hr = _mm256_loadu_ps(h_re.get_unchecked(p).as_ptr().add(off));
                let mut hi = _mm256_loadu_ps(h_im.get_unchecked(p).as_ptr().add(off));
                hr = _mm256_fmadd_ps(xr, gr, hr);
                hr = _mm256_fmadd_ps(xi, gi, hr);
                hi = _mm256_fmadd_ps(xr, gi, hi);
                hi = _mm256_fnmadd_ps(xi, gr, hi);
                _mm256_storeu_ps(h_re.get_unchecked_mut(p).as_mut_ptr().add(off), hr);
                _mm256_storeu_ps(h_im.get_unchecked_mut(p).as_mut_ptr().add(off), hi);
                idx += 1;
                if idx == ring_len {
                    idx = 0;
                }
            }
        }
        let gr64 = g_re[64];
        let gi64 = g_im[64];
        let mut idx = start_pos;
        for p in 0..num_partitions {
            let xr = *x_re.get_unchecked(idx).get_unchecked(64);
            let xi = *x_im.get_unchecked(idx).get_unchecked(64);
            *h_re.get_unchecked_mut(p).get_unchecked_mut(64) += xr * gr64 + xi * gi64;
            *h_im.get_unchecked_mut(p).get_unchecked_mut(64) += xr * gi64 - xi * gr64;
            idx += 1;
            if idx == ring_len {
                idx = 0;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
#[target_feature(enable = "avx2")]
unsafe fn compute_frequency_response_mono_avx2(
    h_re: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    h_im: &[[f32; FFT_LENGTH_BY_2_PLUS_1]],
    num_partitions: usize,
    h2: &mut [[f32; FFT_LENGTH_BY_2_PLUS_1]],
) {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_ps();
        for p in 0..num_partitions {
            let hr_p = h_re.get_unchecked(p).as_ptr();
            let hi_p = h_im.get_unchecked(p).as_ptr();
            let out_p = h2.get_unchecked_mut(p).as_mut_ptr();
            for c in 0..8 {
                let off = c * 8;
                let r = _mm256_loadu_ps(hr_p.add(off));
                let i = _mm256_loadu_ps(hi_p.add(off));
                let pwr = _mm256_add_ps(_mm256_mul_ps(r, r), _mm256_mul_ps(i, i));
                _mm256_storeu_ps(out_p.add(off), _mm256_max_ps(zero, pwr));
            }
            let r64 = *h_re.get_unchecked(p).get_unchecked(64);
            let i64 = *h_im.get_unchecked(p).get_unchecked(64);
            let p64 = r64 * r64 + i64 * i64;
            *h2.get_unchecked_mut(p).get_unchecked_mut(64) = if p64 > 0.0 { p64 } else { 0.0 };
        }
        for h2_p in h2.iter_mut().skip(num_partitions) {
            h2_p.fill(0.0);
        }
    }
}
