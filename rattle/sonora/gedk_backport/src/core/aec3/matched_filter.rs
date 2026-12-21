//! Matched filter for delay estimation via cross-correlation.
//!
//! Produces recursively updated cross-correlation estimates for several signal
//! shifts where the intra-shift spacing is uniform. The core algorithm is NLMS
//! (Normalized Least Mean Squares).
//!
//! Ported from `modules/audio_processing/aec3/matched_filter.h/cc`.

use crate::core::aec3::common::BLOCK_SIZE;
use crate::core::aec3::downsampled_render_buffer::DownsampledRenderBuffer;
use crate::core::simd::SimdBackend;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse2;

/// Subsample rate for computing accumulated error (pre-echo detection).
const ACCUMULATED_ERROR_SUB_SAMPLE_RATE: usize = 4;

/// Smoothing constant for accumulated error increases.
const SMOOTH_CONSTANT_INCREASES: f32 = 0.015;

/// Pre-echo detection threshold.
const PRE_ECHO_THRESHOLD: f32 = 0.5;

/// Lag estimate from the matched filter.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LagEstimate {
    pub lag: usize,
    pub pre_echo_lag: usize,
}

impl LagEstimate {
    pub(crate) fn new(lag: usize, pre_echo_lag: usize) -> Self {
        Self { lag, pre_echo_lag }
    }
}

/// Scalar implementation of the matched filter core.
///
/// Performs NLMS cross-correlation of filter `h` with render signal `x` and
/// capture signal `y`. Optionally computes accumulated error for pre-echo
/// detection.
#[allow(
    clippy::too_many_arguments,
    reason = "SIMD kernel — struct indirection would hurt performance"
)]
pub(crate) fn matched_filter_core(
    mut x_start_index: usize,
    x2_sum_threshold: f32,
    smoothing: f32,
    x: &[f32],
    y: &[f32],
    h: &mut [f32],
    filters_updated: &mut bool,
    error_sum: &mut f32,
    compute_accumulated_error: bool,
    accumulated_error: &mut [f32],
) {
    if compute_accumulated_error {
        accumulated_error.fill(0.0);
    }

    let x_size = x.len();
    let h_size = h.len();

    // Process for all samples in the sub-block.
    for &y_i in y {
        // Apply the matched filter as filter * x, and compute x * x.
        let mut x2_sum = 0.0f32;
        let mut s = 0.0f32;
        let mut x_index = x_start_index;

        if compute_accumulated_error {
            #[allow(clippy::needless_range_loop, reason = "DSP index arithmetic")]
            for k in 0..h_size {
                x2_sum += x[x_index] * x[x_index];
                s += h[k] * x[x_index];
                x_index = if x_index < x_size - 1 { x_index + 1 } else { 0 };
                // Every 4 samples, record the accumulated error.
                if (k + 1) & 0b11 == 0 {
                    let idx = k >> 2;
                    let e = y_i - s;
                    accumulated_error[idx] += e * e;
                }
            }
        } else {
            for &h_k in h.iter() {
                x2_sum += x[x_index] * x[x_index];
                s += h_k * x[x_index];
                x_index = if x_index < x_size - 1 { x_index + 1 } else { 0 };
            }
        }

        // Compute the matched filter error.
        let e = y_i - s;
        let saturation = y_i >= 32000.0 || y_i <= -32000.0;
        *error_sum += e * e;

        // Update the matched filter estimate in an NLMS manner.
        if x2_sum > x2_sum_threshold && !saturation {
            debug_assert!(x2_sum > 0.0);
            let alpha = smoothing * e / x2_sum;

            // filter = filter + smoothing * (y - filter * x) * x / (x * x)
            let mut x_index2 = x_start_index;
            for h_k in h.iter_mut() {
                *h_k += alpha * x[x_index2];
                x_index2 = if x_index2 < x_size - 1 {
                    x_index2 + 1
                } else {
                    0
                };
            }
            *filters_updated = true;
        }

        x_start_index = if x_start_index > 0 {
            x_start_index - 1
        } else {
            x_size - 1
        };
    }
}

/// SIMD-dispatched matched filter core.
///
/// Selects the best available implementation based on `backend`.
/// Falls back to scalar when no SIMD path matches.
#[allow(
    clippy::too_many_arguments,
    reason = "SIMD kernel — struct indirection would hurt performance"
)]
pub(crate) fn matched_filter_core_dispatch(
    backend: SimdBackend,
    x_start_index: usize,
    x2_sum_threshold: f32,
    smoothing: f32,
    x: &[f32],
    y: &[f32],
    h: &mut [f32],
    filters_updated: &mut bool,
    error_sum: &mut f32,
    compute_accumulated_error: bool,
    accumulated_error: &mut [f32],
    scratch_memory: &mut [f32],
) {
    match backend {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdBackend::Avx2 => {
            if compute_accumulated_error {
                // SAFETY: detect_backend() only returns Avx2 after confirming avx2+fma.
                unsafe {
                    avx2::matched_filter_core_accumulated_error(
                        x_start_index,
                        x2_sum_threshold,
                        smoothing,
                        x,
                        y,
                        h,
                        filters_updated,
                        error_sum,
                        accumulated_error,
                        scratch_memory,
                    );
                }
            } else {
                // SAFETY: detect_backend() only returns Avx2 after confirming avx2+fma.
                unsafe {
                    avx2::matched_filter_core(
                        x_start_index,
                        x2_sum_threshold,
                        smoothing,
                        x,
                        y,
                        h,
                        filters_updated,
                        error_sum,
                    );
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdBackend::Sse2 => {
            if compute_accumulated_error {
                // SAFETY: detect_backend() only returns Sse2 after confirming sse2.
                unsafe {
                    sse2::matched_filter_core_accumulated_error(
                        x_start_index,
                        x2_sum_threshold,
                        smoothing,
                        x,
                        y,
                        h,
                        filters_updated,
                        error_sum,
                        accumulated_error,
                        scratch_memory,
                    );
                }
            } else {
                // SAFETY: detect_backend() only returns Sse2 after confirming sse2.
                unsafe {
                    sse2::matched_filter_core(
                        x_start_index,
                        x2_sum_threshold,
                        smoothing,
                        x,
                        y,
                        h,
                        filters_updated,
                        error_sum,
                    );
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            if compute_accumulated_error {
                // SAFETY: NEON is always available on aarch64.
                unsafe {
                    neon::matched_filter_core_accumulated_error(
                        x_start_index,
                        x2_sum_threshold,
                        smoothing,
                        x,
                        y,
                        h,
                        filters_updated,
                        error_sum,
                        accumulated_error,
                        scratch_memory,
                    );
                }
            } else {
                // SAFETY: NEON is always available on aarch64.
                unsafe {
                    neon::matched_filter_core(
                        x_start_index,
                        x2_sum_threshold,
                        smoothing,
                        x,
                        y,
                        h,
                        filters_updated,
                        error_sum,
                    );
                }
            }
        }
        _ => {
            matched_filter_core(
                x_start_index,
                x2_sum_threshold,
                smoothing,
                x,
                y,
                h,
                filters_updated,
                error_sum,
                compute_accumulated_error,
                accumulated_error,
            );
        }
    }
}

/// Find the index of the element with the largest squared value.
///
/// Uses even/odd tracking for better compiler optimization, matching the C++
/// implementation.
pub(crate) fn max_square_peak_index(h: &[f32]) -> usize {
    #[cfg(feature = "rattle")]
    if crate::rattle::KernelSelector::use_opt() {
        return crate::rattle::aec3_max_square_peak_index_opt(h);
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
    {
        static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *HAS_AVX2.get_or_init(|| is_x86_feature_detected!("avx2")) {
            // SAFETY: AVX2 support verified above.
            return unsafe { max_square_peak_index_avx2(h) };
        }
    }

    if h.len() < 2 {
        return 0;
    }

    let mut max_element1 = h[0] * h[0];
    let mut max_element2 = h[1] * h[1];
    let mut lag_estimate1: usize = 0;
    let mut lag_estimate2: usize = 1;
    let last_index = h.len() - 1;

    // Track even and odd max elements separately.
    let mut k = 2;
    while k < last_index {
        let element1 = h[k] * h[k];
        let element2 = h[k + 1] * h[k + 1];
        if element1 > max_element1 {
            max_element1 = element1;
            lag_estimate1 = k;
        }
        if element2 > max_element2 {
            max_element2 = element2;
            lag_estimate2 = k + 1;
        }
        k += 2;
    }

    if max_element2 > max_element1 {
        max_element1 = max_element2;
        lag_estimate1 = lag_estimate2;
    }

    // In case of odd h size, check the last element.
    let last_element = h[last_index] * h[last_index];
    if last_element > max_element1 {
        return last_index;
    }
    lag_estimate1
}

fn update_accumulated_error(
    instantaneous: &[f32],
    accumulated: &mut [f32],
    one_over_error_sum_anchor: f32,
) {
    for (acc, &inst) in accumulated.iter_mut().zip(instantaneous.iter()) {
        let error_norm = inst * one_over_error_sum_anchor;
        if error_norm < *acc {
            *acc = error_norm;
        } else {
            *acc += SMOOTH_CONSTANT_INCREASES * (error_norm - *acc);
        }
    }
}

fn compute_pre_echo_lag(
    accumulated_error: &[f32],
    lag: usize,
    alignment_shift_winner: usize,
) -> usize {
    debug_assert!(lag >= alignment_shift_winner);
    let mut pre_echo_lag_estimate = lag - alignment_shift_winner;
    let maximum_pre_echo_lag =
        (pre_echo_lag_estimate / ACCUMULATED_ERROR_SUB_SAMPLE_RATE).min(accumulated_error.len());

    for k in (0..maximum_pre_echo_lag as i32).rev() {
        let k = k as usize;
        if accumulated_error[k] > PRE_ECHO_THRESHOLD {
            break;
        }
        pre_echo_lag_estimate = (k + 1) * ACCUMULATED_ERROR_SUB_SAMPLE_RATE - 1;
    }
    pre_echo_lag_estimate + alignment_shift_winner
}

/// Matched filter for delay estimation.
///
/// Produces recursively updated cross-correlation estimates for several signal
/// shifts where the intra-shift spacing is uniform.
#[derive(Debug)]
pub(crate) struct MatchedFilter {
    backend: SimdBackend,
    sub_block_size: usize,
    filter_intra_lag_shift: usize,
    filters: Vec<Vec<f32>>,
    accumulated_error: Vec<Vec<f32>>,
    instantaneous_accumulated_error: Vec<f32>,
    scratch_memory: Vec<f32>,
    reported_lag_estimate: Option<LagEstimate>,
    winner_lag: Option<usize>,
    last_detected_best_lag_filter: i32,
    excitation_limit: f32,
    smoothing_fast: f32,
    smoothing_slow: f32,
    matching_filter_threshold: f32,
    detect_pre_echo: bool,
    number_pre_echo_updates: i32,
}

impl MatchedFilter {
    #[allow(
        clippy::too_many_arguments,
        reason = "one-time constructor with independent config parameters"
    )]
    pub(crate) fn new(
        backend: SimdBackend,
        sub_block_size: usize,
        window_size_sub_blocks: usize,
        num_matched_filters: usize,
        alignment_shift_sub_blocks: usize,
        excitation_limit: f32,
        smoothing_fast: f32,
        smoothing_slow: f32,
        matching_filter_threshold: f32,
        detect_pre_echo: bool,
    ) -> Self {
        debug_assert!(window_size_sub_blocks > 0);
        debug_assert!(BLOCK_SIZE.is_multiple_of(sub_block_size));
        debug_assert!(sub_block_size.is_multiple_of(4));

        let filter_intra_lag_shift = alignment_shift_sub_blocks * sub_block_size;
        let filter_size = window_size_sub_blocks * sub_block_size;

        let (accumulated_error, instantaneous_accumulated_error) = if detect_pre_echo {
            let acc_size = filter_size / ACCUMULATED_ERROR_SUB_SAMPLE_RATE;
            (
                vec![vec![1.0f32; acc_size]; num_matched_filters],
                vec![0.0f32; acc_size],
            )
        } else {
            (Vec::new(), Vec::new())
        };

        // Always allocate scratch_memory — SIMD paths use it to linearize
        // the circular buffer even outside the accumulated-error path.
        let scratch_memory = vec![0.0f32; filter_size];

        Self {
            backend,
            sub_block_size,
            filter_intra_lag_shift,
            filters: vec![vec![0.0f32; filter_size]; num_matched_filters],
            accumulated_error,
            instantaneous_accumulated_error,
            scratch_memory,
            reported_lag_estimate: None,
            winner_lag: None,
            last_detected_best_lag_filter: -1,
            excitation_limit,
            smoothing_fast,
            smoothing_slow,
            matching_filter_threshold,
            detect_pre_echo,
            number_pre_echo_updates: 0,
        }
    }

    /// Resets the matched filter.
    pub(crate) fn reset(&mut self, full_reset: bool) {
        for f in &mut self.filters {
            f.fill(0.0);
        }
        self.winner_lag = None;
        self.reported_lag_estimate = None;
        if full_reset {
            for e in &mut self.accumulated_error {
                e.fill(1.0);
            }
            self.number_pre_echo_updates = 0;
        }
    }

    /// Updates the correlation with the values in the capture buffer.
    pub(crate) fn update(
        &mut self,
        render_buffer: &DownsampledRenderBuffer,
        capture: &[f32],
        use_slow_smoothing: bool,
    ) {
        debug_assert_eq!(self.sub_block_size, capture.len());

        let smoothing = if use_slow_smoothing {
            self.smoothing_slow
        } else {
            self.smoothing_fast
        };

        let x2_sum_threshold =
            self.filters[0].len() as f32 * self.excitation_limit * self.excitation_limit;

        // Compute anchor for the matched filter error.
        let error_sum_anchor: f32 = capture.iter().map(|&y| y * y).sum();

        // Apply all matched filters.
        let mut winner_error_sum = error_sum_anchor;
        self.winner_lag = None;
        self.reported_lag_estimate = None;
        let mut alignment_shift: usize = 0;
        let mut previous_lag_estimate: Option<usize> = None;
        let num_filters = self.filters.len();
        let mut winner_index: i32 = -1;

        for n in 0..num_filters {
            let mut error_sum = 0.0f32;
            let mut filters_updated = false;
            let compute_pre_echo =
                self.detect_pre_echo && n as i32 == self.last_detected_best_lag_filter;

            let x_start_index = (render_buffer.read + alignment_shift + self.sub_block_size - 1)
                % render_buffer.buffer.len();

            matched_filter_core_dispatch(
                self.backend,
                x_start_index,
                x2_sum_threshold,
                smoothing,
                &render_buffer.buffer,
                capture,
                &mut self.filters[n],
                &mut filters_updated,
                &mut error_sum,
                compute_pre_echo,
                &mut self.instantaneous_accumulated_error,
                &mut self.scratch_memory,
            );

            // Estimate the lag as the peak of the matched filter.
            let lag_estimate = max_square_peak_index(&self.filters[n]);
            let reliable = lag_estimate > 2
                && lag_estimate < self.filters[n].len() - 10
                && error_sum < self.matching_filter_threshold * error_sum_anchor;

            let lag = lag_estimate + alignment_shift;
            if filters_updated && reliable && error_sum < winner_error_sum {
                winner_error_sum = error_sum;
                winner_index = n as i32;
                // In case 2 matched filters return the same winner candidate
                // (overlap region), choose the one with the smaller index.
                if previous_lag_estimate == Some(lag) {
                    self.winner_lag = previous_lag_estimate;
                    winner_index = n as i32 - 1;
                } else {
                    self.winner_lag = Some(lag);
                }
            }
            previous_lag_estimate = Some(lag);
            alignment_shift += self.filter_intra_lag_shift;
        }

        if winner_index != -1 {
            let winner_lag = self
                .winner_lag
                .expect("winner_lag must be set when winner_index != -1");
            self.reported_lag_estimate = Some(LagEstimate::new(winner_lag, winner_lag));

            if self.detect_pre_echo && self.last_detected_best_lag_filter == winner_index {
                const ENERGY_THRESHOLD: f32 = 1.0;
                if error_sum_anchor > ENERGY_THRESHOLD {
                    update_accumulated_error(
                        &self.instantaneous_accumulated_error,
                        &mut self.accumulated_error[winner_index as usize],
                        1.0 / error_sum_anchor,
                    );
                    self.number_pre_echo_updates += 1;
                }
                if self.number_pre_echo_updates >= 50 {
                    let pre_echo_lag = compute_pre_echo_lag(
                        &self.accumulated_error[winner_index as usize],
                        winner_lag,
                        winner_index as usize * self.filter_intra_lag_shift,
                    );
                    if let Some(ref mut est) = self.reported_lag_estimate {
                        est.pre_echo_lag = pre_echo_lag;
                    }
                } else if let Some(ref mut est) = self.reported_lag_estimate {
                    est.pre_echo_lag = winner_lag;
                }
            }
            self.last_detected_best_lag_filter = winner_index;
        }
    }

    /// Returns the current lag estimate.
    pub(crate) fn get_best_lag_estimate(&self) -> Option<LagEstimate> {
        self.reported_lag_estimate
    }

    /// Returns the maximum filter lag.
    pub(crate) fn get_max_filter_lag(&self) -> usize {
        self.filters.len() * self.filter_intra_lag_shift + self.filters[0].len()
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
#[target_feature(enable = "avx2")]
unsafe fn max_square_peak_index_avx2(h: &[f32]) -> usize {
    use std::arch::x86_64::*;
    let n = h.len();
    if n < 2 {
        return 0;
    }
    unsafe {
        let p = h.as_ptr();
        let mut mx0 = _mm256_set1_ps(-1.0);
        let mut mx1 = _mm256_set1_ps(-1.0);
        let mut mx2 = _mm256_set1_ps(-1.0);
        let mut mx3 = _mm256_set1_ps(-1.0);
        let mut k = 0usize;
        while n - k >= 32 {
            let v0 = _mm256_loadu_ps(p.add(k));
            let v1 = _mm256_loadu_ps(p.add(k + 8));
            let v2 = _mm256_loadu_ps(p.add(k + 16));
            let v3 = _mm256_loadu_ps(p.add(k + 24));
            let s0 = _mm256_mul_ps(v0, v0);
            let s1 = _mm256_mul_ps(v1, v1);
            let s2 = _mm256_mul_ps(v2, v2);
            let s3 = _mm256_mul_ps(v3, v3);
            mx0 = _mm256_blendv_ps(mx0, s0, _mm256_cmp_ps::<_CMP_GT_OQ>(s0, mx0));
            mx1 = _mm256_blendv_ps(mx1, s1, _mm256_cmp_ps::<_CMP_GT_OQ>(s1, mx1));
            mx2 = _mm256_blendv_ps(mx2, s2, _mm256_cmp_ps::<_CMP_GT_OQ>(s2, mx2));
            mx3 = _mm256_blendv_ps(mx3, s3, _mm256_cmp_ps::<_CMP_GT_OQ>(s3, mx3));
            k += 32;
        }
        while n - k >= 8 {
            let v0 = _mm256_loadu_ps(p.add(k));
            let s0 = _mm256_mul_ps(v0, v0);
            mx0 = _mm256_blendv_ps(mx0, s0, _mm256_cmp_ps::<_CMP_GT_OQ>(s0, mx0));
            k += 8;
        }
        let m01 = _mm256_blendv_ps(mx1, mx0, _mm256_cmp_ps::<_CMP_GT_OQ>(mx0, mx1));
        let m23 = _mm256_blendv_ps(mx3, mx2, _mm256_cmp_ps::<_CMP_GT_OQ>(mx2, mx3));
        let m_all = _mm256_blendv_ps(m23, m01, _mm256_cmp_ps::<_CMP_GT_OQ>(m01, m23));
        let mut ma = [0.0f32; 8];
        _mm256_storeu_ps(ma.as_mut_ptr(), m_all);
        let mut max_val = -1.0f32;
        for &v in &ma {
            if v > max_val {
                max_val = v;
            }
        }
        while k < n {
            let sq = h[k] * h[k];
            if sq > max_val {
                max_val = sq;
            }
            k += 1;
        }
        if max_val < 0.0 {
            return 0;
        }
        let mv = _mm256_set1_ps(max_val);
        let mut i = 0usize;
        while n - i >= 8 {
            let v = _mm256_loadu_ps(p.add(i));
            let sq = _mm256_mul_ps(v, v);
            let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(sq, mv));
            if mask != 0 {
                return i + mask.trailing_zeros() as usize;
            }
            i += 8;
        }
        while i < n {
            if h[i] * h[i] == max_val {
                return i;
            }
            i += 1;
        }
        0
    }
}
