//! Wiener filter for frequency-domain noise reduction.
//!
//! Estimates a per-bin gain filter from signal and noise spectra using
//! a directed-decision SNR estimator. During startup, the filter is
//! blended with a parametric estimate.
//!
//! C++ source: `webrtc/modules/audio_processing/ns/wiener_filter.cc`

use crate::core::ns::config::{
    FFT_SIZE_BY_2_PLUS_1, LONG_STARTUP_PHASE_BLOCKS, SHORT_STARTUP_PHASE_BLOCKS,
};
use crate::core::ns::fast_math::sqrt_fast_approximation;
use crate::core::ns::suppression_params::SuppressionParams;

/// Wiener filter for noise suppression.
#[derive(Debug)]
pub(crate) struct WienerFilter {
    suppression_params: &'static SuppressionParams,
    spectrum_prev_process: [f32; FFT_SIZE_BY_2_PLUS_1],
    initial_spectral_estimate: [f32; FFT_SIZE_BY_2_PLUS_1],
    filter: [f32; FFT_SIZE_BY_2_PLUS_1],
}

impl WienerFilter {
    pub(crate) fn new(suppression_params: &'static SuppressionParams) -> Self {
        Self {
            suppression_params,
            spectrum_prev_process: [0.0; FFT_SIZE_BY_2_PLUS_1],
            initial_spectral_estimate: [0.0; FFT_SIZE_BY_2_PLUS_1],
            filter: [1.0; FFT_SIZE_BY_2_PLUS_1],
        }
    }

    /// Update the filter estimate from current signal and noise spectra.
    pub(crate) fn update(
        &mut self,
        num_analyzed_frames: i32,
        noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        prev_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        parametric_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    ) {
        let over_sub = self.suppression_params.over_subtraction_factor;
        let min_gain = self.suppression_params.minimum_attenuating_gain;

        #[cfg(feature = "rattle")]
        if crate::rattle::KernelSelector::use_ns_base() {
            crate::rattle::ns_wiener_filter_update_base(
                num_analyzed_frames,
                over_sub,
                min_gain,
                noise_spectrum,
                prev_noise_spectrum,
                parametric_noise_spectrum,
                signal_spectrum,
                &mut self.spectrum_prev_process,
                &mut self.initial_spectral_estimate,
                &mut self.filter,
            );
            return;
        }

        for i in 0..FFT_SIZE_BY_2_PLUS_1 {
            // Previous estimate based on previous frame with gain filter.
            let prev_tsa =
                self.spectrum_prev_process[i] / (prev_noise_spectrum[i] + 0.0001) * self.filter[i];

            // Current estimate.
            let current_tsa = if signal_spectrum[i] > noise_spectrum[i] {
                signal_spectrum[i] / (noise_spectrum[i] + 0.0001) - 1.0
            } else {
                0.0
            };

            // Directed decision estimate is sum of two terms: current estimate
            // and previous estimate.
            let snr_prior = 0.98 * prev_tsa + (1.0 - 0.98) * current_tsa;
            self.filter[i] = snr_prior / (over_sub + snr_prior);
            self.filter[i] = self.filter[i].clamp(min_gain, 1.0);
        }

        if num_analyzed_frames < SHORT_STARTUP_PHASE_BLOCKS {
            const ONE_BY_SHORT_STARTUP_PHASE_BLOCKS: f32 = 1.0 / SHORT_STARTUP_PHASE_BLOCKS as f32;
            for i in 0..FFT_SIZE_BY_2_PLUS_1 {
                self.initial_spectral_estimate[i] += signal_spectrum[i];
                let mut filter_initial =
                    self.initial_spectral_estimate[i] - over_sub * parametric_noise_spectrum[i];
                filter_initial /= self.initial_spectral_estimate[i] + 0.0001;
                filter_initial = filter_initial.clamp(min_gain, 1.0);

                // Weight the two suppression filters.
                filter_initial *= (SHORT_STARTUP_PHASE_BLOCKS - num_analyzed_frames) as f32;
                self.filter[i] *= num_analyzed_frames as f32;
                self.filter[i] += filter_initial;
                self.filter[i] *= ONE_BY_SHORT_STARTUP_PHASE_BLOCKS;
            }
        }

        self.spectrum_prev_process.copy_from_slice(signal_spectrum);
    }

    /// Compute an overall gain scaling factor.
    ///
    /// Adjusts the overall gain based on the energy ratio before/after
    /// filtering and the prior speech probability. Returns 1.0 during
    /// startup or when attenuation adjustment is disabled.
    pub(crate) fn compute_overall_scaling_factor(
        &self,
        num_analyzed_frames: i32,
        prior_speech_probability: f32,
        energy_before_filtering: f32,
        energy_after_filtering: f32,
    ) -> f32 {
        if !self.suppression_params.use_attenuation_adjustment
            || num_analyzed_frames <= LONG_STARTUP_PHASE_BLOCKS
        {
            return 1.0;
        }

        let mut gain =
            sqrt_fast_approximation(energy_after_filtering / (energy_before_filtering + 1.0));

        // Scaling for new version. Threshold in final energy gain factor.
        const B_LIM: f32 = 0.5;
        let mut scale_factor1 = 1.0f32;
        if gain > B_LIM {
            scale_factor1 = 1.0 + 1.3 * (gain - B_LIM);
            if gain * scale_factor1 > 1.0 {
                scale_factor1 = 1.0 / gain;
            }
        }

        let mut scale_factor2 = 1.0f32;
        if gain < B_LIM {
            // Do not reduce scale too much for pause regions: attenuation here
            // should be controlled by flooring.
            gain = gain.max(self.suppression_params.minimum_attenuating_gain);
            scale_factor2 = 1.0 - 0.3 * (B_LIM - gain);
        }

        // Combine both scales with speech/noise prob: note prior
        // (prior_speech_probability) is not frequency dependent.
        prior_speech_probability * scale_factor1 + (1.0 - prior_speech_probability) * scale_factor2
    }

    /// Returns the per-bin filter gains.
    pub(crate) fn filter(&self) -> &[f32; FFT_SIZE_BY_2_PLUS_1] {
        &self.filter
    }

    /// Fused update + apply gain using verified AVX2 Rattle kernel (`SONORA_RATTLE=opt`).
    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_and_apply_rattle_opt(
        &mut self,
        num_analyzed_frames: i32,
        noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        prev_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        parametric_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        real: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
        imag: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
    ) {
        crate::rattle::ns_wiener_update_and_apply_opt(
            num_analyzed_frames,
            self.suppression_params.over_subtraction_factor,
            self.suppression_params.minimum_attenuating_gain,
            noise_spectrum,
            prev_noise_spectrum,
            parametric_noise_spectrum,
            signal_spectrum,
            &mut self.spectrum_prev_process,
            &mut self.initial_spectral_estimate,
            &mut self.filter,
            real,
            imag,
        );
    }

    /// Fused update + apply gain using pure-Rust AVX2 (Bucket A backport, 0 ULP).
    #[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_and_apply_avx2_checked(
        &mut self,
        num_analyzed_frames: i32,
        noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        prev_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        parametric_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
        real: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
        imag: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
    ) -> bool {
        static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*HAS_AVX2.get_or_init(|| is_x86_feature_detected!("avx2")) {
            return false;
        }
        let over_sub = self.suppression_params.over_subtraction_factor;
        let min_gain = self.suppression_params.minimum_attenuating_gain;
        // SAFETY: AVX2 support verified above.
        unsafe {
            wiener_update_and_apply_avx2(
                num_analyzed_frames,
                over_sub,
                min_gain,
                noise_spectrum,
                prev_noise_spectrum,
                parametric_noise_spectrum,
                signal_spectrum,
                &mut self.spectrum_prev_process,
                &mut self.initial_spectral_estimate,
                &mut self.filter,
                real,
                imag,
            );
        }
        true
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "orig_baseline")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn wiener_update_and_apply_avx2(
    num_analyzed_frames: i32,
    over_sub: f32,
    min_gain: f32,
    noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    prev_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    parametric_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    spectrum_prev_process: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
    initial_spectral_estimate: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
    filter: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
    real: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
    imag: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
) {
    use std::arch::x86_64::*;
    let one_minus_98 = 1.0_f32 - 0.98_f32;
    let startup = num_analyzed_frames < SHORT_STARTUP_PHASE_BLOCKS;
    let nf_s = num_analyzed_frames as f32;
    let rem_s = (SHORT_STARTUP_PHASE_BLOCKS - num_analyzed_frames) as f32;
    const ONE_BY_50: f32 = 1.0 / SHORT_STARTUP_PHASE_BLOCKS as f32;

    unsafe {
        let eps_v = _mm256_set1_ps(0.0001_f32);
        let c98_v = _mm256_set1_ps(0.98_f32);
        let om98_v = _mm256_set1_ps(one_minus_98);
        let os_v = _mm256_set1_ps(over_sub);
        let mg_v = _mm256_set1_ps(min_gain);
        let one_v = _mm256_set1_ps(1.0_f32);
        let zero_v = _mm256_setzero_ps();
        let nf_v = _mm256_set1_ps(nf_s);
        let rem_v = _mm256_set1_ps(rem_s);
        let one_by_50_v = _mm256_set1_ps(ONE_BY_50);

        for c in 0..16 {
            let off = c * 8;
            let sp = _mm256_loadu_ps(spectrum_prev_process.as_ptr().add(off));
            let pn = _mm256_loadu_ps(prev_noise_spectrum.as_ptr().add(off));
            let f_old = _mm256_loadu_ps(filter.as_ptr().add(off));
            let sig = _mm256_loadu_ps(signal_spectrum.as_ptr().add(off));
            let noise = _mm256_loadu_ps(noise_spectrum.as_ptr().add(off));

            let prev_tsa = _mm256_mul_ps(_mm256_div_ps(sp, _mm256_add_ps(pn, eps_v)), f_old);
            let curr_gt = _mm256_sub_ps(_mm256_div_ps(sig, _mm256_add_ps(noise, eps_v)), one_v);
            let curr_tsa =
                _mm256_blendv_ps(zero_v, curr_gt, _mm256_cmp_ps::<_CMP_GT_OQ>(sig, noise));
            let snr_prior = _mm256_add_ps(
                _mm256_mul_ps(c98_v, prev_tsa),
                _mm256_mul_ps(om98_v, curr_tsa),
            );
            let raw = _mm256_div_ps(snr_prior, _mm256_add_ps(os_v, snr_prior));
            let mut fv = _mm256_min_ps(one_v, _mm256_max_ps(mg_v, raw));

            if startup {
                let init_est = _mm256_add_ps(
                    _mm256_loadu_ps(initial_spectral_estimate.as_ptr().add(off)),
                    sig,
                );
                _mm256_storeu_ps(initial_spectral_estimate.as_mut_ptr().add(off), init_est);
                let param = _mm256_loadu_ps(parametric_noise_spectrum.as_ptr().add(off));
                let fi_raw = _mm256_div_ps(
                    _mm256_sub_ps(init_est, _mm256_mul_ps(os_v, param)),
                    _mm256_add_ps(init_est, eps_v),
                );
                let fi = _mm256_mul_ps(_mm256_min_ps(one_v, _mm256_max_ps(mg_v, fi_raw)), rem_v);
                fv = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(fv, nf_v), fi), one_by_50_v);
            }

            _mm256_storeu_ps(filter.as_mut_ptr().add(off), fv);
            _mm256_storeu_ps(spectrum_prev_process.as_mut_ptr().add(off), sig);
            let r = _mm256_loadu_ps(real.as_ptr().add(off));
            let im = _mm256_loadu_ps(imag.as_ptr().add(off));
            _mm256_storeu_ps(real.as_mut_ptr().add(off), _mm256_mul_ps(r, fv));
            _mm256_storeu_ps(imag.as_mut_ptr().add(off), _mm256_mul_ps(im, fv));
        }

        // Scalar bin 128
        let prev_tsa =
            spectrum_prev_process[128] / (prev_noise_spectrum[128] + 0.0001) * filter[128];
        let curr_tsa = if signal_spectrum[128] > noise_spectrum[128] {
            signal_spectrum[128] / (noise_spectrum[128] + 0.0001) - 1.0
        } else {
            0.0
        };
        let snr_prior = 0.98 * prev_tsa + one_minus_98 * curr_tsa;
        let mut f128 = (snr_prior / (over_sub + snr_prior)).clamp(min_gain, 1.0);
        if startup {
            initial_spectral_estimate[128] += signal_spectrum[128];
            let mut fi = initial_spectral_estimate[128] - over_sub * parametric_noise_spectrum[128];
            fi /= initial_spectral_estimate[128] + 0.0001;
            fi = fi.clamp(min_gain, 1.0) * rem_s;
            f128 = (f128 * nf_s + fi) * ONE_BY_50;
        }
        filter[128] = f128;
        spectrum_prev_process[128] = signal_spectrum[128];
        real[128] *= f128;
        imag[128] *= f128;
    }
}
