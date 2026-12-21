//! Coarse filter update gain computation.
//!
//! Computes the fixed gain for the coarse (shadow) adaptive filter using a
//! simple NLMS-like step size based on render power.
//!
//! Ported from
//! `modules/audio_processing/aec3/coarse_filter_update_gain.h/cc`.

use crate::core::aec3::common::FFT_LENGTH_BY_2_PLUS_1;
use crate::core::aec3::config::CoarseConfiguration;
use crate::core::aec3::fft_data::FftData;
use crate::core::aec3::render_signal_analyzer::RenderSignalAnalyzer;

/// Computes the fixed gain for the coarse adaptive filter.
#[derive(Debug)]
pub(crate) struct CoarseFilterUpdateGain {
    current_config: CoarseConfiguration,
    target_config: CoarseConfiguration,
    old_target_config: CoarseConfiguration,
    config_change_duration_blocks: i32,
    one_by_config_change_duration_blocks: f32,
    poor_signal_excitation_counter: usize,
    call_counter: usize,
    config_change_counter: i32,
}

impl CoarseFilterUpdateGain {
    pub(crate) fn new(config: &CoarseConfiguration, config_change_duration_blocks: usize) -> Self {
        debug_assert!(config_change_duration_blocks > 0);
        let mut gain = Self {
            current_config: config.clone(),
            target_config: config.clone(),
            old_target_config: config.clone(),
            config_change_duration_blocks: config_change_duration_blocks as i32,
            one_by_config_change_duration_blocks: 1.0 / config_change_duration_blocks as f32,
            poor_signal_excitation_counter: 0,
            call_counter: 0,
            config_change_counter: 0,
        };
        gain.set_config(config, true);
        gain
    }

    /// Takes action in the case of a known echo path change.
    pub(crate) fn handle_echo_path_change(&mut self) {
        self.poor_signal_excitation_counter = 0;
        self.call_counter = 0;
    }

    /// Computes the gain.
    pub(crate) fn compute(
        &mut self,
        render_power: &[f32; FFT_LENGTH_BY_2_PLUS_1],
        render_signal_analyzer: &RenderSignalAnalyzer,
        e_coarse: &FftData,
        size_partitions: usize,
        saturated_capture_signal: bool,
        g: &mut FftData,
    ) {
        self.call_counter += 1;
        self.update_current_config();

        if render_signal_analyzer.poor_signal_excitation() {
            self.poor_signal_excitation_counter = 0;
        }

        // Do not update the filter if the render is not sufficiently excited.
        self.poor_signal_excitation_counter += 1;
        if self.poor_signal_excitation_counter < size_partitions
            || saturated_capture_signal
            || self.call_counter <= size_partitions
        {
            g.clear();
            return;
        }

        // Compute mu.
        let mut mu = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
        for (mu_k, &rp_k) in mu.iter_mut().zip(render_power.iter()) {
            if rp_k > self.current_config.noise_gate {
                *mu_k = self.current_config.rate / rp_k;
            }
        }

        // Avoid updating the filter close to narrow bands in the render signals.
        render_signal_analyzer.mask_regions_around_narrow_bands(&mut mu);

        // G = mu * E.
        for ((g_re, g_im), (&mu_k, (&e_re, &e_im))) in
            g.re.iter_mut()
                .zip(g.im.iter_mut())
                .zip(mu.iter().zip(e_coarse.re.iter().zip(e_coarse.im.iter())))
        {
            *g_re = mu_k * e_re;
            *g_im = mu_k * e_im;
        }
    }

    /// Sets a new config.
    pub(crate) fn set_config(&mut self, config: &CoarseConfiguration, immediate_effect: bool) {
        if immediate_effect {
            self.old_target_config = config.clone();
            self.current_config = config.clone();
            self.target_config = config.clone();
            self.config_change_counter = 0;
        } else {
            self.old_target_config = self.current_config.clone();
            self.target_config = config.clone();
            self.config_change_counter = self.config_change_duration_blocks;
        }
    }

    fn update_current_config(&mut self) {
        if self.config_change_counter > 0 {
            self.config_change_counter -= 1;
            if self.config_change_counter > 0 {
                let change_factor =
                    self.config_change_counter as f32 * self.one_by_config_change_duration_blocks;

                let average = |from: f32, to: f32, weight: f32| from * weight + to * (1.0 - weight);

                self.current_config.rate = average(
                    self.old_target_config.rate,
                    self.target_config.rate,
                    change_factor,
                );
                self.current_config.noise_gate = average(
                    self.old_target_config.noise_gate,
                    self.target_config.noise_gate,
                    change_factor,
                );
            } else {
                self.current_config = self.target_config.clone();
                self.old_target_config = self.target_config.clone();
            }
        }
    }
}
