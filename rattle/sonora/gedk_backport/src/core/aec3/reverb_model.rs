//! Exponential reverberant model applied over power spectra.
//!
//! Ported from `modules/audio_processing/aec3/reverb_model.h/cc`.

use crate::core::aec3::common::FFT_LENGTH_BY_2_PLUS_1;

/// Describes an exponential reverberant model that can be applied over power
/// spectra.
#[derive(Debug)]
pub(crate) struct ReverbModel {
    reverb: [f32; FFT_LENGTH_BY_2_PLUS_1],
}

impl ReverbModel {
    pub(crate) fn new() -> Self {
        Self {
            reverb: [0.0; FFT_LENGTH_BY_2_PLUS_1],
        }
    }

    /// Resets the state.
    pub(crate) fn reset(&mut self) {
        self.reverb.fill(0.0);
    }

    /// Returns the reverb power spectrum.
    pub(crate) fn reverb(&self) -> &[f32; FFT_LENGTH_BY_2_PLUS_1] {
        &self.reverb
    }

    /// Updates the reverb estimate with uniform frequency scaling.
    ///
    /// Before applying the exponential reverberant model, the input power
    /// spectrum is pre-scaled by a single scalar `power_spectrum_scaling`.
    pub(crate) fn update_reverb_no_freq_shaping(
        &mut self,
        power_spectrum: &[f32],
        power_spectrum_scaling: f32,
        reverb_decay: f32,
    ) {
        if reverb_decay > 0.0 {
            for (k, rev) in self
                .reverb
                .iter_mut()
                .enumerate()
                .take(power_spectrum.len())
            {
                *rev = (*rev + power_spectrum[k] * power_spectrum_scaling) * reverb_decay;
            }
        }
    }

    /// Updates the reverb estimate with per-frequency scaling.
    ///
    /// A different scaling is applied per frequency bin.
    pub(crate) fn update_reverb(
        &mut self,
        power_spectrum: &[f32],
        power_spectrum_scaling: &[f32],
        reverb_decay: f32,
    ) {
        if reverb_decay > 0.0 {
            for (k, rev) in self
                .reverb
                .iter_mut()
                .enumerate()
                .take(power_spectrum.len())
            {
                *rev = (*rev + power_spectrum[k] * power_spectrum_scaling[k]) * reverb_decay;
            }
        }
    }
}
