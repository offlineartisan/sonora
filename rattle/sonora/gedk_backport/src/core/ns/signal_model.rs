//! Signal model for feature tracking.
//!
//! Holds the signal features (LRT, spectral flatness, spectral difference)
//! that are used by the speech probability estimator.
//!
//! C++ source: `webrtc/modules/audio_processing/ns/signal_model.h`

use crate::core::ns::config::{FFT_SIZE_BY_2_PLUS_1, LRT_FEATURE_THR};

/// Signal model containing extracted features.
#[derive(Debug, Clone)]
pub(crate) struct SignalModel {
    /// Log-likelihood ratio test statistic.
    pub lrt: f32,
    /// Spectral difference measure.
    pub spectral_diff: f32,
    /// Spectral flatness measure.
    pub spectral_flatness: f32,
    /// Time-smoothed log LRT per frequency bin.
    pub avg_log_lrt: [f32; FFT_SIZE_BY_2_PLUS_1],
}

/// Spectral flatness feature threshold.
const SF_FEATURE_THR: f32 = 0.5;

impl Default for SignalModel {
    fn default() -> Self {
        Self {
            lrt: LRT_FEATURE_THR,
            spectral_flatness: SF_FEATURE_THR,
            spectral_diff: SF_FEATURE_THR,
            avg_log_lrt: [LRT_FEATURE_THR; FFT_SIZE_BY_2_PLUS_1],
        }
    }
}
