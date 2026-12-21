//! High-pass filter for removing DC and low-frequency noise.
//!
//! Ported from `modules/audio_processing/high_pass_filter.h/cc`.

use crate::core::common_audio::cascaded_biquad_filter::{BiQuadCoefficients, CascadedBiQuadFilter};

use crate::core::apm::audio_buffer::AudioBuffer;

const HIGH_PASS_FILTER_COEFFICIENTS_16KHZ: [BiQuadCoefficients; 3] = [
    BiQuadCoefficients {
        b: [
            0.8773539420715290582_f32,
            -1.754683920749088077_f32,
            0.8773539420715289472_f32,
        ],
        a: [-1.881687317862849707_f32, 0.8880584644559580410_f32],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999810143464515022_f32, 1.0],
        a: [-1.976035417167170793_f32, 0.9779708644868606582_f32],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999669231394235469_f32, 1.0],
        a: [-1.994265767864654482_f32, 0.9954861594635392441_f32],
    },
];

const HIGH_PASS_FILTER_COEFFICIENTS_32KHZ: [BiQuadCoefficients; 3] = [
    BiQuadCoefficients {
        b: [
            0.9102055685511306615_f32,
            -1.820404922871161624_f32,
            0.9102055685511306615_f32,
        ],
        a: [-1.940710875829138482_f32, 0.9423512845457852061_f32],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999952541587768806_f32, 1.0],
        a: [-1.988434609801665420_f32, 0.9889212529819323416_f32],
    },
    BiQuadCoefficients {
        b: [1.0, -1.999917315632020021_f32, 1.0],
        a: [-1.997434723613889629_f32, 0.9977401885079651978_f32],
    },
];

const HIGH_PASS_FILTER_COEFFICIENTS_48KHZ: [BiQuadCoefficients; 3] = [
    BiQuadCoefficients {
        b: [
            0.9213790163564168_f32,
            -1.8427552370064049_f32,
            0.9213790163564168_f32,
        ],
        a: [-1.9604500061078971_f32, 0.9611862979079667_f32],
    },
    BiQuadCoefficients {
        b: [1.0, -1.9999789078432082_f32, 1.0],
        a: [-1.9923834169149972_f32, 0.9926001112941157_f32],
    },
    BiQuadCoefficients {
        b: [1.0, -1.9999632520325810_f32, 1.0],
        a: [-1.9983570340145236_f32, 0.9984928491805198_f32],
    },
];

fn choose_coefficients(sample_rate_hz: i32) -> &'static [BiQuadCoefficients; 3] {
    match sample_rate_hz {
        16000 => &HIGH_PASS_FILTER_COEFFICIENTS_16KHZ,
        32000 => &HIGH_PASS_FILTER_COEFFICIENTS_32KHZ,
        48000 => &HIGH_PASS_FILTER_COEFFICIENTS_48KHZ,
        _ => panic!("unsupported sample rate: {sample_rate_hz}; expected 16000, 32000, or 48000"),
    }
}

/// Per-channel high-pass filter using cascaded biquad sections.
#[derive(Debug)]
pub struct HighPassFilter {
    sample_rate_hz: i32,
    filters: Vec<CascadedBiQuadFilter>,
}

impl HighPassFilter {
    pub fn new(sample_rate_hz: i32, num_channels: usize) -> Self {
        let coefficients = choose_coefficients(sample_rate_hz);
        let filters = (0..num_channels)
            .map(|_| CascadedBiQuadFilter::new(coefficients))
            .collect();
        Self {
            sample_rate_hz,
            filters,
        }
    }

    /// Process audio through the high-pass filter using an AudioBuffer.
    pub(crate) fn process(&mut self, audio: &mut AudioBuffer, use_split_band_data: bool) {
        debug_assert_eq!(self.filters.len(), audio.num_channels());
        if use_split_band_data {
            for (k, filter) in self
                .filters
                .iter_mut()
                .enumerate()
                .take(audio.num_channels())
            {
                let data = audio.split_band_mut(k, 0);
                filter.process_in_place(data);
            }
        } else {
            for (k, filter) in self
                .filters
                .iter_mut()
                .enumerate()
                .take(audio.num_channels())
            {
                let data = audio.channel_mut(k);
                filter.process_in_place(data);
            }
        }
    }

    /// Process audio through the high-pass filter using raw channel vectors.
    pub fn process_channels(&mut self, audio: &mut [Vec<f32>]) {
        debug_assert_eq!(self.filters.len(), audio.len());
        for (k, channel) in audio.iter_mut().enumerate() {
            self.filters[k].process_in_place(channel);
        }
    }

    pub(crate) fn sample_rate_hz(&self) -> i32 {
        self.sample_rate_hz
    }

    pub(crate) fn num_channels(&self) -> usize {
        self.filters.len()
    }
}
