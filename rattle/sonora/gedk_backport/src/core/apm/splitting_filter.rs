//! Band-splitting filter for 2-band (32 kHz) and 3-band (48 kHz) operation.
//!
//! Splits a fullband audio frame into sub-band frames using QMF filter banks:
//! - **2-band** (32 kHz → 2 × 160 samples): allpass-based QMF from SPL library
//! - **3-band** (48 kHz → 3 × 160 samples): FIR filter bank with DCT modulation
//!
//! Ported from `modules/audio_processing/splitting_filter.h/cc` and
//! `common_audio/signal_processing/splitting_filter.c`.

use crate::core::common_audio::channel_buffer::ChannelBuffer;

use crate::core::apm::three_band_filter_bank::ThreeBandFilterBank;

const SAMPLES_PER_BAND: usize = 160;
const TWO_BAND_FILTER_SAMPLES_PER_FRAME: usize = 320;

// ---------------------------------------------------------------------------
// 2-band QMF filter (ported from common_audio/signal_processing/splitting_filter.c)
// ---------------------------------------------------------------------------

const ALL_PASS_FILTER_1: [f32; 3] = [0.097_930_91, 0.564_300_54, 0.873_733_5];
const ALL_PASS_FILTER_2: [f32; 3] = [0.325_515_75, 0.748_626_7, 0.961_456_3];

/// State size for one allpass QMF filter chain (3 cascaded first-order sections,
/// each needing 2 state values = 6 total).
const QMF_STATE_SIZE: usize = 6;

/// Three cascaded first-order allpass sections.
///
/// Each section implements:
///   y[n] = x[n-1] + a * (x[n] - y[n-1])
///
/// The three sections alternate between two scratch buffers to avoid allocation.
fn allpass_qmf(
    in_data: &mut [f32; SAMPLES_PER_BAND],
    out_data: &mut [f32; SAMPLES_PER_BAND],
    coefficients: &[f32; 3],
    state: &mut [f32; QMF_STATE_SIZE],
) {
    let data_length = SAMPLES_PER_BAND;

    // First cascade: in_data → out_data
    let diff = in_data[0] - state[1];
    out_data[0] = state[0] + coefficients[0] * diff;
    for k in 1..data_length {
        let diff = in_data[k] - out_data[k - 1];
        out_data[k] = in_data[k - 1] + coefficients[0] * diff;
    }
    state[0] = in_data[data_length - 1];
    state[1] = out_data[data_length - 1];

    // Second cascade: out_data → in_data
    let diff = out_data[0] - state[3];
    in_data[0] = state[2] + coefficients[1] * diff;
    for k in 1..data_length {
        let diff = out_data[k] - in_data[k - 1];
        in_data[k] = out_data[k - 1] + coefficients[1] * diff;
    }
    state[2] = out_data[data_length - 1];
    state[3] = in_data[data_length - 1];

    // Third cascade: in_data → out_data
    let diff = in_data[0] - state[5];
    out_data[0] = state[4] + coefficients[2] * diff;
    for k in 1..data_length {
        let diff = in_data[k] - out_data[k - 1];
        out_data[k] = in_data[k - 1] + coefficients[2] * diff;
    }
    state[4] = in_data[data_length - 1];
    state[5] = out_data[data_length - 1];
}

/// Split a fullband signal into low-band and high-band using QMF analysis.
fn analysis_qmf(
    in_data: &[f32; TWO_BAND_FILTER_SAMPLES_PER_FRAME],
    low_band: &mut [f32; SAMPLES_PER_BAND],
    high_band: &mut [f32; SAMPLES_PER_BAND],
    filter_state1: &mut [f32; QMF_STATE_SIZE],
    filter_state2: &mut [f32; QMF_STATE_SIZE],
) {
    // Split even and odd samples (stack arrays, matching C++).
    let mut half_in1 = [0.0f32; SAMPLES_PER_BAND];
    let mut half_in2 = [0.0f32; SAMPLES_PER_BAND];
    for i in 0..SAMPLES_PER_BAND {
        half_in2[i] = in_data[2 * i];
        half_in1[i] = in_data[2 * i + 1];
    }

    // Allpass filter even and odd samples independently.
    let mut filter1 = [0.0f32; SAMPLES_PER_BAND];
    let mut filter2 = [0.0f32; SAMPLES_PER_BAND];
    allpass_qmf(
        &mut half_in1,
        &mut filter1,
        &ALL_PASS_FILTER_1,
        filter_state1,
    );
    allpass_qmf(
        &mut half_in2,
        &mut filter2,
        &ALL_PASS_FILTER_2,
        filter_state2,
    );

    // Sum and difference to get low and high bands.
    for i in 0..SAMPLES_PER_BAND {
        low_band[i] = (filter1[i] + filter2[i]) * 0.5;
        high_band[i] = (filter1[i] - filter2[i]) * 0.5;
    }
}

/// Merge low-band and high-band into a fullband signal using QMF synthesis.
fn synthesis_qmf(
    low_band: &[f32; SAMPLES_PER_BAND],
    high_band: &[f32; SAMPLES_PER_BAND],
    out_data: &mut [f32; TWO_BAND_FILTER_SAMPLES_PER_FRAME],
    filter_state1: &mut [f32; QMF_STATE_SIZE],
    filter_state2: &mut [f32; QMF_STATE_SIZE],
) {
    // Sum and difference channels (stack arrays, matching C++).
    let mut half_in1 = [0.0f32; SAMPLES_PER_BAND];
    let mut half_in2 = [0.0f32; SAMPLES_PER_BAND];
    for i in 0..SAMPLES_PER_BAND {
        half_in1[i] = low_band[i] + high_band[i];
        half_in2[i] = low_band[i] - high_band[i];
    }

    // Allpass filter.
    let mut filter1 = [0.0f32; SAMPLES_PER_BAND];
    let mut filter2 = [0.0f32; SAMPLES_PER_BAND];
    allpass_qmf(
        &mut half_in1,
        &mut filter1,
        &ALL_PASS_FILTER_2,
        filter_state1,
    );
    allpass_qmf(
        &mut half_in2,
        &mut filter2,
        &ALL_PASS_FILTER_1,
        filter_state2,
    );

    // Interleave with saturation (matching C++ int16 range clamp).
    for i in 0..SAMPLES_PER_BAND {
        out_data[2 * i] = filter2[i].clamp(-32768.0, 32767.0);
        out_data[2 * i + 1] = filter1[i].clamp(-32768.0, 32767.0);
    }
}

// ---------------------------------------------------------------------------
// TwoBandsStates
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct TwoBandsStates {
    analysis_state1: [f32; QMF_STATE_SIZE],
    analysis_state2: [f32; QMF_STATE_SIZE],
    synthesis_state1: [f32; QMF_STATE_SIZE],
    synthesis_state2: [f32; QMF_STATE_SIZE],
}

impl TwoBandsStates {
    fn new() -> Self {
        Self {
            analysis_state1: [0.0; QMF_STATE_SIZE],
            analysis_state2: [0.0; QMF_STATE_SIZE],
            synthesis_state1: [0.0; QMF_STATE_SIZE],
            synthesis_state2: [0.0; QMF_STATE_SIZE],
        }
    }
}

// ---------------------------------------------------------------------------
// SplittingFilter
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum FilterState {
    TwoBand(Vec<TwoBandsStates>),
    ThreeBand(Vec<ThreeBandFilterBank>),
}

/// Band-splitting filter supporting 2-band and 3-band operation.
///
/// For each block, call [`analysis`] to split into bands, then [`synthesis`]
/// to merge them back.
#[derive(Debug)]
pub(crate) struct SplittingFilter {
    num_bands: usize,
    state: FilterState,
}

impl SplittingFilter {
    /// Create a new splitting filter.
    ///
    /// - `num_channels`: number of audio channels
    /// - `num_bands`: 2 (for 32 kHz) or 3 (for 48 kHz)
    pub(crate) fn new(num_channels: usize, num_bands: usize) -> Self {
        assert!(num_bands == 2 || num_bands == 3, "num_bands must be 2 or 3");
        let state = match num_bands {
            2 => FilterState::TwoBand((0..num_channels).map(|_| TwoBandsStates::new()).collect()),
            3 => FilterState::ThreeBand(
                (0..num_channels)
                    .map(|_| ThreeBandFilterBank::new())
                    .collect(),
            ),
            _ => unreachable!(),
        };
        Self { num_bands, state }
    }

    /// Split fullband data into sub-bands.
    pub(crate) fn analysis(&mut self, data: &ChannelBuffer<f32>, bands: &mut ChannelBuffer<f32>) {
        debug_assert_eq!(self.num_bands, bands.num_bands());
        debug_assert_eq!(data.num_channels(), bands.num_channels());
        debug_assert_eq!(
            data.num_frames(),
            bands.num_frames_per_band() * bands.num_bands()
        );
        match &mut self.state {
            FilterState::TwoBand(states) => {
                Self::two_bands_analysis(states, data, bands);
            }
            FilterState::ThreeBand(banks) => {
                Self::three_bands_analysis(banks, data, bands);
            }
        }
    }

    /// Merge sub-bands back into fullband data.
    pub(crate) fn synthesis(&mut self, bands: &ChannelBuffer<f32>, data: &mut ChannelBuffer<f32>) {
        debug_assert_eq!(self.num_bands, bands.num_bands());
        debug_assert_eq!(data.num_channels(), bands.num_channels());
        debug_assert_eq!(
            data.num_frames(),
            bands.num_frames_per_band() * bands.num_bands()
        );
        match &mut self.state {
            FilterState::TwoBand(states) => {
                Self::two_bands_synthesis(states, bands, data);
            }
            FilterState::ThreeBand(banks) => {
                Self::three_bands_synthesis(banks, bands, data);
            }
        }
    }

    fn two_bands_analysis(
        states: &mut [TwoBandsStates],
        data: &ChannelBuffer<f32>,
        bands: &mut ChannelBuffer<f32>,
    ) {
        debug_assert_eq!(states.len(), data.num_channels());
        debug_assert_eq!(data.num_frames(), TWO_BAND_FILTER_SAMPLES_PER_FRAME);

        for (i, state) in states.iter_mut().enumerate() {
            let mut low_band = [0.0f32; SAMPLES_PER_BAND];
            let mut high_band = [0.0f32; SAMPLES_PER_BAND];

            // C++ uses channels(0)[i] with num_frames() length, which reads
            // the full channel data across all bands (320 samples).
            let in_data: &[f32; TWO_BAND_FILTER_SAMPLES_PER_FRAME] =
                data.bands(i).try_into().unwrap();
            analysis_qmf(
                in_data,
                &mut low_band,
                &mut high_band,
                &mut state.analysis_state1,
                &mut state.analysis_state2,
            );

            bands.channel_mut(0, i).copy_from_slice(&low_band);
            bands.channel_mut(1, i).copy_from_slice(&high_band);
        }
    }

    fn two_bands_synthesis(
        states: &mut [TwoBandsStates],
        bands: &ChannelBuffer<f32>,
        data: &mut ChannelBuffer<f32>,
    ) {
        debug_assert!(data.num_channels() <= states.len());
        debug_assert_eq!(data.num_frames(), TWO_BAND_FILTER_SAMPLES_PER_FRAME);

        for (i, state) in states.iter_mut().enumerate().take(data.num_channels()) {
            let mut low_band = [0.0f32; SAMPLES_PER_BAND];
            let mut high_band = [0.0f32; SAMPLES_PER_BAND];
            low_band.copy_from_slice(bands.channel(0, i));
            high_band.copy_from_slice(bands.channel(1, i));

            // C++ writes to channels(0)[i] with full num_frames() length.
            let out_data: &mut [f32; TWO_BAND_FILTER_SAMPLES_PER_FRAME] =
                data.bands_mut(i).try_into().unwrap();
            synthesis_qmf(
                &low_band,
                &high_band,
                out_data,
                &mut state.synthesis_state1,
                &mut state.synthesis_state2,
            );
        }
    }

    fn three_bands_analysis(
        banks: &mut [ThreeBandFilterBank],
        data: &ChannelBuffer<f32>,
        bands: &mut ChannelBuffer<f32>,
    ) {
        use crate::core::apm::three_band_filter_bank::{
            FULL_BAND_SIZE, NUM_BANDS, SPLIT_BAND_SIZE,
        };
        debug_assert_eq!(banks.len(), data.num_channels());
        debug_assert_eq!(data.num_frames(), FULL_BAND_SIZE);
        debug_assert_eq!(bands.num_frames(), FULL_BAND_SIZE);
        debug_assert_eq!(bands.num_bands(), NUM_BANDS);
        debug_assert_eq!(bands.num_frames_per_band(), SPLIT_BAND_SIZE);

        for (i, bank) in banks.iter_mut().enumerate() {
            // C++ uses channels_view()[i] which gives the full 480 samples.
            let input: &[f32; FULL_BAND_SIZE] = data.bands(i).try_into().unwrap();
            let mut output = [[0.0f32; SPLIT_BAND_SIZE]; NUM_BANDS];
            bank.analysis(input, &mut output);
            for (band, out) in output.iter().enumerate() {
                bands.channel_mut(band, i).copy_from_slice(out);
            }
        }
    }

    fn three_bands_synthesis(
        banks: &mut [ThreeBandFilterBank],
        bands: &ChannelBuffer<f32>,
        data: &mut ChannelBuffer<f32>,
    ) {
        use crate::core::apm::three_band_filter_bank::{
            FULL_BAND_SIZE, NUM_BANDS, SPLIT_BAND_SIZE,
        };
        debug_assert!(data.num_channels() <= banks.len());
        debug_assert_eq!(data.num_frames(), FULL_BAND_SIZE);
        debug_assert_eq!(bands.num_frames(), FULL_BAND_SIZE);
        debug_assert_eq!(bands.num_bands(), NUM_BANDS);
        debug_assert_eq!(bands.num_frames_per_band(), SPLIT_BAND_SIZE);

        for (i, bank) in banks.iter_mut().enumerate().take(data.num_channels()) {
            let mut input = [[0.0f32; SPLIT_BAND_SIZE]; NUM_BANDS];
            for (band, inp) in input.iter_mut().enumerate() {
                inp.copy_from_slice(bands.channel(band, i));
            }
            let output: &mut [f32; FULL_BAND_SIZE] = data.bands_mut(i).try_into().unwrap();
            bank.synthesis(&input, output);
        }
    }
}
