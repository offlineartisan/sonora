//! Pure-Rust GEDK DSP facade for `sonora` (`ooura_fft` + APM 16 kHz mono AEC3 + NS High).
//!
//! Exposes narrow slice/array entry points matching the frozen `sonora` oracle
//! under `dsp_flow/sonora/oracle/` with zero external crates beyond `std` and `gedk`.

use crate::core::aec3::config::{EchoCanceller3Config, TransparentModeType};
use crate::core::apm::audio_buffer::AudioBuffer;
use crate::core::apm::denormal_disabler::DenormalDisabler;
use crate::core::apm::echo_canceller3::EchoCanceller3;
use crate::core::apm::high_pass_filter::HighPassFilter;
use crate::core::apm::stream_config::StreamConfig;
use crate::core::fft::ooura_fft;
use crate::core::ns::config::{NsConfig, SuppressionLevel};
use crate::core::ns::noise_suppressor::NoiseSuppressor;

/// Sample rate for the frozen APM fixtures (16 kHz).
pub const APM_SAMPLE_RATE_HZ: u32 = 16_000;

/// Channel count for the frozen APM fixtures (mono).
pub const APM_CHANNELS: u16 = 1;

/// Samples per 10 ms frame at 16 kHz.
pub const APM_FRAME_LEN: usize = 160;

/// Fixed Ooura real FFT size.
pub const OOURA_FFT_SIZE: usize = 128;

/// Forward 128-point real Ooura FFT in-place.
#[inline]
pub fn ooura_128_forward(block: &mut [f32; OOURA_FFT_SIZE]) {
    ooura_fft::forward(block);
}

/// Inverse 128-point real Ooura FFT in-place.
#[inline]
pub fn ooura_128_inverse(block: &mut [f32; OOURA_FFT_SIZE]) {
    ooura_fft::inverse(block);
}

/// Run forward + inverse 128-point real Ooura FFT on packed frames.
pub fn ooura_128_batch(input: &[f32], fwd_out: &mut [f32], inv_out: &mut [f32]) {
    assert_eq!(input.len() % OOURA_FFT_SIZE, 0);
    assert_eq!(fwd_out.len(), input.len());
    assert_eq!(inv_out.len(), input.len());

    let num_frames = input.len() / OOURA_FFT_SIZE;
    let mut blk = [0.0f32; OOURA_FFT_SIZE];
    for f in 0..num_frames {
        let s = f * OOURA_FFT_SIZE;
        let e = s + OOURA_FFT_SIZE;
        blk.copy_from_slice(&input[s..e]);
        ooura_128_forward(&mut blk);
        fwd_out[s..e].copy_from_slice(&blk);
        ooura_128_inverse(&mut blk);
        inv_out[s..e].copy_from_slice(&blk);
    }
}

/// Telemetry summary produced after processing an APM frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ApmFrameMetrics {
    pub frames_processed: u64,
    pub render_rms: f32,
    pub capture_rms: f32,
    pub output_rms: f32,
}

/// Self-contained 16 kHz mono Sonora APM pipeline (HPF + AEC3 + NS High).
#[derive(Debug)]
pub struct SonoraApm {
    stream_config: StreamConfig,
    render_buffer: AudioBuffer,
    capture_buffer: AudioBuffer,
    high_pass_filter: HighPassFilter,
    echo_canceller: EchoCanceller3,
    noise_suppressor: NoiseSuppressor,
    frames_processed: u64,
}

impl Default for SonoraApm {
    fn default() -> Self {
        Self::new_16khz_mono_aec3_ns_high()
    }
}

impl SonoraApm {
    /// Construct a 16 kHz mono APM matching the frozen oracle configuration:
    /// `EchoCanceller::default()` (enforcing full-band HPF, Legacy transparent mode)
    /// and `NoiseSuppression { level: High, analyze_linear_aec_output_when_available: false }`.
    pub fn new_16khz_mono_aec3_ns_high() -> Self {
        let rate_hz = APM_SAMPLE_RATE_HZ as usize;
        let channels = APM_CHANNELS as usize;
        let stream_config = StreamConfig::new(APM_SAMPLE_RATE_HZ, APM_CHANNELS);

        let mut ec_config = EchoCanceller3Config::default();
        ec_config.echo_removal_control.transparent_mode = TransparentModeType::default();

        let render_buffer = AudioBuffer::new(rate_hz, channels, rate_hz, channels, rate_hz);
        let capture_buffer = AudioBuffer::new(rate_hz, channels, rate_hz, channels, rate_hz);
        let high_pass_filter = HighPassFilter::new(APM_SAMPLE_RATE_HZ as i32, channels);
        let echo_canceller = EchoCanceller3::new(ec_config, None, rate_hz, channels, channels);
        let noise_suppressor = NoiseSuppressor::new_with_bands(
            NsConfig {
                target_level: SuppressionLevel::K18dB,
            },
            1,
        );

        Self {
            stream_config,
            render_buffer,
            capture_buffer,
            high_pass_filter,
            echo_canceller,
            noise_suppressor,
            frames_processed: 0,
        }
    }

    /// Analyze a 160-sample render (far-end) frame in `[-1.0, 1.0]`.
    #[inline(never)]
    pub fn process_render_frame(&mut self, render: &[f32; APM_FRAME_LEN]) {
        let _denormal_disabler = unsafe { DenormalDisabler::new() };
        self.render_buffer
            .copy_from_float(&[render.as_slice()], &self.stream_config);
        self.echo_canceller.analyze_render(&self.render_buffer);
    }

    /// Process a 160-sample capture (near-end + echo + noise) frame in `[-1.0, 1.0]`.
    #[inline(never)]
    pub fn process_capture_frame(
        &mut self,
        capture: &[f32; APM_FRAME_LEN],
        output: &mut [f32; APM_FRAME_LEN],
    ) {
        let _denormal_disabler = unsafe { DenormalDisabler::new() };
        self.capture_buffer
            .copy_from_float(&[capture.as_slice()], &self.stream_config);

        // Phase 1: Full-band high-pass filter (enforced by EchoCanceller::default()).
        self.high_pass_filter
            .process(&mut self.capture_buffer, false);

        // Phase 2b: Echo controller capture analysis.
        self.echo_canceller.analyze_capture(&self.capture_buffer);

        // Phase 6: Noise suppression analysis (before echo cancellation).
        {
            let band0 = self.capture_buffer.split_band(0, 0);
            if let Ok(frame) = <&[f32; APM_FRAME_LEN]>::try_from(band0) {
                self.noise_suppressor.analyze(frame);
            }
        }

        // Phase 7: Echo cancellation.
        self.echo_canceller
            .process_capture(&mut self.capture_buffer, None, false);

        // Phase 7c: Noise suppression processing.
        {
            let band0 = self.capture_buffer.split_band_mut(0, 0);
            if let Ok(frame) = <&mut [f32; APM_FRAME_LEN]>::try_from(band0) {
                self.noise_suppressor.process(frame);
            }
        }

        self.capture_buffer
            .copy_to_float(&self.stream_config, &mut [output.as_mut_slice()]);
        self.frames_processed += 1;
    }

    /// Process paired render and capture frames and return telemetry metrics.
    pub fn process_frame(
        &mut self,
        render: &[f32; APM_FRAME_LEN],
        capture: &[f32; APM_FRAME_LEN],
        output: &mut [f32; APM_FRAME_LEN],
    ) -> ApmFrameMetrics {
        self.process_render_frame(render);
        self.process_capture_frame(capture, output);
        ApmFrameMetrics {
            frames_processed: self.frames_processed,
            render_rms: rms(render),
            capture_rms: rms(capture),
            output_rms: rms(output),
        }
    }

    /// Number of capture frames processed since creation.
    pub fn frames_processed(&self) -> u64 {
        self.frames_processed
    }
}

/// Process a complete packed stream of 160-sample frames.
pub fn process_apm_stream(render_all: &[f32], capture_all: &[f32], out_all: &mut [f32]) {
    assert_eq!(render_all.len(), capture_all.len());
    assert_eq!(render_all.len(), out_all.len());
    assert_eq!(render_all.len() % APM_FRAME_LEN, 0);

    let mut apm = SonoraApm::new_16khz_mono_aec3_ns_high();
    let num_frames = render_all.len() / APM_FRAME_LEN;
    let mut r_frame = [0.0f32; APM_FRAME_LEN];
    let mut c_frame = [0.0f32; APM_FRAME_LEN];
    let mut o_frame = [0.0f32; APM_FRAME_LEN];

    for f in 0..num_frames {
        let s = f * APM_FRAME_LEN;
        let e = s + APM_FRAME_LEN;
        r_frame.copy_from_slice(&render_all[s..e]);
        c_frame.copy_from_slice(&capture_all[s..e]);
        apm.process_render_frame(&r_frame);
        apm.process_capture_frame(&c_frame, &mut o_frame);
        out_all[s..e].copy_from_slice(&o_frame);
    }
}

#[inline]
fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&x| x * x).sum();
    (sum_sq / samples.len() as f32).sqrt()
}
