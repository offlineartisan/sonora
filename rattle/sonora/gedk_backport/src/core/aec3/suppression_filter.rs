//! Suppression filter — applies the suppression gain in the frequency domain
//! and synthesizes the output using overlap-add with a sqrt-Hanning window.
//!
//! Ported from `modules/audio_processing/aec3/suppression_filter.h/cc`.

use std::mem::swap;

use crate::core::aec3::aec3_fft::Aec3Fft;
use crate::core::aec3::block::Block;
use crate::core::aec3::common::{
    FFT_LENGTH, FFT_LENGTH_BY_2, FFT_LENGTH_BY_2_PLUS_1, num_bands_for_rate, valid_full_band_rate,
};
use crate::core::aec3::fft_data::FftData;
use crate::core::aec3::vector_math::VectorMath;

/// Sqrt-Hanning window from Matlab command `win = sqrt(hanning(128))`.
const K_SQRT_HANNING: [f32; FFT_LENGTH] = [
    0.000_000_000_000_00,
    0.024_541_228_522_91,
    0.049_067_674_327_42,
    0.073_564_563_599_67,
    0.098_017_140_329_56,
    0.122_410_675_199_22,
    0.146_730_474_455_36,
    0.170_961_888_760_30,
    0.195_090_322_016_13,
    0.219_101_240_156_87,
    0.242_980_179_903_26,
    0.266_712_757_474_90,
    0.290_284_677_254_46,
    0.313_681_740_398_89,
    0.336_889_853_392_22,
    0.359_895_036_534_99,
    0.382_683_432_365_09,
    0.405_241_314_004_99,
    0.427_555_093_430_28,
    0.449_611_329_654_61,
    0.471_396_736_826_00,
    0.492_898_192_229_78,
    0.514_102_744_193_22,
    0.534_997_619_887_10,
    0.555_570_233_019_60,
    0.575_808_191_417_85,
    0.595_699_304_492_43,
    0.615_231_590_580_63,
    0.634_393_284_163_65,
    0.653_172_842_953_78,
    0.671_558_954_847_02,
    0.689_540_544_737_07,
    0.707_106_781_186_55,
    0.724_247_082_951_47,
    0.740_951_125_354_96,
    0.757_208_846_506_48,
    0.773_010_453_362_74,
    0.788_346_427_626_61,
    0.803_207_531_480_64,
    0.817_584_813_151_58,
    0.831_469_612_302_55,
    0.844_853_565_249_71,
    0.857_728_610_000_27,
    0.870_086_991_108_71,
    0.881_921_264_348_35,
    0.893_224_301_195_52,
    0.903_989_293_123_44,
    0.914_209_755_703_53,
    0.923_879_532_511_29,
    0.932_992_798_834_74,
    0.941_544_065_183_02,
    0.949_528_180_593_04,
    0.956_940_335_732_21,
    0.963_776_065_795_44,
    0.970_031_253_194_54,
    0.975_702_130_038_53,
    0.980_785_280_403_23,
    0.985_277_642_388_94,
    0.989_176_509_964_78,
    0.992_479_534_598_71,
    0.995_184_726_672_20,
    0.997_290_456_678_69,
    0.998_795_456_205_17,
    0.999_698_818_696_20,
    1.000_000_000_000_00,
    0.999_698_818_696_20,
    0.998_795_456_205_17,
    0.997_290_456_678_69,
    0.995_184_726_672_20,
    0.992_479_534_598_71,
    0.989_176_509_964_78,
    0.985_277_642_388_94,
    0.980_785_280_403_23,
    0.975_702_130_038_53,
    0.970_031_253_194_54,
    0.963_776_065_795_44,
    0.956_940_335_732_21,
    0.949_528_180_593_04,
    0.941_544_065_183_02,
    0.932_992_798_834_74,
    0.923_879_532_511_29,
    0.914_209_755_703_53,
    0.903_989_293_123_44,
    0.893_224_301_195_52,
    0.881_921_264_348_35,
    0.870_086_991_108_71,
    0.857_728_610_000_27,
    0.844_853_565_249_71,
    0.831_469_612_302_55,
    0.817_584_813_151_58,
    0.803_207_531_480_64,
    0.788_346_427_626_61,
    0.773_010_453_362_74,
    0.757_208_846_506_48,
    0.740_951_125_354_96,
    0.724_247_082_951_47,
    0.707_106_781_186_55,
    0.689_540_544_737_07,
    0.671_558_954_847_02,
    0.653_172_842_953_78,
    0.634_393_284_163_65,
    0.615_231_590_580_63,
    0.595_699_304_492_43,
    0.575_808_191_417_85,
    0.555_570_233_019_60,
    0.534_997_619_887_10,
    0.514_102_744_193_22,
    0.492_898_192_229_78,
    0.471_396_736_826_00,
    0.449_611_329_654_61,
    0.427_555_093_430_28,
    0.405_241_314_004_99,
    0.382_683_432_365_09,
    0.359_895_036_534_99,
    0.336_889_853_392_22,
    0.313_681_740_398_89,
    0.290_284_677_254_46,
    0.266_712_757_474_90,
    0.242_980_179_903_26,
    0.219_101_240_156_87,
    0.195_090_322_016_13,
    0.170_961_888_760_30,
    0.146_730_474_455_36,
    0.122_410_675_199_22,
    0.098_017_140_329_56,
    0.073_564_563_599_67,
    0.049_067_674_327_42,
    0.024_541_228_522_91,
];

/// Applies frequency-domain suppression gain and comfort noise, then
/// synthesizes the output using overlap-add with a sqrt-Hanning window.
#[derive(Debug)]
pub(crate) struct SuppressionFilter {
    sample_rate_hz: usize,
    num_capture_channels: usize,
    fft: Aec3Fft,
    vector_math: VectorMath,
    e_output_old: Vec<Vec<[f32; FFT_LENGTH_BY_2]>>,
}

impl SuppressionFilter {
    pub(crate) fn new(sample_rate_hz: usize, num_capture_channels: usize) -> Self {
        debug_assert!(valid_full_band_rate(sample_rate_hz));
        let num_bands = num_bands_for_rate(sample_rate_hz);
        let backend = crate::core::simd::detect_backend();
        Self {
            sample_rate_hz,
            num_capture_channels,
            fft: Aec3Fft::new(),
            vector_math: VectorMath::new(backend),
            e_output_old: vec![vec![[0.0; FFT_LENGTH_BY_2]; num_capture_channels]; num_bands],
        }
    }

    /// Applies the suppression gain and comfort noise to the error signal.
    pub(crate) fn apply_gain(
        &mut self,
        comfort_noise: &[FftData],
        comfort_noise_high_band: &[FftData],
        suppression_gain: &[f32; FFT_LENGTH_BY_2_PLUS_1],
        high_bands_gain: f32,
        e_lowest_band: &[FftData],
        e: &mut Block,
    ) {
        debug_assert_eq!(e.num_bands(), num_bands_for_rate(self.sample_rate_hz));

        // Comfort noise gain is sqrt(1-g^2), where g is the suppression gain.
        let mut noise_gain = [0.0f32; FFT_LENGTH_BY_2_PLUS_1];
        for (ng_i, &sg_i) in noise_gain.iter_mut().zip(suppression_gain.iter()) {
            *ng_i = 1.0 - sg_i * sg_i;
        }
        self.vector_math.sqrt(&mut noise_gain);

        let high_bands_noise_scaling = 0.4 * (1.0 - high_bands_gain * high_bands_gain).sqrt();

        for ch in 0..self.num_capture_channels {
            let mut e_freq = FftData::default();

            // Analysis filterbank.
            e_freq.assign(&e_lowest_band[ch]);

            for (((e_re, e_im), (&sg_i, &ng_i)), (&cn_re, &cn_im)) in e_freq
                .re
                .iter_mut()
                .zip(e_freq.im.iter_mut())
                .zip(suppression_gain.iter().zip(noise_gain.iter()))
                .zip(comfort_noise[ch].re.iter().zip(comfort_noise[ch].im.iter()))
            {
                // Apply suppression gains.
                let e_real = *e_re * sg_i;
                let e_imag = *e_im * sg_i;

                // Scale and add the comfort noise.
                *e_re = e_real + ng_i * cn_re;
                *e_im = e_imag + ng_i * cn_im;
            }

            // Synthesis filterbank.
            let mut e_extended = [0.0f32; FFT_LENGTH];
            const K_IFFT_NORMALIZATION: f32 = 2.0 / FFT_LENGTH as f32;
            self.fft.ifft(&e_freq, &mut e_extended);

            let e0 = e.view_mut(0, ch);

            // Window and add the first half of e_extended with the second half
            // of e_extended from the previous block.
            #[allow(clippy::needless_range_loop, reason = "index used in arithmetic")]
            for i in 0..FFT_LENGTH_BY_2 {
                let e0_i = self.e_output_old[0][ch][i] * K_SQRT_HANNING[FFT_LENGTH_BY_2 + i]
                    + e_extended[i] * K_SQRT_HANNING[i];
                e0[i] = e0_i * K_IFFT_NORMALIZATION;
            }

            // The second half of e_extended is stored for the succeeding frame.
            self.e_output_old[0][ch].copy_from_slice(&e_extended[FFT_LENGTH_BY_2..FFT_LENGTH]);

            // Apply suppression gain to upper bands.
            for b in 1..e.num_bands() {
                let e_band = e.view_mut(b, ch);
                for sample in &mut e_band[..FFT_LENGTH_BY_2] {
                    *sample *= high_bands_gain;
                }
            }

            // Add comfort noise to band 1.
            if e.num_bands() > 1 {
                let mut cn_high = FftData::default();
                cn_high.assign(&comfort_noise_high_band[ch]);
                let mut time_domain_high_band_noise = [0.0f32; FFT_LENGTH];
                self.fft.ifft(&cn_high, &mut time_domain_high_band_noise);

                let e1 = e.view_mut(1, ch);
                let gain = high_bands_noise_scaling * K_IFFT_NORMALIZATION;
                for (e1_sample, &noise) in e1[..FFT_LENGTH_BY_2]
                    .iter_mut()
                    .zip(time_domain_high_band_noise[..FFT_LENGTH_BY_2].iter())
                {
                    *e1_sample += noise * gain;
                }
            }

            // Delay upper bands to match the delay of the filter bank.
            for (b, old_band) in self
                .e_output_old
                .iter_mut()
                .enumerate()
                .take(e.num_bands())
                .skip(1)
            {
                let e_band = e.view_mut(b, ch);
                for (e_sample, old_sample) in e_band[..FFT_LENGTH_BY_2]
                    .iter_mut()
                    .zip(old_band[ch][..FFT_LENGTH_BY_2].iter_mut())
                {
                    swap(e_sample, old_sample);
                }
            }

            // Clamp output of all bands.
            for b in 0..e.num_bands() {
                let e_band = e.view_mut(b, ch);
                for sample in &mut e_band[..FFT_LENGTH_BY_2] {
                    *sample = sample.clamp(-32768.0, 32767.0);
                }
            }
        }
    }
}
