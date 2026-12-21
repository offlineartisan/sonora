//! FFT data type for AEC3.
//!
//! Ported from `modules/audio_processing/aec3/fft_data.h` and
//! `fft_data_avx2.cc`.

use crate::core::aec3::common::{FFT_LENGTH, FFT_LENGTH_BY_2, FFT_LENGTH_BY_2_PLUS_1};

/// Holds the real and imaginary parts produced from a 128-point real-valued FFT.
///
/// The FFT of a real 128-sample signal produces 65 complex bins (DC through
/// Nyquist). The DC and Nyquist bins are always real-valued, so `im[0]` and
/// `im[64]` are kept at zero.
#[derive(Clone, Debug)]
pub(crate) struct FftData {
    pub re: [f32; FFT_LENGTH_BY_2_PLUS_1],
    pub im: [f32; FFT_LENGTH_BY_2_PLUS_1],
}

impl Default for FftData {
    fn default() -> Self {
        Self {
            re: [0.0; FFT_LENGTH_BY_2_PLUS_1],
            im: [0.0; FFT_LENGTH_BY_2_PLUS_1],
        }
    }
}

impl FftData {
    /// Copies data from `src`, forcing `im[0]` and `im[N/2]` to zero.
    pub(crate) fn assign(&mut self, src: &Self) {
        self.re = src.re;
        self.im = src.im;
        self.im[0] = 0.0;
        self.im[FFT_LENGTH_BY_2] = 0.0;
    }

    /// Sets all bins to zero.
    pub(crate) fn clear(&mut self) {
        self.re.fill(0.0);
        self.im.fill(0.0);
    }

    /// Computes the power spectrum: `out[k] = re[k]^2 + im[k]^2`.
    ///
    /// Delegates to `crate::core::simd::power_spectrum` for SIMD acceleration.
    pub(crate) fn spectrum(&self, power_spectrum: &mut [f32; FFT_LENGTH_BY_2_PLUS_1]) {
        #[cfg(feature = "rattle")]
        {
            if crate::rattle::KernelSelector::use_opt() {
                crate::rattle::aec3_power_spectrum_65_opt(&self.re, &self.im, power_spectrum);
                return;
            }
            if crate::rattle::KernelSelector::use_aec3_base() {
                crate::rattle::aec3_power_spectrum_65_base(&self.re, &self.im, power_spectrum);
                return;
            }
        }
        #[cfg(feature = "orig_baseline")]
        crate::core::simd::detect_backend().power_spectrum(&self.re, &self.im, power_spectrum);
        #[cfg(not(feature = "orig_baseline"))]
        {
            static BACKEND: std::sync::OnceLock<crate::core::simd::SimdBackend> =
                std::sync::OnceLock::new();
            let backend = *BACKEND.get_or_init(crate::core::simd::detect_backend);
            backend.power_spectrum(&self.re, &self.im, power_spectrum);
        }
    }

    /// Unpacks from Ooura's interleaved format into separate re/im arrays.
    ///
    /// Ooura packs a 128-point real FFT result as:
    /// ```text
    /// v[0] = DC,  v[1] = Nyquist,
    /// v[2] = re[1], v[3] = im[1], v[4] = re[2], v[5] = im[2], ...
    /// ```
    pub(crate) fn copy_from_packed_array(&mut self, v: &[f32; FFT_LENGTH]) {
        self.re[0] = v[0];
        self.re[FFT_LENGTH_BY_2] = v[1];
        self.im[0] = 0.0;
        self.im[FFT_LENGTH_BY_2] = 0.0;
        for k in 1..FFT_LENGTH_BY_2 {
            self.re[k] = v[2 * k];
            self.im[k] = v[2 * k + 1];
        }
    }

    /// Packs re/im arrays back into Ooura's interleaved format.
    pub(crate) fn copy_to_packed_array(&self, v: &mut [f32; FFT_LENGTH]) {
        v[0] = self.re[0];
        v[1] = self.re[FFT_LENGTH_BY_2];
        for k in 1..FFT_LENGTH_BY_2 {
            v[2 * k] = self.re[k];
            v[2 * k + 1] = self.im[k];
        }
    }
}
