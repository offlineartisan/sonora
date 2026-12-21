//! 256-point FFT wrapper for the noise suppressor.
//!
//! Wraps the Ooura fft4g algorithm to convert between time-domain
//! frames and split real/imaginary frequency-domain arrays.
//!
//! C++ source: `webrtc/modules/audio_processing/ns/ns_fft.cc`

use crate::core::fft::fft4g::Fft4g;

use crate::core::ns::config::{FFT_SIZE, FFT_SIZE_BY_2_PLUS_1};

/// 256-point real FFT for noise suppression.
///
/// Maintains pre-initialized twiddle tables for the Ooura fft4g algorithm.
#[derive(Debug)]
pub(crate) struct NsFft {
    fft: Fft4g,
}

impl Default for NsFft {
    fn default() -> Self {
        Self {
            fft: Fft4g::new(FFT_SIZE),
        }
    }
}

impl NsFft {
    /// Forward FFT: time domain -> split real/imaginary arrays.
    ///
    /// `time_data` is transformed in-place (used as scratch), then the
    /// packed output is split into separate `real` and `imag` arrays
    /// of length `FFT_SIZE_BY_2_PLUS_1` (129).
    pub(crate) fn fft(
        &mut self,
        time_data: &mut [f32; FFT_SIZE],
        real: &mut [f32; FFT_SIZE],
        imag: &mut [f32; FFT_SIZE],
    ) {
        self.fft.rdft(time_data);

        // Ooura packing: time_data[0] = DC, time_data[1] = Nyquist,
        // time_data[2k], time_data[2k+1] = real/imag of bin k.
        imag[0] = 0.0;
        real[0] = time_data[0];

        imag[FFT_SIZE_BY_2_PLUS_1 - 1] = 0.0;
        real[FFT_SIZE_BY_2_PLUS_1 - 1] = time_data[1];

        for i in 1..FFT_SIZE_BY_2_PLUS_1 - 1 {
            real[i] = time_data[2 * i];
            imag[i] = time_data[2 * i + 1];
        }
    }

    /// Inverse FFT: split real/imaginary arrays -> time domain.
    ///
    /// Re-packs `real` and `imag` into the Ooura format, performs the
    /// inverse FFT, and scales the output by `2/N`.
    pub(crate) fn ifft(&mut self, real: &[f32], imag: &[f32], time_data: &mut [f32; FFT_SIZE]) {
        // Pack into Ooura format.
        time_data[0] = real[0];
        time_data[1] = real[FFT_SIZE_BY_2_PLUS_1 - 1];
        for i in 1..FFT_SIZE_BY_2_PLUS_1 - 1 {
            time_data[2 * i] = real[i];
            time_data[2 * i + 1] = imag[i];
        }

        self.fft.irdft(time_data);

        // Scale the output (Ooura convention).
        let scaling = 2.0 / FFT_SIZE as f32;
        for d in time_data.iter_mut() {
            *d *= scaling;
        }
    }
}
