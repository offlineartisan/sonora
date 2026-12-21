//! Opt-in Rattle FFI dispatch (`--features rattle`) controlled by `SONORA_RATTLE`.
//!
//! Runtime selector values: `SONORA_RATTLE=rust|fft|aec3|ns|all|opt` (default: `all`).
//! Default Cargo builds omit this module and have zero Bazel/Rattle/cdylib dependency.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelSelector {
    Rust,
    Fft,
    Aec3,
    Ns,
    All,
    Opt,
}

impl KernelSelector {
    pub fn active() -> Self {
        static SELECTED: OnceLock<KernelSelector> = OnceLock::new();
        *SELECTED.get_or_init(|| match std::env::var("SONORA_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("all") => Self::All,
            Ok("rust") => Self::Rust,
            Ok("fft") => Self::Fft,
            Ok("aec3") => Self::Aec3,
            Ok("ns") => Self::Ns,
            Ok("opt") => Self::Opt,
            Ok(other) => {
                panic!("SONORA_RATTLE must be rust, fft, aec3, ns, all, or opt (got {other:?})")
            }
            Err(e) => panic!("invalid SONORA_RATTLE env var: {e}"),
        })
    }

    #[inline]
    pub fn use_fft_base() -> bool {
        matches!(Self::active(), Self::Fft | Self::All)
    }

    #[inline]
    pub fn use_aec3_base() -> bool {
        matches!(Self::active(), Self::Aec3 | Self::All)
    }

    #[inline]
    pub fn use_ns_base() -> bool {
        matches!(Self::active(), Self::Ns | Self::All)
    }

    #[inline]
    pub fn use_opt() -> bool {
        Self::active() == Self::Opt
    }
}

unsafe extern "C" {
    // Stage 3 baseline kernels
    fn sonora_ooura_128_forward(a: &mut [f32; 128]);
    fn sonora_ooura_128_inverse(a: &mut [f32; 128]);

    fn sonora_aec3_apply_filter_partition(
        x_re: &[f32; 65],
        x_im: &[f32; 65],
        h_re: &[f32; 65],
        h_im: &[f32; 65],
        s_re: &mut [f32; 65],
        s_im: &mut [f32; 65],
    );
    fn sonora_aec3_adapt_partition(
        x_re: &[f32; 65],
        x_im: &[f32; 65],
        g_re: &[f32; 65],
        g_im: &[f32; 65],
        h_re: &mut [f32; 65],
        h_im: &mut [f32; 65],
    );
    fn sonora_aec3_compute_freq_response_partition(
        h_re: &[f32; 65],
        h_im: &[f32; 65],
        h2: &mut [f32; 65],
    );
    fn sonora_aec3_power_spectrum_65(re: &[f32; 65], im: &[f32; 65], out: &mut [f32; 65]);
    fn sonora_aec3_linear_echo_power_65(
        e_re: &[f32; 65],
        e_im: &[f32; 65],
        y_re: &[f32; 65],
        y_im: &[f32; 65],
        s2: &mut [f32; 65],
    );

    fn sonora_ns_wiener_filter_update(
        num_analyzed_frames: i32,
        over_sub: f32,
        min_gain: f32,
        noise_spectrum: &[f32; 129],
        prev_noise_spectrum: &[f32; 129],
        parametric_noise_spectrum: &[f32; 129],
        signal_spectrum: &[f32; 129],
        spectrum_prev_process: &mut [f32; 129],
        initial_spectral_estimate: &mut [f32; 129],
        filter: &mut [f32; 129],
    );
    fn sonora_ns_wiener_apply_gain_129(
        filter: &[f32; 129],
        real: &mut [f32; 129],
        imag: &mut [f32; 129],
    );
    fn sonora_ns_compute_snr_129(
        filter: &[f32; 129],
        prev_signal_spectrum: &[f32; 129],
        signal_spectrum: &[f32; 129],
        prev_noise_spectrum: &[f32; 129],
        noise_spectrum: &[f32; 129],
        prior_snr: &mut [f32; 129],
        post_snr: &mut [f32; 129],
    );
    fn sonora_ns_compute_magnitude_spectrum_129(
        real: &[f32; 129],
        imag: &[f32; 129],
        signal_spectrum: &mut [f32; 129],
    );

    // Stage 4 roofline-optimized AVX2 f32x8 kernels (slices passed as explicit (ptr, len) pairs!)
    fn sonora_opt_ooura_128_forward(a: &mut [f32; 128]);
    fn sonora_opt_ooura_128_inverse(a: &mut [f32; 128]);

    fn sonora_opt_apply_filter_mono_ring(
        x_re: *const [f32; 65],
        x_re_len: usize,
        x_im: *const [f32; 65],
        x_im_len: usize,
        h_re: *const [f32; 65],
        h_re_len: usize,
        h_im: *const [f32; 65],
        h_im_len: usize,
        pos: usize,
        num_partitions: usize,
        s_re: &mut [f32; 65],
        s_im: &mut [f32; 65],
    );

    fn sonora_opt_adapt_partitions_mono_ring(
        x_re: *const [f32; 65],
        x_re_len: usize,
        x_im: *const [f32; 65],
        x_im_len: usize,
        g_re: &[f32; 65],
        g_im: &[f32; 65],
        pos: usize,
        num_partitions: usize,
        h_re: *mut [f32; 65],
        h_re_len: usize,
        h_im: *mut [f32; 65],
        h_im_len: usize,
    );

    fn sonora_opt_compute_freq_response_mono(
        h_re: *const [f32; 65],
        h_re_len: usize,
        h_im: *const [f32; 65],
        h_im_len: usize,
        num_partitions: usize,
        h2: *mut [f32; 65],
        h2_len: usize,
    );

    fn sonora_opt_power_spectrum_65(re: &[f32; 65], im: &[f32; 65], out: &mut [f32; 65]);
    fn sonora_opt_linear_echo_power_65(
        e_re: &[f32; 65],
        e_im: &[f32; 65],
        y_re: &[f32; 65],
        y_im: &[f32; 65],
        s2: &mut [f32; 65],
    );

    fn sonora_opt_wiener_update_and_apply(
        num_analyzed_frames: i32,
        over_sub: f32,
        min_gain: f32,
        noise_spectrum: &[f32; 129],
        prev_noise_spectrum: &[f32; 129],
        parametric_noise_spectrum: &[f32; 129],
        signal_spectrum: &[f32; 129],
        spectrum_prev_process: &mut [f32; 129],
        initial_spectral_estimate: &mut [f32; 129],
        filter: &mut [f32; 129],
        real: &mut [f32; 129],
        imag: &mut [f32; 129],
    );

    fn sonora_opt_compute_snr_129(
        filter: &[f32; 129],
        prev_signal_spectrum: &[f32; 129],
        signal_spectrum: &[f32; 129],
        prev_noise_spectrum: &[f32; 129],
        noise_spectrum: &[f32; 129],
        prior_snr: &mut [f32; 129],
        post_snr: &mut [f32; 129],
    );

    fn sonora_opt_compute_magnitude_spectrum_129(
        real: &[f32; 129],
        imag: &[f32; 129],
        signal_spectrum: &mut [f32; 129],
    );

    fn sonora_opt_max_square_peak_index(h_ptr: *const f32, h_len: usize) -> usize;

    fn sonora_opt_aec3_spectral_sum_mono_ring(
        spectra_ptr: *const [f32; 65],
        spectra_len: usize,
        pos: usize,
        num_spectra: usize,
        x2: &mut [f32; 65],
    );
}

#[inline]
pub fn ooura_128_forward_base(a: &mut [f32; 128]) {
    unsafe { sonora_ooura_128_forward(a) }
}

#[inline]
pub fn ooura_128_inverse_base(a: &mut [f32; 128]) {
    unsafe { sonora_ooura_128_inverse(a) }
}

#[inline]
pub fn ooura_128_forward_opt(a: &mut [f32; 128]) {
    unsafe { sonora_opt_ooura_128_forward(a) }
}

#[inline]
pub fn ooura_128_inverse_opt(a: &mut [f32; 128]) {
    unsafe { sonora_opt_ooura_128_inverse(a) }
}

#[inline]
pub fn aec3_apply_filter_partition_base(
    x_re: &[f32; 65],
    x_im: &[f32; 65],
    h_re: &[f32; 65],
    h_im: &[f32; 65],
    s_re: &mut [f32; 65],
    s_im: &mut [f32; 65],
) {
    unsafe { sonora_aec3_apply_filter_partition(x_re, x_im, h_re, h_im, s_re, s_im) }
}

#[inline]
pub fn aec3_adapt_partition_base(
    x_re: &[f32; 65],
    x_im: &[f32; 65],
    g_re: &[f32; 65],
    g_im: &[f32; 65],
    h_re: &mut [f32; 65],
    h_im: &mut [f32; 65],
) {
    unsafe { sonora_aec3_adapt_partition(x_re, x_im, g_re, g_im, h_re, h_im) }
}

#[inline]
pub fn aec3_compute_freq_response_partition_base(
    h_re: &[f32; 65],
    h_im: &[f32; 65],
    h2: &mut [f32; 65],
) {
    unsafe { sonora_aec3_compute_freq_response_partition(h_re, h_im, h2) }
}

#[inline]
pub fn aec3_power_spectrum_65_base(re: &[f32; 65], im: &[f32; 65], out: &mut [f32; 65]) {
    unsafe { sonora_aec3_power_spectrum_65(re, im, out) }
}

#[inline]
pub fn aec3_linear_echo_power_65_base(
    e_re: &[f32; 65],
    e_im: &[f32; 65],
    y_re: &[f32; 65],
    y_im: &[f32; 65],
    s2: &mut [f32; 65],
) {
    unsafe { sonora_aec3_linear_echo_power_65(e_re, e_im, y_re, y_im, s2) }
}

#[inline]
pub fn aec3_apply_filter_mono_ring_opt(
    x_re: &[[f32; 65]],
    x_im: &[[f32; 65]],
    h_re: &[[f32; 65]],
    h_im: &[[f32; 65]],
    pos: usize,
    num_partitions: usize,
    s_re: &mut [f32; 65],
    s_im: &mut [f32; 65],
) {
    unsafe {
        sonora_opt_apply_filter_mono_ring(
            x_re.as_ptr(),
            x_re.len(),
            x_im.as_ptr(),
            x_im.len(),
            h_re.as_ptr(),
            h_re.len(),
            h_im.as_ptr(),
            h_im.len(),
            pos,
            num_partitions,
            s_re,
            s_im,
        );
    }
}

#[inline]
pub fn aec3_adapt_partitions_mono_ring_opt(
    x_re: &[[f32; 65]],
    x_im: &[[f32; 65]],
    g_re: &[f32; 65],
    g_im: &[f32; 65],
    pos: usize,
    num_partitions: usize,
    h_re: &mut [[f32; 65]],
    h_im: &mut [[f32; 65]],
) {
    unsafe {
        sonora_opt_adapt_partitions_mono_ring(
            x_re.as_ptr(),
            x_re.len(),
            x_im.as_ptr(),
            x_im.len(),
            g_re,
            g_im,
            pos,
            num_partitions,
            h_re.as_mut_ptr(),
            h_re.len(),
            h_im.as_mut_ptr(),
            h_im.len(),
        );
    }
}

#[inline]
pub fn aec3_compute_freq_response_mono_opt(
    h_re: &[[f32; 65]],
    h_im: &[[f32; 65]],
    num_partitions: usize,
    h2: &mut [[f32; 65]],
) {
    unsafe {
        sonora_opt_compute_freq_response_mono(
            h_re.as_ptr(),
            h_re.len(),
            h_im.as_ptr(),
            h_im.len(),
            num_partitions,
            h2.as_mut_ptr(),
            h2.len(),
        );
    }
}

#[inline]
pub fn aec3_power_spectrum_65_opt(re: &[f32; 65], im: &[f32; 65], out: &mut [f32; 65]) {
    unsafe { sonora_opt_power_spectrum_65(re, im, out) }
}

#[inline]
pub fn aec3_linear_echo_power_65_opt(
    e_re: &[f32; 65],
    e_im: &[f32; 65],
    y_re: &[f32; 65],
    y_im: &[f32; 65],
    s2: &mut [f32; 65],
) {
    unsafe { sonora_opt_linear_echo_power_65(e_re, e_im, y_re, y_im, s2) }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ns_wiener_filter_update_base(
    num_analyzed_frames: i32,
    over_sub: f32,
    min_gain: f32,
    noise_spectrum: &[f32; 129],
    prev_noise_spectrum: &[f32; 129],
    parametric_noise_spectrum: &[f32; 129],
    signal_spectrum: &[f32; 129],
    spectrum_prev_process: &mut [f32; 129],
    initial_spectral_estimate: &mut [f32; 129],
    filter: &mut [f32; 129],
) {
    unsafe {
        sonora_ns_wiener_filter_update(
            num_analyzed_frames,
            over_sub,
            min_gain,
            noise_spectrum,
            prev_noise_spectrum,
            parametric_noise_spectrum,
            signal_spectrum,
            spectrum_prev_process,
            initial_spectral_estimate,
            filter,
        );
    }
}

#[inline]
pub fn ns_wiener_apply_gain_129_base(
    filter: &[f32; 129],
    real: &mut [f32; 129],
    imag: &mut [f32; 129],
) {
    unsafe { sonora_ns_wiener_apply_gain_129(filter, real, imag) }
}

#[inline]
pub fn ns_compute_snr_129_base(
    filter: &[f32; 129],
    prev_signal_spectrum: &[f32; 129],
    signal_spectrum: &[f32; 129],
    prev_noise_spectrum: &[f32; 129],
    noise_spectrum: &[f32; 129],
    prior_snr: &mut [f32; 129],
    post_snr: &mut [f32; 129],
) {
    unsafe {
        sonora_ns_compute_snr_129(
            filter,
            prev_signal_spectrum,
            signal_spectrum,
            prev_noise_spectrum,
            noise_spectrum,
            prior_snr,
            post_snr,
        );
    }
}

#[inline]
pub fn ns_compute_magnitude_spectrum_129_base(
    real: &[f32; 129],
    imag: &[f32; 129],
    signal_spectrum: &mut [f32; 129],
) {
    unsafe { sonora_ns_compute_magnitude_spectrum_129(real, imag, signal_spectrum) }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ns_wiener_update_and_apply_opt(
    num_analyzed_frames: i32,
    over_sub: f32,
    min_gain: f32,
    noise_spectrum: &[f32; 129],
    prev_noise_spectrum: &[f32; 129],
    parametric_noise_spectrum: &[f32; 129],
    signal_spectrum: &[f32; 129],
    spectrum_prev_process: &mut [f32; 129],
    initial_spectral_estimate: &mut [f32; 129],
    filter: &mut [f32; 129],
    real: &mut [f32; 129],
    imag: &mut [f32; 129],
) {
    unsafe {
        sonora_opt_wiener_update_and_apply(
            num_analyzed_frames,
            over_sub,
            min_gain,
            noise_spectrum,
            prev_noise_spectrum,
            parametric_noise_spectrum,
            signal_spectrum,
            spectrum_prev_process,
            initial_spectral_estimate,
            filter,
            real,
            imag,
        );
    }
}

#[inline]
pub fn ns_compute_snr_129_opt(
    filter: &[f32; 129],
    prev_signal_spectrum: &[f32; 129],
    signal_spectrum: &[f32; 129],
    prev_noise_spectrum: &[f32; 129],
    noise_spectrum: &[f32; 129],
    prior_snr: &mut [f32; 129],
    post_snr: &mut [f32; 129],
) {
    unsafe {
        sonora_opt_compute_snr_129(
            filter,
            prev_signal_spectrum,
            signal_spectrum,
            prev_noise_spectrum,
            noise_spectrum,
            prior_snr,
            post_snr,
        );
    }
}

#[inline]
pub fn ns_compute_magnitude_spectrum_129_opt(
    real: &[f32; 129],
    imag: &[f32; 129],
    signal_spectrum: &mut [f32; 129],
) {
    unsafe { sonora_opt_compute_magnitude_spectrum_129(real, imag, signal_spectrum) }
}

#[inline]
pub fn aec3_max_square_peak_index_opt(h: &[f32]) -> usize {
    unsafe { sonora_opt_max_square_peak_index(h.as_ptr(), h.len()) }
}

#[inline]
pub fn aec3_spectral_sum_mono_ring_opt(
    spectra: &[[f32; 65]],
    pos: usize,
    num_spectra: usize,
    x2: &mut [f32; 65],
) {
    unsafe {
        sonora_opt_aec3_spectral_sum_mono_ring(
            spectra.as_ptr(),
            spectra.len(),
            pos,
            num_spectra,
            x2,
        );
    }
}
