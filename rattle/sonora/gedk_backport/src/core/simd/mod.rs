mod fallback;

#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse2;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;

/// Available SIMD backends, selected at runtime based on CPU features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdBackend {
    /// Scalar fallback — works on all platforms.
    Scalar,
    /// x86/x86_64 SSE2 (128-bit, 4 floats at a time).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse2,
    /// x86/x86_64 AVX2 + FMA (256-bit, 8 floats at a time).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    /// ARM aarch64 NEON (128-bit, 4 floats at a time).
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl SimdBackend {
    /// Returns the name of this backend.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => "sse2",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => "avx2+fma",
            #[cfg(target_arch = "aarch64")]
            Self::Neon => "neon",
        }
    }

    /// Compute the dot product of two float slices.
    ///
    /// `a` and `b` must have the same length. Returns `sum of a[i]*b[i]`.
    pub fn dot_product(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        match self {
            Self::Scalar => fallback::dot_product(a, b),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Sse2 after confirming sse2 support.
            Self::Sse2 => unsafe { sse2::dot_product(a, b) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Avx2 after confirming avx2+fma support.
            Self::Avx2 => unsafe { avx2::dot_product(a, b) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is always available on aarch64.
            Self::Neon => unsafe { neon::dot_product(a, b) },
        }
    }

    /// Compute two dot products in parallel (for sinc resampler convolution).
    ///
    /// Returns (dot(input, k1), dot(input, k2)). All slices must have the
    /// same length.
    pub fn dual_dot_product(self, input: &[f32], k1: &[f32], k2: &[f32]) -> (f32, f32) {
        debug_assert_eq!(input.len(), k1.len());
        debug_assert_eq!(input.len(), k2.len());
        match self {
            Self::Scalar => fallback::dual_dot_product(input, k1, k2),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Sse2 after confirming sse2 support.
            Self::Sse2 => unsafe { sse2::dual_dot_product(input, k1, k2) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Avx2 after confirming avx2+fma support.
            Self::Avx2 => unsafe { avx2::dual_dot_product(input, k1, k2) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is always available on aarch64.
            Self::Neon => unsafe { neon::dual_dot_product(input, k1, k2) },
        }
    }

    /// Sinc resampler convolution: dual dot product with interpolation.
    ///
    /// Computes `(1-f)*dot(input,k1) + f*dot(input,k2)` where `f` is the
    /// `kernel_interpolation_factor`. Unlike [`dual_dot_product()`](Self::dual_dot_product) followed by
    /// scalar interpolation, this performs interpolation on SIMD vectors
    /// *before* horizontal reduction, matching C++ `SincResampler::Convolve_*`
    /// rounding behavior exactly.
    ///
    /// The scalar fallback interpolates in `f64` matching C++ `Convolve_C`.
    pub fn convolve_sinc(
        self,
        input: &[f32],
        k1: &[f32],
        k2: &[f32],
        kernel_interpolation_factor: f64,
    ) -> f32 {
        debug_assert_eq!(input.len(), k1.len());
        debug_assert_eq!(input.len(), k2.len());
        match self {
            Self::Scalar => fallback::convolve_sinc(input, k1, k2, kernel_interpolation_factor),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Sse2 after confirming sse2 support.
            Self::Sse2 => unsafe {
                sse2::convolve_sinc(input, k1, k2, kernel_interpolation_factor)
            },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Avx2 after confirming avx2+fma support.
            Self::Avx2 => unsafe {
                avx2::convolve_sinc(input, k1, k2, kernel_interpolation_factor)
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is always available on aarch64.
            Self::Neon => unsafe {
                neon::convolve_sinc(input, k1, k2, kernel_interpolation_factor)
            },
        }
    }

    /// Element-wise multiply-accumulate: `acc[i] += a[i] * b[i]`
    ///
    /// `acc`, `a`, and `b` must have the same length.
    pub fn multiply_accumulate(self, acc: &mut [f32], a: &[f32], b: &[f32]) {
        debug_assert_eq!(acc.len(), a.len());
        debug_assert_eq!(acc.len(), b.len());
        match self {
            Self::Scalar => fallback::multiply_accumulate(acc, a, b),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Sse2 after confirming sse2 support.
            Self::Sse2 => unsafe { sse2::multiply_accumulate(acc, a, b) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Avx2 after confirming avx2+fma support.
            Self::Avx2 => unsafe { avx2::multiply_accumulate(acc, a, b) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is always available on aarch64.
            Self::Neon => unsafe { neon::multiply_accumulate(acc, a, b) },
        }
    }

    /// Compute the sum of all elements in a slice.
    pub fn sum(self, x: &[f32]) -> f32 {
        match self {
            Self::Scalar => fallback::sum(x),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Sse2 after confirming sse2 support.
            Self::Sse2 => unsafe { sse2::sum(x) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: detect_backend() only returns Avx2 after confirming avx2+fma support.
            Self::Avx2 => unsafe { avx2::sum(x) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is always available on aarch64.
            Self::Neon => unsafe { neon::sum(x) },
        }
    }

    /// Elementwise square root: `x[i] = sqrt(x[i])`
    pub fn elementwise_sqrt(self, x: &mut [f32]) {
        match self {
            Self::Scalar => fallback::elementwise_sqrt(x),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe { sse2::elementwise_sqrt(x) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { avx2::elementwise_sqrt(x) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::elementwise_sqrt(x) },
        }
    }

    /// Elementwise vector multiplication: `z[i] = x[i] * y[i]`
    ///
    /// `x`, `y`, and `z` must have the same length.
    pub fn elementwise_multiply(self, x: &[f32], y: &[f32], z: &mut [f32]) {
        debug_assert_eq!(x.len(), y.len());
        debug_assert_eq!(x.len(), z.len());
        match self {
            Self::Scalar => fallback::elementwise_multiply(x, y, z),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe { sse2::elementwise_multiply(x, y, z) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { avx2::elementwise_multiply(x, y, z) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::elementwise_multiply(x, y, z) },
        }
    }

    /// Elementwise accumulate: `z[i] += x[i]`
    ///
    /// `x` and `z` must have the same length.
    pub fn elementwise_accumulate(self, x: &[f32], z: &mut [f32]) {
        debug_assert_eq!(x.len(), z.len());
        match self {
            Self::Scalar => fallback::elementwise_accumulate(x, z),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe { sse2::elementwise_accumulate(x, z) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { avx2::elementwise_accumulate(x, z) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::elementwise_accumulate(x, z) },
        }
    }

    /// Compute the power spectrum: `out[i] = re[i]^2 + im[i]^2`
    ///
    /// `re`, `im`, and `out` must have the same length.
    pub fn power_spectrum(self, re: &[f32], im: &[f32], out: &mut [f32]) {
        debug_assert_eq!(re.len(), im.len());
        debug_assert_eq!(re.len(), out.len());
        match self {
            Self::Scalar => fallback::power_spectrum(re, im, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe { sse2::power_spectrum(re, im, out) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { avx2::power_spectrum(re, im, out) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::power_spectrum(re, im, out) },
        }
    }

    /// Elementwise minimum: `out[i] = min(a[i], b[i])`
    ///
    /// `a`, `b`, and `out` must have the same length.
    pub fn elementwise_min(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        debug_assert_eq!(a.len(), b.len());
        debug_assert_eq!(a.len(), out.len());
        match self {
            Self::Scalar => fallback::elementwise_min(a, b, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe { sse2::elementwise_min(a, b, out) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { avx2::elementwise_min(a, b, out) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::elementwise_min(a, b, out) },
        }
    }

    /// Elementwise maximum: `out[i] = max(a[i], b[i])`
    ///
    /// `a`, `b`, and `out` must have the same length.
    pub fn elementwise_max(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        debug_assert_eq!(a.len(), b.len());
        debug_assert_eq!(a.len(), out.len());
        match self {
            Self::Scalar => fallback::elementwise_max(a, b, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe { sse2::elementwise_max(a, b, out) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { avx2::elementwise_max(a, b, out) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::elementwise_max(a, b, out) },
        }
    }

    /// Complex multiply-accumulate (AEC3 conjugate convention):
    ///   `acc_re[i] += x_re[i]*h_re[i] + x_im[i]*h_im[i]`
    ///   `acc_im[i] += x_re[i]*h_im[i] - x_im[i]*h_re[i]`
    ///
    /// All slices must have the same length.
    pub fn complex_multiply_accumulate(
        self,
        x_re: &[f32],
        x_im: &[f32],
        h_re: &[f32],
        h_im: &[f32],
        acc_re: &mut [f32],
        acc_im: &mut [f32],
    ) {
        debug_assert_eq!(x_re.len(), x_im.len());
        debug_assert_eq!(x_re.len(), h_re.len());
        debug_assert_eq!(x_re.len(), h_im.len());
        debug_assert_eq!(x_re.len(), acc_re.len());
        debug_assert_eq!(x_re.len(), acc_im.len());
        match self {
            Self::Scalar => {
                fallback::complex_multiply_accumulate(x_re, x_im, h_re, h_im, acc_re, acc_im);
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe {
                sse2::complex_multiply_accumulate(x_re, x_im, h_re, h_im, acc_re, acc_im);
            },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe {
                avx2::complex_multiply_accumulate(x_re, x_im, h_re, h_im, acc_re, acc_im);
            },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe {
                neon::complex_multiply_accumulate(x_re, x_im, h_re, h_im, acc_re, acc_im);
            },
        }
    }
    /// Standard complex multiply-accumulate:
    ///   `acc_re[i] += x_re[i]*h_re[i] - x_im[i]*h_im[i]`
    ///   `acc_im[i] += x_re[i]*h_im[i] + x_im[i]*h_re[i]`
    ///
    /// All slices must have the same length.
    pub fn complex_multiply_accumulate_standard(
        self,
        x_re: &[f32],
        x_im: &[f32],
        h_re: &[f32],
        h_im: &[f32],
        acc_re: &mut [f32],
        acc_im: &mut [f32],
    ) {
        debug_assert_eq!(x_re.len(), x_im.len());
        debug_assert_eq!(x_re.len(), h_re.len());
        debug_assert_eq!(x_re.len(), h_im.len());
        debug_assert_eq!(x_re.len(), acc_re.len());
        debug_assert_eq!(x_re.len(), acc_im.len());
        match self {
            Self::Scalar => {
                fallback::complex_multiply_accumulate_standard(
                    x_re, x_im, h_re, h_im, acc_re, acc_im,
                );
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => unsafe {
                sse2::complex_multiply_accumulate_standard(x_re, x_im, h_re, h_im, acc_re, acc_im);
            },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => unsafe {
                avx2::complex_multiply_accumulate_standard(x_re, x_im, h_re, h_im, acc_re, acc_im);
            },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe {
                neon::complex_multiply_accumulate_standard(x_re, x_im, h_re, h_im, acc_re, acc_im);
            },
        }
    }
}

// Runtime CPU feature detection via std::arch (atomic-cached in std).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod has_avx2_fma {
    #[inline]
    pub fn get() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod has_sse2 {
    #[inline]
    pub fn get() -> bool {
        std::arch::is_x86_feature_detected!("sse2")
    }
}

/// Return all SIMD backends supported by the current CPU.
///
/// Always includes [`SimdBackend::Scalar`]. On x86/x86_64, includes SSE2
/// and/or AVX2+FMA depending on what the CPU reports. On aarch64, includes
/// NEON. Useful for testing every backend, not just the fastest one.
pub fn available_backends() -> Vec<SimdBackend> {
    let mut backends = vec![SimdBackend::Scalar];

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_sse2::get() {
            backends.push(SimdBackend::Sse2);
        }
        if has_avx2_fma::get() {
            backends.push(SimdBackend::Avx2);
        }
    }

    #[cfg(target_arch = "aarch64")]
    backends.push(SimdBackend::Neon);

    backends
}

/// Detect the best available SIMD backend for the current CPU.
///
/// Uses runtime feature detection on x86/x86_64 (cached atomically after
/// first call via `cpufeatures`). On aarch64, NEON is always available.
/// Falls back to scalar on unknown architectures.
pub fn detect_backend() -> SimdBackend {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma::get() {
            return SimdBackend::Avx2;
        }
        if has_sse2::get() {
            return SimdBackend::Sse2;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        return SimdBackend::Neon;
    }

    #[allow(unreachable_code, reason = "fallback for architectures without SIMD")]
    SimdBackend::Scalar
}

/// Whether the scalar kernels of the Sonora crates use [`f32::mul_add`].
///
/// True on AArch64 (`aarch64` and `arm64ec`), and on x86 built with the `fma`
/// target feature: there `mul_add` is one instruction. Every other target
/// uses the plain C++ expressions, in their operation order. Targets without
/// native FMA take this path because `mul_add` would be an `fmaf` library
/// call per operation. Other targets with native FMA, such as riscv64gc,
/// powerpc64 and armv7 with VFPv4, take it by policy, so that they evaluate
/// the expressions as C++ built without floating-point contraction does.
///
/// This is a property of the compilation target, fixed at build time. Unlike
/// [`detect_backend`], it does not depend on the CPU the code runs on.
pub const NATIVE_FMA: bool = cfg!(any(
    target_arch = "aarch64",
    target_arch = "arm64ec",
    target_feature = "fma"
));
