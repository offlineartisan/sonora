//! SIMD-accelerated vector math operations for AEC3.
//!
//! Ported from `modules/audio_processing/aec3/vector_math.h`.
//! Delegates to `sonora_simd` for platform-specific acceleration.

use crate::core::simd::SimdBackend;

/// Provides SIMD-optimized elementwise vector operations.
#[derive(Debug)]
pub(crate) struct VectorMath {
    backend: SimdBackend,
}

impl VectorMath {
    pub(crate) fn new(backend: SimdBackend) -> Self {
        Self { backend }
    }

    /// Elementwise square root: `x[k] = sqrt(x[k])`.
    pub(crate) fn sqrt(&self, x: &mut [f32]) {
        self.backend.elementwise_sqrt(x);
    }
}
