//! AVX2+FMA implementation of matched filter core.
//!
//! Ported from `matched_filter_avx2.cc` (`MatchedFilterCore_AVX2` and
//! `MatchedFilterCore_AccumulatedError_AVX2`).

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute horizontal sums of two 256-bit registers,
/// returning [hsum_a, hsum_b, hsum_a, hsum_b].
///
/// # Safety
/// Requires AVX2 support.
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum_ab(a: __m256, b: __m256) -> __m128 {
    let s_256 = _mm256_hadd_ps(a, b);
    let mask = _mm256_set_epi32(7, 6, 3, 2, 5, 4, 1, 0);
    let s_256 = _mm256_permutevar8x32_ps(s_256, mask);
    let lo = _mm256_extractf128_ps::<0>(s_256);
    let hi = _mm256_extractf128_ps::<1>(s_256);
    let s = _mm_hadd_ps(lo, hi);
    _mm_hadd_ps(s, s)
}

/// Extract a single f32 from a __m128 by index.
///
/// # Safety
/// Requires SSE2. `idx` must be 0..3.
#[cfg(feature = "orig_baseline")]
#[target_feature(enable = "sse2")]
unsafe fn extract_f32_128(v: __m128, idx: i32) -> f32 {
    unsafe {
        #[allow(clippy::cast_ptr_alignment, reason = "__m128 is 16-byte aligned")]
        *(&v as *const __m128).cast::<f32>().offset(idx as isize)
    }
}

/// Extract a single f32 from a __m256 by index.
///
/// # Safety
/// Requires AVX. `idx` must be 0..7.
#[cfg(feature = "orig_baseline")]
#[target_feature(enable = "avx")]
unsafe fn extract_f32_256(v: __m256, idx: i32) -> f32 {
    unsafe {
        #[allow(clippy::cast_ptr_alignment, reason = "__m256 is 32-byte aligned")]
        *(&v as *const __m256).cast::<f32>().offset(idx as isize)
    }
}

#[cfg(not(feature = "orig_baseline"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ab_pair(a: __m256, b: __m256) -> (f32, f32) {
    unsafe {
        let sum = hsum_ab(a, b);
        let r0 = _mm_cvtss_f32(sum);
        let r1 = _mm_cvtss_f32(_mm_movehdup_ps(sum));
        (r0, r1)
    }
}

/// AVX2+FMA matched filter core without accumulated error.
///
/// # Safety
/// Requires AVX2+FMA support. `h.len()` must be divisible by 8.
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "SIMD kernel — struct indirection would hurt performance"
)]
pub(super) unsafe fn matched_filter_core(
    mut x_start_index: usize,
    x2_sum_threshold: f32,
    smoothing: f32,
    x: &[f32],
    y: &[f32],
    h: &mut [f32],
    filters_updated: &mut bool,
    error_sum: &mut f32,
) {
    unsafe {
        let h_size = h.len() as i32;
        let x_size = x.len() as i32;
        debug_assert_eq!(0, h_size % 8);

        for &y_i in y.iter() {
            debug_assert!((x_start_index as i32) < x_size);
            let mut x_p = x.as_ptr().add(x_start_index);
            let mut h_p = h.as_ptr();

            let mut s_256 = _mm256_setzero_ps();
            let mut s_256_8 = _mm256_setzero_ps();
            let mut x2_sum_256 = _mm256_setzero_ps();
            let mut x2_sum_256_8 = _mm256_setzero_ps();
            let mut x2_sum = 0.0f32;
            let mut s = 0.0f32;

            let chunk1 = h_size.min(x_size - x_start_index as i32);
            let chunk2 = h_size - chunk1;

            #[cfg(not(feature = "orig_baseline"))]
            if chunk2 == 0 {
                let limit_by_32 = h_size >> 5;
                for _ in 0..limit_by_32 {
                    let x0 = _mm256_loadu_ps(x_p);
                    let h0 = _mm256_loadu_ps(h_p);
                    let x1 = _mm256_loadu_ps(x_p.add(8));
                    let h1 = _mm256_loadu_ps(h_p.add(8));
                    x2_sum_256 = _mm256_fmadd_ps(x0, x0, x2_sum_256);
                    x2_sum_256_8 = _mm256_fmadd_ps(x1, x1, x2_sum_256_8);
                    s_256 = _mm256_fmadd_ps(h0, x0, s_256);
                    s_256_8 = _mm256_fmadd_ps(h1, x1, s_256_8);

                    let x2 = _mm256_loadu_ps(x_p.add(16));
                    let h2 = _mm256_loadu_ps(h_p.add(16));
                    let x3 = _mm256_loadu_ps(x_p.add(24));
                    let h3 = _mm256_loadu_ps(h_p.add(24));
                    x2_sum_256 = _mm256_fmadd_ps(x2, x2, x2_sum_256);
                    x2_sum_256_8 = _mm256_fmadd_ps(x3, x3, x2_sum_256_8);
                    s_256 = _mm256_fmadd_ps(h2, x2, s_256);
                    s_256_8 = _mm256_fmadd_ps(h3, x3, s_256_8);
                    h_p = h_p.add(32);
                    x_p = x_p.add(32);
                }
                let rem = h_size - limit_by_32 * 32;
                let rem_by_16 = rem >> 4;
                for _ in 0..rem_by_16 {
                    let x_k = _mm256_loadu_ps(x_p);
                    let h_k = _mm256_loadu_ps(h_p);
                    let x_k_8 = _mm256_loadu_ps(x_p.add(8));
                    let h_k_8 = _mm256_loadu_ps(h_p.add(8));
                    x2_sum_256 = _mm256_fmadd_ps(x_k, x_k, x2_sum_256);
                    x2_sum_256_8 = _mm256_fmadd_ps(x_k_8, x_k_8, x2_sum_256_8);
                    s_256 = _mm256_fmadd_ps(h_k, x_k, s_256);
                    s_256_8 = _mm256_fmadd_ps(h_k_8, x_k_8, s_256_8);
                    h_p = h_p.add(16);
                    x_p = x_p.add(16);
                }
                for _ in 0..(rem - rem_by_16 * 16) {
                    let x_k = *x_p;
                    x2_sum += x_k * x_k;
                    s += *h_p * x_k;
                    h_p = h_p.add(1);
                    x_p = x_p.add(1);
                }
            } else {
                for limit in [chunk1, chunk2] {
                    let limit_by_16 = limit >> 4;
                    for _ in 0..limit_by_16 {
                        let x_k = _mm256_loadu_ps(x_p);
                        let h_k = _mm256_loadu_ps(h_p);
                        let x_k_8 = _mm256_loadu_ps(x_p.add(8));
                        let h_k_8 = _mm256_loadu_ps(h_p.add(8));
                        x2_sum_256 = _mm256_fmadd_ps(x_k, x_k, x2_sum_256);
                        x2_sum_256_8 = _mm256_fmadd_ps(x_k_8, x_k_8, x2_sum_256_8);
                        s_256 = _mm256_fmadd_ps(h_k, x_k, s_256);
                        s_256_8 = _mm256_fmadd_ps(h_k_8, x_k_8, s_256_8);
                        h_p = h_p.add(16);
                        x_p = x_p.add(16);
                    }
                    for _ in 0..(limit - limit_by_16 * 16) {
                        let x_k = *x_p;
                        x2_sum += x_k * x_k;
                        s += *h_p * x_k;
                        h_p = h_p.add(1);
                        x_p = x_p.add(1);
                    }
                    x_p = x.as_ptr();
                }
            }

            #[cfg(feature = "orig_baseline")]
            for limit in [chunk1, chunk2] {
                let limit_by_16 = limit >> 4;
                for _ in 0..limit_by_16 {
                    let x_k = _mm256_loadu_ps(x_p);
                    let h_k = _mm256_loadu_ps(h_p);
                    let x_k_8 = _mm256_loadu_ps(x_p.add(8));
                    let h_k_8 = _mm256_loadu_ps(h_p.add(8));
                    x2_sum_256 = _mm256_fmadd_ps(x_k, x_k, x2_sum_256);
                    x2_sum_256_8 = _mm256_fmadd_ps(x_k_8, x_k_8, x2_sum_256_8);
                    s_256 = _mm256_fmadd_ps(h_k, x_k, s_256);
                    s_256_8 = _mm256_fmadd_ps(h_k_8, x_k_8, s_256_8);
                    h_p = h_p.add(16);
                    x_p = x_p.add(16);
                }
                for _ in 0..(limit - limit_by_16 * 16) {
                    let x_k = *x_p;
                    x2_sum += x_k * x_k;
                    s += *h_p * x_k;
                    h_p = h_p.add(1);
                    x_p = x_p.add(1);
                }
                x_p = x.as_ptr();
            }

            x2_sum_256 = _mm256_add_ps(x2_sum_256, x2_sum_256_8);
            s_256 = _mm256_add_ps(s_256, s_256_8);
            #[cfg(feature = "orig_baseline")]
            {
                let sum = hsum_ab(x2_sum_256, s_256);
                x2_sum += extract_f32_128(sum, 0);
                s += extract_f32_128(sum, 1);
            }
            #[cfg(not(feature = "orig_baseline"))]
            {
                let (x2_h, s_h) = hsum_ab_pair(x2_sum_256, s_256);
                x2_sum += x2_h;
                s += s_h;
            }

            let e = y_i - s;
            let saturation = y_i >= 32000.0 || y_i <= -32000.0;
            *error_sum += e * e;

            if x2_sum > x2_sum_threshold && !saturation {
                debug_assert!(x2_sum > 0.0);
                let alpha = smoothing * e / x2_sum;
                let alpha_256 = _mm256_set1_ps(alpha);

                let mut h_p2 = h.as_mut_ptr();
                x_p = x.as_ptr().add(x_start_index);

                #[cfg(not(feature = "orig_baseline"))]
                if chunk2 == 0 {
                    let limit_by_32 = h_size >> 5;
                    for _ in 0..limit_by_32 {
                        let h0 = _mm256_loadu_ps(h_p2);
                        let x0 = _mm256_loadu_ps(x_p);
                        let h1 = _mm256_loadu_ps(h_p2.add(8));
                        let x1 = _mm256_loadu_ps(x_p.add(8));
                        let h2 = _mm256_loadu_ps(h_p2.add(16));
                        let x2 = _mm256_loadu_ps(x_p.add(16));
                        let h3 = _mm256_loadu_ps(h_p2.add(24));
                        let x3 = _mm256_loadu_ps(x_p.add(24));
                        _mm256_storeu_ps(h_p2, _mm256_fmadd_ps(x0, alpha_256, h0));
                        _mm256_storeu_ps(h_p2.add(8), _mm256_fmadd_ps(x1, alpha_256, h1));
                        _mm256_storeu_ps(h_p2.add(16), _mm256_fmadd_ps(x2, alpha_256, h2));
                        _mm256_storeu_ps(h_p2.add(24), _mm256_fmadd_ps(x3, alpha_256, h3));
                        h_p2 = h_p2.add(32);
                        x_p = x_p.add(32);
                    }
                    let rem = h_size - limit_by_32 * 32;
                    let rem_by_8 = rem >> 3;
                    for _ in 0..rem_by_8 {
                        let mut h_k = _mm256_loadu_ps(h_p2);
                        let x_k = _mm256_loadu_ps(x_p);
                        h_k = _mm256_fmadd_ps(x_k, alpha_256, h_k);
                        _mm256_storeu_ps(h_p2, h_k);
                        h_p2 = h_p2.add(8);
                        x_p = x_p.add(8);
                    }
                    for _ in 0..(rem - rem_by_8 * 8) {
                        *h_p2 += alpha * *x_p;
                        h_p2 = h_p2.add(1);
                        x_p = x_p.add(1);
                    }
                } else {
                    for limit in [chunk1, chunk2] {
                        let limit_by_8 = limit >> 3;
                        for _ in 0..limit_by_8 {
                            let mut h_k = _mm256_loadu_ps(h_p2);
                            let x_k = _mm256_loadu_ps(x_p);
                            h_k = _mm256_fmadd_ps(x_k, alpha_256, h_k);
                            _mm256_storeu_ps(h_p2, h_k);
                            h_p2 = h_p2.add(8);
                            x_p = x_p.add(8);
                        }
                        for _ in 0..(limit - limit_by_8 * 8) {
                            *h_p2 += alpha * *x_p;
                            h_p2 = h_p2.add(1);
                            x_p = x_p.add(1);
                        }
                        x_p = x.as_ptr();
                    }
                }

                #[cfg(feature = "orig_baseline")]
                for limit in [chunk1, chunk2] {
                    let limit_by_8 = limit >> 3;
                    for _ in 0..limit_by_8 {
                        let mut h_k = _mm256_loadu_ps(h_p2);
                        let x_k = _mm256_loadu_ps(x_p);
                        h_k = _mm256_fmadd_ps(x_k, alpha_256, h_k);
                        _mm256_storeu_ps(h_p2, h_k);
                        h_p2 = h_p2.add(8);
                        x_p = x_p.add(8);
                    }
                    for _ in 0..(limit - limit_by_8 * 8) {
                        *h_p2 += alpha * *x_p;
                        h_p2 = h_p2.add(1);
                        x_p = x_p.add(1);
                    }
                    x_p = x.as_ptr();
                }

                *filters_updated = true;
            }

            x_start_index = if x_start_index > 0 {
                x_start_index - 1
            } else {
                x_size as usize - 1
            };
        }
    }
}

/// AVX2+FMA matched filter core with accumulated error computation.
///
/// # Safety
/// Requires AVX2+FMA support. `h.len()` must be divisible by 16.
/// `scratch_memory.len()` must be >= `h.len()`.
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "SIMD kernel — struct indirection would hurt performance"
)]
pub(super) unsafe fn matched_filter_core_accumulated_error(
    mut x_start_index: usize,
    x2_sum_threshold: f32,
    smoothing: f32,
    x: &[f32],
    y: &[f32],
    h: &mut [f32],
    filters_updated: &mut bool,
    error_sum: &mut f32,
    accumulated_error: &mut [f32],
    scratch_memory: &mut [f32],
) {
    unsafe {
        let h_size = h.len() as i32;
        let x_size = x.len() as i32;
        debug_assert_eq!(0, h_size % 16);

        accumulated_error.iter_mut().for_each(|v| *v = 0.0);

        for &y_i in y.iter() {
            debug_assert!((x_start_index as i32) < x_size);

            let chunk1 = h_size.min(x_size - x_start_index as i32);
            if chunk1 != h_size {
                let chunk2 = (h_size - chunk1) as usize;
                let chunk1_usize = chunk1 as usize;
                scratch_memory[..chunk1_usize]
                    .copy_from_slice(&x[x_start_index..x_start_index + chunk1_usize]);
                scratch_memory[chunk1_usize..chunk1_usize + chunk2].copy_from_slice(&x[..chunk2]);
            }

            let x_p_base = if chunk1 != h_size {
                scratch_memory.as_ptr()
            } else {
                x.as_ptr().add(x_start_index)
            };
            let mut x_p = x_p_base;
            let mut h_p = h.as_ptr();
            let mut a_p = accumulated_error.as_mut_ptr();

            let mut x2_sum_256 = _mm256_setzero_ps();
            let mut x2_sum_256_8 = _mm256_setzero_ps();
            let mut x2_sum = 0.0f32;
            let mut s_acum = 0.0f32;

            let limit_by_16 = h_size >> 4;
            for _ in 0..limit_by_16 {
                let x_k = _mm256_loadu_ps(x_p);
                let h_k = _mm256_loadu_ps(h_p);
                let x_k_8 = _mm256_loadu_ps(x_p.add(8));
                let h_k_8 = _mm256_loadu_ps(h_p.add(8));

                x2_sum_256 = _mm256_fmadd_ps(x_k, x_k, x2_sum_256);
                x2_sum_256_8 = _mm256_fmadd_ps(x_k_8, x_k_8, x2_sum_256_8);

                let s_inst_256 = _mm256_mul_ps(h_k, x_k);
                let s_inst_256_8 = _mm256_mul_ps(h_k_8, x_k_8);

                let s_inst_hadd = _mm256_hadd_ps(s_inst_256, s_inst_256_8);
                let s_inst_hadd = _mm256_hadd_ps(s_inst_hadd, s_inst_hadd);

                // AVX hadd layout across lanes:
                // [0]=first4_lo, [4]=first4_hi, [1]=second4_lo, [5]=second4_hi
                #[cfg(feature = "orig_baseline")]
                let (e0, e1, e2, e3) = {
                    s_acum += extract_f32_256(s_inst_hadd, 0);
                    let e0 = s_acum - y_i;
                    s_acum += extract_f32_256(s_inst_hadd, 4);
                    let e1 = s_acum - y_i;
                    s_acum += extract_f32_256(s_inst_hadd, 1);
                    let e2 = s_acum - y_i;
                    s_acum += extract_f32_256(s_inst_hadd, 5);
                    let e3 = s_acum - y_i;
                    (e0, e1, e2, e3)
                };
                #[cfg(not(feature = "orig_baseline"))]
                let (e0, e1, e2, e3) = {
                    let lo = _mm256_castps256_ps128(s_inst_hadd);
                    let hi = _mm256_extractf128_ps::<1>(s_inst_hadd);
                    let t0 = _mm_cvtss_f32(lo);
                    let t1 = _mm_cvtss_f32(hi);
                    let t2 = _mm_cvtss_f32(_mm_movehdup_ps(lo));
                    let t3 = _mm_cvtss_f32(_mm_movehdup_ps(hi));
                    s_acum += t0;
                    let e0 = s_acum - y_i;
                    s_acum += t1;
                    let e1 = s_acum - y_i;
                    s_acum += t2;
                    let e2 = s_acum - y_i;
                    s_acum += t3;
                    let e3 = s_acum - y_i;
                    (e0, e1, e2, e3)
                };

                let acum_error = _mm_loadu_ps(a_p);
                let e_128 = _mm_set_ps(e3, e2, e1, e0);
                let acum_error = _mm_add_ps(acum_error, _mm_mul_ps(e_128, e_128));
                _mm_storeu_ps(a_p, acum_error);

                h_p = h_p.add(16);
                x_p = x_p.add(16);
                a_p = a_p.add(4);
            }

            x2_sum_256 = _mm256_add_ps(x2_sum_256, x2_sum_256_8);
            let x2_lo = _mm256_extractf128_ps::<0>(x2_sum_256);
            let x2_hi = _mm256_extractf128_ps::<1>(x2_sum_256);
            let x2_sum_128 = _mm_add_ps(x2_lo, x2_hi);
            #[cfg(feature = "orig_baseline")]
            {
                x2_sum += extract_f32_128(x2_sum_128, 0)
                    + extract_f32_128(x2_sum_128, 1)
                    + extract_f32_128(x2_sum_128, 2)
                    + extract_f32_128(x2_sum_128, 3);
            }
            #[cfg(not(feature = "orig_baseline"))]
            {
                let v0 = _mm_cvtss_f32(x2_sum_128);
                let v1 = _mm_cvtss_f32(_mm_movehdup_ps(x2_sum_128));
                let hi2 = _mm_movehl_ps(x2_sum_128, x2_sum_128);
                let v2 = _mm_cvtss_f32(hi2);
                let v3 = _mm_cvtss_f32(_mm_movehdup_ps(hi2));
                x2_sum += v0 + v1 + v2 + v3;
            }

            let e = y_i - s_acum;
            let saturation = y_i >= 32000.0 || y_i <= -32000.0;
            *error_sum += e * e;

            if x2_sum > x2_sum_threshold && !saturation {
                debug_assert!(x2_sum > 0.0);
                let alpha = smoothing * e / x2_sum;
                let alpha_256 = _mm256_set1_ps(alpha);

                let mut h_p2 = h.as_mut_ptr();
                let mut x_p2 = x_p_base;

                #[cfg(not(feature = "orig_baseline"))]
                {
                    let limit_by_32 = h_size >> 5;
                    for _ in 0..limit_by_32 {
                        let h0 = _mm256_loadu_ps(h_p2);
                        let x0 = _mm256_loadu_ps(x_p2);
                        let h1 = _mm256_loadu_ps(h_p2.add(8));
                        let x1 = _mm256_loadu_ps(x_p2.add(8));
                        let h2 = _mm256_loadu_ps(h_p2.add(16));
                        let x2 = _mm256_loadu_ps(x_p2.add(16));
                        let h3 = _mm256_loadu_ps(h_p2.add(24));
                        let x3 = _mm256_loadu_ps(x_p2.add(24));
                        _mm256_storeu_ps(h_p2, _mm256_fmadd_ps(x0, alpha_256, h0));
                        _mm256_storeu_ps(h_p2.add(8), _mm256_fmadd_ps(x1, alpha_256, h1));
                        _mm256_storeu_ps(h_p2.add(16), _mm256_fmadd_ps(x2, alpha_256, h2));
                        _mm256_storeu_ps(h_p2.add(24), _mm256_fmadd_ps(x3, alpha_256, h3));
                        h_p2 = h_p2.add(32);
                        x_p2 = x_p2.add(32);
                    }
                    let rem_by_8 = (h_size - limit_by_32 * 32) >> 3;
                    for _ in 0..rem_by_8 {
                        let mut h_k = _mm256_loadu_ps(h_p2);
                        let x_k = _mm256_loadu_ps(x_p2);
                        h_k = _mm256_fmadd_ps(x_k, alpha_256, h_k);
                        _mm256_storeu_ps(h_p2, h_k);
                        h_p2 = h_p2.add(8);
                        x_p2 = x_p2.add(8);
                    }
                }
                #[cfg(feature = "orig_baseline")]
                {
                    let limit_by_8 = h_size >> 3;
                    for _ in 0..limit_by_8 {
                        let mut h_k = _mm256_loadu_ps(h_p2);
                        let x_k = _mm256_loadu_ps(x_p2);
                        h_k = _mm256_fmadd_ps(x_k, alpha_256, h_k);
                        _mm256_storeu_ps(h_p2, h_k);
                        h_p2 = h_p2.add(8);
                        x_p2 = x_p2.add(8);
                    }
                }

                *filters_updated = true;
            }

            x_start_index = if x_start_index > 0 {
                x_start_index - 1
            } else {
                x_size as usize - 1
            };
        }
    }
}
