//! AVX2 128-point Ooura real FFT (Bucket A backport from verified `opt_sonora`).
//!
//! Uses non-FMA AVX2 instructions (`_mm256_mul_ps` + `_mm256_add_ps`/`_mm256_sub_ps`)
//! matching the SSE2 WebRTC reference operation order at exact `0 ULP` parity:
//! - Fused `bitrv2_128 + cft1st_128` via bit-reversed permuted twiddle tables `PERM_WK*`
//! - 8-wide contiguous AVX2 `cftmdl_128`, `cftfsub_128_final`, `cftbsub_128_final`
//! - 8-wide AVX2 `rftfsub_128` / `rftbsub_128` with precomputed `RFT_WKR` / `RFT_WKI` LUTs

use std::arch::x86_64::*;

use super::ooura_fft::FFT_SIZE;

const SWAP_SIGN_8: [f32; 8] = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0];
const CONJ_SIGN_8: [f32; 8] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];

const PERM_WK1R: [f32; 32] = [
    1.0,
    1.0,
    0.995_184_72,
    0.995_184_72,
    0.980_785_251,
    0.980_785_251,
    0.956_940_353,
    0.956_940_353,
    0.923_879_564,
    0.923_879_564,
    0.881_921_291,
    0.881_921_291,
    0.831_469_595,
    0.831_469_595,
    0.773_010_433,
    0.773_010_433,
    0.707_106_769,
    0.707_106_769,
    0.634_393_334,
    0.634_393_334,
    0.555_570_245,
    0.555_570_245,
    0.471_396_744,
    0.471_396_744,
    0.382_683_456,
    0.382_683_456,
    0.290_284_663,
    0.290_284_663,
    0.195_090_324,
    0.195_090_324,
    0.098_017_141,
    0.098_017_141,
];

const PERM_WK2R: [f32; 32] = [
    1.0,
    1.0,
    0.980_785_251,
    0.980_785_251,
    0.923_879_564,
    0.923_879_564,
    0.831_469_595,
    0.831_469_595,
    0.707_106_769,
    0.707_106_769,
    0.555_570_245,
    0.555_570_245,
    0.382_683_456,
    0.382_683_456,
    0.195_090_324,
    0.195_090_324,
    -0.0,
    -0.0,
    -0.195_090_324,
    -0.195_090_324,
    -0.382_683_456,
    -0.382_683_456,
    -0.555_570_245,
    -0.555_570_245,
    -0.707_106_769,
    -0.707_106_769,
    -0.831_469_595,
    -0.831_469_595,
    -0.923_879_564,
    -0.923_879_564,
    -0.980_785_251,
    -0.980_785_251,
];

const PERM_WK3R: [f32; 32] = [
    1.0,
    1.0,
    0.956_940_353,
    0.956_940_353,
    0.831_469_536,
    0.831_469_536,
    0.634_393_334,
    0.634_393_334,
    0.382_683_456,
    0.382_683_456,
    0.098_017_156,
    0.098_017_156,
    -0.195_090_353,
    -0.195_090_353,
    -0.471_396_863,
    -0.471_396_863,
    -0.707_106_769,
    -0.707_106_769,
    -0.881_921_172,
    -0.881_921_172,
    -0.980_785_251,
    -0.980_785_251,
    -0.995_184_72,
    -0.995_184_72,
    -0.923_879_564,
    -0.923_879_564,
    -0.773_010_492,
    -0.773_010_492,
    -0.555_570_245,
    -0.555_570_245,
    -0.290_284_693,
    -0.290_284_693,
];

const PERM_WK1I: [f32; 32] = [
    -0.0,
    0.0,
    -0.098_017_141,
    0.098_017_141,
    -0.195_090_324,
    0.195_090_324,
    -0.290_284_663,
    0.290_284_663,
    -0.382_683_456,
    0.382_683_456,
    -0.471_396_744,
    0.471_396_744,
    -0.555_570_245,
    0.555_570_245,
    -0.634_393_334,
    0.634_393_334,
    -0.707_106_769,
    0.707_106_769,
    -0.773_010_433,
    0.773_010_433,
    -0.831_469_595,
    0.831_469_595,
    -0.881_921_291,
    0.881_921_291,
    -0.923_879_564,
    0.923_879_564,
    -0.956_940_353,
    0.956_940_353,
    -0.980_785_251,
    0.980_785_251,
    -0.995_184_72,
    0.995_184_72,
];

const PERM_WK2I: [f32; 32] = [
    -0.0,
    0.0,
    -0.195_090_324,
    0.195_090_324,
    -0.382_683_456,
    0.382_683_456,
    -0.555_570_245,
    0.555_570_245,
    -0.707_106_769,
    0.707_106_769,
    -0.831_469_595,
    0.831_469_595,
    -0.923_879_564,
    0.923_879_564,
    -0.980_785_251,
    0.980_785_251,
    -1.0,
    1.0,
    -0.980_785_251,
    0.980_785_251,
    -0.923_879_564,
    0.923_879_564,
    -0.831_469_595,
    0.831_469_595,
    -0.707_106_769,
    0.707_106_769,
    -0.555_570_245,
    0.555_570_245,
    -0.382_683_456,
    0.382_683_456,
    -0.195_090_324,
    0.195_090_324,
];

const PERM_WK3I: [f32; 32] = [
    -0.0,
    0.0,
    -0.290_284_693,
    0.290_284_693,
    -0.555_570_245,
    0.555_570_245,
    -0.773_010_492,
    0.773_010_492,
    -0.923_879_564,
    0.923_879_564,
    -0.995_184_72,
    0.995_184_72,
    -0.980_785_251,
    0.980_785_251,
    -0.881_921_172,
    0.881_921_172,
    -0.707_106_769,
    0.707_106_769,
    -0.471_396_863,
    0.471_396_863,
    -0.195_090_353,
    0.195_090_353,
    0.098_017_156,
    -0.098_017_156,
    0.382_683_456,
    -0.382_683_456,
    0.634_393_334,
    -0.634_393_334,
    0.831_469_536,
    -0.831_469_536,
    0.956_940_353,
    -0.956_940_353,
];

const MDL_B2_WK1R: [f32; 8] = [0.923_879_564; 8];
const MDL_B2_WK1I: [f32; 8] = [
    -0.382_683_456,
    0.382_683_456,
    -0.382_683_456,
    0.382_683_456,
    -0.382_683_456,
    0.382_683_456,
    -0.382_683_456,
    0.382_683_456,
];
const MDL_B2_WK2R: [f32; 8] = [0.707_106_769; 8];
const MDL_B2_WK2I: [f32; 8] = [
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
];
const MDL_B2_WK3R: [f32; 8] = [0.382_683_456; 8];
const MDL_B2_WK3I: [f32; 8] = [
    -0.923_879_564,
    0.923_879_564,
    -0.923_879_564,
    0.923_879_564,
    -0.923_879_564,
    0.923_879_564,
    -0.923_879_564,
    0.923_879_564,
];
const MDL_B3_WK1R: [f32; 8] = [0.382_683_456; 8];
const MDL_B3_WK1I: [f32; 8] = [
    -0.923_879_564,
    0.923_879_564,
    -0.923_879_564,
    0.923_879_564,
    -0.923_879_564,
    0.923_879_564,
    -0.923_879_564,
    0.923_879_564,
];
const MDL_B3_WK2R: [f32; 8] = [-0.707_106_769; 8];
const MDL_B3_WK2I: [f32; 8] = [
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
];
const MDL_B3_WK3R: [f32; 8] = [-0.923_879_564; 8];
const MDL_B3_WK3I: [f32; 8] = [
    0.382_683_456,
    -0.382_683_456,
    0.382_683_456,
    -0.382_683_456,
    0.382_683_456,
    -0.382_683_456,
    0.382_683_456,
    -0.382_683_456,
];

const RFT_WKR: [f32; 32] = [
    0.0,
    0.5 - 0.024_533_838,
    0.5 - 0.049_008_57,
    0.5 - 0.073_365_234,
    0.5 - 0.097_545_16,
    0.5 - 0.121_490_1,
    0.5 - 0.145_142_33,
    0.5 - 0.168_444_93,
    0.5 - 0.191_341_73,
    0.5 - 0.213_777_54,
    0.5 - 0.235_698_37,
    0.5 - 0.257_051_38,
    0.5 - 0.277_785_12,
    0.5 - 0.297_849_66,
    0.5 - 0.317_196_67,
    0.5 - 0.335_779_5,
    0.5 - 0.353_553_38,
    0.5 - 0.370_475_6,
    0.5 - 0.386_505_22,
    0.5 - 0.401_603_76,
    0.5 - 0.415_734_8,
    0.5 - 0.428_864_3,
    0.5 - 0.440_960_65,
    0.5 - 0.451_994_63,
    0.5 - 0.461_939_78,
    0.5 - 0.470_772_03,
    0.5 - 0.478_470_18,
    0.5 - 0.485_015_63,
    0.5 - 0.490_392_63,
    0.5 - 0.494_588_26,
    0.5 - 0.497_592_36,
    0.5 - 0.499_397_72,
];

const RFT_WKI: [f32; 32] = [
    0.707_106_77,
    0.499_397_72,
    0.497_592_36,
    0.494_588_26,
    0.490_392_63,
    0.485_015_63,
    0.478_470_18,
    0.470_772_03,
    0.461_939_78,
    0.451_994_63,
    0.440_960_65,
    0.428_864_3,
    0.415_734_8,
    0.401_603_76,
    0.386_505_22,
    0.370_475_6,
    0.353_553_38,
    0.335_779_5,
    0.317_196_67,
    0.297_849_66,
    0.277_785_12,
    0.257_051_38,
    0.235_698_37,
    0.213_777_54,
    0.191_341_73,
    0.168_444_93,
    0.145_142_33,
    0.121_490_1,
    0.097_545_16,
    0.073_365_234,
    0.049_008_57,
    0.024_533_838,
];

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn swap_pairs_256(v: __m256) -> __m256 {
    _mm256_permute_ps::<0xB1>(v)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn twiddle_mul_256(x: __m256, wkr: __m256, wki: __m256) -> __m256 {
    unsafe {
        let xs = swap_pairs_256(x);
        _mm256_add_ps(_mm256_mul_ps(wkr, x), _mm256_mul_ps(wki, xs))
    }
}

/// 4x4 64-bit transpose of four `__m256` vectors `[r0, r1, r2, r3]` into `[o0, o1, o2, o3]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_4x4_f64_256(
    r0: __m256,
    r1: __m256,
    r2: __m256,
    r3: __m256,
) -> (__m256, __m256, __m256, __m256) {
    let d0 = _mm256_castps_pd(r0);
    let d1 = _mm256_castps_pd(r1);
    let d2 = _mm256_castps_pd(r2);
    let d3 = _mm256_castps_pd(r3);
    let t0 = _mm256_unpacklo_pd(d0, d1);
    let t1 = _mm256_unpackhi_pd(d0, d1);
    let t2 = _mm256_unpacklo_pd(d2, d3);
    let t3 = _mm256_unpackhi_pd(d2, d3);
    let o0 = _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t0, t2));
    let o1 = _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t1, t3));
    let o2 = _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t0, t2));
    let o3 = _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t1, t3));
    (o0, o1, o2, o3)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cft1st_4bfly_256(
    a0: __m256,
    a1: __m256,
    a2: __m256,
    a3: __m256,
    off: usize,
    swap_sign: __m256,
) -> (__m256, __m256, __m256, __m256) {
    unsafe {
        let x0 = _mm256_add_ps(a0, a1);
        let x1 = _mm256_sub_ps(a0, a1);
        let x2 = _mm256_add_ps(a2, a3);
        let x3 = _mm256_sub_ps(a2, a3);
        let x3s = _mm256_mul_ps(swap_sign, swap_pairs_256(x3));

        let r0 = _mm256_add_ps(x0, x2);
        let d0 = _mm256_sub_ps(x0, x2);
        let s1 = _mm256_add_ps(x1, x3s);
        let s2 = _mm256_sub_ps(x1, x3s);

        let wk1r = _mm256_loadu_ps(PERM_WK1R.as_ptr().add(off));
        let wk1i = _mm256_loadu_ps(PERM_WK1I.as_ptr().add(off));
        let wk2r = _mm256_loadu_ps(PERM_WK2R.as_ptr().add(off));
        let wk2i = _mm256_loadu_ps(PERM_WK2I.as_ptr().add(off));
        let wk3r = _mm256_loadu_ps(PERM_WK3R.as_ptr().add(off));
        let wk3i = _mm256_loadu_ps(PERM_WK3I.as_ptr().add(off));

        let r1 = twiddle_mul_256(s1, wk1r, wk1i);
        let r2 = twiddle_mul_256(d0, wk2r, wk2i);
        let r3 = twiddle_mul_256(s2, wk3r, wk3i);

        transpose_4x4_f64_256(r0, r1, r2, r3)
    }
}

/// Fused `bitrv2_128 + cft1st_128` (0 scalar swaps, 0 input shuffles).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn bitrv2_cft1st_128_avx2(a: &mut [f32; FFT_SIZE]) {
    unsafe {
        let p = a.as_mut_ptr();
        let swap_sign = _mm256_loadu_ps(SWAP_SIGN_8.as_ptr());

        // Group 0 (in-place): offsets 0, 64, 32, 96 -> outputs 0, 64, 32, 96
        {
            let a0 = _mm256_loadu_ps(p);
            let a1 = _mm256_loadu_ps(p.add(64));
            let a2 = _mm256_loadu_ps(p.add(32));
            let a3 = _mm256_loadu_ps(p.add(96));
            let (o0, o1, o2, o3) = cft1st_4bfly_256(a0, a1, a2, a3, 0, swap_sign);
            _mm256_storeu_ps(p, o0);
            _mm256_storeu_ps(p.add(64), o1);
            _mm256_storeu_ps(p.add(32), o2);
            _mm256_storeu_ps(p.add(96), o3);
        }

        // Groups 1 & 2 (swapped via 4 local __m256 registers)
        {
            let g1_a0 = _mm256_loadu_ps(p.add(8));
            let g1_a1 = _mm256_loadu_ps(p.add(72));
            let g1_a2 = _mm256_loadu_ps(p.add(40));
            let g1_a3 = _mm256_loadu_ps(p.add(104));

            let g2_a0 = _mm256_loadu_ps(p.add(16));
            let g2_a1 = _mm256_loadu_ps(p.add(80));
            let g2_a2 = _mm256_loadu_ps(p.add(48));
            let g2_a3 = _mm256_loadu_ps(p.add(112));

            let (o0, o1, o2, o3) = cft1st_4bfly_256(g1_a0, g1_a1, g1_a2, g1_a3, 8, swap_sign);
            _mm256_storeu_ps(p.add(16), o0);
            _mm256_storeu_ps(p.add(80), o1);
            _mm256_storeu_ps(p.add(48), o2);
            _mm256_storeu_ps(p.add(112), o3);

            let (q0, q1, q2, q3) = cft1st_4bfly_256(g2_a0, g2_a1, g2_a2, g2_a3, 16, swap_sign);
            _mm256_storeu_ps(p.add(8), q0);
            _mm256_storeu_ps(p.add(72), q1);
            _mm256_storeu_ps(p.add(40), q2);
            _mm256_storeu_ps(p.add(104), q3);
        }

        // Group 3 (in-place): offsets 24, 88, 56, 120 -> outputs 24, 88, 56, 120
        {
            let a0 = _mm256_loadu_ps(p.add(24));
            let a1 = _mm256_loadu_ps(p.add(88));
            let a2 = _mm256_loadu_ps(p.add(56));
            let a3 = _mm256_loadu_ps(p.add(120));
            let (o0, o1, o2, o3) = cft1st_4bfly_256(a0, a1, a2, a3, 24, swap_sign);
            _mm256_storeu_ps(p.add(24), o0);
            _mm256_storeu_ps(p.add(88), o1);
            _mm256_storeu_ps(p.add(56), o2);
            _mm256_storeu_ps(p.add(120), o3);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cftmdl_128_avx2(a: &mut [f32; FFT_SIZE]) {
    unsafe {
        let p = a.as_mut_ptr();
        let swap_sign = _mm256_loadu_ps(SWAP_SIGN_8.as_ptr());

        // Block 0 (0..32): no twiddle
        {
            let a0 = _mm256_loadu_ps(p);
            let a1 = _mm256_loadu_ps(p.add(8));
            let a2 = _mm256_loadu_ps(p.add(16));
            let a3 = _mm256_loadu_ps(p.add(24));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3s = _mm256_mul_ps(swap_sign, swap_pairs_256(x3));
            _mm256_storeu_ps(p, _mm256_add_ps(x0, x2));
            _mm256_storeu_ps(p.add(16), _mm256_sub_ps(x0, x2));
            _mm256_storeu_ps(p.add(8), _mm256_add_ps(x1, x3s));
            _mm256_storeu_ps(p.add(24), _mm256_sub_ps(x1, x3s));
        }

        // Block 1 (32..64): wk1r = sqrt(2)/2 (exact factored order matching ooura_fft_sse2)
        {
            let w = _mm256_set1_ps(0.707_106_769_f32);
            let ws2 = _mm256_mul_ps(swap_sign, w);
            let a0 = _mm256_loadu_ps(p.add(32));
            let a1 = _mm256_loadu_ps(p.add(40));
            let a2 = _mm256_loadu_ps(p.add(48));
            let a3 = _mm256_loadu_ps(p.add(56));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3s = _mm256_mul_ps(swap_sign, swap_pairs_256(x3));
            _mm256_storeu_ps(p.add(32), _mm256_add_ps(x0, x2));
            let d0 = _mm256_sub_ps(x0, x2);
            _mm256_storeu_ps(p.add(48), _mm256_mul_ps(swap_sign, swap_pairs_256(d0)));
            let s1 = _mm256_add_ps(x1, x3s);
            let s1_r = _mm256_moveldup_ps(s1);
            let s1_i = _mm256_movehdup_ps(s1);
            _mm256_storeu_ps(
                p.add(40),
                _mm256_mul_ps(w, _mm256_add_ps(s1_r, _mm256_mul_ps(swap_sign, s1_i))),
            );
            let s2 = _mm256_sub_ps(x1, x3s);
            let s2_r = _mm256_moveldup_ps(s2);
            let s2_i = _mm256_movehdup_ps(s2);
            let t2 = _mm256_add_ps(s2_r, _mm256_mul_ps(swap_sign, s2_i));
            _mm256_storeu_ps(p.add(56), _mm256_mul_ps(ws2, swap_pairs_256(t2)));
        }

        // Block 2 (64..96)
        {
            let wk1r = _mm256_loadu_ps(MDL_B2_WK1R.as_ptr());
            let wk1i = _mm256_loadu_ps(MDL_B2_WK1I.as_ptr());
            let wk2r = _mm256_loadu_ps(MDL_B2_WK2R.as_ptr());
            let wk2i = _mm256_loadu_ps(MDL_B2_WK2I.as_ptr());
            let wk3r = _mm256_loadu_ps(MDL_B2_WK3R.as_ptr());
            let wk3i = _mm256_loadu_ps(MDL_B2_WK3I.as_ptr());
            let a0 = _mm256_loadu_ps(p.add(64));
            let a1 = _mm256_loadu_ps(p.add(72));
            let a2 = _mm256_loadu_ps(p.add(80));
            let a3 = _mm256_loadu_ps(p.add(88));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3s = _mm256_mul_ps(swap_sign, swap_pairs_256(x3));
            _mm256_storeu_ps(p.add(64), _mm256_add_ps(x0, x2));
            _mm256_storeu_ps(
                p.add(80),
                twiddle_mul_256(_mm256_sub_ps(x0, x2), wk2r, wk2i),
            );
            _mm256_storeu_ps(
                p.add(72),
                twiddle_mul_256(_mm256_add_ps(x1, x3s), wk1r, wk1i),
            );
            _mm256_storeu_ps(
                p.add(88),
                twiddle_mul_256(_mm256_sub_ps(x1, x3s), wk3r, wk3i),
            );
        }

        // Block 3 (96..128)
        {
            let wk1r = _mm256_loadu_ps(MDL_B3_WK1R.as_ptr());
            let wk1i = _mm256_loadu_ps(MDL_B3_WK1I.as_ptr());
            let wk2r = _mm256_loadu_ps(MDL_B3_WK2R.as_ptr());
            let wk2i = _mm256_loadu_ps(MDL_B3_WK2I.as_ptr());
            let wk3r = _mm256_loadu_ps(MDL_B3_WK3R.as_ptr());
            let wk3i = _mm256_loadu_ps(MDL_B3_WK3I.as_ptr());
            let a0 = _mm256_loadu_ps(p.add(96));
            let a1 = _mm256_loadu_ps(p.add(104));
            let a2 = _mm256_loadu_ps(p.add(112));
            let a3 = _mm256_loadu_ps(p.add(120));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3s = _mm256_mul_ps(swap_sign, swap_pairs_256(x3));
            _mm256_storeu_ps(p.add(96), _mm256_add_ps(x0, x2));
            _mm256_storeu_ps(
                p.add(112),
                twiddle_mul_256(_mm256_sub_ps(x0, x2), wk2r, wk2i),
            );
            _mm256_storeu_ps(
                p.add(104),
                twiddle_mul_256(_mm256_add_ps(x1, x3s), wk1r, wk1i),
            );
            _mm256_storeu_ps(
                p.add(120),
                twiddle_mul_256(_mm256_sub_ps(x1, x3s), wk3r, wk3i),
            );
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cftfsub_128_final_avx2(a: &mut [f32; FFT_SIZE]) {
    unsafe {
        let p = a.as_mut_ptr();
        let swap_sign = _mm256_loadu_ps(SWAP_SIGN_8.as_ptr());
        for blk in 0..4 {
            let j = blk * 8;
            let a0 = _mm256_loadu_ps(p.add(j));
            let a1 = _mm256_loadu_ps(p.add(j + 32));
            let a2 = _mm256_loadu_ps(p.add(j + 64));
            let a3 = _mm256_loadu_ps(p.add(j + 96));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3s = _mm256_mul_ps(swap_sign, swap_pairs_256(x3));
            _mm256_storeu_ps(p.add(j), _mm256_add_ps(x0, x2));
            _mm256_storeu_ps(p.add(j + 32), _mm256_add_ps(x1, x3s));
            _mm256_storeu_ps(p.add(j + 64), _mm256_sub_ps(x0, x2));
            _mm256_storeu_ps(p.add(j + 96), _mm256_sub_ps(x1, x3s));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cftbsub_128_final_avx2(a: &mut [f32; FFT_SIZE]) {
    unsafe {
        let p = a.as_mut_ptr();
        let conj = _mm256_loadu_ps(CONJ_SIGN_8.as_ptr());
        for blk in 0..4 {
            let j = blk * 8;
            let a0 = _mm256_mul_ps(_mm256_loadu_ps(p.add(j)), conj);
            let a1 = _mm256_mul_ps(_mm256_loadu_ps(p.add(j + 32)), conj);
            let a2 = _mm256_loadu_ps(p.add(j + 64));
            let a3 = _mm256_loadu_ps(p.add(j + 96));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2c = _mm256_mul_ps(_mm256_add_ps(a2, a3), conj);
            let x3w = swap_pairs_256(_mm256_sub_ps(a2, a3));
            _mm256_storeu_ps(p.add(j), _mm256_add_ps(x0, x2c));
            _mm256_storeu_ps(p.add(j + 32), _mm256_sub_ps(x1, x3w));
            _mm256_storeu_ps(p.add(j + 64), _mm256_sub_ps(x0, x2c));
            _mm256_storeu_ps(p.add(j + 96), _mm256_add_ps(x1, x3w));
        }
    }
}

/// Deinterleave 8 complex pairs `(v0, v1)` -> `(re, im)` using AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_8(v0: __m256, v1: __m256) -> (__m256, __m256) {
    let idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    let re = _mm256_permutevar8x32_ps(_mm256_shuffle_ps::<0x88>(v0, v1), idx);
    let im = _mm256_permutevar8x32_ps(_mm256_shuffle_ps::<0xDD>(v0, v1), idx);
    (re, im)
}

/// Interleave `(re, im)` -> `(v0, v1)` using AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn interleave_8(re: __m256, im: __m256) -> (__m256, __m256) {
    let lo = _mm256_unpacklo_ps(re, im);
    let hi = _mm256_unpackhi_ps(re, im);
    let v0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
    let v1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
    (v0, v1)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reverse_8(v: __m256) -> __m256 {
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    _mm256_permutevar8x32_ps(v, rev)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rftfsub_128_avx2(a: &mut [f32; FFT_SIZE]) {
    unsafe {
        let p = a.as_mut_ptr();
        for blk in 0..3 {
            let j1 = 1 + blk * 8;
            let j2 = 2 * j1;
            let k2_lo = 114 - j2;

            let wkr = _mm256_loadu_ps(RFT_WKR.as_ptr().add(j1));
            let wki = _mm256_loadu_ps(RFT_WKI.as_ptr().add(j1));

            let (aj_r, aj_i) =
                deinterleave_8(_mm256_loadu_ps(p.add(j2)), _mm256_loadu_ps(p.add(j2 + 8)));
            let (ak_r_rev, ak_i_rev) = deinterleave_8(
                _mm256_loadu_ps(p.add(k2_lo)),
                _mm256_loadu_ps(p.add(k2_lo + 8)),
            );
            let ak_r = reverse_8(ak_r_rev);
            let ak_i = reverse_8(ak_i_rev);

            let xr = _mm256_sub_ps(aj_r, ak_r);
            let xi = _mm256_add_ps(aj_i, ak_i);
            let yr = _mm256_sub_ps(_mm256_mul_ps(wkr, xr), _mm256_mul_ps(wki, xi));
            let yi = _mm256_add_ps(_mm256_mul_ps(wkr, xi), _mm256_mul_ps(wki, xr));

            let (oj0, oj1) = interleave_8(_mm256_sub_ps(aj_r, yr), _mm256_sub_ps(aj_i, yi));
            _mm256_storeu_ps(p.add(j2), oj0);
            _mm256_storeu_ps(p.add(j2 + 8), oj1);

            let (ok0, ok1) = interleave_8(
                reverse_8(_mm256_add_ps(ak_r, yr)),
                reverse_8(_mm256_sub_ps(ak_i, yi)),
            );
            _mm256_storeu_ps(p.add(k2_lo), ok0);
            _mm256_storeu_ps(p.add(k2_lo + 8), ok1);
        }

        // Scalar tail: j1 = 25..32 (7 iterations, compiler auto-vectorizes or unrolls cleanly)
        for j1 in 25..32 {
            let j2 = 2 * j1;
            let k2 = 128 - j2;
            let wkr = RFT_WKR[j1];
            let wki = RFT_WKI[j1];
            let xr = a[j2] - a[k2];
            let xi = a[j2 + 1] + a[k2 + 1];
            let yr = wkr * xr - wki * xi;
            let yi = wkr * xi + wki * xr;
            a[j2] -= yr;
            a[j2 + 1] -= yi;
            a[k2] += yr;
            a[k2 + 1] -= yi;
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rftbsub_128_avx2(a: &mut [f32; FFT_SIZE]) {
    unsafe {
        let p = a.as_mut_ptr();
        a[1] = -a[1];
        for blk in 0..3 {
            let j1 = 1 + blk * 8;
            let j2 = 2 * j1;
            let k2_lo = 114 - j2;

            let wkr = _mm256_loadu_ps(RFT_WKR.as_ptr().add(j1));
            let wki = _mm256_loadu_ps(RFT_WKI.as_ptr().add(j1));

            let (aj_r, aj_i) =
                deinterleave_8(_mm256_loadu_ps(p.add(j2)), _mm256_loadu_ps(p.add(j2 + 8)));
            let (ak_r_rev, ak_i_rev) = deinterleave_8(
                _mm256_loadu_ps(p.add(k2_lo)),
                _mm256_loadu_ps(p.add(k2_lo + 8)),
            );
            let ak_r = reverse_8(ak_r_rev);
            let ak_i = reverse_8(ak_i_rev);

            let xr = _mm256_sub_ps(aj_r, ak_r);
            let xi = _mm256_add_ps(aj_i, ak_i);
            let yr = _mm256_add_ps(_mm256_mul_ps(wkr, xr), _mm256_mul_ps(wki, xi));
            let yi = _mm256_sub_ps(_mm256_mul_ps(wkr, xi), _mm256_mul_ps(wki, xr));

            let (oj0, oj1) = interleave_8(_mm256_sub_ps(aj_r, yr), _mm256_sub_ps(yi, aj_i));
            _mm256_storeu_ps(p.add(j2), oj0);
            _mm256_storeu_ps(p.add(j2 + 8), oj1);

            let (ok0, ok1) = interleave_8(
                reverse_8(_mm256_add_ps(ak_r, yr)),
                reverse_8(_mm256_sub_ps(yi, ak_i)),
            );
            _mm256_storeu_ps(p.add(k2_lo), ok0);
            _mm256_storeu_ps(p.add(k2_lo + 8), ok1);
        }

        for j1 in 25..32 {
            let j2 = 2 * j1;
            let k2 = 128 - j2;
            let wkr = RFT_WKR[j1];
            let wki = RFT_WKI[j1];
            let xr = a[j2] - a[k2];
            let xi = a[j2 + 1] + a[k2 + 1];
            let yr = wkr * xr + wki * xi;
            let yi = wkr * xi - wki * xr;
            a[j2] -= yr;
            a[j2 + 1] = yi - a[j2 + 1];
            a[k2] += yr;
            a[k2 + 1] = yi - a[k2 + 1];
        }
        a[65] = -a[65];
    }
}

/// Forward 128-point real FFT using AVX2 (exact `0 ULP` parity with SSE2 reference).
///
/// # Safety
/// Caller must guarantee AVX2 support on the executing CPU.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn forward_avx2(a: &mut [f32; FFT_SIZE]) {
    unsafe {
        bitrv2_cft1st_128_avx2(a);
        cftmdl_128_avx2(a);
        cftfsub_128_final_avx2(a);
        rftfsub_128_avx2(a);
    }
    let xi = a[0] - a[1];
    a[0] += a[1];
    a[1] = xi;
}

/// Inverse 128-point real FFT using AVX2 (exact `0 ULP` parity with SSE2 reference).
///
/// # Safety
/// Caller must guarantee AVX2 support on the executing CPU.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inverse_avx2(a: &mut [f32; FFT_SIZE]) {
    a[1] = 0.5 * (a[0] - a[1]);
    a[0] -= a[1];
    unsafe {
        rftbsub_128_avx2(a);
        bitrv2_cft1st_128_avx2(a);
        cftmdl_128_avx2(a);
        cftbsub_128_final_avx2(a);
    }
}
