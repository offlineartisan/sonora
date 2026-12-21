# FLOW_LEDGER — `sonora` (`dignifiedquire/sonora`)

- **Slug**: `sonora`
- **Upstream**: `https://github.com/dignifiedquire/sonora` @ `6f6aaa807d4f35a68ccee6e646254d2b85c11698` (BSD-3-Clause, v0.3.0)
- **Domain**: Adaptive Filtering & Real-Time Speech/Comms Enhancement (WebRTC APM: Ooura 128-pt real FFT, Wiener Noise Suppression, Partitioned Frequency-Domain Adaptive AEC3)
- **GUI in scope**: No (headless DSP library + GEDK pure-Rust workspace pinning `gedk` with `default-features = false`)
- **Locked Contract**:
  - **Regime B + C**: `0 ULP` bit-exact IEEE-754 `f32` between pure-Rust and Rattle kernels on Ooura 128-pt FFT (`ooura_fft::forward`/`inverse`), Wiener suppression gain & spectrum power kernels, and partitioned frequency-domain adaptive FIR filter (`adaptive_fir_filter` + `fft_data`), with `IsFinite`/`NotNan` and bounded gain/weight guarantees (`0` axioms).
- **Oracle**: Frozen in `dsp_flow/sonora/oracle/` (`ooura_128` 64 frames fwd/inv, `apm_aec3_ns_200f` 32,000 samples @ 16 kHz, `apm_silence_32f`, `apm_impulse_32f`, `sha256sums.txt` verified twice, 0 NaN/Inf).
- **Subsystems**:
  1. `ooura_fft` — Fixed 128-pt real FFT (`forward`/`inverse`) with exact precomputed twiddles (`RDFT_W`)
  2. `aec3_fir` — Partitioned frequency-domain adaptive FIR filter & NLMS update + spectrum power/error computation
  3. `wiener_ns` — Wiener filter suppression gain computation & bounded spectrum scaling
  4. `opt_sonora` — Roofline-optimized `f32x8` AVX2 SIMD Ooura FFT + complex partitioned MAC & Wiener gain kernel

## Stage Status
- Stage 1 (Oracle & Contract): **DONE**
- Stage 2 (GEDK Pure-Rust Engine + Baseline Floor): **DONE** ([stage2-gedk: sonora](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A50ce95f9-8bc7-4a7a-a093-65cfbc7d7b36) — `4/4` tests pass, **`0 ULP` (`max_abs=0e0, non_finite=0`)** across `ooura_128_fwd`, `ooura_128_inv`, `apm_silence_32f`, `apm_impulse_32f`, and `apm_aec3_ns_200f`; pinned `taskset -c 0` medians: `ooura_128_fwd = 108.6 ns/op`, `ooura_128_inv = 109.7 ns/op`, `apm_aec3_ns_200f = 34.085 us/frame`; snapshot at `gedk_app/orig_snapshot/dsp.rs`).
- Stage 3 (Proved Rattle Baseline): **DONE** (delegated to [rattle-dsp-flow: sonora (Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A0edd8d94-4fc1-4eba-9938-2ec747ce800d), Lead-audited — 5 crates: `ooura_fft`, `aec3_fir`, `wiener_ns`, `opt_sonora`, `sonora_bridge` / `libsonora_rattle.so`, `#![total]`, `proved = True`, **0 axioms / 0 postulates / 0 sorry / 0 admit / 0 unproved**; mechanized `ℚ`/`ℤ` theorems in `OouraTheorems.antt`, `Aec3Theorems.antt`, `WienerTheorems.antt`; `bazel test //sonora/... --nocache_test_results` `4/4` passed; `0 ULP` across all 6 `SONORA_RATTLE` modes).
- Stage 4 (Proved Rattle Optimization): **DONE** (`opt_sonora` AVX2 `f32x8` Ooura 128-pt FFT, contiguous mono SoA AEC3 FIR/NLMS/spectral sum, 4x-unrolled peak-index finder, fused Wiener gain+apply; `0` `ud2` in hot kernels; planted-bug rejections verified & restored).
- Stage 5 (Backport & 3-Way Benchmark): **DONE** (`taskset -c 0`, 21 rounds, seed `42`, `bench/{timings.csv,run.json}`, `0 ULP` `FNV1a=b04f8252b66931a8`):
  - `ooura_128_fwd`: `154.95 → 102.26 ns` (`1.52×` Rattle) / **`61.06 ns`** (`2.54×` Backport, min `56.16 ns`)
  - `ooura_128_inv`: `152.46 → 121.10 ns` (`1.26×` Rattle) / **`62.41 ns`** (`2.44×` Backport, min `59.22 ns`)
  - `ooura_128_fwd_inv`: `296.71 → 228.11 ns` (`1.30×` Rattle) / **`110.44 ns`** (`2.69×` Backport)
  - `apm_aec3_ns_200f`: `49.87 → 45.64 us/frame` (`1.09×` Rattle) / **`42.04 us/frame`** (`1.19×` Backport, min `30.32 us/frame`)
  - Gap attribution: Backport captures `178%–287%` via zero PLT/FFI call overhead (~48+ calls/frame) and zero-spill AVX2 shuffle intrinsics; Bucket B retains `0` `ud2` / `0` axioms / `IsFinite`+`GainBounded` contracts.
- Stage 6 (Final Check): **DONE** (`./dsp_flow/sonora/check` Lead-audited exit `0`, `orig_snapshot/dsp.rs` intact, external `gedk` untouched).
