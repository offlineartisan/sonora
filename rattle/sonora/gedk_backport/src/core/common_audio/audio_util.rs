//! Audio sample format conversions matching WebRTC's `audio_util.h`.
//!
//! # Format conventions
//!
//! | Name      | Type    | Range                          |
//! |-----------|---------|--------------------------------|
//! | S16       | `i16`   | \[-32768, 32767\]              |
//! | Float     | `f32`   | \[-1.0, 1.0\]                  |
//! | FloatS16  | `f32`   | \[-32768.0, 32768.0\]          |
//! | Dbfs      | `f32`   | typically \[-90.31, 0\], can exceed 0 for loud signals |

/// Absolute highest acceptable sample rate (Hz).
pub const MAX_SAMPLE_RATE_HZ: u32 = 384_000;

/// Maximum samples per channel in a 10 ms frame at [`MAX_SAMPLE_RATE_HZ`].
pub const MAX_SAMPLES_PER_CHANNEL_10MS: usize = MAX_SAMPLE_RATE_HZ as usize / 100;

const S16_TO_FLOAT_SCALING: f32 = 1.0 / 32768.0;
const MIN_DBFS: f32 = -90.309;
const MAX_ABS_FLOAT_S16: f32 = 32768.0;

// ── Scalar conversions ──────────────────────────────────────────────

/// Convert a single S16 sample to Float \[-1.0, 1.0\].
#[inline]
pub fn s16_to_float(v: i16) -> f32 {
    f32::from(v) * S16_TO_FLOAT_SCALING
}

/// Convert a single FloatS16 sample to S16, rounding to nearest.
#[inline]
pub fn float_s16_to_s16(v: f32) -> i16 {
    let v = v.clamp(-32768.0, 32767.0);
    (v + f32::copysign(0.5, v)) as i16
}

/// Convert a single Float \[-1.0, 1.0\] sample to S16.
#[inline]
pub fn float_to_s16(v: f32) -> i16 {
    let v = (v * 32768.0).clamp(-32768.0, 32767.0);
    (v + f32::copysign(0.5, v)) as i16
}

/// Convert a single Float \[-1.0, 1.0\] to FloatS16 \[-32768.0, 32768.0\].
#[inline]
pub fn float_to_float_s16(v: f32) -> f32 {
    v.clamp(-1.0, 1.0) * 32768.0
}

/// Convert a single FloatS16 \[-32768.0, 32768.0\] to Float \[-1.0, 1.0\].
#[inline]
pub fn float_s16_to_float(v: f32) -> f32 {
    v.clamp(-32768.0, 32768.0) * S16_TO_FLOAT_SCALING
}

/// Convert dBFS to FloatS16 scale.
#[inline]
pub fn dbfs_to_float_s16(v: f32) -> f32 {
    db_to_ratio(v) * MAX_ABS_FLOAT_S16
}

/// Convert FloatS16 (>= 0) to dBFS.
#[inline]
pub fn float_s16_to_dbfs(v: f32) -> f32 {
    debug_assert!(v >= 0.0);
    if v <= 1.0 {
        return MIN_DBFS;
    }
    20.0 * v.log10() + MIN_DBFS
}

/// Convert a dB value to a linear ratio.
#[inline]
pub fn db_to_ratio(v: f32) -> f32 {
    10.0_f32.powf(v / 20.0)
}

// ── Slice conversions ───────────────────────────────────────────────

/// Convert a slice of S16 samples to Float in-place into `dest`.
///
/// # Panics
///
/// Panics if `src` and `dest` have different lengths.
pub fn s16_to_float_slice(src: &[i16], dest: &mut [f32]) {
    assert_eq!(src.len(), dest.len(), "slice length mismatch");
    for (d, &s) in dest.iter_mut().zip(src) {
        *d = s16_to_float(s);
    }
}

/// Convert a slice of Float samples to S16 in-place into `dest`.
///
/// # Panics
///
/// Panics if `src` and `dest` have different lengths.
pub fn float_to_s16_slice(src: &[f32], dest: &mut [i16]) {
    assert_eq!(src.len(), dest.len(), "slice length mismatch");
    for (d, &s) in dest.iter_mut().zip(src) {
        *d = float_to_s16(s);
    }
}

/// Convert a slice of S16 to FloatS16 (just widen to f32).
///
/// # Panics
///
/// Panics if `src` and `dest` have different lengths.
pub fn s16_to_float_s16_slice(src: &[i16], dest: &mut [f32]) {
    assert_eq!(src.len(), dest.len(), "slice length mismatch");
    for (d, &s) in dest.iter_mut().zip(src) {
        *d = f32::from(s);
    }
}

/// Convert a slice of FloatS16 to S16 with rounding.
///
/// # Panics
///
/// Panics if `src` and `dest` have different lengths.
pub fn float_s16_to_s16_slice(src: &[f32], dest: &mut [i16]) {
    assert_eq!(src.len(), dest.len(), "slice length mismatch");
    for (d, &s) in dest.iter_mut().zip(src) {
        *d = float_s16_to_s16(s);
    }
}

/// Convert a slice of Float to FloatS16.
///
/// # Panics
///
/// Panics if `src` and `dest` have different lengths.
pub fn float_to_float_s16_slice(src: &[f32], dest: &mut [f32]) {
    assert_eq!(src.len(), dest.len(), "slice length mismatch");
    for (d, &s) in dest.iter_mut().zip(src) {
        *d = float_to_float_s16(s);
    }
}

/// Convert a slice of FloatS16 to Float.
///
/// # Panics
///
/// Panics if `src` and `dest` have different lengths.
pub fn float_s16_to_float_slice(src: &[f32], dest: &mut [f32]) {
    assert_eq!(src.len(), dest.len(), "slice length mismatch");
    for (d, &s) in dest.iter_mut().zip(src) {
        *d = float_s16_to_float(s);
    }
}

/// Convert a slice of Float to FloatS16 in-place.
pub fn float_to_float_s16_slice_inplace(data: &mut [f32]) {
    for s in data.iter_mut() {
        *s = float_to_float_s16(*s);
    }
}

/// Convert a slice of FloatS16 to Float in-place.
pub fn float_s16_to_float_slice_inplace(data: &mut [f32]) {
    for s in data.iter_mut() {
        *s = float_s16_to_float(*s);
    }
}

// ── Interleave / deinterleave ───────────────────────────────────────

/// Deinterleave multi-channel audio into per-channel buffers.
///
/// `interleaved` contains `num_channels` samples per frame, `samples_per_channel`
/// frames total. Each entry in `deinterleaved` receives one channel's samples.
pub fn deinterleave<T: Copy>(
    interleaved: &[T],
    deinterleaved: &mut [Vec<T>],
    samples_per_channel: usize,
    num_channels: usize,
) {
    assert_eq!(
        interleaved.len(),
        samples_per_channel * num_channels,
        "interleaved length mismatch"
    );
    assert_eq!(deinterleaved.len(), num_channels, "channel count mismatch");

    for (ch, channel_buf) in deinterleaved.iter_mut().enumerate() {
        assert!(
            channel_buf.len() >= samples_per_channel,
            "channel {ch} buffer too short"
        );
        let mut idx = ch;
        for slot in channel_buf.iter_mut().take(samples_per_channel) {
            *slot = interleaved[idx];
            idx += num_channels;
        }
    }
}

/// Interleave per-channel buffers into a single interleaved buffer.
pub fn interleave<T: Copy>(
    deinterleaved: &[&[T]],
    interleaved: &mut [T],
    samples_per_channel: usize,
    num_channels: usize,
) {
    assert_eq!(
        interleaved.len(),
        samples_per_channel * num_channels,
        "interleaved length mismatch"
    );
    assert_eq!(deinterleaved.len(), num_channels, "channel count mismatch");

    for (ch, channel_buf) in deinterleaved.iter().enumerate() {
        assert!(
            channel_buf.len() >= samples_per_channel,
            "channel {ch} buffer too short"
        );
        let mut idx = ch;
        for j in 0..samples_per_channel {
            interleaved[idx] = channel_buf[j];
            idx += num_channels;
        }
    }
}

/// Downmix interleaved multi-channel i16 audio to mono by averaging.
///
/// Uses `i32` accumulator to avoid overflow.
pub fn downmix_interleaved_to_mono_i16(
    interleaved: &[i16],
    num_frames: usize,
    num_channels: usize,
    mono: &mut [i16],
) {
    assert!(num_channels > 0, "num_channels must be > 0");
    assert!(num_frames > 0, "num_frames must be > 0");
    assert_eq!(
        interleaved.len(),
        num_frames * num_channels,
        "interleaved length mismatch"
    );
    assert!(mono.len() >= num_frames, "mono buffer too short");

    for (slot, frame) in mono.iter_mut().zip(interleaved.chunks(num_channels)) {
        let acc: i32 = frame.iter().map(|&s| i32::from(s)).sum();
        *slot = (acc / num_channels as i32) as i16;
    }
}

/// Downmix interleaved multi-channel f32 audio to mono by averaging.
pub fn downmix_interleaved_to_mono_f32(
    interleaved: &[f32],
    num_frames: usize,
    num_channels: usize,
    mono: &mut [f32],
) {
    assert!(num_channels > 0, "num_channels must be > 0");
    assert!(num_frames > 0, "num_frames must be > 0");
    assert_eq!(
        interleaved.len(),
        num_frames * num_channels,
        "interleaved length mismatch"
    );
    assert!(mono.len() >= num_frames, "mono buffer too short");

    for (slot, frame) in mono.iter_mut().zip(interleaved.chunks(num_channels)) {
        let acc: f32 = frame.iter().sum();
        *slot = acc / num_channels as f32;
    }
}
