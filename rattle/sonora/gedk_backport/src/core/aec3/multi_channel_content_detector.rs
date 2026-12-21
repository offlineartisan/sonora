//! Multi-channel content detection — determines whether audio is proper
//! multichannel or upmixed mono.
//!
//! Ported from
//! `modules/audio_processing/aec3/multi_channel_content_detector.h/cc`.

use crate::core::aec3::common::NUM_FRAMES_PER_SECOND;

/// Checks whether any sample pair across bands exceeds the detection threshold.
fn has_stereo_content(frame: &[Vec<Vec<f32>>], detection_threshold: f32) -> bool {
    if frame[0].len() < 2 {
        return false;
    }
    for band in frame {
        for (&s0, &s1) in band[0].iter().zip(band[1].iter()) {
            if (s0 - s1).abs() > detection_threshold {
                return true;
            }
        }
    }
    false
}

/// Analyzes audio content to determine whether it is proper multichannel
/// or only upmixed mono.
#[derive(Debug)]
pub struct MultiChannelContentDetector {
    detect_stereo_content: bool,
    detection_threshold: f32,
    detection_timeout_threshold_frames: Option<i64>,
    stereo_detection_hysteresis_frames: i64,
    persistent_multichannel_content_detected: bool,
    temporary_multichannel_content_detected: bool,
    frames_since_stereo_detected_last: i64,
    consecutive_frames_with_stereo: i64,
}

impl MultiChannelContentDetector {
    pub fn new(
        detect_stereo_content: bool,
        num_render_input_channels: usize,
        detection_threshold: f32,
        stereo_detection_timeout_threshold_seconds: i32,
        stereo_detection_hysteresis_seconds: f32,
    ) -> Self {
        let detection_timeout_threshold_frames = if stereo_detection_timeout_threshold_seconds > 0 {
            Some(stereo_detection_timeout_threshold_seconds as i64 * NUM_FRAMES_PER_SECOND as i64)
        } else {
            None
        };

        Self {
            detect_stereo_content,
            detection_threshold,
            detection_timeout_threshold_frames,
            stereo_detection_hysteresis_frames: (stereo_detection_hysteresis_seconds
                * NUM_FRAMES_PER_SECOND as f32)
                as i64,
            persistent_multichannel_content_detected: !detect_stereo_content
                && num_render_input_channels > 1,
            temporary_multichannel_content_detected: false,
            frames_since_stereo_detected_last: 0,
            consecutive_frames_with_stereo: 0,
        }
    }

    /// Updates the detection with a new frame. Returns `true` if the
    /// persistent multichannel detection status changed.
    ///
    /// `frame` is indexed as `[band][channel][sample]`.
    pub fn update_detection(&mut self, frame: &[Vec<Vec<f32>>]) -> bool {
        if !self.detect_stereo_content {
            debug_assert_eq!(
                frame[0].len() > 1,
                self.persistent_multichannel_content_detected
            );
            return false;
        }

        let previous = self.persistent_multichannel_content_detected;
        let stereo_detected_in_frame = has_stereo_content(frame, self.detection_threshold);

        self.consecutive_frames_with_stereo = if stereo_detected_in_frame {
            self.consecutive_frames_with_stereo + 1
        } else {
            0
        };
        self.frames_since_stereo_detected_last = if stereo_detected_in_frame {
            0
        } else {
            self.frames_since_stereo_detected_last + 1
        };

        // Detect persistent multichannel content.
        if self.consecutive_frames_with_stereo > self.stereo_detection_hysteresis_frames {
            self.persistent_multichannel_content_detected = true;
        }
        if let Some(timeout) = self.detection_timeout_threshold_frames
            && self.frames_since_stereo_detected_last >= timeout
        {
            self.persistent_multichannel_content_detected = false;
        }

        // Detect temporary multichannel content.
        self.temporary_multichannel_content_detected =
            if self.persistent_multichannel_content_detected {
                false
            } else {
                stereo_detected_in_frame
            };

        previous != self.persistent_multichannel_content_detected
    }

    /// Returns whether persistent multichannel content has been detected.
    pub fn is_proper_multi_channel_content_detected(&self) -> bool {
        self.persistent_multichannel_content_detected
    }

    /// Returns whether temporary multichannel content has been detected.
    pub fn is_temporary_multi_channel_content_detected(&self) -> bool {
        self.temporary_multichannel_content_detected
    }
}
