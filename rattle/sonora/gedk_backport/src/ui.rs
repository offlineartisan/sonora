//! Minimal headless-compatible GEDK UI view for `sonora` APM telemetry.

use gedk::prelude::*;

use crate::dsp::ApmFrameMetrics;

/// Telemetry snapshot view implementing [`gedk::prelude::Render`].
#[derive(Clone, Debug)]
pub struct SonoraView {
    pub frames_processed: u64,
    pub render_rms: f32,
    pub capture_rms: f32,
    pub output_rms: f32,
}

impl Default for SonoraView {
    fn default() -> Self {
        Self {
            frames_processed: 0,
            render_rms: 0.0,
            capture_rms: 0.0,
            output_rms: 0.0,
        }
    }
}

impl SonoraView {
    pub fn update_from_metrics(&mut self, metrics: ApmFrameMetrics) {
        self.frames_processed = metrics.frames_processed;
        self.render_rms = metrics.render_rms;
        self.capture_rms = metrics.capture_rms;
        self.output_rms = metrics.output_rms;
    }
}

impl Render for SonoraView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .p(px(16.0))
            .bg(rgb(0x14161b))
            .text_color(white())
            .child(format!(
                "sonora APM (16 kHz mono AEC3 + NS High) | frames={}",
                self.frames_processed
            ))
            .child(format!(
                "render_rms={:.5} | capture_rms={:.5} | output_rms={:.5}",
                self.render_rms, self.capture_rms, self.output_rms
            ))
    }
}
