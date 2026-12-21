//! Self-contained pure-Rust GEDK crate for `sonora` DSP kernels.

pub(crate) mod core;
pub mod dsp;
#[cfg(feature = "rattle")]
pub mod rattle;
pub mod ui;

pub use dsp::{
    APM_CHANNELS, APM_FRAME_LEN, APM_SAMPLE_RATE_HZ, ApmFrameMetrics, OOURA_FFT_SIZE, SonoraApm,
    ooura_128_batch, ooura_128_forward, ooura_128_inverse, process_apm_stream,
};
pub use ui::SonoraView;
