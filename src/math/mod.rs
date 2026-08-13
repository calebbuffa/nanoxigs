//! Mathematical utilities for 3DGS encodings, quaternions, and 3x3 matrices.

mod encoding;
pub mod mat3;
pub mod quat;

pub use encoding::{exp_scale, log_scale, logit, normalize_quat, sigmoid};
