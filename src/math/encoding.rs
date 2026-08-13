//! Scalar encodings used by the 3DGS PLY adapter.

use super::quat;

#[inline]
pub fn exp_scale(value: f32) -> f32 {
    value.exp()
}

#[inline]
pub fn log_scale(value: f32) -> f32 {
    value.max(f32::MIN_POSITIVE).ln()
}

#[inline]
pub fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

#[inline]
pub fn logit(value: f32) -> f32 {
    let clamped = value.clamp(f32::EPSILON, 1.0 - f32::EPSILON);
    (clamped / (1.0 - clamped)).ln()
}

#[inline]
pub fn normalize_quat(value: [f32; 4]) -> [f32; 4] {
    quat::normalize(value)
}
