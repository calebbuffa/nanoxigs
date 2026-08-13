//! Unified error type for the nanoxigs crate.
//!
//! Every fallible operation in the crate returns [`Error`]. The variants
//! cover input validation (shape, range, finiteness) and a single numerical
//! failure mode (the 3×3 symmetric eigendecomposition producing a
//! non-positive eigenvalue that cannot be stabilized).

use core::fmt;

/// Error payload describing why an operation failed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    /// The splat set is empty and the operation requires at least one splat.
    Empty,
    /// Two attribute buffers disagree on the number of splats.
    LengthMismatch {
        /// The length of the reference buffer.
        expected: usize,
        /// The length of the offending buffer.
        actual: usize,
    },
    /// `SimplificationConfig::ratio` is outside the open interval (0, 1).
    InvalidRatio(f32),
    /// `SimplificationConfig::merge_cap` is outside (0, 0.5].
    InvalidMergeCap(f32),
    /// `SimplificationConfig::opacity_threshold` is outside (0, 1).
    InvalidOpacityThreshold(f32),
    /// An attribute buffer contains NaN or infinity.
    NonFinite(&'static str),
    /// A linear scale component is <= 0.
    NegativeScale,
    /// An activated opacity is outside [0, 1].
    OpacityOutOfRange,
    /// `appearance.len()` is not `N * appearance_channels`.
    AppearanceLayout,
    /// The numerical routine failed (e.g. non-positive covariance eigenvalue).
    Numerical,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "splat set is empty"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidRatio(r) => write!(f, "ratio must be in (0, 1), got {r}"),
            Self::InvalidMergeCap(c) => write!(f, "merge_cap must be in (0, 0.5], got {c}"),
            Self::InvalidOpacityThreshold(t) => {
                write!(f, "opacity_threshold must be in (0, 1), got {t}")
            }
            Self::NonFinite(what) => write!(f, "non-finite value in {what}"),
            Self::NegativeScale => write!(f, "scale must be positive"),
            Self::OpacityOutOfRange => write!(f, "opacity must be in [0, 1]"),
            Self::AppearanceLayout => {
                write!(
                    f,
                    "appearance length must equal splat count times appearance_channels"
                )
            }
            Self::Numerical => write!(f, "numerical failure"),
        }
    }
}

impl core::error::Error for Error {}
