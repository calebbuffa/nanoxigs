//! # NanOxiGs (`nanoxigs`)
//!
//! Training-free Gaussian-splat simplification: reduce the primitive count of a
//! 3D Gaussian Splat model while preserving geometry and appearance, with no
//! images, no optimization, and no training.
//!
//! The algorithm is a clean-room implementation of the method described in
//! Xiong et al., "NanoGS: Training-Free Gaussian Splat Simplification",
//! arXiv:2603.16103. It works purely on the in-memory attributes of a splat
//! set: positions, linear scales, unit quaternions, opacities, and optional
//! appearance features (e.g. spherical-harmonic coefficients). The public API
//! is I/O-agnostic — you feed it activated splat buffers and receive the
//! simplified buffers; file formats are entirely out of scope.
//!
//! The pipeline follows the paper's simplification stages:
//! 1. **Opacity pruning** removes dim floaters below min(threshold, median).
//! 2. A sparse **KNN merge graph** (§3.1) proposes O(kN) candidate pairs.
//! 3. Each candidate is scored by the **merge cost** (§3.2, Eqs. 1–6):
//!    a geometric term (the paper's Monte Carlo I-divergence) plus
//!    squared-L2 appearance distance (Eq. 6).
//! 4. **Greedy disjoint low-cost pairs** are fused by **MPMM** (§3.3,
//!    Eqs. 7–11): mass-weighted mean/covariance, Porter–Duff opacity union,
//!    mass-weighted appearance; fused covariance re-parameterized via
//!    symmetric eigendecomposition into (quaternion, linear scales).
//! 5. The pass repeats, rebuilding the full candidate topology from the
//!    current splat set (a full rebuild, not an incremental refresh).
//!
//! The supported pipeline is Morton KNN candidate generation, the NanoGS
//! merge cost, stable greedy matching, and MPMM fusion.
//!
//! Everything is deterministic and runs without OS entropy, threads (unless
//! the `parallel` feature is enabled), or file access — suitable for Wasm.
//!
//! # Usage
//!
//! Construct [`pipeline::Simplifier::default`] and call
//! [`pipeline::Simplifier::simplify`] with an activated
//! [`core::GaussianSplatView`]. It reads the input zero-copy and writes the
//! result into a caller-owned [`core::GaussianSplat`]:
//!
//! ```
//! use nanoxigs::core::{GaussianSplat, GaussianSplatView, SimplificationConfig};
//! use nanoxigs::pipeline::{DefaultPipelineScratch, Simplifier};
//!
//! // Your own activated buffers (or `owned.view()` for an owned set).
//! let view = GaussianSplatView::new(
//!     &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
//!     &[0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
//!     &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
//!     &[0.5, 0.5],
//!     &[],
//!     0,
//! ).unwrap();
//!
//! let config = SimplificationConfig::default();
//! let mut scratch = DefaultPipelineScratch::new();
//! let mut out = GaussianSplat::default();
//! let mut simplifier = Simplifier::default();
//! simplifier.simplify(&view, &config, &mut scratch, &mut out).unwrap();
//! ```

pub mod core;
pub mod math;
pub mod pipeline;
pub mod strategies;
