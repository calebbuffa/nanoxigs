//! Candidate topology strategies: propose merge candidate edges.

pub mod morton;

pub use morton::{MortonConfig, MortonTopology};

pub use crate::core::Edge;
pub use crate::core::Error;
pub use crate::core::GaussianSplat;

/// Proposes candidate merge edges from a splat set.
///
/// The lifecycle is three stages:
/// - [`initialize`](Self::initialize): one-time setup for the input asset.
/// - [`update`](Self::update): called once at the start of each pass.
/// - [`candidates`](Self::candidates): produce edges for the current active splat set.
pub trait CandidateTopology {
    /// Reusable scratch buffers owned by this strategy.
    type Scratch: Default;

    /// Reserves capacity for `n` splats in the strategy-owned scratch.
    fn reserve(_scratch: &mut Self::Scratch, _n: usize) {}

    /// One-time initialization for the input asset.
    fn initialize(
        &mut self,
        splats: &GaussianSplat,
        scratch: &mut Self::Scratch,
    ) -> Result<(), Error>;

    /// Called once at the beginning of each simplification pass.
    ///
    /// Default: no-op for topologies whose initial structure remains valid.
    fn update(
        &mut self,
        _splats: &GaussianSplat,
        _scratch: &mut Self::Scratch,
    ) -> Result<(), Error> {
        Ok(())
    }

    /// Produces the candidate edges for the current active splat set, using
    /// `k` nearest neighbors per splat.
    fn candidates(
        &mut self,
        splats: &GaussianSplat,
        scratch: &mut Self::Scratch,
        edges: &mut Vec<Edge>,
    ) -> Result<(), Error>;
}
