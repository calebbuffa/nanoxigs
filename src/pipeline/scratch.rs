//! Reusable scratch buffers for the simplification pipeline.

use crate::core::GaussianSplat;
use crate::strategies::{CandidateTopology, Model, PairSelector};

/// Reusable scratch buffers for the simplification pipeline.
#[derive(Debug)]
pub struct PipelineScratch<T, M, P>
where
    T: CandidateTopology,
    M: Model,
    P: PairSelector,
{
    /// Working copy of the splat set (normalized quats, pruned).
    pub work: GaussianSplat,
    /// Output buffers for the merged splat set.
    pub out: GaussianSplat,
    /// Topology-owned scratch.
    pub topology: T::Scratch,
    /// Objective-owned precomputed state.
    pub model: M::Scratch,
    /// Selector-owned scratch.
    pub selector: P::Scratch,
    /// Candidate edges.
    pub edges: Vec<crate::core::Edge>,
    /// Edge costs.
    pub costs: Vec<f32>,
    /// Selected disjoint pairs.
    pub pairs: Vec<crate::core::Edge>,
    /// Indices of selected candidate edges, aligned with `pairs`.
    pub selected_edge_indices: Vec<u32>,
    /// Scratch for the opacity median (partial selection).
    pub opacity_scratch: Vec<f32>,
}

impl<T, M, P> Default for PipelineScratch<T, M, P>
where
    T: CandidateTopology,
    M: Model,
    P: PairSelector,
    T::Scratch: Default,
    M::Scratch: Default,
    P::Scratch: Default,
{
    fn default() -> Self {
        Self {
            work: GaussianSplat::default(),
            out: GaussianSplat::default(),
            topology: T::Scratch::default(),
            model: M::Scratch::default(),
            selector: P::Scratch::default(),
            edges: Vec::new(),
            costs: Vec::new(),
            pairs: Vec::new(),
            selected_edge_indices: Vec::new(),
            opacity_scratch: Vec::new(),
        }
    }
}

impl<T, M, P> PipelineScratch<T, M, P>
where
    T: CandidateTopology,
    M: Model,
    P: PairSelector,
    T::Scratch: Default,
    P::Scratch: Default,
{
    /// Creates an empty scratch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a scratch pre-sized for `n` splats.
    pub fn with_capacity(n: usize) -> Self {
        let mut s = Self::default();
        s.reserve(n);
        s
    }

    /// Reserves capacity for `n` splats in the shared buffers and delegates
    /// to each strategy's `reserve` hook for its owned scratch.
    pub fn reserve(&mut self, n: usize) {
        self.work.positions.reserve(n * 3);
        self.work.scales.reserve(n * 3);
        self.work.rotations.reserve(n * 4);
        self.work.opacities.reserve(n);
        self.out.positions.reserve(n * 3);
        self.out.scales.reserve(n * 3);
        self.out.rotations.reserve(n * 4);
        self.out.opacities.reserve(n);
        self.edges.reserve(n * 16);
        self.costs.reserve(n * 16);
        self.pairs.reserve(n / 2);
        self.selected_edge_indices.reserve(n / 2);
        self.opacity_scratch.reserve(n);

        T::reserve(&mut self.topology, n);
        M::reserve(&mut self.model, n);
        P::reserve(&mut self.selector, n);
    }
}

/// The default NanoGS pipeline scratch.
pub type DefaultPipelineScratch = PipelineScratch<
    crate::strategies::topology::MortonTopology,
    crate::strategies::ModelAdapter<
        crate::strategies::objective::NanoGsObjective,
        crate::strategies::operator::MpmmOperator,
    >,
    crate::strategies::selector::StableGreedySelector,
>;
