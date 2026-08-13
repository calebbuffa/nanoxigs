//! Coupled merge models: one objective and one projection/operator state.

use super::{MergeObjective, SplatOperator};
use crate::core::{Edge, Error, GaussianSplat};

pub trait Model {
    type Scratch: Default;
    fn reserve(scratch: &mut Self::Scratch, n: usize);
    fn precompute(&mut self, splats: &GaussianSplat, scratch: &mut Self::Scratch);
    fn score(
        &mut self,
        edges: &[Edge],
        splats: &GaussianSplat,
        scratch: &mut Self::Scratch,
        costs: &mut Vec<f32>,
    );
    fn prepare_pairs(
        &mut self,
        selected_edge_indices: &[u32],
        scratch: &mut Self::Scratch,
    ) -> Result<(), Error>;
    fn merge_pairs(
        &mut self,
        splats: &GaussianSplat,
        pairs: &[Edge],
        scratch: &mut Self::Scratch,
        output: &mut GaussianSplat,
    ) -> Result<(), Error>;
}

pub struct ModelScratch<O, S>
where
    O: MergeObjective,
    S: SplatOperator<Projection = O::Projection>,
{
    pub objective: O::Precomputed,
    pub operator: S::Scratch,
    pub projections: Vec<O::Projection>,
    pub pair_projections: Vec<O::Projection>,
}

impl<O, S> Default for ModelScratch<O, S>
where
    O: MergeObjective,
    S: SplatOperator<Projection = O::Projection>,
    O::Precomputed: Default,
    S::Scratch: Default,
{
    fn default() -> Self {
        Self {
            objective: Default::default(),
            operator: Default::default(),
            projections: Vec::new(),
            pair_projections: Vec::new(),
        }
    }
}

pub struct ModelAdapter<O, S> {
    pub objective: O,
    pub operator: S,
}

impl<O, S> ModelAdapter<O, S> {
    pub fn new(objective: O, operator: S) -> Self {
        Self {
            objective,
            operator,
        }
    }
}

impl<O, S> Model for ModelAdapter<O, S>
where
    O: MergeObjective,
    S: SplatOperator<Projection = O::Projection>,
    O::Precomputed: Default,
    S::Scratch: Default,
{
    type Scratch = ModelScratch<O, S>;
    fn reserve(scratch: &mut Self::Scratch, n: usize) {
        O::reserve(&mut scratch.objective, n);
        S::reserve(&mut scratch.operator, n);
        scratch.projections.reserve(n * 16);
        scratch.pair_projections.reserve(n / 2);
    }
    fn precompute(&mut self, splats: &GaussianSplat, scratch: &mut Self::Scratch) {
        self.objective.precompute(splats, &mut scratch.objective);
    }
    fn score(
        &mut self,
        edges: &[Edge],
        splats: &GaussianSplat,
        scratch: &mut Self::Scratch,
        costs: &mut Vec<f32>,
    ) {
        self.objective.score(
            edges,
            splats,
            &scratch.objective,
            costs,
            &mut scratch.projections,
        );
    }
    fn prepare_pairs(
        &mut self,
        selected_edge_indices: &[u32],
        scratch: &mut Self::Scratch,
    ) -> Result<(), Error> {
        scratch.pair_projections.clear();
        scratch
            .pair_projections
            .reserve(selected_edge_indices.len());
        for &index in selected_edge_indices {
            scratch.pair_projections.push(
                scratch
                    .projections
                    .get(index as usize)
                    .cloned()
                    .ok_or(Error::Numerical)?,
            );
        }
        Ok(())
    }
    fn merge_pairs(
        &mut self,
        splats: &GaussianSplat,
        pairs: &[Edge],
        scratch: &mut Self::Scratch,
        output: &mut GaussianSplat,
    ) -> Result<(), Error> {
        self.operator.merge_pairs(
            splats,
            pairs,
            &scratch.pair_projections,
            &mut scratch.operator,
            output,
        )
    }
}
