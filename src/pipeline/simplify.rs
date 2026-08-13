//! Generic simplification pipeline.

use crate::core::{Error, GaussianSplat, GaussianSplatView, SimplificationConfig};
use crate::pipeline::scratch::PipelineScratch;
use crate::strategies::{CandidateTopology, Model, PairSelector};

/// Simplifier composed from candidate, model, and pair-selection strategies.
pub struct Simplifier<T, M, P> {
    topology: T,
    model: M,
    selector: P,
}

impl<T, M, P> Simplifier<T, M, P>
where
    T: CandidateTopology,
    M: Model,
    P: PairSelector,
    T::Scratch: Default,
    P::Scratch: Default,
{
    /// Creates a simplifier with the given strategies.
    pub fn new(topology: T, model: M, selector: P) -> Self {
        Self {
            topology,
            model,
            selector,
        }
    }

    /// Simplifies a splat set to the target ratio (deterministic).
    pub fn simplify(
        &mut self,
        splats: &GaussianSplatView<'_>,
        config: &SimplificationConfig,
        scratch: &mut PipelineScratch<T, M, P>,
        output: &mut GaussianSplat,
    ) -> Result<(), Error> {
        config.validate()?;
        if splats.is_empty() {
            return Err(Error::Empty);
        }

        let n0 = splats.len();
        let target = target_count(n0, config.ratio);
        scratch.work.positions.clear();
        scratch.work.scales.clear();
        scratch.work.rotations.clear();
        scratch.work.opacities.clear();
        scratch.work.appearance.clear();
        scratch.work.appearance_channels = splats.appearance_channels;
        scratch.work.positions.extend_from_slice(splats.positions);
        scratch.work.scales.extend_from_slice(splats.scales);
        scratch.work.rotations.extend_from_slice(splats.rotations);
        scratch.work.opacities.extend_from_slice(splats.opacities);
        scratch.work.appearance.extend_from_slice(splats.appearance);

        let mut needs_normalize = false;
        for q in scratch.work.rotations.chunks_exact(4) {
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if (norm - 1.0).abs() > 1e-4 {
                needs_normalize = true;
                break;
            }
        }
        if needs_normalize {
            for q in scratch.work.rotations.chunks_exact_mut(4) {
                let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                if norm > 1e-12 {
                    let inverse = 1.0 / norm;
                    q[0] *= inverse;
                    q[1] *= inverse;
                    q[2] *= inverse;
                    q[3] *= inverse;
                } else {
                    q.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
                }
            }
        }

        prune_by_opacity(
            &mut scratch.work,
            config.opacity_threshold,
            &mut scratch.opacity_scratch,
        );
        let cap = ((n0 as f32) * config.merge_cap).trunc().max(1.0) as usize;
        let mut topology_time = std::time::Duration::ZERO;
        let mut precompute_time = std::time::Duration::ZERO;
        let mut score_time = std::time::Duration::ZERO;
        let mut select_time = std::time::Duration::ZERO;
        let mut prepare_time = std::time::Duration::ZERO;
        let mut merge_time = std::time::Duration::ZERO;
        let t0 = std::time::Instant::now();
        self.topology
            .initialize(&scratch.work, &mut scratch.topology)?;
        topology_time += t0.elapsed();

        while scratch.work.len() > target {
            let n = scratch.work.len();
            let t0 = std::time::Instant::now();
            self.topology.update(&scratch.work, &mut scratch.topology)?;
            self.topology
                .candidates(&scratch.work, &mut scratch.topology, &mut scratch.edges)?;
            topology_time += t0.elapsed();
            if scratch.edges.is_empty() {
                break;
            }
            let t0 = std::time::Instant::now();
            self.model.precompute(&scratch.work, &mut scratch.model);
            precompute_time += t0.elapsed();
            let t0 = std::time::Instant::now();
            self.model.score(
                &scratch.edges,
                &scratch.work,
                &mut scratch.model,
                &mut scratch.costs,
            );
            score_time += t0.elapsed();
            scratch.selected_edge_indices.clear();
            let t0 = std::time::Instant::now();
            self.selector.select(
                &scratch.edges,
                &scratch.costs,
                (n - target).min(cap),
                &mut scratch.selector,
                &mut scratch.selected_edge_indices,
            );
            select_time += t0.elapsed();
            scratch.pairs.clear();
            scratch.pairs.extend(
                scratch
                    .selected_edge_indices
                    .iter()
                    .map(|&index| scratch.edges[index as usize]),
            );
            if scratch.pairs.is_empty() {
                break;
            }
            let t0 = std::time::Instant::now();
            self.model
                .prepare_pairs(&scratch.selected_edge_indices, &mut scratch.model)?;
            prepare_time += t0.elapsed();
            let t0 = std::time::Instant::now();
            self.model.merge_pairs(
                &scratch.work,
                &scratch.pairs,
                &mut scratch.model,
                &mut scratch.out,
            )?;
            merge_time += t0.elapsed();
            std::mem::swap(&mut scratch.work, &mut scratch.out);
        }

        eprintln!(
            "  pipeline detail: topology={:.3}s precompute={:.3}s score={:.3}s select={:.3}s prepare={:.3}s merge={:.3}s",
            topology_time.as_secs_f64(),
            precompute_time.as_secs_f64(),
            score_time.as_secs_f64(),
            select_time.as_secs_f64(),
            prepare_time.as_secs_f64(),
            merge_time.as_secs_f64(),
        );

        std::mem::swap(output, &mut scratch.work);

        Ok(())
    }
}

fn target_count(n0: usize, ratio: f32) -> usize {
    ((n0 as f32) * ratio).ceil().max(1.0) as usize
}

fn median_opacity(opacities: &[f32], scratch: &mut Vec<f32>) -> f32 {
    if opacities.is_empty() {
        return 0.0;
    }
    scratch.clear();
    scratch.extend_from_slice(opacities);
    let middle = scratch.len() / 2;
    scratch.select_nth_unstable_by(middle, |a, b| a.total_cmp(b));
    if scratch.len() % 2 == 1 {
        scratch[middle]
    } else {
        let lower = scratch[..middle]
            .iter()
            .copied()
            .max_by(f32::total_cmp)
            .unwrap_or(scratch[middle]);
        (lower + scratch[middle]) * 0.5
    }
}

fn prune_by_opacity(splats: &mut GaussianSplat, threshold: f32, scratch: &mut Vec<f32>) {
    let effective = threshold.min(median_opacity(&splats.opacities, scratch));
    let channels = splats.appearance_channels;
    let mut write = 0;
    for read in 0..splats.len() {
        if splats.opacities[read] >= effective {
            if write != read {
                splats
                    .positions
                    .copy_within(read * 3..read * 3 + 3, write * 3);
                splats.scales.copy_within(read * 3..read * 3 + 3, write * 3);
                splats
                    .rotations
                    .copy_within(read * 4..read * 4 + 4, write * 4);
                splats.opacities[write] = splats.opacities[read];
                if channels > 0 {
                    splats.appearance.copy_within(
                        read * channels..read * channels + channels,
                        write * channels,
                    );
                }
            }
            write += 1;
        }
    }
    splats.positions.truncate(write * 3);
    splats.scales.truncate(write * 3);
    splats.rotations.truncate(write * 4);
    splats.opacities.truncate(write);
    splats.appearance.truncate(write * channels);
}

impl Default
    for Simplifier<
        crate::strategies::topology::MortonTopology,
        crate::strategies::ModelAdapter<
            crate::strategies::objective::NanoGsObjective,
            crate::strategies::operator::MpmmOperator,
        >,
        crate::strategies::selector::StableGreedySelector,
    >
{
    fn default() -> Self {
        Self::new(
            crate::strategies::topology::MortonTopology::default(),
            crate::strategies::ModelAdapter::new(
                crate::strategies::objective::NanoGsObjective::default(),
                crate::strategies::operator::MpmmOperator,
            ),
            crate::strategies::selector::StableGreedySelector,
        )
    }
}
