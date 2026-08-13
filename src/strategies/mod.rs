//! Pluggable strategy implementations for simplification.

pub mod model;
pub mod objective;
pub mod operator;
pub mod selector;
pub mod topology;

pub use model::{Model, ModelAdapter, ModelScratch};
pub use objective::{MergeObjective, NanoGsConfig, NanoGsObjective};
pub use operator::{MpmmOperator, SplatOperator};
pub use selector::{PairSelector, StableGreedySelector};
pub use topology::{CandidateTopology, MortonConfig, MortonTopology};
