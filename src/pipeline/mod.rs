//! Simplification pipeline.

pub mod scratch;
pub mod simplify;

pub use scratch::{DefaultPipelineScratch, PipelineScratch};
pub use simplify::Simplifier;
