//! `nanoxigs` — Gaussian-splat simplification CLI.
//!
//! Reads a standard 3DGS `.ply` file, simplifies it with the nanoxigs library,
//! and writes the simplified `.ply` (preserving the original property order and
//! types). The library itself stays I/O-free; this binary is a thin consumer.

mod ply;

use std::path::PathBuf;

use clap::Parser;
use nanoxigs::core::{Error, GaussianSplat, SimplificationConfig};
use nanoxigs::pipeline::{PipelineScratch, Simplifier};
use nanoxigs::strategies::{CandidateTopology, Model, PairSelector};
use nanoxigs::strategies::{
    ModelAdapter, MortonConfig, MortonTopology, MpmmOperator, NanoGsConfig, NanoGsObjective,
    StableGreedySelector,
};

/// Simplifies a 3D Gaussian Splat PLY file.
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Cli {
    /// Input 3DGS `.ply` file.
    input: PathBuf,

    /// Output `.ply` file. Defaults to `<input>_<ratio>.ply`.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Fraction of splats to keep, in (0, 1).
    #[arg(short, long, default_value_t = 0.5)]
    ratio: f32,

    /// Opacity pruning floor (clamped to median opacity).
    /// Raise this to remove more floaters before merging.
    #[arg(long, default_value_t = 0.1)]
    opacity_threshold: f32,

    /// Weight on NanoGS's Monte Carlo mixture-to-Gaussian cost.
    #[arg(long, default_value_t = 1.0)]
    lam_geo: f32,

    /// Weight on the appearance feature distance.
    #[arg(long, default_value_t = 1.0)]
    lam_app: f32,
}

fn simplify_with<T, M, P>(
    splats: &GaussianSplat,
    config: &SimplificationConfig,
    topology: T,
    model: M,
    selector: P,
) -> Result<GaussianSplat, Error>
where
    T: CandidateTopology,
    M: Model,
    P: PairSelector,
    T::Scratch: Default,
    M::Scratch: Default,
    P::Scratch: Default,
{
    let mut scratch = PipelineScratch::<T, M, P>::with_capacity(splats.len());
    let mut output = GaussianSplat::default();
    let mut simplifier = Simplifier::new(topology, model, selector);
    simplifier.simplify(&splats.view(), config, &mut scratch, &mut output)?;
    Ok(output)
}

fn main() {
    let cli = Cli::parse();

    let ply = match ply::read_ply(&cli.input.to_string_lossy()) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: failed to read `{}`: {e}", cli.input.display());
            std::process::exit(1);
        }
    };

    let config = SimplificationConfig {
        ratio: cli.ratio,
        opacity_threshold: cli.opacity_threshold,
        ..SimplificationConfig::default()
    };

    // Simplify (zero-copy input via the view; scratch/out are reusable).
    // The pipeline validates the configuration and returns an error if invalid.
    let n0 = ply.splats.len();
    let t0 = std::time::Instant::now();
    let result = simplify_with(
        &ply.splats,
        &config,
        MortonTopology::new(MortonConfig::default()),
        ModelAdapter::new(
            NanoGsObjective::new(NanoGsConfig {
                lam_geo: cli.lam_geo,
                lam_app: cli.lam_app,
                ..NanoGsConfig::default()
            }),
            MpmmOperator,
        ),
        StableGreedySelector,
    );
    let out = match result {
        Ok(output) => output,
        Err(e) => {
            eprintln!("error: simplification failed: {e}");
            std::process::exit(1);
        }
    };

    // Write the simplified PLY (preserving the original property layout).
    let out_path = cli
        .output
        .unwrap_or_else(|| default_output(&cli.input, cli.ratio));
    if let Err(e) = ply::write_ply(
        &out_path.to_string_lossy(),
        &ply.props,
        &ply.appearance_names,
        &out,
    ) {
        eprintln!("error: failed to write `{}`: {e}", out_path.display());
        std::process::exit(1);
    }

    eprintln!(
        "simplified {} -> {} splats (ratio {:.2}) in {:.2}s -> {}",
        n0,
        out.len(),
        cli.ratio,
        t0.elapsed().as_secs_f32(),
        out_path.display()
    );
}

/// Default output path: `<stem>_<ratio>.ply` next to the input.
fn default_output(input: &std::path::Path, ratio: f32) -> PathBuf {
    let mut name = input
        .file_stem()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    name.push(format!("_{ratio}"));
    let ext = input.extension().unwrap_or_default();
    if !ext.is_empty() {
        name.push(".");
        name.push(ext);
    }
    let mut out = input.to_path_buf();
    out.set_file_name(name);
    out
}
