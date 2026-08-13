//! Hand-rolled 3DGS PLY reader/writer for the `nanoxigs` CLI.
//!
//! The standard 3DGS `.ply` is a binary-little-endian PLY with one `vertex`
//! element carrying a fixed set of properties (`x y z`, `opacity`,
//! `scale_0..scale_2`, `rot_0..rot_3`) plus optional float appearance fields
//! (e.g. `f_dc_0..f_dc_2`, `f_rest_*`). The attributes are stored raw:
//! scales as `log(linear)`, opacity as `logit(alpha)`, quaternions in
//! `[w, x, y, z]` order (possibly unnormalized).
//!
//! This module converts between that raw storage form and the activated
//! [`nanoxigs::core::GaussianSplat`] used by the library, keeping the library
//! itself I/O-free.
//!
//! Appearance handling matches the reference implementation:
//! - `nx`, `ny`, `nz` (and any other non-float unknown property) are dropped —
//!   they are not appearance features.
//! - All remaining float properties (e.g. `f_dc_*`, `f_rest_*`) become
//!   appearance columns, preserved in file order.
//! - At write time, appearance properties are mapped **by name** back to the
//!   appearance buffer; unrecognized properties are written as zeros.

use std::collections::HashMap;

use nanoxigs::core::GaussianSplat;
use nanoxigs::math::{exp_scale, log_scale, logit, normalize_quat, sigmoid};

/// PLY property metadata (type name, property name) in file order, plus the
/// decoded attribute buffers.
pub(crate) struct PlyData {
    /// `(ply_type, name)` for every vertex property, in file order.
    pub(crate) props: Vec<(String, String)>,
    /// Appearance column names in file order (the float properties that were
    /// collected into `splats.appearance`).
    pub(crate) appearance_names: Vec<String>,
    /// Activated splat set.
    pub(crate) splats: GaussianSplat,
}

/// PLY scalar type byte widths (binary_little_endian).
fn ply_type_size(ty: &str) -> Result<usize, String> {
    match ty {
        "char" | "int8" | "uchar" | "uint8" => Ok(1),
        "short" | "int16" | "ushort" | "uint16" => Ok(2),
        "int" | "int32" | "uint" | "uint32" | "float" | "float32" => Ok(4),
        "double" | "float64" => Ok(8),
        other => Err(format!("unsupported PLY property type `{other}`")),
    }
}

/// True for the PLY scalar types that are stored as floating point.
fn is_float_type(ty: &str) -> bool {
    matches!(ty, "float" | "float32" | "double" | "float64")
}

/// Reads one scalar of the given PLY type from a little-endian byte slice.
fn read_scalar(ty: &str, b: &[u8]) -> f32 {
    match ty {
        "char" | "int8" => b[0] as i8 as f32,
        "uchar" | "uint8" => b[0] as f32,
        "short" | "int16" => i16::from_le_bytes([b[0], b[1]]) as f32,
        "ushort" | "uint16" => u16::from_le_bytes([b[0], b[1]]) as f32,
        "int" | "int32" => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        "uint" | "uint32" => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        "float" | "float32" => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        "double" | "float64" => {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
        }
        _ => 0.0,
    }
}

/// Returns the byte offset just after the `end_header` line.
fn body_start(bytes: &[u8]) -> Result<usize, String> {
    let end = bytes
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or("missing end_header")?;
    let mut p = end + 10;
    if bytes.get(p) == Some(&b'\n') {
        p += 1;
    }
    Ok(p)
}

/// Parsed PLY header.
struct Header {
    /// `(ply_type, name)` for every vertex property, in file order.
    props: Vec<(String, String)>,
    /// Number of vertices.
    count: usize,
    /// Byte size of one vertex row.
    row_size: usize,
}

/// Parses the PLY header.
fn parse_header(bytes: &[u8]) -> Result<Header, String> {
    let end = bytes
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or("missing end_header")?;
    let text = String::from_utf8_lossy(&bytes[..end]);
    let mut props: Vec<(String, String)> = Vec::new();
    let mut vertex_count: Option<usize> = None;
    let mut in_vertex = false;
    let mut seen_format = false;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("format") => seen_format = true,
            Some("element") => {
                in_vertex = parts.next() == Some("vertex");
                if in_vertex {
                    vertex_count = parts.next().and_then(|c| c.parse().ok());
                }
            }
            Some("property") => {
                if parts.clone().next() == Some("list") {
                    return Err("list properties are not supported".to_string());
                }
                let ty = parts.next().ok_or("malformed property")?.to_string();
                let name = parts.next().ok_or("malformed property")?.to_string();
                if in_vertex {
                    props.push((ty, name));
                }
            }
            _ => {}
        }
    }

    if !seen_format {
        return Err("missing format".to_string());
    }
    let count = vertex_count.ok_or("missing vertex element")?;
    let row_size: usize = props
        .iter()
        .map(|(ty, _)| ply_type_size(ty))
        .collect::<Result<Vec<_>, _>>()?
        .iter()
        .sum();
    Ok(Header {
        props,
        count,
        row_size,
    })
}

/// Indexes a property name into the built-in attribute categories.
enum BuiltIn {
    X,
    Y,
    Z,
    Opacity,
    Scale(usize),
    Rot(usize),
    Other,
}

fn built_in(name: &str) -> BuiltIn {
    match name {
        "x" => BuiltIn::X,
        "y" => BuiltIn::Y,
        "z" => BuiltIn::Z,
        "opacity" => BuiltIn::Opacity,
        _ => {
            if let Some(k) = name.strip_prefix("scale_").and_then(|s| s.parse().ok()) {
                return BuiltIn::Scale(k);
            }
            if let Some(k) = name.strip_prefix("rot_").and_then(|s| s.parse().ok()) {
                return BuiltIn::Rot(k);
            }
            BuiltIn::Other
        }
    }
}

/// Reads a binary-little-endian PLY file, activating the attributes.
pub(crate) fn read_ply(path: &str) -> Result<PlyData, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;

    let header = parse_header(&bytes)?;
    let props = header.props;
    let n = header.count;
    let row_size = header.row_size;
    let body_start = body_start(&bytes)?;
    let body = &bytes[body_start..];
    if body.len() < row_size * n {
        return Err("truncated PLY body".to_string());
    }

    // Decode each property column, advancing a per-column byte offset so every
    // property reads from its own slot of each row (NOT the first slot).
    let mut raw: Vec<Vec<f32>> = Vec::with_capacity(props.len());
    let mut col_offset = 0usize;
    for (ty, _) in &props {
        let size = ply_type_size(ty)?;
        let mut col = Vec::with_capacity(n);
        for row in 0..n {
            let start = row * row_size + col_offset;
            col.push(read_scalar(ty, &body[start..start + size]));
        }
        raw.push(col);
        col_offset += size;
    }

    // Assemble activated buffers.
    let mut positions = vec![0.0f32; n * 3];
    let mut scale_log = vec![0.0f32; n * 3];
    let mut rotations = vec![0.0f32; n * 4];
    let mut opacity_logit = vec![0.0f32; n];
    // Appearance columns collected separately so they can be interleaved into
    // row-major layout (row * c + col_idx) expected by write_ply and the lib.
    let mut appearance_cols: Vec<Vec<f32>> = Vec::new();
    let mut appearance_names: Vec<String> = Vec::new();

    for (i, (ty, name)) in props.iter().enumerate() {
        let col = &raw[i];
        match built_in(name) {
            BuiltIn::X => {
                for (r, &v) in col.iter().enumerate() {
                    positions[r * 3] = v;
                }
            }
            BuiltIn::Y => {
                for (r, &v) in col.iter().enumerate() {
                    positions[r * 3 + 1] = v;
                }
            }
            BuiltIn::Z => {
                for (r, &v) in col.iter().enumerate() {
                    positions[r * 3 + 2] = v;
                }
            }
            BuiltIn::Opacity => opacity_logit.copy_from_slice(col),
            BuiltIn::Scale(k) if k < 3 => {
                for (r, &v) in col.iter().enumerate() {
                    scale_log[r * 3 + k] = v;
                }
            }
            BuiltIn::Rot(k) if k < 4 => {
                for (r, &v) in col.iter().enumerate() {
                    rotations[r * 4 + k] = v;
                }
            }
            _ => {
                // Float properties other than the built-ins (and `nx/ny/nz`)
                // become appearance columns. Non-float unknown properties
                // are dropped, matching the reference.
                if is_float_type(ty) && !matches!(name.as_str(), "nx" | "ny" | "nz") {
                    appearance_names.push(name.clone());
                    appearance_cols.push(col.clone());
                }
            }
        }
    }

    let appearance_channels = appearance_cols.len();
    // Interleave column-major reads into row-major: appearance[row * c + col].
    let mut appearance = vec![0.0f32; n * appearance_channels];
    for (c_idx, col) in appearance_cols.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            appearance[r * appearance_channels + c_idx] = v;
        }
    }

    // Activate.
    let scales = scale_log.iter().map(|&s| exp_scale(s)).collect::<Vec<_>>();
    let opacities = opacity_logit
        .iter()
        .map(|&o| sigmoid(o))
        .collect::<Vec<_>>();
    let rotations = rotations
        .chunks_exact(4)
        .flat_map(|q| normalize_quat([q[0], q[1], q[2], q[3]]))
        .collect::<Vec<_>>();

    let splats = GaussianSplat::new(
        positions,
        scales,
        rotations,
        opacities,
        appearance,
        appearance_channels,
    )
    .map_err(|e| e.to_string())?;

    Ok(PlyData {
        props,
        appearance_names,
        splats,
    })
}

/// Writes a simplified [`GaussianSplat`] as binary-little-endian PLY,
/// preserving the original property order and types.
///
/// Appearance properties are mapped back to the appearance buffer **by name**;
/// unrecognized properties (e.g. `nx/ny/nz`) are written as zeros.
pub(crate) fn write_ply(
    path: &str,
    props: &[(String, String)],
    appearance_names: &[String],
    splats: &GaussianSplat,
) -> Result<(), String> {
    let n = splats.len();

    // Deactivate.
    let scale_log = splats
        .scales
        .iter()
        .map(|&s| log_scale(s))
        .collect::<Vec<_>>();
    let opacity_logit = splats
        .opacities
        .iter()
        .map(|&a| logit(a))
        .collect::<Vec<_>>();

    // Map appearance columns by name (as in the reference).
    let app_to_col: HashMap<&str, usize> = appearance_names
        .iter()
        .enumerate()
        .map(|(idx, name)| (name.as_str(), idx))
        .collect();
    let c = splats.appearance_channels;

    // Per-row byte layout for the scalar types.
    let sizes = props
        .iter()
        .map(|(ty, _)| ply_type_size(ty))
        .collect::<Result<Vec<_>, _>>()?;
    let row_size: usize = sizes.iter().sum();

    let mut out = Vec::with_capacity(64 + props.len() * 32 + row_size * n);
    out.extend_from_slice(b"ply\n");
    out.extend_from_slice(b"format binary_little_endian 1.0\n");
    out.extend_from_slice(format!("element vertex {n}\n").as_bytes());
    for (ty, name) in props {
        out.extend_from_slice(format!("property {ty} {name}\n").as_bytes());
    }
    out.extend_from_slice(b"end_header\n");

    for row in 0..n {
        let mut row_bytes = Vec::with_capacity(row_size);
        for ((ty, name), &size) in props.iter().zip(sizes.iter()) {
            let value = match built_in(name) {
                BuiltIn::X => splats.positions[row * 3],
                BuiltIn::Y => splats.positions[row * 3 + 1],
                BuiltIn::Z => splats.positions[row * 3 + 2],
                BuiltIn::Opacity => opacity_logit[row],
                BuiltIn::Scale(k) if k < 3 => scale_log[row * 3 + k],
                BuiltIn::Rot(k) if k < 4 => splats.rotations[row * 4 + k],
                _ => match app_to_col.get(name.as_str()) {
                    // Appearance column (by name), or zero if dropped.
                    Some(&idx) if c > 0 => splats.appearance[row * c + idx],
                    _ => 0.0,
                },
            };
            write_scalar(ty, value, size, &mut row_bytes);
        }
        out.extend_from_slice(&row_bytes);
    }

    std::fs::write(path, out).map_err(|e| e.to_string())
}

/// Serializes one scalar with the given PLY type (little-endian).
fn write_scalar(ty: &str, v: f32, size: usize, out: &mut Vec<u8>) {
    let mut buf = vec![0u8; size];
    match ty {
        "char" | "int8" => buf[0] = v as i8 as u8,
        "uchar" | "uint8" => buf[0] = v as u8,
        "short" | "int16" => buf[..2].copy_from_slice(&(v as i16).to_le_bytes()),
        "ushort" | "uint16" => buf[..2].copy_from_slice(&(v as u16).to_le_bytes()),
        "int" | "int32" => buf[..4].copy_from_slice(&(v as i32).to_le_bytes()),
        "uint" | "uint32" => buf[..4].copy_from_slice(&(v as u32).to_le_bytes()),
        "float" | "float32" => buf[..4].copy_from_slice(&v.to_le_bytes()),
        "double" | "float64" => buf[..8].copy_from_slice(&(v as f64).to_le_bytes()),
        _ => {}
    }
    out.extend_from_slice(&buf);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Writes a binary-little-endian PLY with distinct per-column values:
    /// `value = 0.1 * (row + 1) + 0.01 * col_index`. Every column can be told
    /// apart, so a misaligned read (all columns from the first slot) or a
    /// scrambled appearance mapping is detected exactly.
    fn write_distinct_ply(path: &std::path::Path, n: usize, props: &[(&str, &str)]) {
        let mut hdr = String::from("ply\nformat binary_little_endian 1.0\n");
        hdr.push_str(&format!("element vertex {n}\n"));
        for (ty, name) in props {
            hdr.push_str(&format!("property {ty} {name}\n"));
        }
        hdr.push_str("end_header\n");

        let sizes: Vec<usize> = props
            .iter()
            .map(|(ty, _)| ply_type_size(ty).unwrap())
            .collect();
        let row_size: usize = sizes.iter().sum();
        let mut body = Vec::with_capacity(n * row_size);
        for row in 0..n {
            let mut row_bytes = Vec::with_capacity(row_size);
            for (col, ((ty, _), &size)) in props.iter().zip(sizes.iter()).enumerate() {
                let v = 0.1 * (row as f32 + 1.0) + 0.01 * col as f32;
                // `write_scalar` appends exactly `size` bytes; start empty so
                // the first `size` bytes are the value, not zeros.
                let mut buf = Vec::with_capacity(size);
                write_scalar(ty, v, size, &mut buf);
                row_bytes.extend_from_slice(&buf);
                let _ = col;
            }
            body.extend_from_slice(&row_bytes);
        }

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&body).unwrap();
    }

    /// Reads every column back from a binary PLY, advancing a per-column
    /// offset so each property is read from its own slot.
    fn read_columns(path: &std::path::Path) -> (Vec<String>, Vec<Vec<f32>>) {
        let bytes = std::fs::read(path).unwrap();
        let hdr = parse_header(&bytes).unwrap();
        let body_start = body_start(&bytes).unwrap();
        let body = &bytes[body_start..];
        let mut cols = Vec::new();
        let mut col_offset = 0usize;
        for (ty, _) in &hdr.props {
            let size = ply_type_size(ty).unwrap();
            let mut col = Vec::with_capacity(hdr.count);
            for row in 0..hdr.count {
                let start = row * hdr.row_size + col_offset;
                col.push(read_scalar(ty, &body[start..start + size]));
            }
            cols.push(col);
            col_offset += size;
        }
        (hdr.props.iter().map(|(_, n)| n.clone()).collect(), cols)
    }

    #[test]
    fn round_trip_distinct_columns_exact() {
        // Layout mirrors a real 3DGS file: x y z, normals, SH appearance
        // columns, then opacity/scale/rot. Distinct per-column values catch
        // read misalignment (all columns from slot 0) and appearance
        // scrambling.
        let props: &[(&str, &str)] = &[
            ("float", "x"),
            ("float", "y"),
            ("float", "z"),
            ("float", "nx"),
            ("float", "ny"),
            ("float", "nz"),
            ("float", "f_dc_0"),
            ("float", "f_dc_1"),
            ("float", "f_dc_2"),
            ("float", "f_rest_0"),
            ("float", "f_rest_1"),
            ("float", "opacity"),
            ("float", "scale_0"),
            ("float", "scale_1"),
            ("float", "scale_2"),
            ("float", "rot_0"),
            ("float", "rot_1"),
            ("float", "rot_2"),
            ("float", "rot_3"),
        ];
        let n = 8;
        let dir = std::env::temp_dir().join("reigs_ply_test");
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("distinct.ply");

        write_distinct_ply(&input, n, props);
        let ply = read_ply(input.to_str().unwrap()).unwrap();
        assert_eq!(ply.splats.len(), n);

        // nx/ny/nz must NOT be appearance columns.
        assert_eq!(
            ply.appearance_names,
            vec!["f_dc_0", "f_dc_1", "f_dc_2", "f_rest_0", "f_rest_1"]
        );
        assert_eq!(ply.splats.appearance_channels, 5);

        // Round-trip by writing and re-reading columns.
        let output = dir.join("roundtrip.ply");
        write_ply(
            output.to_str().unwrap(),
            &ply.props,
            &ply.appearance_names,
            &ply.splats,
        )
        .unwrap();
        let (names, cols) = read_columns(&output);
        assert_eq!(names.len(), props.len());

        // Each column must retain its distinct signature: the first row value
        // is determined solely by the column index. Round-tripping identity
        // quats and log scales is exact for f32 (exp/ln round-trip within
        // precision); opacity goes through sigmoid/logit with soft clamping.
        //
        // `nx/ny/nz` are deliberately dropped (written as zeros), matching the
        // reference implementation.
        //
        // `rot_*` columns are NORMALIZED on read (the reader normalizes
        // quaternions), so they do not round-trip to their raw value — instead
        // the round-tripped quaternion is unit-norm. We verify that separately.
        for (i, name) in names.iter().enumerate() {
            let want = if matches!(name.as_str(), "nx" | "ny" | "nz") {
                0.0
            } else if name.starts_with("rot_") {
                continue; // checked below
            } else {
                0.1 + 0.01 * i as f32
            };
            let diff = (cols[i][0] - want).abs();
            assert!(
                diff < 1e-3,
                "column {name} (idx {i}) first value {} != expected {want} (diff {diff})",
                cols[i][0]
            );
        }

        // The round-tripped quaternion (rot_0..rot_3 of row 0) must be unit-norm.
        let rot: Vec<f32> = names
            .iter()
            .enumerate()
            .filter(|(_, n)| n.starts_with("rot_"))
            .map(|(i, _)| cols[i][0])
            .collect();
        assert_eq!(rot.len(), 4);
        let norm = rot.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "round-tripped quaternion must be unit-norm, got {norm}"
        );

        let _ = std::fs::remove_file(&input);
        let _ = std::fs::remove_file(&output);
        let _ = std::fs::remove_dir(&dir);
    }
}
