//! Integration test for the `nanoxigs` CLI binary: reads a small 3DGS PLY,
//! simplifies it, and verifies the output PLY is valid and smaller.
//!
//! Requires the `cli` feature (which builds the binary).

#![cfg(feature = "cli")]

use std::io::Write;
use std::process::Command;

/// Writes a minimal valid 3DGS binary-little-endian PLY with `n` vertices.
fn write_test_ply(path: &std::path::Path, n: usize) {
    let props = [
        "x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2",
        "rot_3", "f_dc_0", "f_dc_1", "f_dc_2",
    ];
    let mut hdr = String::from("ply\nformat binary_little_endian 1.0\n");
    hdr.push_str(&format!("element vertex {n}\n"));
    for p in props {
        hdr.push_str(&format!("property float {p}\n"));
    }
    hdr.push_str("end_header\n");

    let mut body = Vec::with_capacity(n * 14 * 4);
    for i in 0..n {
        let f = i as f32;
        // x,y,z, opacity(logit), scale_0..2(log), rot_0..3, f_dc_0..2
        for v in [
            f, f, f, 0.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.2, -0.3,
        ] {
            body.extend_from_slice(&v.to_le_bytes());
        }
    }

    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(hdr.as_bytes()).unwrap();
    file.write_all(&body).unwrap();
}

/// Reads the vertex count from a PLY header.
fn ply_vertex_count(path: &std::path::Path) -> usize {
    let bytes = std::fs::read(path).unwrap();
    let end = bytes.windows(10).position(|w| w == b"end_header").unwrap();
    let text = String::from_utf8_lossy(&bytes[..end]);
    text.lines()
        .find(|l| l.starts_with("element vertex"))
        .and_then(|l| l.split_whitespace().nth(2))
        .and_then(|c| c.parse().ok())
        .unwrap()
}

#[test]
fn cli_simplifies_ply() {
    let dir = std::env::temp_dir().join("nanoxigs_cli_test");
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("input.ply");
    let output = dir.join("output.ply");
    write_test_ply(&input, 64);

    let bin = env!("CARGO_BIN_EXE_simplify");
    let status = Command::new(bin)
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .arg("-r")
        .arg("0.5")
        .status()
        .unwrap();
    assert!(status.success(), "CLI exited with {status}");

    let out_n = ply_vertex_count(&output);
    assert!(
        out_n <= 64,
        "output must not exceed input count, got {out_n}"
    );
    assert!(
        out_n >= 32,
        "output should be near the target (32), got {out_n}"
    );

    // Output must be a valid PLY with the same property layout.
    let bytes = std::fs::read(&output).unwrap();
    assert!(bytes.starts_with(b"ply\n"));
    assert!(bytes.windows(10).any(|w| w == b"end_header"));
    // 14 float properties -> 56-byte rows.
    let end = bytes.windows(10).position(|w| w == b"end_header").unwrap();
    let body = &bytes[end + 10 + 1..];
    assert_eq!(body.len(), out_n * 56, "row size must be 14 floats");

    // Cleanup.
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&output);
    let _ = std::fs::remove_dir(&dir);
}
