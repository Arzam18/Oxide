# Oxide v5 NNUE network

`src/network.rs` embeds `resources/oxide-v5.bin` at compile time. The binary network
is intentionally not duplicated in this source-only port archive.

The Android GitHub Actions workflow downloads the exact v3.0.0 network file from
this immutable upstream source commit before compiling:

`aaf0956640db2672b373918b6ff515e91b569872`

Pinned download URL:

`https://raw.githubusercontent.com/Miguevrgo/Oxide/aaf0956640db2672b373918b6ff515e91b569872/resources/oxide-v5.bin`

Expected file size: **18,883,648 bytes**. The workflow checks this exact size,
records the SHA-256, and lets Rust's `include_bytes!` enforce the compile-time
network/structure size match.

For a manual build, download the same file to this directory as `oxide-v5.bin`
before running `cargo build --release`.
