# Oxide 3.0.0 — Android ARM64 NEON port

## Source

- Engine: Oxide 3.0.0
- Source commit: `aaf0956640db2672b373918b6ff515e91b569872`
- Language: Rust 2021
- Evaluation: embedded Oxide v5 NNUE

## ARM64 implementation

`src/network.rs` now selects its SIMD implementation by architecture:

- x86_64: existing AVX2 and AVX-512/VNNI paths are retained.
- aarch64: new baseline NEON kernels implement accumulator multi-update and
  NNUE output projection.
- Other architectures: portable scalar fallbacks are provided.

The NEON accumulator path uses 16-bit vector add/subtract with wrapping
semantics matching the existing x86 accumulator updates. The output path
clamps activations to `[0, QA]`, performs the same wrapping 16-bit product as
the AVX2 path, widens products to signed 32-bit lanes, and horizontally sums.
No DotProd/SDOT requirement is introduced.

The implementation is shared by Android ARM64 and Apple Silicon because both
compile with Rust's `target_arch = "aarch64"`.

## Android build

- Target: `aarch64-linux-android`
- NDK: r27c (`27.2.12479018`)
- Minimum API: 24
- ISA: ARMv8-A NEON (`+neon`), generic AArch64 CPU target
- Link: PIE, 16 KiB maximum and common page sizes
- Artifact: engine-only `oxide`

## NNUE resource

The supplied source ZIP did not contain `resources/oxide-v5.bin`, despite the
compile-time `include_bytes!` reference in `src/network.rs`. The workflow fetches
the exact v5 network from the immutable upstream v3.0.0 source commit, validates
its expected size of 18,883,648 bytes, and records its SHA-256. It does not use a
replacement network or a dummy network.

## Validation

The source adds scalar-reference equivalence tests for output projection and
wrapping accumulator updates. The workflow runs host tests, host UCI/bench smoke
tests, Android test-harness cross-compilation, the Android release build, ELF
architecture/interpreter/16 KiB segment checks, and NEON disassembly inspection.

A successful GitHub Actions build is still required to confirm the Android
cross-build. Device runtime, NPS, and playing strength must be measured separately.
