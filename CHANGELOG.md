# Changelog

All notable changes to `littoral` are documented in this file.

## [0.1.0] - 2026-12-19

### Added
- Portable C++20 engine (`src/littoral/_native/`) compiling cleanly under GCC and Clang (`-std=c++20 -O3 -Wall -Wextra -Werror`) with guarded `#ifdef _OPENMP` parallelism (single-threaded build supported on Apple Clang without OpenMP).
- Strictly reverse-complement-invariant open-syncmer sketching (`k = 23, s = 15, t = 4`) with nested dense sampling (`f = 1.0`) for small genomes under 500 kb and AMR CDS genes, and `f = 0.5` for larger genomes.
- Cache-line-blocked host Bloom filter (up to 512 MiB) supporting multi-assembly human references (GRCh38 + T2T-CHM13v2.0) with build-time host-seed masking and empirical per-block FPR measurement.
- 64-shard streaming index builder producing a single 64-byte-aligned `mmap`-able flat radix index with FNV-1a header checksum plus streaming 64-bit full-body checksum and 1:1 reversed-non-complemented decoy syncmers for empirical clinical FDR calibration.
- Collinear open-syncmer chaining with paired-end FR concordance, linear-counting PCR deduplication, Lander-Waterman bin-occupancy uniformity testing, unified chain plus zero-truncated Poisson containment ANI estimation, canonical 95% ANI species boundary with taxonomic ascent and family-level genus-split LCA handling, and monotonic SQUAREM-3 equivalence-class EM.
- Independent AMR CDS profiling with 1:1 reverse-decoy FDR and per-gene coverage estimation.
- Disjoint-slice batched parallelism delivering byte-identical outputs across `--threads 1` and `--threads N`, plus exact byte-identical read-order permutation, mate-swap, and reverse-complement invariance.
- Strict `zlib` `inflate`-based FASTQ/FASTA reader catching truncated/corrupt gzip streams, malformed records, and mismatched mate counts, alongside `lstat` symlink refusal (exit `3`) and atomic temp-file renames.
- Python package API (`littoral.build_index`, `littoral.profile`, `littoral.classify`, `littoral.rescue_unclassified`), CLI (`littoral build`, `littoral profile`, `littoral classify`, `littoral rescue`, `littoral build-native`), and plain executable Python twin reference (`littoral.reference`).
