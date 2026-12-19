# Changelog

All notable changes to `littoral` are documented in this file.

## [0.2.0] - 2026-12-19

### Added
- **Competitive EM-winner ANI reassignment and owned sketch masking:** Runs EM before ANI estimation and assigns deferred multi-species (`q_dll <= 4`) OOA, chain, error-rate, and sketch/bin events strictly to the single highest-EM species (deterministic tie-break by smallest `species_taxid`), masking 32-bit sketch suffixes shared with strictly outranking partner species to eliminate recombinant sister-species false positives while keeping minor co-infectors unbiased.
- **One-sided ZIP occupancy GLRT:** Exact intersection-union zero-inflated Poisson GLRT (`min(glrt_spu, glrt_emwin) >= 3.0`) on deduplicated per-bin counts (winsorized at `max(2, 3 * median_nz)` for breadth `< 0.40`), reusing existing `0.40` and `3.0` threshold literals to ascend localized recombinant sister-species tracts to genus rank.
- **Forward-search doubly-truncated Poisson (DTP) containment ANI:** Replaces `3 * median` sketch winsorization with a Fisher-uncertainty-guarded (`Z_99`) forward-search DTP bulk/tail estimator (`1 <= c <= T`), estimating total reachable keys without double-counting the upper tail (`S_hat = n_in * (e^{-lam} + p_in) / p_in + n_hi`) with matching delta-method Fisher variance.
- **Stevens (1939) circular-span occupancy:** Rejects reads confined to a single contiguous localized island strictly narrower than `40%` of accessible bins (applied symmetrically to targets and reverse decoys at `ALPHA_FDR / ns`).
- **Exact concave simplex MLE EM (`em_kkt_gap`):** Jacobi-equilibrated active-set SQP (`mixsqp`) for active support `|S| < 512` (or `|S| == 512` when `na == 512`), monotonic boundary projection of negligible suboptimal coordinates (`theta_a <= 1e-12` and `g_a < 1.0`, `df >= 0.0`) when `na > 512`, and backtracking SQUAREM-3 with Frank-Wolfe revival when `|S| >= 512` remains. Converges with certified KKT gap `< 1e-8` across all 56 benchmarked runs (including degenerate 16S amplicons and the 1,005-genome Zymo mock) and fixes a v0.1.0 SQUAREM-3 face-clamping issue on `strain_50_50`.
- **1.8x–3.2x profiling speedup (with +13%–21% peak RSS on 305-genome mocks):** Optional SIMD `zlib-ng` auto-probe (with seamless `-lz` fallback), 256 KiB `StrictGzWriter` with `fsync`, 1 MiB / 2 MiB reader buffers, double-buffered background `std::thread` reader (`--threads >= 2`), branchless 9-register open-syncmer extractor, 16-fragment tiled software-prefetched Bloom and 4-stage radix gather, lazy OOA evaluation, worker-side sketch lookup, and bounded thread-local EC accumulation — strictly byte-identical across threads, compilers, and `zlib`/`zlib-ng`. Peak RSS increases by roughly 13%–21% on 305-genome runs (+9% on 1,005-genome Zymo) due to double-buffered 16k read batches, thread-local EC maps, and deferred multi-species event buffers.
- **Explicit Linux PIE (`-fPIE -pie`):** Emits `ET_DYN` position-independent executables explicitly on Linux in both `_backend.py` and `CMakeLists.txt`, verified by `tests/test_littoral_contract.py` (18 tests).
- **Constant-cliff audit (`C3_CONSTANT_AUDIT.md`):** Full numeric-literal census and `0.5x / 2x` perturbation classification across `src/`.

### Changed
- Index format remains `FORMAT_VERSION = 2` (byte-identical to v0.1.0).
- `METHOD.md`, `CLAIM.md`, `README.md`, `benchmarks/numbers.json`, and both master benchmark plates refreshed with v0.1.0-vs-v0.2.0 results plus six additional public wet-lab datasets (reclassified `SRR8029984` to full-length ONT 16S amplicon control after verifying 95.7% rRNA-bin stacking).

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
