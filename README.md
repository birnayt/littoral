# LITTORAL

**Low-RAM, zero-tuning clinical metagenomics profiler, pathogen detector, strain resolver, and AMR profiler.**

LITTORAL profiles short paired-end, single-end, PacBio HiFi, and Oxford Nanopore reads through one unified C++20/Python core. It pairs 64-shard streaming open-syncmer indexing and built-in human host depletion with collinear chaining, competitive EM-winner reassignment, 1:1 reverse-decoy FDR, and dual ANI estimation.

## Highlights

- **Zero tuning knobs:** Only I/O paths, thread count, and optional output flags are exposed; unknown threshold flags exit with code 2.
- **Low RAM, fast builds:** Builds a 1,005-genome index with GRCh38, T2T-CHM13v2.0, 1:1 decoys, and 9,866 AMR genes in 409.1 s and 1,898.5 MB peak RAM (5.0x faster, 6.2x less RAM than Kraken2).
- **1.8x–3.2x faster queries in v0.2.0:** Profiles 47.8M Zymo D6310 pairs in 34.5 s (faster than Sylph's 40.6 s with host depletion included), trading +13%–21% peak RSS on 305-genome mocks for async batching and deferred buffers.
- **Sister-species specificity:** Competitive EM-winner reassignment, owned sketch masking, and a ZIP occupancy GLRT remove recombinant sister calls (reusing existing 0.40 and 3.0 constants), lifting ATCC MSA-1003 to 20/3/0 (F1 0.930) and D6310 to 7/0/3 (F1 0.824).
- **Tail-safe containment and spatial span:** Forward-search DTP containment avoids upper-tail double-counting and raises ATCC *S. cerevisiae* ANI from 0.933 to 0.965; Stevens circular-span occupancy rejects tight localized HGT islands.
- **Certified EM convergence:** Active-set SQP with monotonic boundary projection and backtracking SQUAREM-3 converges across 56/56 benchmarked runs (max KKT gap 9.17e-09, including 18-iteration convergence on 16S amplicons).
- **Strict determinism:** Byte-identical TSVs across 1, 4, 8, and 16 threads, GCC and Clang, zlib and zlib-ng, paired-end read-order permutations, mate swaps, and single-end reverse complements.
- **Optional novel-virus rescue:** Hands unclassified reads to PARALLAX (`littoral rescue`) for translated protein search, recovering 6,633 of 9,914 reads across 5 held-out viruses with 100% family purity.

![Clinical accuracy, specificity, and held-out validation](figures/fig1_accuracy_and_calibration.png)

## Installation

Requires Python 3.10 or later, a C++20 compiler (GCC 10+ or Clang 12+), and zlib (zlib-ng is auto-detected for SIMD gzip decompression with automatic zlib fallback). Zero third-party Python runtime dependencies are required.

```bash
pip install littoral
```

For optional translated novel-virus rescue via PARALLAX:

```bash
pip install "littoral[rescue]"
```

Linux builds pass explicit `-fPIE -pie` for position-independent executables (`ET_DYN`). Every OpenMP directive is guarded with `#ifdef _OPENMP` for single-threaded Apple Clang compilation on macOS.

## Quick Start

```bash
# Build a compact index with human host depletion and AMR genes
littoral build \
  --manifest genomes.tsv \
  --taxonomy taxonomy.tsv \
  --host GRCh38.fa.gz,chm13v2.0.fa.gz \
  --amr AMR_CDS.fa \
  --out clinical.lit \
  --threads 16

# Profile paired-end reads (use --r1 only for SE, HiFi, or ONT)
littoral profile \
  --index clinical.lit \
  --r1 sample_R1.fastq.gz \
  --r2 sample_R2.fastq.gz \
  --out-dir results/ \
  --emit-unclassified \
  --threads 16
```

Each run writes `species.tsv`, `strains.tsv`, `taxonomy.tsv`, `amr.tsv`, and `summary.json` atomically. All output files refuse to follow symlinks (exit code 3), and corrupt indexes or truncated gzip streams exit with code 2.

```python
import littoral

summary = littoral.profile(
    index="clinical.lit",
    r1="sample_R1.fastq.gz",
    r2="sample_R2.fastq.gz",
    out_dir="results/",
    threads=16,
)
print(summary["n_called_species"], summary["em_kkt_gap"])
```

## Method Overview

1. **Nested open syncmers:** Canonical, strictly RC-invariant open syncmers (k = 23, s = 15, t = 4, w = 9) extracted by a branchless 9-register shift register at rate 1/9 for genomes under 500 kb and AMR genes, and 1/18 for larger genomes.
2. **Host masking and 1:1 decoys:** A cache-line-blocked host Bloom filter (up to 512 MiB) masks host syncmers at build time. Every target contig and AMR gene emits reversed-non-complemented decoy syncmers preserving GC and repeat density.
3. **Collinear chaining and exact EM:** Bounded-bandwidth integer DP chains surviving anchors with paired-end FR concordance, retaining all near-tied hits (within 1.0 nat) beyond 32 candidates. Jacobi-equilibrated active-set SQP solves the concave simplex MLE to certified KKT gap below 1e-8.
4. **Competitive reassignment and dual ANI:** Multi-species groups assign deferred OOA, chain, error, and sketch events to the highest-EM species, masking shared sketch suffixes against outranking partners. Dual ANI takes the tighter marginal 95% bound of out-of-anchor survival and forward-search doubly-truncated Poisson containment.
5. **Occupancy, span, and localization:** Presence requires Lander–Waterman uniformity, Stevens circular-span coverage, Poisson GLRT >= 3.0, and combined BH plus reverse-decoy q <= 0.01. Species rank requires ANI bound >= 0.95 and ZIP occupancy GLRT < 3.0; otherwise clades ascend to genus, family, or order.

See `METHOD.md` for the exact specification, `CLAIM.md` for contracts and non-claims, and `C3_CONSTANT_AUDIT.md` for the full literal census and 0.5x/2x constant-cliff sweep.

## Benchmarks

All CPU runs used 16 uncontended threads on a 32-core x86_64 Linux host (binary SHA-256 `dbc5db929bbdf6be5729ae47076bdcf7d52bd92923495e983f85f04eaa9cf00b`). LITTORAL and Kraken2 indexes include GRCh38 plus T2T-CHM13v2.0 (6.22 Gb); Sylph, Bracken, and Metabuli are microbe-only (no host). Every table value below is generated directly from `benchmarks/numbers.json`.

### Additional Public Wet-Lab Datasets (Added in v0.2.0)

Six public wet-lab datasets were locked read-only prior to v0.2.0 benchmarking. After initial runs on `5f446323`, non-blind fixes were applied (monotonic `na > 512` EM projection, removing an orphan 1-seed veto, and fixing DTP tail double-counting), and all datasets were re-run on `dbc5db92`. They were not tuned on, though they are no longer strictly single-shot blind.

| Dataset (305-genome DB unless noted; 16 CPU threads) | LITTORAL v0.2.0 | LITTORAL v0.1.0 | Sylph 1.1.0 (no host) | Kraken2 c=0.1 (+host) |
|---|---|---|---|---|
| ATCC MSA-1002 even PE (20 sp.) | 19/2/1, F1 0.927 (3.30 s) | 19/2/1, F1 0.927 (6.11 s) | 19/0/1, F1 0.974 (2.20 s) | 20/35/0, F1 0.533 |
| Zymo alt MiSeq PE (10 sp.) | 9/2/1, F1 0.857 (2.29 s) | 9/3/1, F1 0.818 (4.11 s) | 9/0/1, F1 0.947 (1.49 s) | 10/39/0, F1 0.339 |
| Zymo alt MiSeq PE (1,005-genome DB) | 10/2/0, F1 0.909 (2.71 s) | — | — | — |
| HMP Mock B even SE (20 bact.) | 19/4/1, F1 0.884 (5.12 s) | 19/7/1, F1 0.826 (9.14 s) | 18/0/2, F1 0.947 (5.06 s) | 20/142/0, F1 0.220 |
| Zymo ONT 16S amplicon (`SRR8029984`)* | 0 calls (4.54 s) | 0 calls (10.87 s) | 0 calls (1.01 s) | 7 calls (6 true, 1 extra) |
| Gu 2021 ONT body fluid (6 runs) | 4/5 confirmed (80.0%) | 6 calls | 0 calls | 12 calls |
| Miller 2019 CSF v2 (8 runs) | 157/166 confirmed (94.6%) | 185 calls | 28 calls | 765 calls |

- On the three WGS mocks, Sylph achieves higher raw F1 on all three. Every extra v0.2.0 call (8/8) is `minimap2`-confirmed DNA: ATCC-1002 *A. muciniphila* (43, 98.5%) and *C. aerofaciens* (235, 99.8%); Zymo alt phage Henu2 (389, 97.1%) and *P. gingivalis* (18, 96.9%).
- HMP Mock B extra calls (4/4 confirmed): *C. albicans* (19, 98.5%), phage Henu2 (956, 99.7%), *S. maltophilia* (445, 99.4%), and *S. marcescens* (714, 99.5%).
- `*SRR8029984` was initially queued with a 10-species WGS truth (scoring 0/10 for LITTORAL and Sylph, 6/1/4 for Kraken2 c=0.1) and reclassified post-inspection after verifying 95.7% of its 88,820 ONT reads (mean 1,247 bp) stack into 3–18 rRNA bins per species (16S amplicon; whole-genome profilers return 0 calls).
- On Gu et al. 2021 ONT runs (18.5% error, mean 388 bp), confirmation uses `minimap2 -x map-ont` (ID >= 0.70, len >= 80 bp, MAPQ >= 5; LITTORAL calls only). In `SRR12458774`, *K. pneumoniae* (801 est. reads, 333/4,096 bins, 223 `minimap2` reads) was ascended to genus *Klebsiella* by the ZIP GLRT while *K. oxytoca* (181 reads) stayed at species rank.

### Core and Held-Out Mock Benchmarks

Zymo D6310 (`ERR2935805`) and ATCC MSA-1003 (`SRR8359173`) were held blind at the initial v0.1.0 lock and informed subsequent ANI and reassignment revisions. All CPU runs used 16 threads; metrics are TP/extra/missed (theoretical L1).

| Benchmark / Tool | TP/FP/FN | F1 | L1 | RSS (MB) | Wall (s) |
|---|---|---|---|---|---|
| **Zymo D6300 (305 gen., 8.79M PE)** | | | | | |
| LITTORAL v0.2.0 | 9/0/1 | 0.947 | 0.294 | 2300.2 | 11.8 |
| LITTORAL v0.1.0 | 9/0/1 | 0.947 | 0.294 | 1937.2 | 31.1 |
| Sylph 1.1.0 (no host) | 9/0/1 | 0.947 | 0.286 | 203.2 | 8.9 |
| Kraken2 c=0.1 (+host) | 10/47/0 | 0.299 | 0.253 | 6708.2 | 39.5 |
| Kraken2 c=0.1 (>=0.01% filter) | 10/17/0 | 0.541 | 0.252 | 6708.2 | 39.5 |
| Kraken2 default (+host) | 10/146/0 | 0.120 | 0.183 | 6716.4 | 41.4 |
| Bracken 150 (no host) | 10/110/0 | 0.154 | 0.151 | — | — |
| Metabuli (no host) | 10/191/0 | 0.095 | 0.165 | 25952.0 | 101.6 |
| **Zymo D6300 (1,005 gen., +*B. spizizenii*)** | | | | | |
| LITTORAL v0.2.0 | 10/0/0 | 1.000 | 0.127 | 6256.4 | 14.1 |
| **Held-out Zymo D6310 (47.8M PE)** | | | | | |
| LITTORAL v0.2.0 | 7/0/3 | 0.824 | 0.099 | 2363.0 | 34.5 |
| LITTORAL v0.1.0 | 7/1/3 | 0.778 | 0.104 | 1956.8 | 109.4 |
| Sylph 1.1.0 (no host) | 6/0/4 | 0.750 | 0.044 | 430.0 | 40.6 |
| Kraken2 c=0.1 (+host) | 10/68/0 | 0.227 | — | 7549.5 | 140.1 |
| **Held-out ATCC MSA-1003 (5.0M PE)** | | | | | |
| LITTORAL v0.2.0 | 20/3/0 | 0.930 | 0.374 | 2050.8 | 6.9 |
| LITTORAL v0.1.0 | 20/5/0 | 0.889 | 0.374 | 1821.1 | 14.8 |
| Sylph 1.1.0 (no host) | 19/1/1 | 0.950 | 0.404 | 114.1 | 5.5 |
| Kraken2 c=0.1 (+host) | 20/68/0 | 0.370 | — | 6719.6 | 18.4 |

- On Zymo D6300 (305 genomes), LITTORAL calls 10/10 true genera (plus 1 ascended *Shigella* genus at 0.44%) and 9/9 exact families; *B. spizizenii* ascends to *Bacillus* and is recovered at species rank (10/0/0, oracle L1 0.062) on the 1,005-genome panel.
- On ATCC MSA-1003, all 3 extra calls are `minimap2`-confirmed contaminants (*S. cerevisiae*, 5,309 reads, ANI 0.965; *L. argentoratensis*, 164; HHV-3, 49), leaving 0 algorithmic false positives (down from 2 in v0.1.0). Peak RSS is 5–18x microbe-only Sylph, and +13%–21% vs v0.1.0 (+9% on 1,005-genome Zymo).

### Ultra-Low-Abundance Clinical Spike-In Ladder (1M HG002 Pairs)

Equal pairs of real *S. pneumoniae*, *N. meningitidis*, and HSV-1 spiked into 1M real HG002 human pairs (16 CPU threads). Shown as TP / FP and wall time (s).

| Pairs / pathogen | LITTORAL v0.2.0 (s) | Sylph (no host) | Kraken2 c=0.1 | Kraken2 c=0.1 (>=10 reads) |
|---|---|---|---|---|
| 10 (0.001%) | 3 / 0 (1.66) | 0 / 0 (1.16) | 3 / 0 (6.91) | 2 / 0 |
| 25 (0.0025%) | 3 / 0 (1.64) | 0 / 0 (1.17) | 3 / 1 (6.76) | 3 / 0 |
| 100 (0.01%) | 3 / 0 (1.62) | 1 / 0 (1.19) | 3 / 2 (6.79) | 3 / 0 |
| 1000 (0.1%) | 3 / 0 (1.68) | 3 / 0 (1.25) | 3 / 5 (6.67) | 3 / 2 |

LITTORAL v0.2.0 uses 1,391–1,690 MB RSS across all four levels (versus ~6.6 GB for Kraken2).

### Null Controls, Novel Relatives, Strains, Long Reads, and AMR

- **Host and adversarial nulls:** 0 algorithmic false positives across all 9 controls (HG002 ILMN 2.96 s, 99.995% depleted; HiFi 2.43 s, 100.0%; ONT 4.51 s, 94.3%; HG008 0.98 s, 96.5%, 1 confirmed *C. acnes*; random 50k; 10 kb island; ILMN/ONT 16S; 5 novel viruses).
- **Full-depth absent relatives:** *S. enterica* on the *Salmonella*-free DB yields 0 species calls (calling *Enterobacteriaceae*). *L. innocua* (`ERR10660307`) yields 0 *Listeria* species calls (calling genus *Listeria*, *Streptococcaceae* family, and 1 confirmed SARS-CoV-2 carryover).
- **Subsampled depth ladders (30–100k pairs, 37 runs each):** *E. coli* K-12 is called 37/37. Excluding the verified SARS-CoV-2 carryover, *Salmonella* triggers 4/37 and *L. innocua* drops from 26/37 to 17/37 (0/17 at 3,000+ pairs; unfiltered *L. innocua* incl. carryover is 35/37).
- **Held-out clinical CSF v1 (8 DNA runs):** 148/152 calls (97.4%) are `minimap2`-confirmed (>=3 reads), versus 162/165 in v0.1.0 (98.2%), 22 in Sylph, and 771 in Kraken2 c=0.1.
- **Two-strain *E. coli* (K-12 vs O157:H7):** Base-fraction L1 is 0.000, 0.060, 0.080, 0.045, and 0.000 across 100:0 to 0:100 (0 extra *E. coli* strains; 0.01%–0.02% non-*E. coli* trace reads). Sylph collapses K-12 to 0.0 on all three mixtures.
- **Long-read metagenomes and AMR:** HiFi mock is 2/0/0 (L1 0.019 in 3.00 s vs Sylph 0.002); ONT mock is 5/2/0 (L1 0.055 in 6.07 s vs Sylph 0.400; 2 confirmed bleed). `SRR12707110` yields 58 AMR loci incl. *bla*KPC-3 in 2.60 s (KMA 52 in 5.07 s).
- **Optional PARALLAX 0.7.1 rescue (1x NVIDIA H100 GPU):** Rescues 6,633 of 9,914 unclassified reads across 5 held-out viruses in 145.2 s with 100% family purity (0 hits on 2,000 random reads).

![Systems scaling, speedup, and ecosystem benchmarks](figures/fig2_systems_scaling_and_ecosystem.png)

### Reference Build Scaling (16 CPU Threads)

| Reference (+GRCh38 + CHM13v2.0 = 6.22 Gb) | Wall (s) | Peak RSS (MB) | Index (MB) |
|---|---|---|---|
| LITTORAL v0.2.0 — 30 gen. + AMR | 122.7 | 1042.8 | 716.4 |
| LITTORAL v0.2.0 — 305 gen. + AMR | 199.3 | 1843.1 | 1694.5 |
| LITTORAL v0.2.0 — 1,005 gen. + AMR (9.87 Gb) | 409.1 | 1898.5 | 5455.1 |
| Kraken2 — 305 gen. (+host) | 1121.1 | 7353.5 | 6128.3 |
| Kraken2 — 1,005 gen. (+host) | 2029.6 | 11842.8 | 11032.9 |
| Sylph — 1,005 gen. (no host) | 2.1 | 565.3 | 142.0 |
| Metabuli — 305 gen. (no host) | 106.6 | 68096.9 | 4113.9 |

Index files (`FORMAT_VERSION = 2`) are byte-identical to v0.1.0; head-to-head on the same host session, v0.2.0 builds the 30-genome reference in 122.7 s versus 144.4 s for v0.1.0. On the 1,005-genome index, LITTORAL profiles a 25-pair clinical spike in 1.56 s and 3,399.8 MB RSS (3/3 TP, 0 FP) versus Kraken2 c=0.1 at 7.58 s and 11,269.4 MB RSS (5 non-host species).

## Limitations

- **Zero tuning knobs, not zero constants:** Fixed compile-time constants remain and are audited in `METHOD.md` and `C3_CONSTANT_AUDIT.md` (the ZIP GLRT and circular-span gates reuse existing 0.40, 3.0, and 0.01 constants; `MIN_LOG10_BF = 3.0` is non-monotone because it gates both presence and ZIP ascent).
- **Low-depth absent relatives:** On disjoint depth ladders (30–100k pairs, excluding verified SARS-CoV-2 carryover), absent *Salmonella* triggers 4/37 runs and absent *L. innocua* triggers 17/37 (0/17 at 3,000+ pairs; unfiltered *L. innocua* is 35/37).
- **Partial genomes and localized hotspots:** Organisms whose observed-to-expected breadth ratio falls below 0.40 fail occupancy and are reported at no rank; those passing occupancy with raw breadth under 0.40 and ZIP GLRT >= 3.0 ascend to genus rank (including *K. pneumoniae* in `SRR12458774`). Severe scattered hotspots can demote a 100%-identical organism to genus at low depth.
- **Cross-species collapse and strain scope:** When >512 total postings share a key across the index, postings collapse to one representative per species; species with >=1% of expected single-genome keys collapsed report `best_strain_id = unresolved`.
- **Memory and saturation:** `unique_reads` saturates near 786,000 fragments per genome. Exact sketch-event deduplication uses 8 bytes per unique event (amortized doubling from 16M; <10 MB on short-read mocks, ~1.1 GB RSS at 2,000x long-read depth across 12 genomes). Query RSS is +13%–21% vs v0.1.0.
- **Marginal bounds, `q_value`, and scope:** Dual ANI is the minimum of two marginal 95% bounds. Reverse-decoy q-values are not real-world FDRs (4/152 unconfirmed in CSF v1, 9/166 in CSF v2). Raw host depletion on ~12%-error ONT reads is 94.3% (0 host reads assigned to microbes). LITTORAL does not perform MAG binning.

## License

Apache-2.0. See `LICENSE` and `CITATION.cff`.
