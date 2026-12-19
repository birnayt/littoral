# LITTORAL

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-teal.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v0.1.0-0f766e.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](pyproject.toml)

**LITTORAL** is a zero-tuning-knob clinical metagenomics profiler, pathogen detector, strain resolver, and antimicrobial resistance (AMR) profiler written in portable C++20 with a dependency-free Python CLI and API.

One unified algorithm runs on paired-end Illumina, single-end Illumina, PacBio HiFi, and Oxford Nanopore reads without mode switches, threshold flags, or separate abundance-reestimation passes.

<p align="center">
  <img src="figures/fig1_accuracy_and_calibration.png" alt="LITTORAL accuracy, null calibration, ultra-low spike-in sensitivity, strain deconvolution, and held-out benchmarks" width="100%">
</p>

## Why LITTORAL

- **Multi-assembly host depletion:** Masks host seeds out of microbial and AMR references during indexing via a cache-line-blocked Bloom filter (GRCh38 plus T2T-CHM13v2.0 in up to 512 MiB).
- **Zero-tuning false-positive control:** Combines collinear open-syncmer chaining, paired-end FR concordance, PCR deduplication, Lander-Waterman bin uniformity, and 1:1 reverse-decoy FDR.
- **Ultra-low-abundance sensitivity:** Nested fractional sketching preserves full syncmer density on small viral genomes (< 500 kb) and AMR genes, recovering 3/3 spiked pathogens down to 10 pairs in 1,000,000 human pairs (0.001%).
- **Dual ANI and rank ascent:** Combines Strong-Markov out-of-anchor syncmer survival (Cochran sandwich variance) with whole-genome 16-block genomic jackknife containment ANI (no regime-switch gate).
- **Low build memory and fast queries:** A 64-shard streaming builder indexes 1,005 RefSeq genomes plus GRCh38, T2T-CHM13v2.0, 1:1 decoys, and 9,866 AMR CDS records in 182.1 s and 1,898.0 MB peak RAM (16 CPU threads).
- **Composable ecosystem:** Streams unclassified non-host reads to `unclassified.fastq.gz` for optional translated novel-virus rescue via PARALLAX (`littoral rescue`) or downstream assembly.
- **Deterministic and portable:** Produces byte-identical TSV outputs and binary indices across thread counts, read permutations, mate swaps, reverse complements, GCC with OpenMP, and Clang without OpenMP.

## Quickstart

```bash
pip install littoral
littoral build-native
littoral --version
```

Build an index from a genome manifest (`genomes.tsv`), taxonomy table (`taxonomy.tsv`), optional host FASTAs, and optional NCBI AMRFinderPlus `AMR_CDS.fa`:

```bash
littoral build \
  --manifest genomes.tsv \
  --taxonomy taxonomy.tsv \
  --host GRCh38.primary_assembly.genome.fa.gz,chm13v2.0.fa.gz \
  --amr AMR_CDS.fa \
  --out clinical.lit \
  --threads 16
```

Profile paired-end, single-end, HiFi, or ONT reads with zero accuracy flags:

```bash
littoral profile \
  --index clinical.lit \
  --r1 sample_R1.fastq.gz \
  --r2 sample_R2.fastq.gz \
  --out-dir results/ \
  --threads 16 \
  --emit-unclassified
```

Optionally hand unclassified reads to PARALLAX for translated novel-pathogen rescue:

```bash
littoral rescue \
  --unclassified results/unclassified.fastq.gz \
  --db viral_orfs.pxdb \
  --out results/novel_hits.tsv
```

Python API:

```python
import littoral

littoral.build_index(
    manifest="genomes.tsv",
    taxonomy="taxonomy.tsv",
    out="clinical.lit",
    host=["GRCh38.primary_assembly.genome.fa.gz", "chm13v2.0.fa.gz"],
    amr="AMR_CDS.fa",
    threads=16,
)
summary = littoral.profile(
    index="clinical.lit",
    r1="sample_R1.fastq.gz",
    r2="sample_R2.fastq.gz",
    out_dir="results",
    threads=16,
    emit_unclassified=True,
)
print(summary["n_called_species"], summary["n_called_amr"], summary["em_converged"])
```

## How It Works

Full equations and every compile-time constant are mapped one-to-one with `src/littoral/_native/` in [METHOD.md](METHOD.md). Safety contracts, trusted base, and non-claims live in [CLAIM.md](CLAIM.md).

1. **Open-syncmer sketching:** Extracts strictly reverse-complement-invariant open syncmers (k = 23, s = 15, t = 4; density 1/9), keeping all syncmers on small genomes (< 500 kb) and AMR CDS and half on larger genomes (1/18).
2. **Host masking and 1:1 decoys:** Drops syncmers hitting the host Bloom filter at build time and indexes reversed-without-complement decoy syncmers (preserving GC and repeat structure without homology).
3. **Collinear chaining:** Runs bounded-bandwidth integer DP over 64-bit packed postings, pairs inward-facing mates (insert -50 to 2,500 bp), and retains all near-tied candidates so large strain panels preserve species detection.
4. **EM and presence testing:** Solves abundances on sorted equivalence classes via monotonic SQUAREM-3 EM, checks Lander-Waterman bin occupancy, and combines BH-FDR with monotone reverse-decoy FDR (q <= 0.01, Poisson GLRT >= 3.0).
5. **Dual ANI and ascent:** Takes the minimum of two marginal 95% one-sided upper bounds: Strong-Markov out-of-anchor disjoint syncmer survival (exact integer sums, Cochran sandwich variance) and 16-block jackknife ZTP containment (exact deduplicated sketch hits).

<p align="center">
  <img src="figures/fig2_systems_scaling_and_ecosystem.png" alt="LITTORAL systems scaling, build and query memory, long-read accuracy, and PARALLAX novel-virus rescue" width="100%">
</p>

## Benchmarks

All numbers below come programmatically from [benchmarks/numbers.json](benchmarks/numbers.json). Every tool ran on matched NCBI RefSeq microbial genomes using 16 uncontended CPU threads on a 32-core x86_64 Linux host.

LITTORAL and Kraken2 also indexed GRCh38 plus T2T-CHM13v2.0 (6.22 Gb); Sylph, Bracken, and Metabuli ran on the microbial genomes alone (marked "no host"). A GPU is used only for optional PARALLAX translated rescue.

### Mock Communities (16 CPU threads)

ZymoBIOMICS D6300 (ERR2984773, 8.79M pairs) was evaluated on both the 305-genome panel (plus host and AMR) and the 1,005-genome panel. ZymoBIOMICS D6310 Log (ERR2935805, 47.8M pairs) and ATCC MSA-1003 (SRR8359173, 5.0M pairs) were held blind at the initial model lock; the ANI estimator was later revised after audit findings on those mocks and synthetic controls.

| Dataset | Tool | Hardware | TP | FP | FN | Species F1 | L1 (seq) | Peak RSS (MB) | Wall (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Zymo D6300 (305 genomes) | **LITTORAL 0.1.0** | 16 CPU threads | 9 | 0 | 1 | 0.947 | 0.294 | 1937.2 | 31.1 |
| Zymo D6300 (305 genomes) | Sylph 1.1.0 (no host) | 16 CPU threads | 9 | 0 | 1 | 0.947 | 0.286 | 203.2 | 8.9 |
| Zymo D6300 (305 genomes) | Kraken2 2.17.2 (c=0.1, +host) | 16 CPU threads | 10 | 47 | 0 | 0.299 | 0.253 | 6708.2 | 39.5 |
| Zymo D6300 (305 genomes) | Kraken2 2.17.2 (c=0.1, >=0.01%) | 16 CPU threads | 10 | 17 | 0 | 0.541 | 0.252 | 6708.2 | 39.5 |
| Zymo D6300 (305 genomes) | Kraken2 2.17.2 (default, +host) | 16 CPU threads | 10 | 146 | 0 | 0.120 | 0.183 | 6716.4 | 41.4 |
| Zymo D6300 (305 genomes) | Kraken2 2.17.2 (def., >=0.01%) | 16 CPU threads | 10 | 22 | 0 | 0.476 | 0.182 | 6716.4 | 41.4 |
| Zymo D6300 (305 genomes) | Bracken 3.1 (150-mer, no host) | 16 CPU threads | 10 | 110 | 0 | 0.154 | 0.151 | — | — |
| Zymo D6300 (305 genomes) | Metabuli 1.2.0 (no host) | 16 CPU threads | 10 | 191 | 0 | 0.095 | 0.165 | 25952.0 | 101.6 |
| Zymo D6300 (1,005 genomes) | **LITTORAL 0.1.0** | 16 CPU threads | 10 | 0 | 0 | 1.000 | 0.127 | 5722.4 | 39.5 |
| Held-out: Zymo D6310 Log | **LITTORAL 0.1.0** | 16 CPU threads | 7 | 1 | 3 | 0.778 | 0.104 | 1956.8 | 109.4 |
| Held-out: Zymo D6310 Log | Sylph 1.1.0 (no host) | 16 CPU threads | 6 | 0 | 4 | 0.750 | 0.044 | 430.0 | 40.6 |
| Held-out: Zymo D6310 Log | Kraken2 2.17.2 (c=0.1, +host) | 16 CPU threads | 10 | 68 | 0 | 0.227 | 0.094 | 7549.5 | 140.1 |
| Held-out: Zymo D6310 Log | Kraken2 2.17.2 (default, +host) | 16 CPU threads | 10 | 166 | 0 | 0.108 | 0.089 | 7412.3 | 140.9 |
| Held-out: ATCC MSA-1003 | **LITTORAL 0.1.0** | 16 CPU threads | 20 | 5 | 0 | 0.889 | 0.374 | 1821.1 | 14.8 |
| Held-out: ATCC MSA-1003 | Sylph 1.1.0 (no host) | 16 CPU threads | 19 | 1 | 1 | 0.950 | 0.404 | 114.1 | 5.5 |
| Held-out: ATCC MSA-1003 | Kraken2 2.17.2 (c=0.1, +host) | 16 CPU threads | 20 | 68 | 0 | 0.370 | 0.303 | 6719.6 | 18.4 |
| Held-out: ATCC MSA-1003 | Kraken2 2.17.2 (default, +host) | 16 CPU threads | 20 | 132 | 0 | 0.233 | 0.319 | 6694.9 | 19.0 |

On the 305-genome panel, Zymo's *Bacillus* strain is reclassified *Bacillus spizizenii* (~93.4% ANI to *B. subtilis* str. 168), so both LITTORAL and Sylph exclude it at 95% ANI. LITTORAL calls all 10/10 exact genera and 9/9 exact families (0 FP/FN).

On the 1,005-genome panel, *B. spizizenii* TU-B-10 (taxid 96241) is included, and LITTORAL achieves 10/10 TP, 0 FP, F1 = 1.000, and L1 = 0.062 against the minimap2 alignment oracle (0.127 theoretical).

On Zymo D6310 Log (89.1% to 0.000089%), LITTORAL calls 7/10 species with 1 FP (*Pseudomonas paraeruginosa*, F1 = 0.778) and 8/10 true genera (0 FP), detecting *Cryptococcus neoformans* at 0.00089% (1 in 112,000), which Sylph misses.

On ATCC MSA-1003 (18% to 0.02%), LITTORAL recovers all 20/20 true species (Sylph misses *Schaalia odontolytica* at 0.02%) with 5 extra calls (F1 = 0.889, L1 = 0.374): three confirmed trace contaminants (*S. cerevisiae* 4,978 reads, VZV 46 reads, *L. argentoratensis* 51 reads) and two sister species (*N. gonorrhoeae*, *A. calcoaceticus*).

### Ultra-Low-Abundance Clinical Spike-In Ladder (1M Human Pairs, 16 CPU threads)

Confirmed real read pairs from *S. pneumoniae* (DRR098628), *N. meningitidis* (DRR278079), and HSV-1 (SRR9594004) were spiked into 1,000,000 real HG002 Illumina paired-end host pairs (3 true pathogens per level).

| Spike / pathogen | Share | LITTORAL TP/FP | LITTORAL Wall (s) | Sylph TP/FP | Kraken2 (c=0.1) TP/FP | Kraken2 (c=0.1, >=10 reads) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 pairs | 0.0010% | **3 / 0** | 2.50 | 0 / 0 | 3 / 0 | 2 / 0 |
| 25 pairs | 0.0025% | **3 / 0** | 2.45 | 0 / 0 | 3 / 1 | 3 / 0 |
| 100 pairs | 0.0100% | **3 / 0** | 2.43 | 1 / 0 | 3 / 2 | 3 / 0 |
| 1,000 pairs | 0.1000% | **3 / 0** | 2.55 | 3 / 0 | 3 / 5 | 3 / 2 |

Kraken2 wall times on these 1M-pair spike-ins are 6.67–6.91 s at 6,551–6,610 MB RSS (LITTORAL: 2.43–2.55 s at 1,354–1,654 MB RSS; Sylph: 1.16–1.25 s at 84 MB RSS).

### Null Controls, Amplicon Traps, and Leave-Species-Out Relatives (305 genomes)

| Control / Trap | LITTORAL | Kraken2 (default) | Kraken2 (c=0.1) | Sylph | Metabuli |
|---|---:|---:|---:|---:|---:|
| HG002 Illumina PE (2.1M pairs) | **0** | 0 | 0 | 0 | — |
| HG002 PacBio HiFi (31k reads) | **0** | 0 | 0 | 0 | — |
| HG002 ONT (25.5k reads) | **0** | 1 | 0 | 0 | — |
| HG008 WGS 2x50 (1.4M pairs)* | **1*** | 13 | 9 | 0 | — |
| Random + dinuc + low-complex (50k) | **0** | 0 | 0 | 0 | 16 |
| Single 10 kb island trap (10k) | **0** | 2 | 2 | 0 | 3 |
| Real 16S V3-V4 amplicon (SRR23926897) | **0** | 140 | 58 | 0 | 140 |
| Real 16S V1-V9 amplicon ONT (SRR23926888) | **0** | 108 | 11 | 0 | 95 |
| Leave-species-out *Salmonella* (SRR11294376) | **0**† | 118 | 14 | 0 | — |
| Leave-species-out *L. innocua* (ERR10660307) | **0** *Listeria*‡ | 93 | 38 | 1‡ | 111 |
| 5 held-out novel viruses (10k reads) | **0** | 2 | 1 | 0 | 11 |

*HG008 WGS (`SRR30713460`) contains real trace *Cutibacterium acnes* DNA (9 reads across 5 ten-kb bins confirmed by minimap2). †Ascended to *Enterobacteriaceae* (0 species, 0 genera). ‡`ERR10660307` contains 1,469 verified SARS-CoV-2 carryover reads (called by LITTORAL and Sylph); *L. innocua* ascended to *Listeria* (plus a *Streptococcaceae* family call).

Across disjoint subsampled depth ladders (30 to 100,000 pairs; `benchmarks/numbers.json`), confirmed *E. coli* K-12 is called in 37/37 runs. Counting any wrong species call, *Salmonella* triggers 4/37 runs (0/12 from 10,000+ pairs), and *L. innocua* triggers 26/37 runs (5/5 at 30–3,000 pairs, including *L. monocytogenes* [0/5 by 3,000] and *S. agalactiae*, 1/5 at 10,000, 0/7 from 30,000+).

### Strain Resolution, Long Reads, AMR, and Held-Out Clinical CSF

- **Real *E. coli* strains (K-12 SRR20677273 vs O157:H7 DRR171230):** Across 100:0, 95:5, 90:10, 50:50, and 0:100 pair mixes, base-fraction L1 is 0.000, 0.060, 0.080, 0.045, and 0.0004 (pair-count L1: 0.000, 0.039, 0.098, 0.309, 0.0004; 0 extra *E. coli* strains; 0.01%–0.02% trace non-*E. coli* species on three mixes). Sylph collapses K-12 to 0.0 on all three mixtures.
- **PacBio HiFi metagenome (2 microbes + 15k host, 16 CPU threads):** LITTORAL reaches F1 = 1.000, L1 = 0.019 in 4.26 s (Sylph F1 = 1.000, L1 = 0.002; Kraken2 c=0.1 F1 = 0.364, L1 = 0.387).
- **ONT metagenome (5 microbes + 15k host, 16 CPU threads):** LITTORAL recovers 5/5 with L1 = 0.055 in 8.32 s (Sylph 0.400, Metabuli 0.413, Kraken2 c=0.1 0.562), plus 2 real barcode-bleed calls (*E. faecium*, *A. baumannii*; confirmed up to 31.0 kb, MAPQ >= 60).
- **Host depletion:** Removes 99.995% of HG002 Illumina PE (5.10 s), 100.000% of HG002 HiFi (3.46 s), 94.341% of HG002 ONT (5.65 s, ~12% error), and 96.518% of HG008 2x50 WGS (1.53 s), with 0 AMR false positives on all four.
- **AMR profiling (`SRR12707110`, 16 CPU threads):** Calls only *K. pneumoniae* (taxid 573) and 59 AMR/stress/virulence loci including *bla*KPC-3 in 3.83 s (standalone KMA: 52 hits in 5.07 s).
- **Miller et al. 2019 CSF cohort (PRJNA516289, 8 DNA runs):** LITTORAL makes 165 total calls (4–37 per sample), with 162/165 (98.2%) confirmed by minimap2 (>= 3 reads, MAPQ >= 10, >= 90% identity), versus 1,056 for Kraken2 default, 771 for Kraken2 (c=0.1), and 22 for Sylph.

### Reference Build Scaling (16 CPU threads)

| Reference Panel | Tool | Build Wall (s) | Peak Build RSS (MB) | Index Size (MB) |
|---|---|---:|---:|---:|
| 30 genomes + GRCh38 + CHM13 + AMR | **LITTORAL 0.1.0** | 95.2 | 1026.0 | 716.4 |
| 305 genomes + GRCh38 + CHM13 + AMR | **LITTORAL 0.1.0** | 112.1 | 1810.9 | 1694.5 |
| 305 genomes + GRCh38 + CHM13 | Kraken2 2.17.2 | 1121.1 | 7353.5 | 6128.3 |
| 305 genomes (no host) | Metabuli 1.2.0 | 106.6 | 68096.9 | 4113.9 |
| 305 genomes (no host) | Sylph 1.1.0 | 0.5 | 375.1 | 32.4 |
| 1,005 genomes + GRCh38 + CHM13 + AMR | **LITTORAL 0.1.0** | **182.1** | **1898.0** | **5455.1** |
| 1,005 genomes + GRCh38 + CHM13 | Kraken2 2.17.2 | 2029.6 | 11842.8 | 11032.9 |
| 1,005 genomes (no host) | Sylph 1.1.0 | 2.1 | 565.3 | 142.0 |

On the 1,005-genome panel (9.87 Gb total: 3.65 Gb microbial plus 6.22 Gb human), LITTORAL queries the 25-pair spike-in in 2.87 s and 3,370.1 MB RSS (3/3 TP, 0 FP) versus Kraken2 (c=0.1) in 7.58 s and 11,269.4 MB RSS (5 non-host species called).

### Optional Translated Novel-Virus Rescue (PARALLAX 0.7.1)

On 10,000 error-bearing 150 bp reads sampled from five held-out RefSeq viruses absent from the 305-genome panel (HCoV-HKU1, Japanese encephalitis, MERS-CoV, Marburg, and Sindbis virus), LITTORAL makes 0 species calls, calls *Coronaviridae* at family rank, and emits 9,914 unclassified reads.

Running `littoral rescue` via PARALLAX 0.7.1 against 16,354 viral ORFs translated strictly from the 305-genome panel (145.2 s on 1x H100 GPU) rescues 6,633 reads across all 5/5 viruses (59.6%–75.0% mean AA identity) with 100.0% family purity and 0/2,000 hits on random DNA.

## Honest Limitations

- **Zero tuning knobs, not zero constants:** LITTORAL exposes no accuracy flags, but uses fixed compile-time constants (derived and empirical) documented in full in [METHOD.md](METHOD.md).
- **No reference-free MAG binning:** v0.1.0 profiles against supplied reference genomes or MAGs and does not replace de novo contig binners such as MetaBAT2.
- **Multi-block hot-spot coverage:** Whole-genome ZTP jackknife containment tolerates single-block hotspots, replication gradients, and lognormal noise, but can demote a 100%-identical organism to genus at intermediate depth when hotspots span many blocks (5 Mb genome, 2% of 10 kb windows carrying 50% of reads: 0/5 species at 500–5,000 reads, 4/5 at 10,000, 5/5 from 20,000).
- **Partial-genome breadth floor:** Because species calling enforces a 0.40 Lander-Waterman uniformity floor, an organism covering under 40% of its reference (e.g., partial capture or coordinate-sorted slices) is not reported at any rank.
- **Strain resolution under cross-species key collapse:** Whenever a key exceeds 512 postings across all indexed genomes (including across sister species), postings collapse to one representative per species; any species with >= 1% of one genome's expected keys collapsed skips strain calling (`best_strain_id = unresolved`).
- **Memory versus sparse sketchers:** Query RAM (1.8–5.7 GB) is 3.3–3.9x below Kraken2 and 13x below Metabuli, but higher than microbial-only sketchers such as Sylph (0.2 GB on 305 genomes) that omit host depletion, chaining, decoys, and AMR.
- **Reverse-decoy FDR and sister complexes:** The 1:1 reverse-decoy null models chance matches preserving GC and repeats, not homologous recombination between sister species (*P. paraeruginosa*, *N. gonorrhoeae*, *A. calcoaceticus*) or low-biomass CSF calls (3/165 unconfirmed by minimap2).
- **Low-depth real-isolate heterogeneity:** On heterogeneous real isolates with conserved core genes, subsampled leave-species-out reads trigger false species calls before containment tightens (4/37 runs on *Salmonella*; 26/37 on *L. innocua*, 0/7 from 30,000+ pairs).
- **Degenerate 16S amplicons:** Genome EM converges (delta < 1e-8) on 23/24 benchmarks; on the rank-deficient Illumina V3-V4 16S trap, SQUAREM-3 reaches delta = 1.93e-6 at 2,000 iterations and calls 0 species.
- **Sketch-event memory and linear-counting saturation:** `unique_reads` saturates near 786,000 fragments per genome. Exact sketch-event deduplication uses 8 bytes per unique event (amortized doubling from 16M; < 10 MB on short-read mocks, ~1.1 GB RSS at 2,000x long-read depth across 12 genomes).
- **Noisy ONT host depletion:** On ~12%-error ONT reads, raw host depletion is 94.3% (0 host reads assigned to microbes).
- **Research use only:** Apache-2.0 research software; not a cleared clinical diagnostic (IVD).

## Citation

If you use LITTORAL, please cite the metadata in [CITATION.cff](CITATION.cff).

## License

Apache License 2.0. See [LICENSE](LICENSE).
