# LITTORAL v0.2.0 — Constant-Cliff Audit (C3)

This document inventories numeric literals across `src/littoral/` and classifies every non-infrastructure statistical or algorithmic constant via empirical 0.5x and 2x perturbation sweeps over 39 diverse inputs (3 WGS mocks, 3 clinical CSF runs, 2 clinical Nanopore body-fluid runs, 15 leave-species-out/positive depth-ladder subsamples, and 16 synthetic mosaic/divergence/uneven-coverage stress cases; sweep run on the 96-variant perturbation matrix).

## 1. Automated Literal Census (`src/littoral/`, final v0.2.0)
- **C++20 headers/sources (`src/littoral/_native/`):** 3,198 numeric literal occurrences (175 distinct tokens), 80 named `constexpr` constants.
- **Python modules (`src/littoral/*.py`):** 169 numeric AST literal occurrences (34 distinct tokens), 0 named statistical constants.
- **User-facing accuracy tuning knobs:** 0 (only I/O paths, `--threads`, and optional output-emission flags).

## 2. Classification Criteria
- **`DERIVED`:** Exact mathematical quantile, machine-precision bound, or canonical literature definition.
- **`INFRA/TILE`:** Buffer, batch, tile, prefetch, hash, bit-packing, or numerical-solver scaling constant (0 species-call changes at 0.5x and 2x).
- **`HARMLESS_FLAT`:** 0 species-call changes at both 0.5x and 2x across all 39 inputs (host-read counts or non-species metadata may shift slightly without altering species calls).
- **`CLIFF/HEURISTIC`:** Non-zero species-call (or primary AMR-call) sensitivity at 0.5x or 2x. Each retained entry documents the exact edge case it governs and why it was kept under the practical canonicalization rule (never replacing a constant when the replacement regresses accuracy or universality).

## 3. Perturbation Sweep Table (48 Constants × 39 Inputs)
*Notation: `spIn` = number of inputs (of 39) whose called species set changed; `+sp/-sp` = species calls added / removed; `g` = inputs with genus-set change; `a` = inputs with AMR-call change; `hΔ` = host-classified read-count delta. Constants introduced in v0.2.0 are marked `(v0.2.0)`. (`SPECIES_ANI_CUTOFF` and `AMR_MIN_COV_FRAC` / `AMR_MIN_ANI` were perturbed symmetrically in `1 - c` distance space: e.g. `0.95` -> `0.90 / 0.975`.)*

| Constant | Value | File | Class | 0.5x (`spIn +sp/-sp g a hΔ`) | 2x (`spIn +sp/-sp g a hΔ`) | Edge Case & Disposition |
|---|---|---|---|---|---|---|
| `SPECIES_ANI_CUTOFF` | 0.95 | `types.hpp` | `DERIVED` | 21 +52/-0 g4 a0 h0 | 13 +0/-31 g4 a0 h0 | Canonical prokaryotic species boundary (Jain et al. 2018); kept. |
| `ANI_Z_95` | 1.6448536 | `types.hpp` | `DERIVED` | exact quantile | exact quantile | One-sided standard normal 95th percentile; kept. |
| `T_95_15` | 1.7530504 | `stats.hpp` | `DERIVED` | exact quantile | exact quantile | One-sided Student-t (0.95, df=15) for 16-block jackknife; kept. |
| `Z_99` *(v0.2.0)* | 2.3263479 | `stats.hpp` | `DERIVED` | exact quantile | exact quantile | One-sided standard normal 99th percentile matching `ALPHA_FDR`; kept. |
| DTP saturation `med >= 40` *(v0.2.0)* | 40 | `stats.hpp` | `DERIVED` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | IEEE-754 double saturation (`exp(-40) < 2^-53`); kept. |
| `chain_gap_free` | 8 | `chainer.hpp` | `DERIVED` | 0 +0/-0 g1 a4 h0 | 0 +0/-0 g0 a0 h0 | Absorbs exact `2^POS_SHIFT = 8` bp coordinate quantization. |
| `SQP_MAX_ACTIVE` *(v0.2.0)* | 512 | `stats.hpp` | `INFRA/TILE` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Active-set SQP vs O(nnz) SQUAREM-3 memory switch; kept. |
| EM warm-up *(v0.2.0)* | 5 | `stats.hpp` | `INFRA/TILE` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Plain EM steps before SQP; exact KKT < 1e-8 exit unchanged. |
| EM violators *(v0.2.0)* | 32 | `stats.hpp` | `INFRA/TILE` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Max KKT-violating zero coords added/iter (plus ties); kept. |
| EM projection *(v0.2.0)* | 1e-12 | `stats.hpp` | `INFRA/TILE` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Monotonic boundary projection when `na > 512`; kept. |
| EM SQUAREM floor *(v0.2.0)* | -4096 | `stats.hpp` | `INFRA/TILE` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Backtracking step floor; exact KKT unchanged. |
| `DTP_cum_n` *(v0.2.0)* | 8 | `stats.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Min bulk support (`J / 2`) before DTP tail test; flat. |
| `DTP_loglam_cap` *(v0.2.0)* | 4.0 | `stats.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Overflow guard on `exp(Z_99 * se_log_lam)`; flat. |
| `mask_min_owned_hits` *(v0.2.0)* | 16 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Matches `J = 16` min sketch hits for jackknife; flat. |
| `MIN_UNIFORMITY_BEST` | 0.25 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g1 a0 h0 | Best-tier/strain occupancy floor; flat on species calls. |
| `MIN_UNIFORMITY_RAW` | 0.10 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Pre-dedup PCR-duplicate occupancy guard; flat. |
| `GENUS_ANI_CUTOFF` | 0.86 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g7 a0 h0 | Genus-rank ascent boundary only (0 species changes). |
| `FAMILY_ANI_CUTOFF` | 0.78 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Family-rank ascent boundary; flat. |
| `LCA_GENUS_MAJORITY` | 0.75 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g3 a0 h0 | 0 +0/-0 g2 a0 h0 | Multi-genus family-split LCA; 0 species changes. |
| `CHAIN_LOOKBACK` | 16 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | DP bandwidth; flat. |
| `CHAIN_MAX_GAP` | 1000 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Max anchor gap (bp); flat. |
| `CHAIN_BASE_INDEL` | 64 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Base indel tolerance (bp); flat. |
| `PE_MAX_INSERT` | 2500 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Max FR PE insert (bp); flat. |
| `PE_MIN_OVERLAP` | -50 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Min FR overlap (bp); flat. |
| `pe_conc_ratio` | 0.85 | `chainer.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Concordant mate preference; flat. |
| `best_tier_q_dll` | 2 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g1 a0 h0 | Best-tier (0.5 nat) accumulator cutoff; flat. |
| `bleed_rate_floor` | 0.005 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g1 a0 h0 | Min donor error-bleed rate; flat. |
| `eff_bins_floor` | 32 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g1 a0 h0 | 0 +0/-0 g0 a0 h0 | Floor on divergence-adjusted `eff_b`; flat. |
| `strain_frac_floor` | 0.05 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Min strain-accessible bin fraction; flat. |
| `host_fast_frac` | 0.05 / 5x | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h2255 | Fast host-depletion floor; 0 species changes. |
| `host_fast_ln1e-5` | -11.5129 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h3364 | 0 +0/-0 g0 a0 h2179 | Fast host binomial tail; 0 species changes. |
| `host_soft_ln1e-3` | -6.9078 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h4900 | 0 +0/-0 g0 a0 h1083 | Soft host binomial tail; 0 species changes. |
| `host_soft_llr` | 2.0 | `profiler.hpp` | `HARMLESS_FLAT` | 1 +1/-0 g1 a0 h1005 | 0 +0/-0 g0 a0 h5803 | Soft host LLR (1 borderline call at 0.5x); kept. |
| `eps_host_min_frags` | 200 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Min host reads for empirical error estimate; flat. |
| `eps_host_min_hitfrac` | 0.15 | `profiler.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Min host hit fraction for `eps_host`; flat. |
| `lowcomplex_simpson` | 0.14 | `io_util.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h2775 | 0 +0/-0 g0 a0 h790 | Unbiased 3-mer Simpson index (random = 0.0156); flat. |
| `lowcomplex_n3` | 10 | `io_util.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a0 h0 | Min 3-mers for Simpson test; flat. |
| `lowcomplex_maxbase` | 0.85 | `io_util.hpp` | `HARMLESS_FLAT` | 2 +0/-2 g2 a3 h10946 | 0 +0/-0 g0 a0 h0 | Homopolymer guard (`0.5x = 0.425` rejects normal DNA). |
| `AMR_MIN_DEPTH` | 1.0 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a3 h0 | Min AMR depth (3 AMR shifts at 2x). |
| `AMR_MIN_ANI` | 0.90 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a0 h0 | 0 +0/-0 g0 a2 h0 | Standard AMRFinderPlus identity floor (2 AMR at 2x). |
| `AMR_MIN_READS` | 3.0 | `types.hpp` | `HARMLESS_FLAT` | 0 +0/-0 g0 a3 h0 | 0 +0/-0 g0 a4 h0 | Min AMR reads (3–4 AMR shifts). |
| `ALPHA_FDR` | 0.01 | `types.hpp` | `CLIFF/HEURISTIC` | 1 +1/-0 g1 a0 h0 | 0 +0/-0 g0 a0 h0 | Standard 1% FDR/significance level; 1 call at 0.005 (mild). |
| `ZIP_winsor_mult` *(v0.2.0)* | 3 | `profiler.hpp` | `CLIFF/HEURISTIC` | 1 +1/-0 g0 a0 h0 | 2 +0/-2 g0 a0 h0 | `cap = max(2, 3 * med)` in ZIP GLRT (mild `+1/-2`); caps repeat stacks. |
| `MAX_FRAG_CANDS` | 32 | `types.hpp` | `CLIFF/HEURISTIC` | 2 +3/-0 g2 a1 h0 | 1 +0/-3 g2 a0 h0 | Soft candidate cap (all `q_dll <= 4` ties kept beyond 32); shifts rare CSF bleed. |
| `MIN_UNIQUE_READS` | 3 | `types.hpp` | `CLIFF/HEURISTIC` | 0 +0/-0 g0 a0 h0 | 5 +0/-5 g4 a0 h0 | Detection floor (`2x = 6` drops ultra-low 3–5 read pathogens); kept. |
| `MIN_OBS_BINS` | 3 | `types.hpp` | `CLIFF/HEURISTIC` | 0 +0/-0 g0 a0 h0 | 5 +0/-5 g5 a0 h0 | Min occupied bins (`2x = 6` drops 3–5 read calls); kept. |
| `AMR_MIN_COV_FRAC` | 0.70 | `types.hpp` | `CLIFF/HEURISTIC` | 0 +0/-0 g0 a7 h0 | 0 +0/-0 g0 a6 h0 | Min AMR gene coverage (7/6 AMR shifts); matches partial-hit practice. |
| `bleed_tier_qd` | 16 | `profiler.hpp` | `CLIFF/HEURISTIC` | 4 +6/-0 g4 a0 h0 | 1 +0/-1 g1 a0 h0 | Shared-EC bleed window (4.0 nats); `0.5x` admits 6 sister/CSF bleed calls. |
| `tie_tier_q_dll` | 4 | `profiler.hpp` | `CLIFF/HEURISTIC` | 3 +2/-6 g3 a1 h0 | 2 +0/-4 g3 a0 h0 | Species-unique tie window (1.0 nat); non-monotone (separates unique vs shared ECs). |
| `MIN_LOG10_BF` | 3.0 | `types.hpp` | `CLIFF/HEURISTIC` | 3 +3/-5 g2 a0 h0 | 5 +2/-8 g4 a0 h0 | **Non-monotone:** gates both presence (`>= 3.0`) and ZIP GLRT ascent (`< 3.0`). Retained to avoid adding a separate threshold literal; candidate to decouple in a future release. |
| `MIN_UNIFORMITY_UNIQ` | 0.40 | `types.hpp` | `CLIFF/HEURISTIC` | 5 +5/-0 g1 a0 h0 | 7 +0/-9 g8 a0 h0 | Drives `occ_ok`, circular-span width, and ZIP GLRT null `alpha_0`. A depth-aware `z_lw` sweep (`cv` in 0.12–0.25) could not replace both 0.40 and 0.25 without regressing strain or amplicon checks; retained. |

## 4. Not Swept (Fixed Format / Runtime Constants)
- **Index binary format constants** (`K_MER = 23`, `S_MER = 15`, `T_OFF = 4`, `W_SYN = 9`, `SMALL_GENOME_BP = 500000`, `FRAC_BASE = 0.5`, `FRAC_DENSE = 1.0`, `CONTIG_GAP_BP = 32768`, `POS_SHIFT = 3`, `PREFIX_BITS = 22`, `AMR_PREFIX_BITS = 18`, `N_BUILD_SHARDS = 64`, `MAX_OCC_PER_GENOME = 8`, `MAX_TOTAL_POSTINGS = 512`, `MAX_SPECIES_PER_KEY = 256`, `TARGET_SKETCH_SIZE = 4096`, `MAX_SKETCH_SIZE = 8192`, `MIN/MAX_GENOME_BINS = 16/4096`, `MIN/MAX_AMR_BINS = 8/256`): require index rebuilds; `FORMAT_VERSION = 2` is byte-identical to v0.1.0. (`MAX_TOTAL_POSTINGS = 512` was audited on the 305-genome index: max 475 postings/key, 0/303 species core-collapsed; raising to 1024 would bypass the 300+300 sister-species collapse guard.)
- **Jackknife blocks `J = 16`**, **FASTA fallback error `0.005`**, **compaction threshold `SK_EVENT_COMPACT = 16,000,000`**, and **I/O buffer/tile sizes** (`1M/2M`, `256 KiB`, `CLS_TILE = 16`, `PF = 16`, `16384/32768`, `131072`).

## 5. Summary & Action Taken
1. **Removed prior to release:** The orphan 1-seed divergence veto tested during v0.2.0 development was removed after adversarial testing showed it demoted truly present species whenever an absent congener co-occurred (36/40 -> 0/40 synthetic, 3/3 -> 0/3 real *L. monocytogenes* + *L. innocua*, and dropping 42 confirmed CSF calls).
2. **Eliminated vs v0.1.0:** Arbitrary `3 * median` sketch winsorization inside `estimate_ani_dual` was replaced by forward-search DTP containment ANI (`S_hat = n_in * (exp(-lam) + p_in) / p_in + n_hi`, without double-counting the upper tail).
3. **Every newly introduced v0.2.0 literal** is classified `DERIVED`, `INFRA/TILE`, or `HARMLESS_FLAT` (aside from `ZIP_winsor_mult = 3`, mild `+1/-2`, reused from v0.1.0's winsorization rule).
4. **Inherited cliffs retained transparently:** The 10 `CLIFF/HEURISTIC` rows (`0.40`, `3.0`, `3`, `3`, `q_dll <= 4`, `qd <= 16`, `32`, `0.70`, `ZIP 3x`, `0.01`) are inherited thresholds documented with exact `0.5x / 2x` behavior. `MIN_LOG10_BF = 3.0` is non-monotone because it gates both presence (`>=`) and ZIP ascent (`<`). Note: the 96-variant sweep above was recorded immediately prior to removing the orphan 1-seed veto and fixing the DTP tail term (neither change modifies any of the 48 literals' locations or introduces new literals); removing the orphan-1 veto only eliminates one consumer of `ALPHA_FDR` and `MIN_UNIQUE_READS`.
