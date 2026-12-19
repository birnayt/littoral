#!/usr/bin/env python3
"""LITTORAL Plain Executable Twin Reference (v0.1.0).

Small, readable, pure-Python/math specification implementation for differential
verification against the C++20 engine.
Covers:
  1. Canonical 2-bit k-mer encoding and splitmix64 hashing.
  2. Strictly reverse-complement-invariant open-syncmer extraction.
  3. Exact unbiased 3-mer Simpson low-complexity statistic.
  4. Exact Lander-Waterman / birthday-occupancy expected occupied bins E[U],
     exact variance Var(U), and occupancy-uniformity ratio U / E[U].
  5. Exact Poisson k-mer-survival ANI inversion adjusted for error rate eps.
  6. Exact EM read-to-genome abundance estimation with effective-length
     normalization (sequence_abundance and taxonomic_abundance).
  7. Exact Benjamini-Hochberg q-value adjustment (monotone, in [0, 1]).
"""
from __future__ import annotations
import math
from typing import Dict, List, Sequence, Tuple

MASK64 = (1 << 64) - 1
_BASE = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}

def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64

def canonical_kmer_hashes(seq: str, k: int) -> List[Tuple[int, int]]:
    """Return list of (pos, hash64(canonical_kmer)) for every valid ACGT k-mer."""
    if k <= 0 or k > 32 or len(seq) < k:
        return []
    mask = (1 << (2 * k)) - 1 if k < 32 else MASK64
    shift = 2 * (k - 1)
    fwd = rev = run = 0
    out: List[Tuple[int, int]] = []
    for i, ch in enumerate(seq):
        b = _BASE.get(ch, -1)
        if b < 0:
            fwd = rev = run = 0
            continue
        fwd = ((fwd << 2) | b) & mask
        rev = (rev >> 2) | ((b ^ 3) << shift)
        run += 1
        if run >= k:
            can = fwd if fwd < rev else rev
            out.append((i - k + 1, splitmix64(can)))
    return out

def open_syncmers(seq: str, k: int = 23, s: int = 15, t: int = 4) -> List[Tuple[int, int]]:
    """Strictly RC-invariant open syncmers matching `types.hpp::extract_open_syncmers`.

    Selects a k-mer if and only if the splitmix64 hash of its **canonical** s-mer
    `min(fwd_s, rev_s)` at offset `t` is the **strict unique minimum** among all
    `k - s + 1` s-mers in the k-mer window. Returns `(pos, splitmix64(canonical_kmer))`.
    """
    if not (0 < s < k <= 32) or t < 0 or t > k - s or len(seq) < k:
        return []
    rc_map = str.maketrans("ACGTacgt", "TGCAtgca")

    def enc(sub: str) -> int:
        v = 0
        for c in sub:
            v = (v << 2) | _BASE[c]
        return v

    def can_hash(sub: str) -> int:
        vf = enc(sub)
        vr = enc(sub.translate(rc_map)[::-1])
        return splitmix64(vf if vf < vr else vr)

    out: List[Tuple[int, int]] = []
    w = k - s + 1
    for i in range(len(seq) - k + 1):
        sub = seq[i : i + k]
        if any(c not in _BASE for c in sub):
            continue
        hashes = [can_hash(sub[j : j + s]) for j in range(w)]
        center = hashes[t]
        if all(hashes[j] > center for j in range(w) if j != t):
            out.append((i, can_hash(sub)))
    return out

def unbiased_trimer_simpson(seq: str) -> float:
    """Exact unbiased 3-mer Simpson coincidence index in [0, 1]."""
    counts = [0] * 64
    prev1 = prev2 = -1
    n3 = 0
    for ch in seq:
        b = _BASE.get(ch, -1)
        if b < 0:
            prev1 = prev2 = -1
            continue
        if prev1 >= 0 and prev2 >= 0:
            counts[(prev2 << 4) | (prev1 << 2) | b] += 1
            n3 += 1
        prev2, prev1 = prev1, b
    if n3 < 2:
        return 1.0
    pairs = sum(c * (c - 1) for c in counts)
    return pairs / (n3 * (n3 - 1))

def occupancy_moments(n_balls: float, n_bins: int) -> Tuple[float, float]:
    """Exact expected number of occupied bins E[U] and variance Var(U) when throwing
    n_balls independently and uniformly into n_bins bins (balls-and-bins / Lander-Waterman)."""
    if n_bins <= 0 or n_balls <= 0.0:
        return 0.0, 0.0
    b = float(n_bins)
    q1 = math.pow(1.0 - 1.0 / b, n_balls) if n_bins > 1 else 0.0
    eu = b * (1.0 - q1)
    if n_bins == 1:
        return eu, 0.0
    q2 = math.pow(1.0 - 2.0 / b, n_balls) if n_bins > 2 else 0.0
    var = b * q1 + b * (b - 1.0) * q2 - b * b * q1 * q1
    return eu, max(0.0, var)

def estimate_ani_from_containment(p_hit: float, k: int, err_rate: float = 0.0) -> float:
    """Invert p_hit = (ANI * (1 - err_rate))^k cleanly in [0, 1]."""
    if p_hit <= 0.0 or k <= 0:
        return 0.0
    denom = max(1e-6, 1.0 - max(0.0, min(0.5, err_rate)))
    ani = math.pow(p_hit, 1.0 / k) / denom
    return max(0.0, min(1.0, ani))

def em_abundance(
    read_compat: Sequence[Sequence[Tuple[int, float]]],
    eff_lengths: Sequence[float],
    max_iter: int = 200,
    tol: float = 1e-8,
) -> Dict[str, object]:
    """Exact EM over read-to-genome compatibility likelihoods.
    read_compat[r] = list of (genome_idx, likelihood_weight > 0).
    Returns genome sequence_abundance (read share), taxonomic_abundance (copy share),
    expected_reads, iterations, converged, delta."""
    g = len(eff_lengths)
    n_reads = len(read_compat)
    if g == 0 or n_reads == 0:
        return {"seq_abund": [0.0]*g, "tax_abund": [0.0]*g, "est_reads": [0.0]*g,
                "iterations": 0, "converged": True, "delta": 0.0}
    theta = [1.0 / g] * g
    converged = False
    delta = 0.0
    it = 0
    for it in range(1, max_iter + 1):
        counts = [0.0] * g
        total = 0.0
        for compat in read_compat:
            if not compat:
                continue
            denom = sum(theta[j] * w for j, w in compat)
            if denom <= 0.0:
                continue
            inv = 1.0 / denom
            for j, w in compat:
                c = theta[j] * w * inv
                counts[j] += c
                total += c
        if total <= 0.0:
            break
        new_theta = [c / total for c in counts]
        delta = max(abs(new_theta[j] - theta[j]) for j in range(g))
        theta = new_theta
        if delta < tol:
            converged = True
            break
    est_reads = [t * n_reads for t in theta]
    s_seq = sum(est_reads) or 1.0
    seq_abund = [c / s_seq for c in est_reads]
    copies = [est_reads[j] / max(1.0, eff_lengths[j]) for j in range(g)]
    s_cop = sum(copies) or 1.0
    tax_abund = [c / s_cop for c in copies]
    return {
        "seq_abund": seq_abund, "tax_abund": tax_abund, "est_reads": est_reads,
        "iterations": it, "converged": converged, "delta": delta,
    }

def bh_fdr(p_values: Sequence[float]) -> List[float]:
    """Exact Benjamini-Hochberg adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    q = [0.0] * m
    running = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig = order[rank_idx]
        rank = rank_idx + 1
        val = min(1.0, p_values[orig] * m / rank)
        running = min(running, val)
        q[orig] = running
    return q

if __name__ == "__main__":
    # Quick self-check
    eu, var = occupancy_moments(100.0, 1000)
    assert abs(eu - 95.20785) < 1e-3 and var > 0
    assert abs(estimate_ani_from_containment(0.95**31, 31, 0.0) - 0.95) < 1e-9
    assert bh_fdr([0.001, 0.04, 0.03, 0.5]) == [0.004, 0.05333333333333334, 0.05333333333333334, 0.5]
    print("TWIN_REF_OK")

