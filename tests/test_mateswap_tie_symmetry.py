"""Regression tests for exact mate-swap invariance on tied paired-end chains."""
from __future__ import annotations

import gzip
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import littoral


def _make_seq(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choices("ACGT", k=n))


def _write_fq_gz(path: Path, recs) -> None:
    with gzip.open(path, "wt") as f:
        for h, s, q in recs:
            f.write(f"{h}\n{s}\n+\n{q}\n")


def test_mateswap_byte_identical_on_tied_nonconcordant_pairs(tmp_path: Path):
    """Non-concordant pairs whose R1 and R2 chains tie on chain_better must yield
    byte-identical species/strains/taxonomy/amr TSVs when R1 and R2 are swapped."""
    bin_p = str(littoral.get_binary())
    g1 = _make_seq(150_000, 71)
    (tmp_path / "g1.fa").write_text(f">g1\n{g1}\n")
    (tmp_path / "m.tsv").write_text(
        "genome_id\tpath\ttaxid\tspecies_taxid\tgenus_taxid\tfamily_taxid\tgroup\tgenome_bp\torganism_name\n"
        f"g1\t{tmp_path/'g1.fa'}\t1001\t1001\t100\t10\tbacteria\t{len(g1)}\tTie sp\n"
    )
    (tmp_path / "t.tsv").write_text(
        "taxid\tparent_taxid\trank\tname\n"
        "1\t1\tno rank\troot\n10\t1\tfamily\tF\n100\t10\tgenus\tG\n1001\t100\tspecies\tTie sp\n"
    )
    idx = tmp_path / "tie.lit"
    subprocess.run(
        [bin_p, "build", "--manifest", str(tmp_path / "m.tsv"), "--taxonomy", str(tmp_path / "t.tsv"),
         "--out", str(idx), "--threads", "2"],
        check=True,
    )

    # Both mates forward (discordant FF) with identical 100 bp chain, but mate 2 has a 50 bp unmatched tail.
    r1_recs, r2_recs = [], []
    for i in range(200):
        pos = 5_000 + i * 500
        common = g1[pos : pos + 100]
        s1 = common
        s2 = common + _make_seq(50, 9_000 + i)
        r1_recs.append((f"@t{i}/1", s1, "I" * len(s1)))
        r2_recs.append((f"@t{i}/2", s2, "I" * len(s2)))

    f1, f2 = tmp_path / "r1.fq.gz", tmp_path / "r2.fq.gz"
    _write_fq_gz(f1, r1_recs)
    _write_fq_gz(f2, r2_recs)

    od_orig = tmp_path / "o_orig"
    od_swap = tmp_path / "o_swap"
    littoral.profile(idx, f1, od_orig, r2=f2, threads=2)
    littoral.profile(idx, f2, od_swap, r2=f1, threads=2)

    for fn in ("species.tsv", "strains.tsv", "taxonomy.tsv", "amr.tsv"):
        assert (od_orig / fn).read_bytes() == (od_swap / fn).read_bytes(), f"Mate swap differed in {fn}"


def test_concordant_tie_breaking_is_mateswap_invariant(tmp_path: Path):
    """When two distinct concordant FR pairs tie on score and min(ref_start),
    combine_fragment_chains must select the same pair under R1/R2 swap."""
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    assert cxx, "No C++ compiler available"
    nat = Path(littoral.__file__).resolve().parent / "_native"
    src = tmp_path / "conc_tie.cpp"
    src.write_text(
        '#include "chainer.hpp"\n'
        '#include <cassert>\n'
        '#include <vector>\n'
        'int main() {\n'
        '  // Two chains per mate: both (c1[0], c2[1]) and (c1[1], c2[0]) are concordant FR with\n'
        '  // identical score and identical min(ref_start)=1000, but different max(ref_end) (1300 vs 1400).\n'
        '  litd::ReadChain a_fwd{}; a_fwd.entity_key = 0; a_fwd.orient = 0; a_fwd.score = 46; a_fwd.n_seeds = 2; a_fwd.ref_start = 1000; a_fwd.ref_end = 1100;\n'
        '  litd::ReadChain a_rev{}; a_rev.entity_key = 0; a_rev.orient = 1; a_rev.score = 46; a_rev.n_seeds = 2; a_rev.ref_start = 1200; a_rev.ref_end = 1300;\n'
        '  litd::ReadChain b_fwd{}; b_fwd.entity_key = 0; b_fwd.orient = 0; b_fwd.score = 46; b_fwd.n_seeds = 2; b_fwd.ref_start = 1000; b_fwd.ref_end = 1100;\n'
        '  litd::ReadChain b_rev{}; b_rev.entity_key = 0; b_rev.orient = 1; b_rev.score = 46; b_rev.n_seeds = 2; b_rev.ref_start = 1300; b_rev.ref_end = 1400;\n'
        '  std::vector<litd::ReadChain> c1 = {a_fwd, a_rev};\n'
        '  std::vector<litd::ReadChain> c2 = {b_fwd, b_rev};\n'
        '  std::vector<uint32_t> sk;\n'
        '  std::vector<litd::FragHit> t1, d1, t2, d2;\n'
        '  std::vector<uint32_t> osk1, osk2;\n'
        '  litd::combine_fragment_chains(c1, sk, c2, sk, true, 10, 10, nullptr, t1, d1, osk1);\n'
        '  litd::combine_fragment_chains(c2, sk, c1, sk, true, 10, 10, nullptr, t2, d2, osk2);\n'
        '  assert(t1.size() == 1 && t2.size() == 1);\n'
        '  assert(t1[0].ref_start_q == t2[0].ref_start_q);\n'
        '  assert(t1[0].ref_span_q == t2[0].ref_span_q);\n'
        '  // Palindromic/inverted-repeat tie: (c1.fwd, c2.rev) and (c1.rev, c2.fwd) share identical\n'
        '  // coordinates, score, n_seeds, q_span, and pad2, differing only in mate syncmer content\n'
        '  // and per-chain sketch suffixes. The selected pair and multiset of sketch hashes must match.\n'
        '  litd::ReadChain p1_fwd{}; p1_fwd.entity_key = 0; p1_fwd.orient = 0; p1_fwd.score = 46; p1_fwd.n_seeds = 2; p1_fwd.q_span = 50; p1_fwd.ref_start = 1000; p1_fwd.ref_end = 1100; p1_fwd.anchor_end_idx = 0; p1_fwd.pad2 = 1;\n'
        '  litd::ReadChain p1_rev{}; p1_rev.entity_key = 0; p1_rev.orient = 1; p1_rev.score = 46; p1_rev.n_seeds = 2; p1_rev.q_span = 50; p1_rev.ref_start = 1200; p1_rev.ref_end = 1300; p1_rev.anchor_end_idx = 1; p1_rev.pad2 = 1;\n'
        '  litd::ReadChain p2_fwd{}; p2_fwd.entity_key = 0; p2_fwd.orient = 0; p2_fwd.score = 46; p2_fwd.n_seeds = 2; p2_fwd.q_span = 50; p2_fwd.ref_start = 1000; p2_fwd.ref_end = 1100; p2_fwd.anchor_end_idx = 0; p2_fwd.pad2 = 1;\n'
        '  litd::ReadChain p2_rev{}; p2_rev.entity_key = 0; p2_rev.orient = 1; p2_rev.score = 46; p2_rev.n_seeds = 2; p2_rev.q_span = 50; p2_rev.ref_start = 1200; p2_rev.ref_end = 1300; p2_rev.anchor_end_idx = 1; p2_rev.pad2 = 1;\n'
        '  std::vector<litd::ReadChain> pc1 = {p1_fwd, p1_rev};\n'
        '  std::vector<litd::ReadChain> pc2 = {p2_fwd, p2_rev};\n'
        '  std::vector<uint32_t> psk1 = {111U, 222U};\n'
        '  std::vector<uint32_t> psk2 = {333U, 444U};\n'
        '  std::vector<litd::Syncmer> syn1 = {{1001ULL, 0U, 0}, {1002ULL, 10U, 0}};\n'
        '  std::vector<litd::Syncmer> syn2 = {{2001ULL, 0U, 0}, {2002ULL, 10U, 0}, {2003ULL, 20U, 0}};\n'
        '  std::vector<uint8_t> hshort = {0};\n'
        '  std::vector<litd::FragHit> pt1, pd1, pt2, pd2;\n'
        '  std::vector<uint32_t> posk1, posk2;\n'
        '  litd::combine_fragment_chains(pc1, psk1, pc2, psk2, true, 10, 10, nullptr, pt1, pd1, posk1, &syn1, &hshort, nullptr, &syn2, &hshort, nullptr);\n'
        '  litd::combine_fragment_chains(pc2, psk2, pc1, psk1, true, 10, 10, nullptr, pt2, pd2, posk2, &syn2, &hshort, nullptr, &syn1, &hshort, nullptr);\n'
        '  assert(pt1.size() == 1 && pt2.size() == 1);\n'
        '  assert(pt1[0].c1_idx == pt2[0].c2_idx && pt1[0].c2_idx == pt2[0].c1_idx);\n'
        '  std::sort(posk1.begin(), posk1.end());\n'
        '  std::sort(posk2.begin(), posk2.end());\n'
        '  assert(posk1 == posk2);\n'
        '  return 0;\n'
        '}\n'
    )
    exe = tmp_path / "conc_tie"
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    cmd = [cxx, "-std=c++20", "-O2", "-I", str(nat)]
    if (Path(prefix) / "include").is_dir():
        cmd += ["-I", str(Path(prefix) / "include")]
    cmd += [str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True, capture_output=True)
    subprocess.run([str(exe)], check=True)
