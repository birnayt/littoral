"""Regression test for 54-bit containment sketch threshold parity in chain_read_anchors."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import littoral


def test_sketch_threshold_uses_shifted_key(tmp_path: Path):
    """chain_read_anchors must compare (h >> key_shift) <= (ani_thresh >> key_shift)
    to match the index builder predicate in index_io.hpp."""
    cxx_env = os.environ.get("CXX")
    cxx_cmd = shlex.split(cxx_env) if cxx_env else None
    if not cxx_cmd:
        found = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
        if found:
            cxx_cmd = [found]
    if not cxx_cmd:
        if os.environ.get("CI"):
            pytest.fail("No C++ compiler available in CI")
        pytest.skip("No C++ compiler available")

    nat = Path(littoral.__file__).resolve().parent / "_native"
    src = tmp_path / "key54_unit.cpp"
    src.write_text(
        '#include "chainer.hpp"\n'
        '#include <cstdio>\n'
        '#include <cstdint>\n'
        '#include <limits>\n'
        '#include <vector>\n'
        'using namespace litd;\n'
        'static bool expect(bool cond, const char* msg) {\n'
        '  if (!cond) {\n'
        '    std::fprintf(stderr, "FAIL: %s\\n", msg);\n'
        '    return false;\n'
        '  }\n'
        '  return true;\n'
        '}\n'
        'int main() {\n'
        '  uint8_t is_dense[1] = {1};\n'
        '  // 1) KEY54_SHIFT boundary: same 54-bit key with higher low bits must be included;\n'
        '  //    next 54-bit key must be excluded.\n'
        '  {\n'
        '    const uint64_t low_mask = (1ULL << KEY54_SHIFT) - 1ULL;\n'
        '    const uint64_t ath_k54 = 0x12345ULL;\n'
        '    uint64_t th54[1] = {(ath_k54 << KEY54_SHIFT) | 0x10ULL};\n'
        '    uint64_t h_exact = th54[0];\n'
        '    uint64_t h_same_key_gt_raw = (ath_k54 << KEY54_SHIFT) | low_mask;\n'
        '    uint64_t h_next_key = (ath_k54 + 1ULL) << KEY54_SHIFT;\n'
        '    if (!expect(h_same_key_gt_raw > th54[0], "fixture raw hash > threshold")) return 1;\n'
        '    std::vector<Syncmer> sb = {{h_exact, 0, 0}, {h_same_key_gt_raw, 25, 0}, {h_next_key, 50, 0}};\n'
        '    std::vector<uint8_t> hb = {0, 0, 0};\n'
        '    ChainScratch sc;\n'
        '    sc.anchors.push_back({(0U << 1) | 0U, 1000U, 0, 1, 0});\n'
        '    sc.anchors.push_back({(0U << 1) | 0U, 1025U, 25, 1, 1});\n'
        '    sc.anchors.push_back({(0U << 1) | 0U, 1050U, 50, 1, 2});\n'
        '    chain_read_anchors(sc, sb, th54, 1, KEY54_SHIFT, &hb, is_dense);\n'
        '    if (!expect(sc.chains.size() == 1, "one chain expected")) return 1;\n'
        '    if (!expect(sc.chains[0].pad2 == 2 && sc.sketch_pool.size() == 2,\n'
        '                "same-key hash with higher low bits must pass shifted predicate")) return 1;\n'
        '    const uint32_t expected_suf = static_cast<uint32_t>(ath_k54 & 0xFFFFFFFFULL);\n'
        '    if (!expect(sc.sketch_pool[0] == expected_suf && sc.sketch_pool[1] == expected_suf,\n'
        '                "emitted suffixes must match 54-bit key")) return 1;\n'
        '  }\n'
        '  // 2) Verify non-default key_shift (AMR_KEY50_SHIFT) respects the passed shift.\n'
        '  {\n'
        '    const uint64_t low_mask = (1ULL << AMR_KEY50_SHIFT) - 1ULL;\n'
        '    const uint64_t ath_k50 = 0x54321ULL;\n'
        '    uint64_t th50[1] = {ath_k50 << AMR_KEY50_SHIFT};\n'
        '    uint64_t h_same = (ath_k50 << AMR_KEY50_SHIFT) | low_mask;\n'
        '    uint64_t h_next = (ath_k50 + 1ULL) << AMR_KEY50_SHIFT;\n'
        '    std::vector<Syncmer> sb = {{h_same, 0, 0}, {h_next, 25, 0}};\n'
        '    std::vector<uint8_t> hb = {0, 0};\n'
        '    ChainScratch sc;\n'
        '    sc.anchors.push_back({(0U << 1) | 0U, 2000U, 0, 1, 0});\n'
        '    sc.anchors.push_back({(0U << 1) | 0U, 2025U, 25, 1, 1});\n'
        '    chain_read_anchors(sc, sb, th50, 1, AMR_KEY50_SHIFT, &hb, is_dense);\n'
        '    if (!expect(sc.chains.size() == 1 && sc.chains[0].pad2 == 1 && sc.sketch_pool.size() == 1,\n'
        '                "AMR_KEY50_SHIFT boundary must include same-key and exclude next-key")) return 1;\n'
        '  }\n'
        '  // 3) Verify UINT64_MAX keeps both hashes, and decoy/nullptr paths emit none.\n'
        '  {\n'
        '    uint64_t th_max[1] = {std::numeric_limits<uint64_t>::max()};\n'
        '    std::vector<Syncmer> sb = {{0xABCDEFULL << KEY54_SHIFT, 0, 0}, {std::numeric_limits<uint64_t>::max(), 25, 0}};\n'
        '    std::vector<uint8_t> hb = {0, 0};\n'
        '    ChainScratch sc, sc_null, sc_decoy;\n'
        '    for (int idx = 0; idx < 2; ++idx) {\n'
        '      uint32_t off = static_cast<uint32_t>(idx * 25);\n'
        '      sc.anchors.push_back({(0U << 1) | 0U, 3000U + off, off, 1, static_cast<uint16_t>(idx)});\n'
        '      sc_null.anchors.push_back({(0U << 1) | 0U, 3000U + off, off, 1, static_cast<uint16_t>(idx)});\n'
        '      sc_decoy.anchors.push_back({(1U << 21) | (0U << 1) | 0U, 3000U + off, off, 1, static_cast<uint16_t>(idx)});\n'
        '    }\n'
        '    chain_read_anchors(sc, sb, th_max, 1, KEY54_SHIFT, &hb, is_dense);\n'
        '    chain_read_anchors(sc_null, sb, nullptr, 1, KEY54_SHIFT, &hb, is_dense);\n'
        '    chain_read_anchors(sc_decoy, sb, th_max, 1, KEY54_SHIFT, &hb, is_dense);\n'
        '    if (!expect(sc.chains[0].pad2 == 2 && sc.sketch_pool.size() == 2, "UINT64_MAX keeps all")) return 1;\n'
        '    if (!expect(sc_null.chains[0].pad2 == 0 && sc_null.sketch_pool.empty(), "nullptr emits none")) return 1;\n'
        '    if (!expect(sc_decoy.chains[0].pad2 == 0 && sc_decoy.sketch_pool.empty(), "decoy emits none")) return 1;\n'
        '  }\n'
        '  return 0;\n'
        '}\n'
    )

    exe = tmp_path / "key54_unit"
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    cmd = [*cxx_cmd, "-std=c++20", "-O2", "-DNDEBUG", "-I", str(nat)]
    if (Path(prefix) / "include").is_dir():
        cmd += ["-I", str(Path(prefix) / "include")]
    cmd += [str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"Compile failed ({res.returncode}):\n{res.stderr}")
    subprocess.run([str(exe)], check=True)
