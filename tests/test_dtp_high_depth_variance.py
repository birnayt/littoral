"""Regression tests for DTP containment ANI Fisher variance at high depth (med >= 40)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import littoral


def test_dtp_high_depth_fisher_variance_not_double_counted(tmp_path: Path):
    """At med >= 40, estimate_ani_dual must not double-count tot_hi_n in s_tot_f,
    which previously collapsed the binomial Fisher variance floor to 0 for containment >= 2/3."""
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    assert cxx, "No C++ compiler available"
    nat = Path(littoral.__file__).resolve().parent / "_native"
    src = tmp_path / "dtp_var_unit.cpp"
    src.write_text(
        '#include "stats.hpp"\n'
        '#include <cassert>\n'
        '#include <cmath>\n'
        '#include <vector>\n'
        'int main() {\n'
        '  // Case 1: 70% containment (ANI ~ 0.9846) at depth 50 (med >= 40), uniform across 16 blocks\n'
        '  // so var_jack == 0 and se_jack equals exact sqrt(var_fish).\n'
        '  {\n'
        '    const uint32_t M = 4096;\n'
        '    const uint32_t nz = 2864; // 179 per block\n'
        '    std::vector<uint32_t> sk_hits(M, 0);\n'
        '    std::vector<uint8_t> sk_blk(M, 0);\n'
        '    for (uint32_t u = 0; u < nz; ++u) {\n'
        '      sk_blk[u] = static_cast<uint8_t>(u % 16);\n'
        '      sk_hits[u] = ((u / 16) % 2 == 0) ? 45U : 55U;\n'
        '    }\n'
        '    auto ad = litd::estimate_ani_dual(0, 0, 0, 0, 0, 0, 1.0, 100.0, 100.0, 10.0,\n'
        '                                      sk_hits.data(), sk_blk.data(), M, 0.0, 23);\n'
        '    double c_hat = static_cast<double>(nz) / static_cast<double>(M);\n'
        '    double a_exp = std::pow(c_hat, 1.0 / 23.0);\n'
        '    double se_exp = (a_exp / 23.0) * std::sqrt((1.0 - c_hat) / static_cast<double>(nz));\n'
        '    assert(std::abs(ad.ani_jack - a_exp) < 1e-12);\n'
        '    assert(std::abs(ad.se_jack - se_exp) < 1e-12);\n'
        '    assert(ad.ani_jack_hi > ad.ani_jack + 1e-4);\n'
        '  }\n'
        '  // Case 2: 30% containment (ANI ~ 0.9490) at depth 50 (med >= 40), uniform across 16 blocks\n'
        '  {\n'
        '    const uint32_t M = 4096;\n'
        '    const uint32_t nz = 1232; // 77 per block\n'
        '    std::vector<uint32_t> sk_hits(M, 0);\n'
        '    std::vector<uint8_t> sk_blk(M, 0);\n'
        '    for (uint32_t u = 0; u < nz; ++u) {\n'
        '      sk_blk[u] = static_cast<uint8_t>(u % 16);\n'
        '      sk_hits[u] = ((u / 16) % 2 == 0) ? 42U : 58U;\n'
        '    }\n'
        '    auto ad = litd::estimate_ani_dual(0, 0, 0, 0, 0, 0, 1.0, 100.0, 100.0, 10.0,\n'
        '                                      sk_hits.data(), sk_blk.data(), M, 0.0, 23);\n'
        '    double c_hat = static_cast<double>(nz) / static_cast<double>(M);\n'
        '    double a_exp = std::pow(c_hat, 1.0 / 23.0);\n'
        '    double se_exp = (a_exp / 23.0) * std::sqrt((1.0 - c_hat) / static_cast<double>(nz));\n'
        '    assert(std::abs(ad.se_jack - se_exp) < 1e-12);\n'
        '  }\n'
        '  // Case 3: Normal path parity check (med < 40 unchanged, exact analytic delta-method check)\n'
        '  {\n'
        '    const uint32_t M = 4096;\n'
        '    const uint32_t nz = 2048;\n'
        '    std::vector<uint32_t> sk_hits(M, 0);\n'
        '    std::vector<uint8_t> sk_blk(M, 0);\n'
        '    for (uint32_t u = 0; u < nz; ++u) {\n'
        '      sk_blk[u] = static_cast<uint8_t>(u % 16);\n'
        '      sk_hits[u] = ((u / 16) % 2 == 0) ? 4U : 6U;\n'
        '    }\n'
        '    auto ad = litd::estimate_ani_dual(0, 0, 0, 0, 0, 0, 1.0, 100.0, 100.0, 10.0,\n'
        '                                      sk_hits.data(), sk_blk.data(), M, 0.0, 23);\n'
        '    double lam = litd::solve_dtp_lambda(5.0, 6U);\n'
        '    double mt = 0.0, vt = 0.0, p_in = 0.0, p_gt = 0.0;\n'
        '    litd::dtp_moments(lam, 6U, mt, vt, p_in, p_gt);\n'
        '    double p0 = std::exp(-lam);\n'
        '    double s_tot = static_cast<double>(nz) * (p0 + p_in) / p_in;\n'
        '    double c_hat = std::clamp(s_tot / static_cast<double>(M), 1e-6, 1.0);\n'
        '    double a_exp = std::pow(c_hat, 1.0 / 23.0);\n'
        '    double s0 = static_cast<double>(nz) * p0 / p_in;\n'
        '    double var_s = s_tot * (1.0 - c_hat) + s0 * (1.0 + p0 / p_in) + (s0 * s0 * mt * mt) / (static_cast<double>(nz) * vt);\n'
        '    double se_exp = (a_exp / 23.0) * std::sqrt(var_s) / s_tot;\n'
        '    assert(std::abs(ad.ani_jack - a_exp) < 1e-12);\n'
        '    assert(std::abs(ad.se_jack - se_exp) < 1e-12);\n'
        '  }\n'
        '  return 0;\n'
        '}\n'
    )
    exe = tmp_path / "dtp_var_unit"
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    cmd = [cxx, "-std=c++20", "-O2", "-I", str(nat)]
    if (Path(prefix) / "include").is_dir():
        cmd += ["-I", str(Path(prefix) / "include")]
    cmd += [str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True, capture_output=True)
    subprocess.run([str(exe)], check=True)
