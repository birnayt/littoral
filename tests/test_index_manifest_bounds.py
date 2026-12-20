"""Regression tests for index metadata/section overflow guards and manifest column bounds."""
from __future__ import annotations

import os
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import littoral


def _make_seq(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choices("ACGT", k=n))


def test_corrupt_meta_len_wraparound_exits_2(tmp_path: Path):
    """Crafted meta_len values near UINT64_MAX must fail cleanly with exit 2, never SIGSEGV."""
    bin_p = str(littoral.get_binary())
    g1 = _make_seq(40_000, 11)
    (tmp_path / "g1.fa").write_text(f">g1\n{g1}\n")
    (tmp_path / "m.tsv").write_text(
        "genome_id\tpath\ttaxid\tspecies_taxid\tgenus_taxid\tfamily_taxid\tgroup\tgenome_bp\torganism_name\n"
        f"g1\t{tmp_path/'g1.fa'}\t1001\t1001\t100\t10\tbacteria\t{len(g1)}\tTest sp\n"
    )
    (tmp_path / "t.tsv").write_text(
        "taxid\tparent_taxid\trank\tname\n"
        "1\t1\tno rank\troot\n10\t1\tfamily\tF\n100\t10\tgenus\tG\n1001\t100\tspecies\tTest sp\n"
    )
    idx = tmp_path / "ok.lit"
    subprocess.run(
        [bin_p, "build", "--manifest", str(tmp_path / "m.tsv"), "--taxonomy", str(tmp_path / "t.tsv"),
         "--out", str(idx), "--threads", "1"],
        check=True,
    )
    empty_fq = tmp_path / "empty.fq"
    empty_fq.write_text("")
    raw = idx.read_bytes()

    # Exact wraparound values around UINT64_MAX - 24 (including -32 which previously caused SIGSEGV)
    for meta_val in ((1 << 64) - 32, (1 << 64) - 31, (1 << 64) - 25, (1 << 64) - 24, (1 << 64) - 1, len(raw)):
        ba = bytearray(raw)
        struct.pack_into("<Q", ba, 16, meta_val)
        bad_idx = tmp_path / f"bad_{meta_val}.lit"
        bad_idx.write_bytes(ba)
        proc = subprocess.run(
            [bin_p, "profile", "--index", str(bad_idx), "--r1", str(empty_fq),
             "--out-dir", str(tmp_path / f"o_{meta_val}")],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, f"meta_len={meta_val}: expected exit 2, got {proc.returncode} ({proc.stderr})"


def test_manifest_extra_column_truncated_row_exits_2(tmp_path: Path):
    """A manifest with an extra leading column and a truncated row must exit 2, never crash OOB."""
    bin_p = str(littoral.get_binary())
    g1 = _make_seq(10_000, 22)
    (tmp_path / "g1.fa").write_text(f">g1\n{g1}\n")
    (tmp_path / "t.tsv").write_text(
        "taxid\tparent_taxid\trank\tname\n"
        "1\t1\tno rank\troot\n10\t1\tfamily\tF\n100\t10\tgenus\tG\n1001\t100\tspecies\tTest sp\n"
    )
    # 10 header columns so organism_name sits at index 9; row has only 9 columns (indices 0..8).
    (tmp_path / "m_trunc.tsv").write_text(
        "extra_col\tgenome_id\tpath\ttaxid\tspecies_taxid\tgenus_taxid\tfamily_taxid\tgroup\tgenome_bp\torganism_name\n"
        f"x\tg1\t{tmp_path/'g1.fa'}\t1001\t1001\t100\t10\tbacteria\t{len(g1)}\n"
    )
    proc = subprocess.run(
        [bin_p, "build", "--manifest", str(tmp_path / "m_trunc.tsv"), "--taxonomy", str(tmp_path / "t.tsv"),
         "--out", str(tmp_path / "out.lit"), "--threads", "1"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2, f"expected exit 2 on truncated row, got {proc.returncode}: {proc.stderr}"

    # Positive control: valid 10-column row with extra leading column must succeed.
    (tmp_path / "m_ok.tsv").write_text(
        "extra_col\tgenome_id\tpath\ttaxid\tspecies_taxid\tgenus_taxid\tfamily_taxid\tgroup\tgenome_bp\torganism_name\n"
        f"x\tg1\t{tmp_path/'g1.fa'}\t1001\t1001\t100\t10\tbacteria\t{len(g1)}\tTest sp\n"
    )
    ok_proc = subprocess.run(
        [bin_p, "build", "--manifest", str(tmp_path / "m_ok.tsv"), "--taxonomy", str(tmp_path / "t.tsv"),
         "--out", str(tmp_path / "ok.lit"), "--threads", "1"],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr


def test_mapped_index_get_str_u32_overflow_guard(tmp_path: Path):
    """MappedIndex::get_str must reject uint32_t off + len wraparound without OOB access."""
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    assert cxx, "No C++ compiler available"
    nat = Path(littoral.__file__).resolve().parent / "_native"
    src = tmp_path / "get_str_unit.cpp"
    src.write_text(
        '#include "index_io.hpp"\n'
        '#include <cassert>\n'
        'int main() {\n'
        '  static const char pool[16] = "hello_world_123";\n'
        '  litd::MappedIndex idx;\n'
        '  idx.str_pool = pool;\n'
        '  idx.hdr.str_pool_bytes = 15;\n'
        '  assert(idx.get_str(0, 5) == "hello");\n'
        '  // uint32_t wraparound: 0xFFFFFFFC + 8 == 4 <= 15 in 32-bit arithmetic!\n'
        '  assert(idx.get_str(0xFFFFFFFCU, 8U).empty());\n'
        '  assert(idx.get_str(10U, 0xFFFFFFFCU).empty());\n'
        '  return 0;\n'
        '}\n'
    )
    exe = tmp_path / "get_str_unit"
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    cmd = [cxx, "-std=c++20", "-O2", "-I", str(nat)]
    if (Path(prefix) / "include").is_dir():
        cmd += ["-I", str(Path(prefix) / "include")]
    cmd += [str(src)]
    if (Path(prefix) / "lib").is_dir():
        cmd += ["-L", str(Path(prefix) / "lib"), f"-Wl,-rpath,{Path(prefix) / 'lib'}"]
    cmd += ["-lz", "-o", str(exe)]
    subprocess.run(cmd, check=True, capture_output=True)
    subprocess.run([str(exe)], check=True)
