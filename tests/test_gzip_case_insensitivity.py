"""Regression tests for case-insensitive .gz suffix detection in reader and host Bloom sizing."""
from __future__ import annotations

import gzip
import json
import random
import shutil
import struct
import subprocess
from pathlib import Path

import littoral


def _make_seq(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choices("ACGT", k=n))


def _read_index_meta(path: Path) -> dict:
    raw = path.read_bytes()
    ml = struct.unpack_from("<Q", raw, 16)[0]
    return json.loads(raw[24 : 24 + ml].decode("utf-8"))


def test_uppercase_gz_empty_and_plaintext_rejected_with_exit_2(tmp_path: Path):
    """Zero-byte and non-gzip files with uppercase .GZ/.Gz suffixes must exit 2."""
    bin_p = str(littoral.get_binary())
    g1 = _make_seq(40_000, 31)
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

    for fname in ("ZERO.FASTQ.GZ", "ZERO.FA.Gz"):
        zb = tmp_path / fname
        zb.write_bytes(b"")
        proc = subprocess.run(
            [bin_p, "profile", "--index", str(idx), "--r1", str(zb), "--out-dir", str(tmp_path / f"o_{fname}")],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, f"{fname}: expected exit 2, got {proc.returncode}"

    plain_gz = tmp_path / "PLAIN.FASTQ.GZ"
    plain_gz.write_text(f"@r1\n{g1[:150]}\n+\n{'I'*150}\n")
    proc = subprocess.run(
        [bin_p, "profile", "--index", str(idx), "--r1", str(plain_gz), "--out-dir", str(tmp_path / "o_plain")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2, f"PLAIN.FASTQ.GZ: expected exit 2, got {proc.returncode}"

    # Positive control: valid gzipped .FASTQ.GZ must succeed
    valid_gz = tmp_path / "VALID.FASTQ.GZ"
    with gzip.open(valid_gz, "wt") as f:
        f.write(f"@r1\n{g1[:150]}\n+\n{'I'*150}\n")
    ok_proc = subprocess.run(
        [bin_p, "profile", "--index", str(idx), "--r1", str(valid_gz), "--out-dir", str(tmp_path / "o_valid")],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr


def test_uppercase_host_fa_gz_matches_lowercase_bloom_sizing(tmp_path: Path):
    """Uppercase HOST.FA.GZ must produce an identical host Bloom filter and FPR to host.fa.gz."""
    bin_p = str(littoral.get_binary())
    g1 = _make_seq(40_000, 41)
    # 8 Mb host exceeds the 1 MiB minimum Bloom floor so 4x gzip scaling changes n_blocks on main
    host = _make_seq(8_000_000, 42)
    (tmp_path / "g1.fa").write_text(f">g1\n{g1}\n")
    # Keep lowercase and uppercase copies in separate directories so case-insensitive APFS (macOS) works.
    lo_dir = tmp_path / "lo"
    hi_dir = tmp_path / "hi"
    lo_dir.mkdir()
    hi_dir.mkdir()
    host_lo = lo_dir / "host.fa.gz"
    host_hi = hi_dir / "HOST.FA.GZ"
    with gzip.open(host_lo, "wt", compresslevel=1) as f:
        f.write(f">h1\n{host}\n")
    shutil.copyfile(host_lo, host_hi)
    (tmp_path / "m.tsv").write_text(
        "genome_id\tpath\ttaxid\tspecies_taxid\tgenus_taxid\tfamily_taxid\tgroup\tgenome_bp\torganism_name\n"
        f"g1\t{tmp_path/'g1.fa'}\t1001\t1001\t100\t10\tbacteria\t{len(g1)}\tTest sp\n"
    )
    (tmp_path / "t.tsv").write_text(
        "taxid\tparent_taxid\trank\tname\n"
        "1\t1\tno rank\troot\n10\t1\tfamily\tF\n100\t10\tgenus\tG\n1001\t100\tspecies\tTest sp\n"
    )
    idx_lo = tmp_path / "lo.lit"
    idx_hi = tmp_path / "hi.lit"
    subprocess.run(
        [bin_p, "build", "--manifest", str(tmp_path / "m.tsv"), "--taxonomy", str(tmp_path / "t.tsv"),
         "--host", str(host_lo), "--out", str(idx_lo), "--threads", "4"],
        check=True,
    )
    subprocess.run(
        [bin_p, "build", "--manifest", str(tmp_path / "m.tsv"), "--taxonomy", str(tmp_path / "t.tsv"),
         "--host", str(host_hi), "--out", str(idx_hi), "--threads", "4"],
        check=True,
    )
    assert idx_lo.read_bytes() == idx_hi.read_bytes()
    assert _read_index_meta(idx_lo)["host_fpr"] == _read_index_meta(idx_hi)["host_fpr"]
