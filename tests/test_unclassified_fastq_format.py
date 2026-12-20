"""Regression tests for preserving FASTQ format in unclassified.fastq.gz on empty mates."""
from __future__ import annotations

import gzip
import random
import subprocess
from pathlib import Path

import littoral


def _make_seq(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choices("ACGT", k=n))


def test_unclassified_fastq_preserves_format_for_empty_mate(tmp_path: Path):
    """When a paired-end FASTQ read has an empty mate, unclassified.fastq.gz must stay valid FASTQ."""
    bin_p = str(littoral.get_binary())
    g1 = _make_seq(40_000, 51)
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

    u1 = _make_seq(150, 52)
    u2 = _make_seq(150, 53)
    r1 = tmp_path / "r1.fq"
    r2 = tmp_path / "r2.fq"
    # Pair 1 has an empty R2 mate; Pair 2 has an empty R1 mate.
    r1.write_text(f"@u1/1\n{u1}\n+\n{'I'*150}\n@u2/1\n\n+\n\n")
    r2.write_text(f"@u1/2\n\n+\n\n@u2/2\n{u2}\n+\n{'I'*150}\n")

    for threads in (1, 2):
        od = tmp_path / f"out_t{threads}"
        sm = littoral.profile(idx, r1, od, r2=r2, threads=threads, emit_unclassified=True)
        assert sm["n_reads_unclassified"] == 2
        uncls = od / "unclassified.fastq.gz"
        dec = gzip.decompress(uncls.read_bytes()).decode("ascii")
        lines = dec.splitlines()
        assert len(lines) == 16, f"Expected 4 FASTQ records (16 lines), got {len(lines)}: {dec!r}"
        for k in range(0, 16, 4):
            assert lines[k].startswith("@"), f"Record {k//4} header corrupted: {lines[k]!r}"
            assert lines[k + 2] == "+"
            assert len(lines[k + 1]) == len(lines[k + 3])

        # Downstream round-trip: littoral itself must parse unclassified.fastq.gz cleanly.
        re_sm = littoral.profile(idx, uncls, tmp_path / f"re_t{threads}", threads=1)
        assert re_sm["n_reads_input"] == 4

    # Positive control: FASTA input still emits valid FASTA records.
    fa1 = tmp_path / "u1.fa"
    fa2 = tmp_path / "u2.fa"
    fa1.write_text(f">f1/1\n{u1}\n")
    fa2.write_text(">f1/2\n\n")
    od_fa = tmp_path / "out_fa"
    littoral.profile(idx, fa1, od_fa, r2=fa2, threads=1, emit_unclassified=True)
    dec_fa = gzip.decompress((od_fa / "unclassified.fastq.gz").read_bytes()).decode("ascii")
    assert dec_fa.startswith(">f1/1\n") and "\n>f1/2\n" in dec_fa
