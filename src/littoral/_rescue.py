"""Optional translated novel-pathogen rescue handoff via PARALLAX."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Union


def rescue_unclassified(
    unclassified_fastq: Union[str, Path],
    protein_db: Union[str, Path],
    out_tsv: Union[str, Path],
    device: str = "auto",
    model_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, object]:
    """Run optional translated `parallax blastx` on LITTORAL's unclassified FASTQ."""
    exe = shutil.which("parallax")
    if not exe:
        raise RuntimeError(
            "Optional dependency `parallax` not found on PATH. "
            "Install `parallax-align` to enable translated novel-pathogen rescue."
        )
    q = Path(unclassified_fastq)
    db = Path(protein_db)
    out = Path(out_tsv)
    if not q.is_file():
        raise FileNotFoundError(f"Unclassified FASTQ not found: {q}")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "blastx", "-q", str(q), "-d", str(db), "-o", str(out), "--device", str(device)]
    if model_dir is not None:
        cmd += ["--model-dir", str(model_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"parallax blastx failed (rc={proc.returncode}):\n{proc.stderr}")
    n_hits = 0
    if out.is_file():
        with open(out, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    n_hits += 1
    return {"out_tsv": str(out), "returncode": proc.returncode, "n_hits": n_hits}
