#!/usr/bin/env python
"""Download BeyondArena dataset files with SHA-256 verification.

IEEE-CIS is non-commercial and must not be redistributed; this script fetches it
from the public Hugging Face mirror of BeyondArena (TabArena/BeyondArena) into
data/raw/, which is gitignored. If a local copy already exists and matches the
pinned checksum, nothing is downloaded.

Usage:
  python scripts/download_data.py --dataset ieee_cis
  python scripts/download_data.py --dataset ieee_cis --from-local /path/to/ieee.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_BASE = "https://huggingface.co/datasets/TabArena/BeyondArena/resolve/main"

DATASETS = {
    "ieee_cis": {
        "dir": "data/raw/ieee_fraud_detection",
        "files": {
            "dataset.parquet": {
                "remote": "ieee_fraud_detection/019db516-2f8e-7e50-a8c4-f1c57754f52c/dataset.parquet",
                "sha256": "22d1ab229422a9e3e9be460baa7b9198f98fbb7ce13271603c505d6a515bb3da",
            },
        },
        "meta": [
            "ieee_fraud_detection/019db516-2f8e-7e50-a8c4-f1c57754f52c/experiment_metadata.predictive-ml-splits-mold-v1.json",
            "ieee_fraud_detection/019db516-2f8e-7e50-a8c4-f1c57754f52c/dtypes.json",
            "ieee_fraud_detection/019db516-2f8e-7e50-a8c4-f1c57754f52c/task_metadata.predictive-ml-task-mold-v1.json",
            "ieee_fraud_detection/019db516-2f8e-7e50-a8c4-f1c57754f52c/dataset_metadata.dataset-mold-v1.json",
        ],
    },
}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "tfm-oot-reliability/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ieee_cis", choices=sorted(DATASETS))
    ap.add_argument("--from-local", type=Path, default=None,
                    help="copy an existing local parquet instead of downloading (still checksum-verified)")
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    out_dir = ROOT / spec["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    ok = True
    for name, info in spec["files"].items():
        dest = out_dir / name
        if dest.exists() and sha256_of(dest) == info["sha256"]:
            status = "present_verified"
        elif args.from_local is not None:
            shutil.copyfile(args.from_local, dest)
            status = "copied_local"
        else:
            fetch(f"{HF_BASE}/{info['remote']}", dest)
            status = "downloaded"
        digest = sha256_of(dest)
        verified = digest == info["sha256"]
        ok &= verified
        report[name] = {"status": status, "sha256": digest, "expected": info["sha256"], "verified": verified,
                        "bytes": dest.stat().st_size}
        print(f"{name}: {status} sha256={digest} verified={verified}")
    for remote in spec["meta"]:
        dest = out_dir / "meta" / Path(remote).name
        if not dest.exists():
            fetch(f"{HF_BASE}/{remote}", dest)
        report[dest.name] = {"sha256": sha256_of(dest)}
    (out_dir / "checksums.json").write_text(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
