"""Check extracted checkpoint bytes against the frozen manuscript manifest."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "metadata"


def verify(root, dataset):
    manifest = (METADATA / "checkpoints.json").read_bytes()
    digest = (METADATA / "checkpoints.sha256").read_text().split()[0]
    if hashlib.sha256(manifest).hexdigest() != digest:
        raise ValueError("Frozen manifest digest does not match")
    jobs = json.loads(manifest)["jobs"]
    count = 0
    for job in jobs:
        if dataset is not None and job["dataset"] != dataset:
            continue
        for kind in ("best", "last"):
            path = root / job[kind + "_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != job[kind + "_sha256"]:
                raise ValueError(f"Checkpoint hash does not match: {path}")
            count += 1
    if not count:
        raise ValueError(f"No checkpoints for {dataset}")
    return count


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--dataset", help="limit verification to one extracted dataset")
    args = parser.parse_args()
    print(f"Verified {verify(args.checkpoints, args.dataset)} checkpoint files")
