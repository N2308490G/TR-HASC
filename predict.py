"""Forecast from a released TR-HASC checkpoint on a user-supplied history."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models import build

ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "metadata" / "calibration.json"
MANIFEST = ROOT / "metadata" / "checkpoints.json"
CHECKPOINTS = ROOT / "checkpoints"


def load_model(dataset, variant, seed, checkpoints):
    calibration = json.loads(CALIBRATION.read_text())[dataset]
    jobs = json.loads(MANIFEST.read_text())["jobs"]
    job = next((record for record in jobs if
                (record["dataset"], record["variant"], record["seed"]) == (dataset, variant, seed)), None)
    if job is None:
        raise ValueError(f"No frozen checkpoint for {dataset}, {variant}, seed {seed}")
    path = checkpoints / job["best_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != job["best_sha256"]:
        raise ValueError(f"Checkpoint hash does not match the manifest: {path}")
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if weights["epoch"] != job["selected_epoch"]:
        raise ValueError(f"Checkpoint epoch does not match the manifest: {path}")
    model = build(variant, *calibration["input_dimensions"], calibration["channel_mean_train"][0],
                  calibration["channel_std_train"][0], calibration["log_flow_mean_train"],
                  calibration["log_flow_std_train"])
    model.load_state_dict(weights["model"], strict=True)
    return model.eval(), calibration


@torch.inference_mode()
def forecast(model, raw, calibration, first_index):
    """Map physical histories [B, 12, N, C] to physical forecasts [B, 12, N]."""
    nodes, channels = calibration["input_dimensions"]
    if raw.ndim != 4 or raw.shape[1:] != (12, nodes, channels) or raw.shape[0] == 0:
        raise ValueError(f"Expected a nonempty [B, 12, {nodes}, {channels}] input")
    if first_index < 0 or first_index > np.iinfo(np.int64).max - 11:
        raise ValueError("The first index must be a nonnegative array-relative timestamp")
    raw = raw.astype(np.dtype(calibration["dtype"]), copy=False)
    if not np.isfinite(raw).all():
        raise ValueError("The history must contain finite observations")
    mean = np.asarray(calibration["channel_mean_train"], dtype=raw.dtype)
    std = np.asarray(calibration["channel_std_train"], dtype=raw.dtype)
    x = torch.from_numpy(((raw - mean) / std).astype(np.float32))
    idx = torch.arange(12, dtype=torch.long) + first_index
    time = torch.stack(((idx // 288) % 7, idx % 288), dim=-1)
    standardized = model(x, time.unsqueeze(0).expand(len(x), -1, -1))
    physical = standardized * float(std[0]) + float(mean[0])
    if not torch.isfinite(physical).all():
        raise FloatingPointError("Nonfinite prediction")
    return physical.numpy()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(json.loads(CALIBRATION.read_text())), required=True)
    parser.add_argument("--variant", default="log_enc_asym")
    parser.add_argument("--seed", type=int, choices=range(20260924, 20260929), default=20260924)
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS,
                        help="directory containing extracted formal_runs/")
    history = parser.add_mutually_exclusive_group(required=True)
    history.add_argument("--input", type=Path, help="physical history as a .npy array")
    history.add_argument("--smoke", action="store_true", help="exercise a deterministic synthetic history")
    parser.add_argument("--first-index", type=int, default=0,
                        help="array-relative timestamp of the first history step, shared by all batch items")
    parser.add_argument("--output", type=Path, help="new .npy file for the physical forecast")
    args = parser.parse_args()
    if args.input and not args.output:
        parser.error("--input requires --output")
    torch.set_num_threads(1)
    model, cal = load_model(args.dataset, args.variant, args.seed, args.checkpoints)
    if args.smoke:
        nodes, channels = cal["input_dimensions"]
        raw = np.broadcast_to(np.asarray(cal["channel_mean_train"]), (1, 12, nodes, channels))
    else:
        raw = np.load(args.input, allow_pickle=False)
        if not isinstance(raw, np.ndarray):
            raise ValueError("Provide a single .npy history array")
    pred = forecast(model, raw, cal, args.first_index)
    if args.output:
        with args.output.open("xb") as f:
            np.save(f, pred, allow_pickle=False)
    print(f"{args.dataset} {args.variant} seed {args.seed}: finite forecast {pred.shape}")


if __name__ == "__main__":
    main()
