"""Paired inverse-design benchmark. No test case is used for training or selection."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial import cKDTree

from . import physics as p
from .inverse import STEPS, propose, read_model, refine

METHODS = ("random", "nearest", "supervised", "spectral")
REFERENCE_CUTOFF = 21.0


def summarize(errors):
    return {
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "p95": float(np.quantile(errors, 0.95)),
        "below_one_cent": float(np.mean(errors < 1)),
    }


def paired(a, b, seed):
    """Mean per-target improvement over a baseline, with paired bootstrap CI."""
    rng = np.random.default_rng(seed)
    diffs = a - b
    resampled = diffs[rng.integers(0, len(a), (2000, len(a)))].mean(1)
    return {
        "mean_delta": float(diffs.mean()),
        "ci95": np.quantile(resampled, [0.025, 0.975]).tolist(),
    }


def evaluate(train, networks, seed, n, low, high, check):
    x, y = p.dataset(n, seed, low, high)
    bank, pitches = train
    nearest = cKDTree(pitches).query(y, 3)[1]
    starts = {
        "random": p.sample(n * 3, seed + 10_000).reshape(n, 3, -1),
        "nearest": bank[nearest],
        "supervised": propose(networks["supervised"], y),
        "spectral": propose(networks["spectral"], y),
    }
    metrics = {"targets": n, "seed": seed, "deformation": [low, high], "methods": {}}
    reference = p.spectrum(x[:check], REFERENCE_CUTOFF)
    metrics["simulator_disagreement"] = summarize(
        np.sqrt(np.mean((reference - y[:check]) ** 2, 1))
    )
    histories = {}
    for name, batch in starts.items():
        designs, traces = [], []
        for i in range(0, n, 64):
            z, h = refine(y[i : i + 64], batch[i : i + 64])
            designs.append(z[np.arange(len(z)), h[:, :, -1].argmin(1)])
            traces.append(h.min(1))
        best = np.concatenate(designs)
        history = np.concatenate(traces)
        histories[name] = history
        # Re-evaluate both objects at higher resolution. Selection remains
        # entirely at the original resolution, including which head wins.
        delta = p.spectrum(best[:check], REFERENCE_CUTOFF) - reference
        metrics["methods"][name] = {
            "starts": batch.shape[1],
            "rms_cents_by_step": [summarize(column) for column in history.T],
            "rescored_rms_cents": summarize(np.sqrt(np.mean(delta**2, axis=1))),
        }
        print(
            seed,
            name,
            np.round(history.mean(0), 4),
            "rescore",
            round(np.linalg.norm(delta, axis=1).mean() / np.sqrt(7), 3),
            flush=True,
        )
    metrics["nearest_minus_spectral"] = [
        paired(a, b, seed)
        for a, b in zip(histories["nearest"].T, histories["spectral"].T, strict=True)
    ]
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="docs/model.json")
    cli.add_argument("--supervised", default="results/supervised.json")
    cli.add_argument("--output", default="results/benchmark.json")
    cli.add_argument("--size", type=int, default=1024)
    args = cli.parse_args()
    if args.size < 1:
        cli.error("size must be positive")
    train = p.dataset(50_000, 101)
    nets = {
        "supervised": read_model(args.supervised),
        "spectral": read_model(args.model),
    }
    check = min(256, args.size)
    results = {
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "arch": platform.machine(),
        },
        "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
        "train_size": len(train[0]),
        "steps": STEPS,
        "basis_size": len(p.basis(p.CUTOFF)),
        "check_size": check,
        "check_basis_size": len(p.basis(REFERENCE_CUTOFF)),
    }
    for name, seed, low, high in (
        ("test", 2001, 0.25, 0.9),
        ("shift", 2002, 0.90, 0.94),
    ):
        results[name] = evaluate(train, nets, seed, args.size, low, high, check)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
