"""Pack the model and the preintegrated solver for the browser."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import jv

from . import physics as p
from .inverse import DAMPING, MAX_MOVE, STEPS, read_model


def write_model(source, output):
    """Round-trip float32 parameters as short decimal literals in plain JSON."""
    model = read_model(source)
    for layer in model["layers"]:
        for key in ("w", "b"):
            layer[key] = np.asarray(layer[key], dtype=np.float32).astype(str).tolist()
            layer[key] = np.asarray(layer[key], dtype=float).tolist()
    Path(output).write_text(json.dumps(model, separators=(",", ":")) + "\n")


def export_solver(output):
    matrices = p.kernel()
    n = matrices.shape[1]
    # Store just the nonzero upper triangle for each polynomial term.
    block, row, col = np.nonzero(np.triu(matrices))
    modes = p.basis(p.CUTOFF)
    r = np.linspace(0, 1, 129)
    tables = []
    for j, m, sine in modes:
        norm = np.sqrt(np.pi if m == 0 else np.pi / 2) * j * abs(jv(m + 1, j))
        tables.append([m, int(sine), (jv(m, j * r) / norm).round(9).tolist()])
    payload = {
        "n": n,
        "row": p.ROW.tolist(),
        "col": p.COL.tolist(),
        "block": block.tolist(),
        "index": (row * n + col).tolist(),
        "data": matrices[block, row, col].tolist(),
        "radial": tables,
        "powers": p.POWERS.tolist(),
        "angles": p.N_ANGLES,
        "limit": p.LIMIT,
        "damping": DAMPING,
        "maxMove": MAX_MOVE,
        "steps": STEPS,
    }
    Path(output).write_text(json.dumps(payload, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--src", default="build")
    args = cli.parse_args()
    write_model(Path(args.src) / "model.json", "docs/model.json")
    write_model(Path(args.src) / "supervised.json", "results/supervised.json")
    export_solver("docs/solver.json")
