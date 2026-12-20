"""Inference and constrained Gauss–Newton search, independent of PyTorch."""

import json
from pathlib import Path

import numpy as np

from . import physics as p

STEPS = 4
DAMPING = 12.0
MAX_MOVE = 0.24


def read_model(path):
    model = json.loads(Path(path).read_text())
    if model["format"] != 1:
        raise ValueError("unsupported model format")
    return model


def propose(model, target):
    """Run the SiLU MLP, returning (..., heads, coefficients)."""
    z = (np.asarray(target) - model["mean"]) / model["scale"]
    for i, layer in enumerate(model["layers"]):
        if i:
            z = z / (1 + np.exp(-np.clip(z, -80, 80)))
        z = z @ np.asarray(layer["w"]).T + layer["b"]
    return p.project(z.reshape(*z.shape[:-1], -1, p.DIM))


def refine(target, initial, steps=STEPS, damping=DAMPING):
    """Refine every candidate independently. Keep the best iterate per head.

    One solve scores the initial point. Each update costs one more solve,
    including rejected steps. Damping is in cents per coefficient unit.
    """
    x = np.asarray(initial, dtype=float)
    target = np.asarray(target, dtype=float)[..., None, :]
    best = np.full(x.shape[:-1], np.inf)
    lam = np.full_like(best, damping)
    best_x = x.copy()
    history = []
    eye = np.eye(p.MODES - 1)
    for iteration in range(steps + 1):
        y, jac = p.linearize(x)
        r = target - y
        error = np.sqrt(np.mean(r * r, axis=-1))
        keep = error < best
        best = np.minimum(best, error)
        best_x = np.where(keep[..., None], x, best_x)
        history.append(best.copy())
        if iteration == steps:
            break
        if iteration:
            lam = np.clip(lam * np.where(keep, 0.6, 3.0), 0.5, 512)
        if not iteration:
            best_r, best_j = r, jac
        else:
            best_r = np.where(keep[..., None], r, best_r)
            best_j = np.where(keep[..., None, None], jac, best_j)
        jt = best_j.swapaxes(-1, -2)
        lhs = best_j @ jt + lam[..., None, None] ** 2 * eye
        delta = (jt @ np.linalg.solve(lhs, best_r[..., None]))[..., 0]
        length = np.linalg.norm(delta, axis=-1, keepdims=True)
        x = p.project(best_x + delta / np.maximum(1, length / MAX_MOVE))
    return best_x, np.stack(history, axis=-1)


def design(model, frequencies, steps=STEPS):
    """Return proposals in order of final spectral RMS, plus error histories."""
    hz = np.asarray(frequencies, dtype=float)
    if (
        hz.shape != (p.MODES,)
        or not np.isfinite(hz).all()
        or hz[0] <= 0
        or (np.diff(hz) < 0).any()
    ):
        raise ValueError(f"expected {p.MODES} ascending, positive frequencies")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    target = 1200 * np.log2(hz[1:] / hz[0])
    x, trace = refine(target, propose(model, target), steps)
    order = np.argsort(trace[:, -1])
    return x[order], trace[order]
