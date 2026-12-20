"""Train a small inverse model either on pitch error or on shape labels."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import physics as p

TRAIN_SEED = 101
TRAIN_SIZE = 50_000
VAL_SEED = 102
TRAIN_STEPS = 4000
HEADS = 3
BATCH_SIZE = 64


def make_network(heads=HEADS):
    return nn.Sequential(
        nn.Linear(7, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, heads * p.DIM),
    )


def safe_shapes(raw):
    x = raw.reshape(-1, p.DIM)
    g = torch.as_tensor(p.GRID, dtype=x.dtype)
    c = torch.as_tensor(p.CURVATURE, dtype=x.dtype)
    size = (-x @ g.T).amax(1) + x.abs() @ c
    return x / torch.clamp(size / p.LIMIT, min=1)[:, None], size


def simulate(x, kernel):
    """Autodiff through the batched symmetric eigensolve, in cents."""
    v = torch.cat((torch.ones_like(x[:, :1]), x), 1)
    h = (v[:, p.ROW] * v[:, p.COL]) @ kernel.flatten(1)
    vals = torch.linalg.eigvalsh(h.reshape(-1, *kernel.shape[1:]))
    e = vals[:, -p.MODES :].flip(1)
    return p.CENTS * torch.log(e[:, :1] / e[:, 1:])


def export(net, mean, scale, step, loss):
    return {
        "format": 1,
        "training": loss,
        "step": step,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "layers": [
            {
                "w": layer.weight.detach().numpy().tolist(),
                "b": layer.bias.detach().numpy().tolist(),
            }
            for layer in net
            if isinstance(layer, nn.Linear)
        ],
    }


def fit(x, y, steps=TRAIN_STEPS, loss="spectral", seed=7, output=None):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    heads = HEADS if loss == "spectral" else 1
    net = make_network(heads)
    mean, scale = y.mean(0), y.std(0)
    inputs = torch.Tensor((y - mean) / scale)
    labels = torch.Tensor(x)
    pitches = torch.Tensor(y)
    kernel = torch.Tensor(p.kernel())
    _, val_y = p.dataset(256, VAL_SEED)
    val_inputs = torch.Tensor((val_y - mean) / scale)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.0001
    )
    best, checkpoint = math.inf, None
    t = time.monotonic()
    for step in range(1, steps + 1):
        idx = torch.randint(len(x), (BATCH_SIZE,))
        pred, size = safe_shapes(net(inputs[idx]))
        if loss == "spectral":
            error = (
                simulate(pred, kernel).view(-1, heads, p.MODES - 1) - pitches[idx, None]
            )
            # Each head should work on its own. The second term rewards
            # specialization where the inverse has multiple branches.
            per_head = torch.sqrt(1.0 + error.square().mean(2))
            objective = per_head.mean() + 0.5 * per_head.min(1).values.mean()
            objective += 20 * torch.relu(size - p.LIMIT).square().mean()
        else:
            objective = (pred - labels[idx]).square().mean()
            objective += torch.relu(size - p.LIMIT).square().mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == steps or step == 1:
            with torch.no_grad():
                shapes, _ = safe_shapes(net(val_inputs))
                errors = (
                    simulate(shapes, kernel).view(len(val_y), heads, -1).numpy()
                    - val_y[:, None]
                )
                rms = np.sqrt(np.mean(errors**2, 2))
                score = rms.min(1).mean()
            print(
                f"step {step:4d}   val mean {score:6.3f} cents   "
                f"all heads {rms.mean():6.3f}   {time.monotonic() - t:.1f}s",
                flush=True,
            )
            if score < best:
                best = score
                checkpoint = export(net, mean, scale, step, loss)
                if output:
                    Path(output).parent.mkdir(exist_ok=True, parents=True)
                    Path(output).write_text(
                        json.dumps(checkpoint, separators=(",", ":")) + "\n"
                    )
    return checkpoint


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--size", type=int, default=TRAIN_SIZE)
    cli.add_argument("--steps", type=int, default=TRAIN_STEPS)
    cli.add_argument("--loss", choices=["spectral", "supervised"], default="spectral")
    cli.add_argument("--output", default="build/model.json")
    args = cli.parse_args()
    x, y = p.dataset(args.size, TRAIN_SEED)
    fit(x, y, args.steps, args.loss, output=args.output)


if __name__ == "__main__":
    main()
