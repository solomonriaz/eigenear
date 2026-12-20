"""Design a drumhead for eight ascending modal frequencies (Hz)."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write

from . import physics as p
from .inverse import design, read_model


def synthesize(pitches, rate=44100):
    t = np.arange(int(1.5 * rate)) / rate
    signal = np.zeros_like(t)
    for i, hz in enumerate(pitches):
        gain = 0.18 / (1 + 0.38 * i)
        duration = 1.35 / (1 + 0.12 * i)
        envelope = np.minimum(t / 0.003, 1) * np.exp(
            np.log(1e-5 / gain) * np.maximum(0, t - 0.003) / (duration - 0.003)
        )
        signal += gain * envelope * np.sin(2 * np.pi * hz * t)
    return (signal * 32767).astype(np.int16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hz", type=float, nargs=8, metavar="Hz")
    parser.add_argument("--model", type=Path, default=Path("docs/model.json"))
    parser.add_argument(
        "--out", type=Path, help="write the best outline and an A/B WAV here"
    )
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("model file missing. Run from the repository root or pass --model")
    model = read_model(args.model)
    try:
        x, errors = design(model, args.hz)
    except ValueError as exc:
        parser.error(str(exc))
    hz = args.hz[0] * np.exp2(np.column_stack([np.zeros(len(x)), p.spectrum(x)]) / 1200)
    if args.out:
        if max(hz[0, -1], args.hz[-1]) >= 22050:
            parser.error("audio export requires frequencies below 22050 Hz")
        args.out.mkdir(parents=True, exist_ok=True)
        z = p.deform(x[0], np.exp(1j * np.linspace(0, 2 * np.pi, 513)))
        points = " ".join(f"{v.real:.6f},{-v.imag:.6f}" for v in z)
        radius = max(abs(z)) * 1.05
        (args.out / "outline.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-radius} {-radius} {2 * radius} {2 * radius}">'
            f'<polygon points="{points}" fill="#a89aff"/></svg>\n'
        )
        audio = np.concatenate([synthesize(args.hz), synthesize(hz[0])])
        write(args.out / "comparison.wav", 44100, audio)
    print(
        json.dumps(
            [
                {"coefficients": a.tolist(), "hz": b.tolist(), "rms_cents": r.tolist()}
                for a, b, r in zip(x, hz, errors, strict=True)
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
