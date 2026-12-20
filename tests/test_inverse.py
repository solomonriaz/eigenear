import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.io.wavfile import read

from eigenear import physics as p
from eigenear.inverse import design, propose, read_model, refine

MODEL = Path("docs/model.json")
NET = read_model(MODEL)


def test_refinement_retains_best_point():
    _, y = p.dataset(24, 66)
    x, trace = refine(y, propose(NET, y))
    assert x.shape == (24, 3, 9)
    assert (np.diff(trace, axis=-1) <= 0).all()
    assert (p.bound(x) <= p.LIMIT + 1e-12).all()
    assert np.median(trace[:, :, -1].min(1)) < 0.25
    actual = np.sqrt(np.mean((p.spectrum(x) - y[:, None]) ** 2, 2))
    assert_allclose(trace[:, :, -1], actual, atol=1e-8)


def test_transposition_invariance():
    hz = np.array([196, 278, 329, 379, 411, 460, 492, 531])
    x, history = design(NET, hz)
    assert_allclose(design(NET, hz * 2)[0], x)
    assert np.all(np.diff(history[:, -1]) >= 0)


@pytest.mark.parametrize(
    "hz", [[1] * 7, [-1] * 8, [0] * 8, [1, 2, 4, 3, 5, 6, 7, 8], [float("nan")] * 8]
)
def test_reject_invalid_frequencies(hz):
    with pytest.raises(ValueError):
        design(NET, hz)


def test_model_matches_published_benchmark():
    report = json.loads(Path("results/benchmark.json").read_text())
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == report["model_sha256"]


def test_cli(tmp_path):
    data = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "eigenear",
            "196",
            "278",
            "329",
            "379",
            "411",
            "460",
            "492",
            "531",
            "--out",
            str(tmp_path),
        ]
    )
    assert len(json.loads(data)) == 3
    rate, samples = read(tmp_path / "comparison.wav")
    assert rate == 44100 and len(samples) == 3 * rate
    assert max(abs(samples)) > 1000
    assert "<polygon " in (tmp_path / "outline.svg").read_text()
