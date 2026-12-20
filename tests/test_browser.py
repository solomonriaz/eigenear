import json
import shutil
import subprocess

import numpy as np
import pytest
from numpy.testing import assert_allclose

from eigenear import physics as p
from eigenear.inverse import design, read_model


@pytest.mark.skipif(
    not shutil.which("node"), reason="Node.js needed for browser parity"
)
def test_browser_and_python_end_to_end():
    x = p.sample(10, 470, low=0.25, high=0.94)
    data = subprocess.check_output(
        ["node", "tests/browser.mjs"], input=json.dumps(x.tolist()).encode()
    )
    model = read_model("docs/model.json")
    for shape, js in zip(x, json.loads(data), strict=True):
        target, jac = p.linearize(shape)
        hz = np.r_[1, 2 ** (target / 1200)]
        candidates, history = design(model, hz)
        assert_allclose(js["pitches"], target, atol=1e-8)
        assert_allclose(js["jacobian"], jac, atol=1e-7)
        assert_allclose(js["designs"], candidates, atol=1e-7)
        assert_allclose(js["histories"], history, atol=1e-7)
