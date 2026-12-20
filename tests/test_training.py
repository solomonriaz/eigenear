import numpy as np
import pytest

from eigenear import physics as p
from eigenear.inverse import propose


def test_spectral_loss_has_correct_gradients():
    torch = pytest.importorskip("torch")
    from eigenear.train import simulate

    x = p.sample(3, 39)
    inputs = torch.tensor(x, requires_grad=True)
    output = simulate(inputs, torch.tensor(p.kernel()))
    output.sum().backward()
    _, jac = p.linearize(x)
    np.testing.assert_allclose(inputs.grad.numpy(), jac.sum(1), atol=1e-7)


def test_tiny_fit_and_export():
    pytest.importorskip("torch")
    from eigenear.train import fit

    x, y = p.dataset(64, 39)
    model = fit(x, y, steps=2)
    assert np.isfinite(propose(model, y)).all()
