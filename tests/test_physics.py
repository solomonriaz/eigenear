import numpy as np
from numpy.testing import assert_allclose

from eigenear import physics as p


def test_circle_matches_analytic_bessel_roots():
    # Positive zeros J0, J1 (twice), J2 (twice), J0, J3 (twice).
    expected = [
        2.4048255577,
        3.8317059702,
        3.8317059702,
        5.1356223018,
        5.1356223018,
        5.5200781103,
        6.3801618959,
        6.3801618959,
    ]
    eigenvalues = np.linalg.eigvalsh(p.matrix(np.zeros(p.DIM)))
    assert_allclose(1 / np.sqrt(eigenvalues[::-1][:8]), expected, atol=1e-9, rtol=0)


def test_derivative_lower_bound_holds_between_grid_points():
    x = p.project(np.random.default_rng(77).normal(size=(50, p.DIM)))
    theta = np.arange(4096) * (2 * np.pi / 4096)
    dense = (np.exp(1j * np.outer(p.POWERS, theta)) * p.PHASE[:, None]).real
    assert (1 + x @ dense).min() >= 1 - p.LIMIT
    assert_allclose(p.project(x), x, atol=1e-14)


def test_reflection_preserves_pitches():
    x = p.sample(5, 7)
    mirrored = x.copy()
    mirrored[:, 2::2] *= -1
    assert_allclose(p.spectrum(x), p.spectrum(mirrored), atol=1e-8)


def test_ritz_frequencies_decrease_as_basis_grows():
    x = p.sample(4, 8)

    def frequencies(c):
        return 1 / np.sqrt(np.linalg.eigvalsh(p.matrix(x, c))[:, ::-1][:, : p.MODES])

    assert (frequencies(21) <= frequencies(13) + 1e-10).all()


def test_linearization_against_central_differences():
    x = p.sample(3, 2)
    values, jac = p.linearize(x)
    delta = np.eye(p.DIM) * 1e-6
    finite = (p.spectrum(x[:, None] + delta) - p.spectrum(x[:, None] - delta)) / 2e-6
    assert_allclose(jac, finite.swapaxes(1, 2), atol=2e-5)
    assert_allclose(values, p.spectrum(x), atol=1e-8)
