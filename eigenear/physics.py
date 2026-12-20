"""A differentiable Rayleigh–Ritz solver on conformally deformed disks."""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jn_zeros, jv

# f'(z) = 1 + x[0] z² + (x[1] + i x[2]) z³ + ... . Fix the z² phase.
POWERS = np.array([2, 3, 3, 4, 4, 5, 5, 6, 6])
PHASE = np.array([1, 1, 1j, 1, 1j, 1, 1j, 1, 1j])
DIM = len(POWERS)
ROW, COL = np.triu_indices(DIM + 1)
MODES = 8
CUTOFF = 13.0
N_ANGLES = 128
ANGLES = 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES
GRID = (PHASE * np.exp(1j * np.outer(ANGLES, POWERS))).real
CURVATURE = 0.5 * (np.pi * POWERS / N_ANGLES) ** 2
LIMIT = 0.94
CENTS = 600 / np.log(2.0)  # Convert log ratios of squared frequencies.


def bound(x):
    """Upper bound on max(1 - Re f') by Taylor expansion around its maximizer."""
    x = np.asarray(x)
    return -(x @ GRID.T).min(axis=-1) + np.abs(x) @ CURVATURE


def project(x):
    """Keep Re f' >= 0.06 throughout the disk, hence f is injective."""
    x = np.asarray(x)
    return x / np.maximum(1.0, bound(x) / LIMIT)[..., None]


def sample(n, seed, low=0.25, high=0.9):
    """Random directions in coefficient space with a controlled deformation."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, DIM)) * (2 / POWERS) ** 0.85
    # Rotations and reflections leave frequencies unchanged.
    x[:, :3] = np.abs(x[:, :3])
    return x * (rng.uniform(low, high, n) / bound(x))[:, None]


def deform(x, z):
    """Integrate f' to map points in the unit disk into physical space."""
    z = np.asarray(z, dtype=complex)
    y = z.copy()
    for a, k, p in zip(x, POWERS, PHASE, strict=True):
        y += a * p * z ** (k + 1) / (k + 1)
    return y


def basis(cutoff):
    """Disk modes (radial wavenumber, angular order, sine flag). Keep whole pairs."""
    modes = []
    for m in range(int(cutoff)):
        for j in jn_zeros(m, int(cutoff / np.pi) + 1):
            if j <= cutoff:
                modes.append((float(j), m, False))
                if m:
                    modes.append((float(j), m, True))
    return sorted(modes)


@lru_cache(maxsize=4)
def kernel(cutoff=CUTOFF):
    """Return 55 symmetric matrices for the quadratic dependence on [1,x].

    In disk coordinates the stiffness is the identity after normalising
    each Bessel mode by its gradient norm. The mass gains the weight |f'|².
    Its largest eigenvalues are the reciprocals of the lowest λ on f(disk).
    """
    modes = basis(cutoff)
    j, m, sine = np.array(modes).T
    # Radial Gauss–Legendre quadrature, periodic trapezoid for the angular
    # factors. Angular bandwidth of any product is at most 2*max(m) + 6.
    s, w = leggauss(max(48, int(2 * cutoff)))
    r, w = (1 + s) / 2, w * (1 + s) / 4
    norm = np.sqrt(np.where(m == 0, np.pi, np.pi / 2)) * j * np.abs(jv(m + 1, j))
    radial = jv(m, np.outer(r, j)) / norm
    n = 2 * int(m.max()) + 2 * max(POWERS) + 1
    theta = 2 * np.pi * np.arange(n) / n
    t = np.outer(theta, m)
    angular = np.where(sine, np.sin(t), np.cos(t))
    powers = np.r_[0, POWERS]
    unit = np.r_[1, PHASE] * np.exp(1j * np.outer(theta, powers))
    terms = []
    for a, b in zip(ROW, COL, strict=True):
        weights = w * r ** (powers[a] + powers[b])
        trig = (unit[:, a] * unit[:, b].conj()).real * (2 * np.pi / n)
        rad = (radial.T * weights) @ radial
        ang = (angular.T * trig) @ angular
        terms.append((1 if a == b else 2) * rad * ang)
    matrices = np.array(terms)
    matrices[np.abs(matrices) < 1e-15] = 0
    return matrices


def terms(x):
    """Distinct pairwise products of [1, x]."""
    x = np.asarray(x)
    v = np.concatenate((np.ones((*x.shape[:-1], 1)), x), axis=-1)
    return v[..., ROW] * v[..., COL]


def matrix(x, cutoff=CUTOFF):
    k = kernel(cutoff)
    q = terms(x)
    return (q @ k.reshape(len(k), -1)).reshape(*q.shape[:-1], *k.shape[1:])


def intervals(e):
    """Largest eigenvalues first. Return ascending pitch intervals in cents."""
    return CENTS * np.log(e[..., :1] / e[..., 1:MODES])


def spectrum(x, cutoff=CUTOFF):
    return intervals(np.linalg.eigvalsh(matrix(x, cutoff))[..., ::-1])


def linearize(x, cutoff=CUTOFF):
    """Spectrum and its Jacobian by first-order eigenvalue perturbation.

    Assumes simple eigenvalues. Ties such as the exact circle have no unique
    derivative, so inverse design starts from asymmetric proposals.
    """
    e, u = np.linalg.eigh(matrix(x, cutoff))
    e, u = e[..., : -MODES - 1 : -1], u[..., :, : -MODES - 1 : -1]
    u = u.swapaxes(-2, -1)
    outer = (u[..., :, :, None] * u[..., :, None, :]).reshape(*e.shape, -1)
    k = kernel(cutoff)
    dlog = (outer @ k.reshape(len(k), -1).T) / e[..., None]
    v = np.concatenate((np.ones((*x.shape[:-1], 1)), x), axis=-1)
    dq = v[..., ROW, None] * np.eye(DIM + 1)[COL, 1:]
    dq += v[..., COL, None] * np.eye(DIM + 1)[ROW, 1:]
    jac = dlog @ dq
    return intervals(e), CENTS * (jac[..., :1, :] - jac[..., 1:, :])


def dataset(n, seed, low=0.25, high=0.9, cutoff=CUTOFF):
    x = sample(n, seed, low, high)
    y = np.concatenate(
        [spectrum(block, cutoff) for block in np.array_split(x, (n + 511) // 512)]
    )
    return x, y
