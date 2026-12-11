"""The DR4 external-calibration pseudo-inverse, as an independent reference.

``f = H c`` with ``H = (P^T P + eps I)^-1 P^T`` minimises
``|P f - c|^2 + eps |f|^2``.  The implementation evaluates that through the SVD
of ``P`` instead of forming ``P^T P``, because ``P`` has a condition number of
~1e9 and squaring it costs half the double-precision digits.  These tests pin
the two forms to each other, and pin the property that matters for the
comparison in the panels: ``H`` depends on the operator and the weight only,
never on a star's covariance.
"""

from __future__ import annotations

import numpy as np
import pytest

from ssm.starplot import (
    FLUX_UNIT_W_M2_NM,
    TIKHONOV_EPS_DEFAULT,
    tikhonov_inverse,
    tikhonov_reconstruct,
)


def _operator(seed=0, n_coeff=6, n_points=9):
    """A synthetic operator whose model-unit response is of order one."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n_coeff, n_points)) / FLUX_UNIT_W_M2_NM
    offset = rng.normal(size=n_coeff)
    lam = np.linspace(4000.0, 9000.0, n_points)
    return matrix, offset, lam


def _packed_diagonal(sigma):
    rows, cols = np.tril_indices(sigma.size)
    return np.where(rows == cols, sigma[rows], 0.0)


def test_inverse_satisfies_the_normal_equations():
    """``(P^T P + eps I) H = P^T``, with the model flux unit folded in."""
    operator = _operator()
    matrix = operator[0] * FLUX_UNIT_W_M2_NM
    for eps in (0.017, 0.042, 1.0):
        inverse = tikhonov_inverse(operator, eps)
        lhs = (matrix.T @ matrix + eps * np.eye(matrix.shape[1])) @ inverse
        assert np.allclose(lhs, matrix.T, rtol=1e-10, atol=1e-10 * np.abs(lhs).max())


def test_solution_is_the_minimiser():
    """Perturbing ``H c`` in any direction raises the Tikhonov objective."""
    operator = _operator(seed=1)
    matrix = operator[0] * FLUX_UNIT_W_M2_NM
    rng = np.random.default_rng(2)
    coefficients = rng.normal(size=matrix.shape[0])
    eps = 0.042

    solved = tikhonov_inverse(operator, eps) @ coefficients

    def objective(flux):
        residual = matrix @ flux - coefficients
        return float(residual @ residual + eps * (flux @ flux))

    reference = objective(solved)
    for _ in range(20):
        step = rng.normal(size=matrix.shape[1])
        step *= 1e-3 * np.linalg.norm(solved) / np.linalg.norm(step)
        assert objective(solved + step) > reference
        assert objective(solved - step) > reference


def test_weight_suppresses_the_inverse_variance():
    """A larger weight shrinks the solution: that is the bias the paper accepts."""
    operator = _operator(seed=3)
    coefficients = np.ones(operator[0].shape[0])
    weak = tikhonov_inverse(operator, 1e-6) @ coefficients
    strong = tikhonov_inverse(operator, 1e3) @ coefficients
    assert np.linalg.norm(strong) < np.linalg.norm(weak)


def test_defaults_are_the_published_weights():
    assert TIKHONOV_EPS_DEFAULT == {"bp": 0.017, "rp": 0.042}


def test_different_operators_do_not_share_an_inverse():
    """The cache is keyed on the operator's contents, not on its shape or name."""
    first = _operator(seed=10)
    second = _operator(seed=11)
    assert first[0].shape == second[0].shape
    assert not np.allclose(
        tikhonov_inverse(first, 0.042),
        tikhonov_inverse(second, 0.042),
    )


def test_covariance_does_not_change_the_curve_only_its_chi2():
    """The point of the construction: one fixed matrix, whatever the star is."""
    operator = _operator(seed=4)
    coefficients = np.linspace(1.0, 2.0, operator[0].shape[0])

    tight = _packed_diagonal(np.full(coefficients.size, 0.01))
    loose = _packed_diagonal(np.full(coefficients.size, 0.10))

    first = tikhonov_reconstruct(coefficients, tight, operator, eps=0.042, label="test")
    second = tikhonov_reconstruct(coefficients, loose, operator, eps=0.042, label="test")

    assert np.allclose(first.flux, second.flux, rtol=0, atol=0)
    # Ten times the uncertainty is one hundredth of the chi2.
    assert first.chi2 == pytest.approx(100.0 * second.chi2, rel=1e-8)


def test_chi2_matches_a_direct_computation():
    operator = _operator(seed=5)
    coefficients = np.linspace(1.0, 2.0, operator[0].shape[0])
    packed = _packed_diagonal(np.full(coefficients.size, 0.05))

    rec = tikhonov_reconstruct(coefficients, packed, operator, eps=0.017, label="test")

    residual = operator[0] * FLUX_UNIT_W_M2_NM @ rec.flux - coefficients
    expected = float(np.sum((residual / 0.05) ** 2) / coefficients.size)
    assert rec.chi2 == pytest.approx(expected, rel=1e-10)
    assert rec.mu == 0.017
    assert np.all(np.isnan(rec.sigma))
