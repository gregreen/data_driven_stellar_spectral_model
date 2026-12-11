#!/usr/bin/env python
"""Can a non-negative spectrum reproduce a star's XP coefficients?

The Gauss-Newton iteration converges (see ``xp_gn_convergence.py``), but to
``chi2/n`` ~ 1.8e3, while the unpenalised least-squares floor is ~1e-18.  The
gap has one of two explanations:

  * the least-squares solution needs **negative** flux somewhere, so the floor
    is not admissible under ``f = exp(x) > 0`` and ~1.8e3 is the true
    constrained optimum; or
  * a non-negative solution exists, and Gauss-Newton is stuck in a local
    minimum because the objective is non-convex in ``x``.

The two are easy to tell apart: solve the same whitened problem with
non-negativity enforced, and compare.  Also reported: whether a free constant
offset in coefficient space absorbs the residual, and which coefficients carry
it.

    python scripts/xp_positivity_check.py --kind rp
    python scripts/xp_positivity_check.py --kind rp --floor 0 --jitter 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssm.starplot import (  # noqa: E402
    FLUX_UNIT_W_M2_NM,
    XP_EPS_DEFAULT,
    XP_SLOPE_DEFAULT,
    _first_difference,
    _second_difference,
    star_data,
)
from ssm.xp_data import unpack_lower  # noqa: E402
from ssm.xp_projection import build_or_load_operator  # noqa: E402

JITTER = 1.0e-6
JITTER_ABS = 1.0e-12

#: The stars the panels show, so the numbers here are the ones in the figures.
BRIGHT = (184616, 172376, 19355, 42933)
FAINT = (46811, 168263, 238014, 276016)


def whitened(coefficients, packed, operator, *, use_offset=False,
             floor_relative=1e-8, jitter=JITTER):
    """The whitened, scaled system the kernel solves, as ``(A, b, scale)``."""
    matrix, offset, lam_angstrom = operator
    n_coeff, n_points = matrix.shape
    if not use_offset:
        offset = np.zeros_like(offset)
    factor = unpack_lower(np.asarray(packed, dtype=float)[None, :], n_coeff)[0]
    covariance = factor @ factor.T
    if jitter:
        covariance = covariance + np.diag(
            jitter * np.asarray(coefficients) ** 2 + JITTER_ABS
        )
    values, vectors = np.linalg.eigh(covariance)
    if floor_relative:
        values = np.maximum(values, max(float(values.max()), 1e-300) * floor_relative)
    else:
        values = np.maximum(values, 1e-300)
    whitening = (vectors / np.sqrt(values)).T
    design = whitening @ (matrix * FLUX_UNIT_W_M2_NM)
    target = whitening @ (np.asarray(coefficients, dtype=float) - offset)
    scale = float(np.linalg.norm(design))
    return design / scale, target / scale, scale, n_coeff, n_points


def chi2_of(residual, scale, n_coeff):
    """The panels' ``chi2/n``: the scaled residual restored to data units."""
    return float(residual @ residual * scale * scale / n_coeff)


def converged_solution(a_matrix, b_vector, curvature, slope_op, eps, slope,
                       n_points):
    """The kernel, given enough iterations to actually converge."""
    basis = np.stack([np.ones(n_points), np.linspace(-1.0, 1.0, n_points)], axis=1)
    projected = a_matrix @ basis
    gram = projected.T @ projected + 1e-12 * np.eye(2)
    x = np.log(np.maximum(
        basis @ np.linalg.solve(gram, projected.T @ b_vector), 1e-12
    ))
    weight_c, weight_s = np.sqrt(eps), np.sqrt(slope)

    def objective(state):
        residual = a_matrix @ np.exp(state) - b_vector
        d2 = curvature @ state
        d1 = slope_op @ state
        return float(residual @ residual + eps * (d2 @ d2) + slope * (d1 @ d1))

    current = objective(x)
    for _ in range(400):
        flux = np.exp(x)
        lhs = np.concatenate([
            a_matrix * flux,
            weight_c * curvature,
            weight_s * slope_op,
        ])
        rhs = np.concatenate([
            b_vector - a_matrix @ flux,
            -weight_c * (curvature @ x),
            -weight_s * (slope_op @ x),
        ])
        u, s, vt = np.linalg.svd(lhs, full_matrices=False)
        keep = s > s[0] * max(lhs.shape) * np.finfo(np.float64).eps
        delta = vt.T @ ((u[:, keep].T @ rhs) / s[keep])
        step, accepted = 1.0, False
        for _ in range(40):
            trial = x + step * delta
            value = objective(trial)
            if value < current:
                x, current, accepted = trial, value, True
                break
            step *= 0.5
        if not accepted:
            break
    return x


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--indices", default="",
                        help="comma-separated star indices (default: the plotted ones)")
    parser.add_argument("--kind", default="rp", choices=("bp", "rp"))
    parser.add_argument("--floor", type=float, default=1e-8,
                        help="relative eigenvalue floor in the whitening, 0 for none")
    parser.add_argument("--jitter", type=float, default=JITTER,
                        help="relative diagonal inflation, 0 for none")
    parser.add_argument("--detail", action="store_true",
                        help="break the residual down by coefficient")
    args = parser.parse_args(argv)

    from scipy.optimize import nnls

    from ssm.config import OBSERVATIONS_PATH
    from ssm.dataset import load_observations

    indices = ([int(v) for v in args.indices.split(",") if v.strip()]
               if args.indices else list(BRIGHT + FAINT))

    obs = load_observations(OBSERVATIONS_PATH)
    operator = build_or_load_operator(args.kind)
    print(f"  {args.kind.upper()}  floor {args.floor:g}  jitter {args.jitter:g}")
    print(f"    {'star':>7s} {'f>0 free':>10s} {'f>=0':>10s} {'f>=0,+const':>12s} "
          f"{'solver':>10s} {'neg':>8s}")

    for index in indices:
        data = star_data(obs, index)
        coefficients = data[f"c_{args.kind}"]
        packed = data[f"chol_{args.kind}"]
        a_matrix, b_vector, scale, n_coeff, n_points = whitened(
            coefficients, packed, operator,
            floor_relative=args.floor, jitter=args.jitter,
        )
        curvature = _second_difference(n_points)
        slope_op = _first_difference(n_points)

        free, *_ = np.linalg.lstsq(a_matrix, b_vector, rcond=None)
        non_negative, _ = nnls(a_matrix, b_vector)
        with_constant = np.column_stack([a_matrix, np.ones(n_coeff)])
        shifted, _ = nnls(with_constant, b_vector)

        eps = XP_EPS_DEFAULT.get(args.kind, 1.0) * 5.0 ** -4
        slope = XP_SLOPE_DEFAULT.get(args.kind, 1.0e-2) * 5.0 ** -4
        state = converged_solution(
            a_matrix, b_vector, curvature, slope_op, eps, slope, n_points
        )
        residual = a_matrix @ np.exp(state) - b_vector

        print(
            f"    {index:7d} "
            f"{chi2_of(a_matrix @ free - b_vector, scale, n_coeff):10.3e} "
            f"{chi2_of(a_matrix @ non_negative - b_vector, scale, n_coeff):10.3e} "
            f"{chi2_of(with_constant @ shifted - b_vector, scale, n_coeff):12.3e} "
            f"{chi2_of(residual, scale, n_coeff):10.3e} "
            f"{np.sum(free < 0):4d}/{n_points}"
        )

        if args.detail:
            share = residual ** 2 / float(residual @ residual)
            order = np.argsort(share)[::-1]
            print("             residual by whitened coefficient, largest first")
            for i in order[:6]:
                print(f"               index {i:3d}  {residual[i]:+12.4e}  "
                      f"{100 * share[i]:5.1f}%")
            print(f"               top 3 carry {100 * share[order[:3]].sum():.1f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
