#!/usr/bin/env python
"""Does the log-space Gauss-Newton iteration for XP actually converge?

The smoothing sweep in ``xp_roundtrip.py stars`` shows a star whose RP
``chi2/n`` *rises* as the smoothness weight is lowered (``bright_3``, m1 ->
m4).  At a converged solution that cannot happen: the model sets are nested in
the weight, so lowering it can only fit better.  Either the iteration stops
short of the minimum, or it settles in a different local minimum.

This script rebuilds the kernel from ``ssm.starplot._jitted_solver`` in NumPy
with the iteration history exposed, and compares four strategies on one star:

  A  cold start, kernel budget       exactly what the panels do (12, 6 halvings)
  B  cold start, generous budget     same start, many more steps and halvings
  C  homotopy                        solve the heaviest weight first, then
                                     warm-start each lower weight from it
  D  Levenberg-Marquardt             trust-region damping, adapted per step

    python scripts/xp_gn_convergence.py --index 42933 --kind rp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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


def prepare(coefficients, packed, operator, eps, slope, *, use_offset=False):
    """Everything the kernel computes once, before the iteration."""
    matrix, offset, lam_angstrom = operator
    n_coeff, n_points = matrix.shape
    if not use_offset:
        offset = np.zeros_like(offset)

    factor = unpack_lower(np.asarray(packed, dtype=float)[None, :], n_coeff)[0]
    covariance = factor @ factor.T
    covariance = covariance + np.diag(
        JITTER * np.asarray(coefficients) ** 2 + JITTER_ABS
    )
    values, vectors = np.linalg.eigh(covariance)
    floor = max(float(values.max()), 1e-300) * 1e-8
    whitening = (vectors / np.sqrt(np.maximum(values, floor))).T

    design = whitening @ (matrix * FLUX_UNIT_W_M2_NM)
    target = whitening @ (np.asarray(coefficients, dtype=float) - offset)
    scale = float(np.linalg.norm(design))
    a_matrix = design / scale
    b_vector = target / scale

    curvature = _second_difference(n_points)
    slope_op = _first_difference(n_points)

    basis = np.stack([np.ones(n_points), np.linspace(-1.0, 1.0, n_points)], axis=1)
    projected = a_matrix @ basis
    gram = projected.T @ projected + 1e-12 * np.eye(2)
    line = np.linalg.solve(gram, projected.T @ b_vector)
    fitted = basis @ line
    amplitude = 1e-2 * float(np.max(np.abs(fitted), initial=0.0))
    state = np.log(np.maximum(fitted, max(amplitude, 1e-300)))

    return dict(
        a_matrix=a_matrix, b_vector=b_vector, scale=scale,
        curvature=curvature, slope_op=slope_op,
        weight_c=np.sqrt(eps), weight_s=np.sqrt(slope),
        eps=eps, slope=slope, state=state,
        n_coeff=n_coeff, n_points=n_points,
        floor_chi2=_floor_chi2(a_matrix, b_vector, n_coeff),
    )


def _floor_chi2(a_matrix, b_vector, n_coeff):
    """Residual of the unpenalised solve: the floor a perfect fit would reach."""
    solution, *_ = np.linalg.lstsq(a_matrix, b_vector, rcond=None)
    residual = a_matrix @ solution - b_vector
    return float(residual @ residual / n_coeff)


def objective(problem, x):
    residual = problem["a_matrix"] @ np.exp(x) - problem["b_vector"]
    d2 = problem["curvature"] @ x
    d1 = problem["slope_op"] @ x
    return float(
        residual @ residual
        + problem["eps"] * (d2 @ d2)
        + problem["slope"] * (d1 @ d1)
    )


def data_chi2(problem, x):
    """The quantity the panels label ``chi2/n``."""
    residual = problem["a_matrix"] @ np.exp(x) - problem["b_vector"]
    return float(residual @ residual * problem["scale"] ** 2 / problem["n_coeff"])


def augmented(problem, x, damping=0.0):
    flux = np.exp(x)
    a_matrix = problem["a_matrix"]
    blocks = [
        a_matrix * flux,
        problem["weight_c"] * problem["curvature"],
        problem["weight_s"] * problem["slope_op"],
    ]
    rhs_blocks = [
        problem["b_vector"] - a_matrix @ flux,
        -problem["weight_c"] * (problem["curvature"] @ x),
        -problem["weight_s"] * (problem["slope_op"] @ x),
    ]
    if damping > 0.0:
        blocks.append(np.sqrt(damping) * np.eye(problem["n_points"]))
        rhs_blocks.append(np.zeros(problem["n_points"]))
    return np.concatenate(blocks), np.concatenate(rhs_blocks)


def step_of(problem, x, damping=0.0):
    """Truncated-SVD Gauss-Newton step, as the kernel computes it."""
    lhs, rhs = augmented(problem, x, damping)
    u, s, vt = np.linalg.svd(lhs, full_matrices=False)
    tolerance = s[0] * max(lhs.shape) * np.finfo(np.float64).eps
    keep = s > tolerance
    return vt.T @ ((u[:, keep].T @ rhs) / s[keep]), int(keep.sum())


def solve(problem, *, iterations, halvings, state=None, damping=False,
          tolerance=1e-10, history=None):
    """The kernel's loop, recording every iteration.

    ``damping`` switches on Levenberg-Marquardt: the weight is adapted by the
    usual accept/reject rule instead of a fixed number of halvings.
    """
    state = np.array(problem["state"] if state is None else state, dtype=float)
    current = objective(problem, state)
    lam = 1e-6 if damping else 0.0
    converged = False
    moved = float("inf")

    for step_index in range(iterations):
        delta, rank = step_of(problem, state, lam if damping else 0.0)

        if damping:
            step_used, accepted = 1.0, False
            value, candidate = current, state
            for _ in range(60):
                trial = state + delta
                trial_value = objective(problem, trial)
                if trial_value <= current:
                    value, candidate, accepted = trial_value, trial, True
                    lam = max(lam / 10.0, 1e-12)
                    break
                lam *= 10.0
                delta, rank = step_of(problem, state, lam)
        else:
            step_used, accepted = 1.0, False
            value, candidate = current, state
            for _ in range(halvings):
                trial = state + step_used * delta
                trial_value = objective(problem, trial)
                if trial_value < current:
                    value, candidate, accepted = trial_value, trial, True
                    break
                step_used *= 0.5

        if history is not None:
            history.append(
                dict(
                    iteration=step_index,
                    objective=current,
                    chi2=data_chi2(problem, state),
                    delta_norm=float(np.linalg.norm(delta)),
                    step=step_used if accepted else 0.0,
                    rank=rank,
                    accepted=accepted,
                )
            )

        if not accepted:
            converged = True
            break

        moved = float(np.linalg.norm(step_used * delta))
        state, current = candidate, value
        if moved < tolerance:
            converged = True
            break
    else:
        converged = moved < 1e-7

    return state, current, history, converged


def show(label, problem, history, state, note=""):
    print(f"\n  {label}{note}")
    print(
        f"    {'it':>3s} {'objective':>13s} {'chi2/n':>12s} "
        f"{'|delta|':>10s} {'step':>9s} {'rank':>5s}"
    )
    rows = history if len(history) <= 14 else history[:7] + history[-7:]
    for row in rows:
        print(
            f"    {row['iteration']:3d} {row['objective']:13.6e} "
            f"{row['chi2']:12.4e} {row['delta_norm']:10.3e} "
            f"{row['step']:9.4f} {row['rank']:5d}"
        )
    print(
        f"    -> {len(history)} iterations, chi2/n = {data_chi2(problem, state):.4e}"
        f"   (unpenalised floor {problem['floor_chi2']:.3e})"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=int, default=42933)
    parser.add_argument("--kind", default="rp", choices=("bp", "rp"))
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--factor", type=float, default=5.0)
    args = parser.parse_args(argv)

    from ssm.config import OBSERVATIONS_PATH
    from ssm.dataset import load_observations

    print(f"  observations: {OBSERVATIONS_PATH}")
    obs = load_observations(OBSERVATIONS_PATH)
    data = star_data(obs, args.index)

    coefficients = data[f"c_{args.kind}"]
    packed = data[f"chol_{args.kind}"]
    operator = build_or_load_operator(args.kind)
    matrix = operator[0]
    print(f"  star {args.index}, {args.kind.upper()}: {matrix.shape[0]} "
          f"coefficients on {matrix.shape[1]} points")

    base_eps = XP_EPS_DEFAULT.get(args.kind, 1.0)
    base_slope = XP_SLOPE_DEFAULT.get(args.kind, 1.0e-2)
    scales = [args.factor ** (-level) for level in range(args.levels)]
    problems = [
        prepare(coefficients, packed, operator, base_eps * s, base_slope * s)
        for s in scales
    ]

    print("\n  A. exactly what the panels run (12 steps, 6 halvings)")
    print(f"    {'m':>2s} {'eps':>10s} {'chi2/n':>12s} {'iters':>6s} "
          f"{'stopped because':>16s}")
    for level, problem in enumerate(problems):
        history: List[Dict[str, float]] = []
        state, _, history, converged = solve(
            problem, iterations=12, halvings=6, history=history
        )
        reason = "step small" if converged else "budget"
        if history and not history[-1]["accepted"]:
            reason = "line search gave up"
        print(f"    {level:2d} {problem['eps']:10.3e} "
              f"{data_chi2(problem, state):12.4e} {len(history):6d} "
              f"{reason:>16s}")

    for title, kwargs in (
        ("B. cold start, 200 steps and 40 halvings", dict(damping=False)),
        ("D. Levenberg-Marquardt, cold start", dict(damping=True)),
    ):
        print(f"\n  {title}")
        print(f"    {'m':>2s} {'chi2/n':>12s} {'iters':>6s} {'|delta|':>10s}")
        for level, problem in enumerate(problems):
            history = []
            state, _, history, _ = solve(
                problem, iterations=200, halvings=40, history=history, **kwargs
            )
            last = history[-1]["delta_norm"] if history else float("nan")
            print(f"    {level:2d} {data_chi2(problem, state):12.4e} "
                  f"{len(history):6d} {last:10.3e}")

    print("\n  C. homotopy: warm-start each weight from the previous solution")
    print(f"    {'m':>2s} {'chi2/n':>12s} {'iters':>6s} {'|delta|':>10s}")
    warm = None
    homotopy = []
    for level, problem in enumerate(problems):
        history = []
        state, _, history, _ = solve(
            problem, iterations=400, halvings=40, state=warm, history=history
        )
        warm = state
        homotopy.append((history, state))
        last = history[-1]["delta_norm"] if history else float("nan")
        print(f"    {level:2d} {data_chi2(problem, state):12.4e} "
              f"{len(history):6d} {last:10.3e}")

    for level in sorted({0, args.levels - 1}):
        problem = problems[level]
        history = []
        state, _, history, _ = solve(
            problem, iterations=12, halvings=6, history=history
        )
        show(f"A. m{level} (eps {problem['eps']:.3g}), kernel budget",
             problem, history, state)
        history = []
        state, _, history, _ = solve(
            problem, iterations=200, halvings=40, history=history
        )
        show(f"B. m{level}, cold start, generous budget",
             problem, history, state)
        history = []
        state, _, history, _ = solve(
            problem, iterations=200, halvings=40, damping=True, history=history
        )
        show(f"D. m{level}, Levenberg-Marquardt", problem, history, state)
        show(f"C. m{level}, homotopy", problem, *homotopy[level])

    return 0


if __name__ == "__main__":
    sys.exit(main())
