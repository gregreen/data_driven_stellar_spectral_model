"""Penalty sweeps on the frozen stage: wavelength (``--suite slope``, ``--suite lambda1``) and stellar type (``--suite theta``).

``--suite slope``: does a slope penalty on the network part remove broad IR undulations
better than curvature?  ``--suite theta``: what do the stellar-type-gradient penalties
(``smooth_theta_1``: the dispersion of the gradient norm across stars; ``smooth_theta_2``:
how fast that norm changes with stellar type) do, in addition to the adopted defaults?

Each variant is a from-scratch **frozen-stage** run (high-quality stars, per-star values
and calibration fixed) of the same length, on the same cosine schedule, differing only
in the smoothness penalties:

    R0   reference: penalties on baseline + network, lambda_1 1e-3, lambda_2 1e-4
    A1   network only, same weights                (isolates the network-only change)
    A2   network only, lambda_1 1e-2
    A3   network only, lambda_1 1e-1
    A4   network only, lambda_1 1e-1 and lambda_2 1e-3   (slope and curvature together)

The summary compares, per run: the IR undulations (rms / peak-to-peak of the detrended
ln F above 1.5 um, over 2000 stars and over four reference stars), the curvature of a hot
star's spectrum at 0.3-0.4 um (Balmer line sharpness -- should NOT fall), the log g
response (should stay ~ the reference), and the fit (photometry and XP deviances).

    python scripts/ir_penalty_sweep.py --observations data/observations_xp318k.h5
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from ssm.config import MODELS_DIR, ModelConfig

#: Suites of variants: name -> ModelConfig overrides, run name prefix, reference rows.
#: (The adopted default is A3: network-only penalties, lambda_1 = 1e-1, lambda_2 = 1e-4.)
SUITES = {
    "slope": dict(
        prefix="ir_sweep",
        variants={
            "R0": dict(smooth_nn_only=False, smooth_lambda_1=1.0e-3),
            "A1": dict(smooth_nn_only=True, smooth_lambda_1=1.0e-3),
            "A2": dict(smooth_nn_only=True, smooth_lambda_1=1.0e-2),
            "A3": dict(smooth_nn_only=True, smooth_lambda_1=1.0e-1),
            "A4": dict(smooth_nn_only=True, smooth_lambda_1=1.0e-1, smooth_lambda_2=1.0e-3),
        },
        reference={},
    ),
    # Weights chosen from the measured scale on the A3 model (HQ stars): std(D1) = 2.2,
    # mean(D2) = 63, so theta_1 in {0.1, 1, 10} costs ~0.2 / 2 / 22 loss units and
    # theta_2 in {0.01, 0.1, 1} ~0.6 / 6 / 63 (the loss is ~350-700 per star).
    "theta": dict(
        prefix="theta_sweep",
        variants={
            "P1a": dict(smooth_theta_1=0.1),
            "P1b": dict(smooth_theta_1=1.0),
            "P1c": dict(smooth_theta_1=10.0),
            "P2a": dict(smooth_theta_2=0.01),
            "P2b": dict(smooth_theta_2=0.1),
            "P2c": dict(smooth_theta_2=1.0),
        },
        reference={"A3": "ir_sweep_A3"},
    ),
    # Slope-penalty weight above the A3 value, on top of the new default theta penalties
    # (theta_1 = theta_2 = 1); B0 is the baseline with lambda_1 = 0.1.
    "lambda1": dict(
        prefix="lambda1_sweep",
        variants={
            "B0": dict(smooth_lambda_1=1.0e-1),
            "B1": dict(smooth_lambda_1=3.0e-1),
            "B2": dict(smooth_lambda_1=1.0),
            "B3": dict(smooth_lambda_1=3.0),
        },
        reference={},
    ),
}
BATCHES_PER_EPOCH = 16          # high-quality subset at batch 8192


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--observations", required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--suite", choices=list(SUITES), default="slope")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("sweep")
    suite = SUITES[args.suite]
    VARIANTS = suite["variants"]
    prefix = args.prefix or suite["prefix"]
    names = args.only or list(VARIANTS)

    if not args.summarize_only:
        from ssm.train import train

        for name in names:
            run = MODELS_DIR / f"{prefix}_{name}"
            if (run / "params.npz").exists() and not args.force:
                log.info("%s already trained; skipping (use --force)", run.name)
                continue
            cfg = ModelConfig(
                stage="frozen", batch_size=8192, lr_schedule="cosine",
                n_epochs=math.ceil(args.steps / BATCHES_PER_EPOCH),
                progress_every=2500, val_every=100, **VARIANTS[name],
            )
            log.info("=== %s: %s", name, VARIANTS[name])
            train(cfg, run_name=run.name, observations_path=args.observations, verbose=False)

    from ssm.ir_metrics import run_metrics

    rows = []
    for name, ref in suite["reference"].items():
        if (MODELS_DIR / ref / "params.npz").exists():
            rows.append((name + "*", run_metrics(MODELS_DIR / ref)))
    for name in VARIANTS:
        run = MODELS_DIR / f"{prefix}_{name}"
        if (run / "params.npz").exists():
            rows.append((name, run_metrics(run)))
    cols = (("steps", "%6d"), ("ir_ptp_stars", "%6.2f"), ("ir_rms_stars", "%6.2f"), ("ir_ptp_ref", "%6.2f"),
            ("hot_line_curvature", "%7.0f"), ("logg_response", "%7.0f"), ("dev_photometry", "%7.1f"),
            ("feh_response", "%7.3f"), ("theta_d1_std", "%7.2f"), ("theta_d2_mean", "%7.1f"),
            ("dev_xp_bp", "%7.1f"), ("dev_xp_rp", "%7.1f"), ("val_loss", "%7.1f"), ("rejected", "%4d"))
    heads = ("steps", "IRptp*", "IRrms*", "IRptp**", "hot-curv", "logg", "phot", "feh", "D1std", "D2mean",
             "xp_bp", "xp_rp", "val", "rej")
    lines = ["%-5s " % "run" + " ".join("%7s" % h for h in heads)]
    for name, m in rows:
        lines.append("%-5s " % name + " ".join(fmt % m[key] for key, fmt in cols))
    lines += ["(* over 2000 stars, ** over 4 reference stars; IR = undulations above 1.5 um in ln F;",
              " hot-curv = Balmer-region curvature rms (should not fall); logg = F(1.55)/F(4.4) and",
              " feh = F([Fe/H]=-1.5)/F(0) at 0.6 um; D1std, D2mean = the quantities the theta penalties act on;",
              " a trailing * marks the reference run from the earlier sweep)"]
    text = "\n".join(lines)
    print("\n" + text)
    (MODELS_DIR / f"{prefix}_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
