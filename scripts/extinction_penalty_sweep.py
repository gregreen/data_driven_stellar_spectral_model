"""Slope and curvature penalties on the extinction curve: do they remove its sharp IR features?

Every run warm-starts from the same finished run (``--base``, default ``xp318k_v9_s2``)
and trains the ``full`` stage for ``--steps`` steps with the current defaults for
everything else, so the only difference between runs is the penalty on ``ln R0(lambda)``
and ``dln R(lambda)`` (``smooth_r_lambda_1``, ``smooth_r_lambda_2``; the same weights on both).
``C0`` is the control (no new penalty).

    python scripts/extinction_penalty_sweep.py --observations data/observations_xp318k.h5
    python scripts/extinction_penalty_sweep.py --observations ... --only S3b --add S3b=3e-2,0

``--add NAME=L1,L2`` defines further variants (for bisecting).  Writes
``models/extinction_sweep_summary.txt``; the per-run star-level diagnostics are made with
``scripts/extinction_curve_diagnostics.py models/extinction_sweep_<name>``.
"""

from __future__ import annotations

import argparse
import logging
import math

from ssm.config import MODELS_DIR, ModelConfig

VARIANTS = {
    "C0": (0.0, 0.0),
    "S3": (1.0e-1, 0.0),
    "Q3": (0.0, 1.0e-4),
}
BATCHES_PER_EPOCH = 34      # full stage at batch 8192: 278k training stars
PREFIX = "extinction_sweep"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--observations", required=True)
    parser.add_argument("--base", default="xp318k_v9_s2")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--add", nargs="*", default=[], metavar="NAME=L1,L2")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--prefix", default=PREFIX)
    parser.add_argument("--suffix", default="", help="appended to each run name when summarizing (e.g. _s2 for pipeline runs)")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("sweep")

    variants = dict(VARIANTS)
    for spec in args.add:
        name, weights = spec.split("=")
        l1, l2 = (float(x) for x in weights.split(","))
        variants[name] = (l1, l2)
    names = args.only or list(variants)

    base = MODELS_DIR / args.base
    if not args.summarize_only:
        from ssm.train import train

        for name in names:
            l1, l2 = variants[name]
            run = MODELS_DIR / f"{args.prefix}_{name}"
            if (run / "params.npz").exists() and not args.force:
                log.info("%s already trained; skipping (use --force)", run.name)
                continue
            cfg = ModelConfig(
                stage="full", init_from=str(base), batch_size=8192, lr_schedule="cosine",
                n_epochs=math.ceil(args.steps / BATCHES_PER_EPOCH), progress_every=2500, val_every=100,
                smooth_r_lambda_1=l1, smooth_r_lambda_2=l2,
            )
            log.info("=== %s: slope %g, curvature %g", name, l1, l2)
            train(cfg, run_name=run.name, observations_path=args.observations, verbose=False)

    from ssm.extinction_diagnostics import curve_metrics

    rows = [("v9_s2", curve_metrics(base))]
    for name, (l1, l2) in variants.items():
        run = MODELS_DIR / f"{args.prefix}_{name}{args.suffix}"
        if (run / "params.npz").exists():
            rows.append((name, curve_metrics(run, MODELS_DIR / f"{args.prefix}_C0{args.suffix}")))
    cols = (("feature_ln_r0_near", "%7.3f"), ("feature_dln_r_near", "%7.3f"), ("feature_ln_r0_peak", "%7.3f"),
            ("feature_dln_r_peak", "%7.3f"), ("rough_ln_r0", "%7.3f"), ("rough_dln_r", "%7.3f"),
            ("optical_d_ln_r0", "%7.3f"), ("optical_d_dln_r", "%7.3f"), ("zp_glimpse_4.5", "%7.3f"),
            ("zp_unwise_W2", "%7.3f"), ("dev_photometry", "%7.1f"), ("dev_xp_bp", "%7.1f"),
            ("dev_xp_rp", "%7.1f"), ("val_loss", "%7.2f"), ("rejected", "%4d"))
    heads = ("f_R0@4.0", "f_dlnR@3.9", "fpk_R0", "fpk_dlnR", "rgh_R0", "rgh_dlnR", "opt_dR0", "opt_ddlnR",
             "zp_G4.5", "zp_W2", "phot", "xp_bp", "xp_rp", "val", "rej")
    lines = ["%-8s" % "run" + " ".join("%10s" % h for h in heads)]
    for name, m in rows:
        lines.append("%-8s" % name + " ".join(("%10s" % (fmt % m[key])) if key in m else "%10s" % "-" for key, fmt in cols))
    lines += ["(f_*: peak |sharp structure| near the v9 bumps, fpk_*: in the whole 2.5-5.4 um window, rgh_*: rms over the grid;",
              " opt_*: rms change against C0 over 0.4-1.0 um; zp_*: zero points of the 3-5 um bands [mag];",
              " phot/xp_*: mean deviance per observable over the last 200 steps)"]
    text = "\n".join(lines)
    print("\n" + text)
    (MODELS_DIR / f"{args.prefix}_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
