"""The four training stages, back to back: frozen -> latent_init -> latent -> full.

    stage 1   ``frozen``      high-quality stars, per-star values and calibration fixed
    stage 1b  ``latent_init`` high-quality stars, per-star Gauss-Newton only, globals frozen
    stage 1.5 ``latent``      the same stars, per-star Gauss-Newton on, calibration fixed
    stage 2   ``full``        every star, everything free (calibration on its ramp)

``latent_init`` is one pass over the high-quality subset with multiple GN steps
per star (default 8) and no global updates; stars are independent when the
globals are frozen, so a second epoch would only reread the same data.  It
warm-starts from ``frozen`` and settles the per-star latents, especially xi,
before ``latent`` frees ``dln_r`` and the other globals.

Each stage warm-starts from the previous one (``init_from``) and writes its own run
directory ``<prefix>_s1`` / ``_s1b`` / ``_s15`` / ``_s2``, so a failure part-way
leaves the earlier stages intact -- and every stage checkpoints at each progress
step.  The stages share every hyperparameter except the ones that define them.

    python scripts/train_pipeline.py --prefix xp318k_v9 \\
        --observations data/observations_xp318k.h5 --epochs 2500 1500 800
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from ssm.config import MODELS_DIR, ModelConfig
from ssm.train import train

STAGES = (("frozen", "s1"), ("latent_init", "s1b"), ("latent", "s15"), ("full", "s2"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--epochs", type=int, nargs=3, required=True,
                        metavar=("FROZEN", "LATENT", "FULL"),
                        help="epochs for frozen/latent/full; _s1b is always one pass")
    parser.add_argument("--s1b-gn-steps", type=int, default=8,
                        help="Gauss-Newton steps per star in the one-pass _s1b stage (default: 8)")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--progress-every", type=int, default=2000)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--smooth-r-lambda-1", type=float, default=None,
                        help="slope penalty on ln R0 and dln R (default: the config's)")
    parser.add_argument("--smooth-r-lambda-2", type=float, default=None,
                        help="curvature penalty on ln R0 and dln R (default: the config's)")
    parser.add_argument("--resume", action="store_true",
                        help="continue a killed stage from its last checkpoint (same run names)")
    parser.add_argument("--only", choices=[name for name, _ in STAGES], nargs="+",
                        default=[name for name, _ in STAGES])
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    log = logging.getLogger("pipeline")

    epochs_by_stage = {
        "frozen": args.epochs[0],
        "latent_init": 1,
        "latent": args.epochs[1],
        "full": args.epochs[2],
    }
    previous = None
    for stage, tag in STAGES:
        name = f"{args.prefix}_{tag}"
        if stage not in args.only:
            previous = MODELS_DIR / name
            continue
        epochs = epochs_by_stage[stage]
        overrides = {
            key: value
            for key, value in (("smooth_r_lambda_1", args.smooth_r_lambda_1),
                               ("smooth_r_lambda_2", args.smooth_r_lambda_2))
            if value is not None
        }
        if stage == "latent_init":
            overrides["n_gn_steps"] = args.s1b_gn_steps
        cfg = ModelConfig(
            **overrides,
            stage=stage,
            resume=args.resume,
            n_epochs=epochs,
            batch_size=args.batch_size,
            lr_schedule="cosine",
            progress_every=args.progress_every,
            val_every=args.val_every,
            init_from="" if previous is None else str(previous),
        )
        log.info("=== stage %s -> %s (%d epochs, init from %s)", stage, name, epochs, previous)
        started = time.time()
        previous = train(cfg, run_name=name, observations_path=args.observations, verbose=False)
        log.info("=== stage %s done in %.1f min", stage, (time.time() - started) / 60.0)


if __name__ == "__main__":
    main()
