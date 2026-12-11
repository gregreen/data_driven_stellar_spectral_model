"""Star panels for stars that several surveys measured in the same infrared bands.

If the infrared ringing of the model spectrum is a calibration problem, it should
show up where two surveys disagree about the *same* star in the *same* band.  Two
groups of stars are drawn, each colour-coded by survey:

* ``jhk``:  JHKs from both 2MASS and VVV;
* ``irac``: 3.6 / 4.5 micron from both unWISE (W1, W2) and GLIMPSE (IRAC 1, 2).

The stars outside a frozen-stage run's subset have unfitted latents, so each star
is first fitted at the fixed model (Gauss-Newton, global parameters untouched) --
the panels then show the best this model can do for the star, which is what a
calibration discrepancy would have to survive.

    python scripts/plot_multisurvey_stars.py --run models/xp318k_s1 \\
        --observations data/observations_xp318k.h5
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from ssm.config import ModelConfig, WavelengthGrid
from ssm.dataset import load_observations
from ssm.filters import load_band_set
from ssm.star_panels import StarPanels, fit_latents, select_with_bands
from ssm.train import load_global

GROUPS = {
    "jhk": [["twomass_J", "twomass_H", "twomass_Ks"], ["vvv_J", "vvv_H", "vvv_Ks"]],
    "irac": [["unwise_W1", "unwise_W2"], ["glimpse_3.6", "glimpse_4.5"]],
}

#: (colour, marker) per survey.
STYLES = {
    "twomass": ("#1b9e77", "o"),
    "vvv": ("#d95f02", "s"),
    "unwise": ("#7570b3", "^"),
    "glimpse": ("#e7298a", "D"),
    "gaia": ("0.45", "o"),
    "sdss": ("#66a61e", "v"),
    "panstarrs": ("#e6ab02", "<"),
    "decaps": ("#a6761d", ">"),
    "jplus": ("#1f78b4", "p"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="run directory (params.npz, config.json)")
    parser.add_argument("--observations", default=None)
    parser.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    parser.add_argument("-n", type=int, default=6, help="stars per group")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=60, help="Gauss-Newton sweeps per star")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    run = Path(args.run)
    cfg = ModelConfig.load(run / "config.json")
    bandset = load_band_set()
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    gp = load_global(run / "params.npz", cfg, bandset, grid)
    obs = load_observations(args.observations) if args.observations else load_observations()

    for name in args.groups:
        idx = select_with_bands(obs, GROUPS[name], n=args.n, seed=args.seed)
        print(f"{name}: {len(idx)} stars", [int(s) for s in obs["source_id"][idx]])
        latent = fit_latents(gp, cfg, bandset, obs, idx, n_steps=args.steps)
        panels = StarPanels(obs, bandset, cfg, idx, survey_styles=STYLES)
        out = panels.draw(
            gp, latent, run / f"stars_{name}_multisurvey.png",
            title=f"{run.name}: stars with {name.upper()} from two surveys "
            f"(latents refitted at the fixed model)",
        )
        print("wrote", out)


if __name__ == "__main__":
    main()
