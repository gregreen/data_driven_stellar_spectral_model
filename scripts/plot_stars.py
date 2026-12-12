"""Draw the standard 4 x 4 star panels for one or more finished runs.

The same figure the training loop writes (``ssm.star_panels.StarPanels.standard``):
four selections (cool, solar-type, hot, reddened), four fixed stars each, the model
spectrum over the BP/RP spectra and the photometry.  The latents are those saved in
the run's ``latents.npz``.

    python scripts/plot_stars.py models/xp318k_v9_s2 \\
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
from ssm.star_panels import StarPanels
from ssm.train import load_global


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="run directories")
    parser.add_argument("--observations", required=True)
    parser.add_argument("--seed", type=int, default=0, help="selection seed (default: the standard one)")
    parser.add_argument("--output", default="stars.png", help="file name inside each run directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    bandset = load_band_set()
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    obs = load_observations(args.observations)

    for name in args.runs:
        run = Path(name)
        cfg = ModelConfig.load(run / "config.json")
        gp = load_global(run / "params.npz", cfg, bandset, grid)
        latents = np.load(run / "latents.npz")
        if not np.array_equal(latents["source_id"], obs["source_id"]):
            raise SystemExit(f"{run}: latents.npz is for a different set of stars than {args.observations}")
        panels = StarPanels.standard(obs, bandset, cfg, seed=args.seed)
        out = panels.draw(gp, latents["latent"], run / args.output, title=f"{run.name} - final")
        print("wrote", out)


if __name__ == "__main__":
    main()
