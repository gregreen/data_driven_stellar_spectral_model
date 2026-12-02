"""Command-line interface.

    ssm prepare-priors --n-stars 2000
    ssm download-filters
    ssm prepare sdss
    ssm prepare-all
    ssm build-observations
    ssm train --run-name debug --tiny
    ssm info
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from . import __version__, config, registry
from .config import (
    FILTERS_PATH,
    OBSERVATIONS_PATH,
    PRIORS_PATH,
    TINY_CONFIG,
    ModelConfig,
    survey_path,
)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_prepare_priors(args):
    from .priors import build_priors

    build_priors(
        n_stars=args.n_stars,
        block_size=args.block_size,
        seed=args.seed,
        force=args.force,
        n_plane=args.n_plane,
        plane_b_max=args.plane_b_max,
    )


def cmd_download_filters(args):
    from .filters import build_band_set, load_band_set

    grid = ModelConfig(
        lam_min=args.lam_min,
        lam_max=args.lam_max,
        resolving_power=args.resolving_power,
    ).wavelength_grid()
    build_band_set(grid, registry.all_bands(), force=args.force)
    _write_filters_overview(load_band_set())


def _write_filters_overview(bandset):
    from .diagnostics import filters_overview

    path = filters_overview(bandset)
    if path is not None:
        print(f"wrote {path}")


def cmd_plot_filters(args):
    from .filters import load_band_set

    _write_filters_overview(load_band_set())


def cmd_prepare(args):
    from .prepare import prepare_survey

    prepare_survey(
        args.key,
        block_size=args.block_size,
        max_blocks=args.max_blocks,
        force=args.force,
        make_plots=not args.no_plots,
    )


def cmd_prepare_all(args):
    from .prepare import prepare_all

    prepare_all(
        block_size=args.block_size,
        max_blocks=args.max_blocks,
        force=args.force,
        make_plots=not args.no_plots,
    )


def cmd_build_observations(args):
    from .dataset import build_observations

    build_observations(force=args.force)


def cmd_train(args):
    from .train import train

    overrides = {}
    if args.tiny:
        overrides.update(TINY_CONFIG)
    if args.epochs is not None:
        overrides["n_epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        overrides["learning_rate"] = args.learning_rate
    if args.resolving_power is not None:
        overrides["resolving_power"] = args.resolving_power
    cfg = ModelConfig(**overrides)
    cfg.run_name = args.run_name
    if Path(FILTERS_PATH).exists() is False:
        raise SystemExit(
            f"{FILTERS_PATH} not found; run `ssm download-filters` first"
        )
    if Path(OBSERVATIONS_PATH).exists() is False:
        raise SystemExit(
            f"{OBSERVATIONS_PATH} not found; run `ssm build-observations` first"
        )
    train(
        cfg,
        run_name=args.run_name,
        max_stars=args.max_stars,
        observations_path=args.observations,
    )


def cmd_predict(args):
    from .filters import load_band_set
    from .model import GlobalParams, latent_ln_f
    from .train import load_global

    from .config import WavelengthGrid

    run_dir = Path(args.run_dir)
    cfg = ModelConfig.load(run_dir / "config.json")
    bandset = load_band_set()
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    gp = load_global(run_dir / "params.npz", cfg, bandset, grid)

    import jax.numpy as jnp

    theta = jnp.asarray(
        [
            5.0 * np.log(args.teff / 5000.0),
            args.feh,
            args.logg,
            args.alpha,
        ],
        dtype=jnp.float32,
    )
    u = jnp.asarray(
        [
            theta[0],
            theta[1],
            theta[2],
            theta[3],
            np.log(args.distance_kpc),
            np.log(args.extinction) if args.extinction > 0 else -13.8,
            0.0,
        ],
        dtype=jnp.float32,
    )
    ln_f = latent_ln_f(gp, u, cfg, grid.lam)
    m = bandset.predicted_magnitudes(ln_f, gp.shape_a, gp.shape_c, gp.zp)
    m = np.asarray(m)
    print(f"{'band':>14s}  {'mag':>7s}")
    for i, name in enumerate(bandset.names):
        print(f"{name:>14s}  {m[i]:7.3f}")
    if args.spectrum:
        from .plots import plot_spectrum

        plot_spectrum(grid.lam, np.asarray(ln_f), Path(args.spectrum))


def cmd_info(args):
    from .dataset import load_observations
    from .priors import load_priors

    print(f"ssm {__version__}")
    print(f"  project root : {config.PROJECT_ROOT}")
    print(f"  priors       : {PRIORS_PATH} ({'present' if Path(PRIORS_PATH).exists() else 'MISSING'})")
    if Path(PRIORS_PATH).exists():
        priors = load_priors()
        print(f"                 {len(priors['source_id'])} stars")
    print(f"  filters      : {FILTERS_PATH} ({'present' if Path(FILTERS_PATH).exists() else 'MISSING'})")
    print(f"  observations : {OBSERVATIONS_PATH}")
    if Path(OBSERVATIONS_PATH).exists():
        obs = load_observations()
        print(
            f"                 {len(obs['source_id'])} stars, "
            f"{len(obs['band_names'])} bands, "
            f"{int(obs['mask'].sum())} measurements, "
            f"{int(obs['use_parallax'].sum())} parallaxes"
        )
    else:
        print("                 MISSING (run `ssm build-observations`)")
    print("  surveys:")
    for spec in registry.SURVEYS:
        path = survey_path(spec.key)
        n = ""
        if path.exists():
            meta = path.with_suffix(".json")
            try:
                n = f"  {json.load(open(meta))['n_unique_stars']} stars"
            except Exception:  # noqa: BLE001
                n = ""
        print(f"    {spec.key:<12s} {spec.tap_url:<38s} {'ready' if path.exists() else 'not prepared'}{n}")
    print("  bands:")
    for i, (survey, name, svo, *_) in enumerate(registry.all_bands()):
        print(f"    {i:2d}  {survey}/{name:<4s} {svo}")


def cmd_smoke_test(args):
    """End-to-end on a handful of stars; used by CI and first-time setup."""
    from .dataset import build_observations
    from .filters import build_band_set
    from .prepare import prepare_survey
    from .priors import build_priors
    from .train import train

    build_priors(n_stars=args.n_stars, block_size=min(200, args.n_stars), force=True)
    grid = ModelConfig(**TINY_CONFIG).wavelength_grid()
    if not Path(FILTERS_PATH).exists() or args.force:
        build_band_set(grid, registry.all_bands(), force=args.force)
    for spec in registry.SURVEYS:
        prepare_survey(spec.key, block_size=min(200, args.n_stars), max_blocks=1, force=True)
    build_observations(force=True)
    cfg = ModelConfig(**TINY_CONFIG, run_name="smoke")
    train(cfg, run_name="smoke")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ssm", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("prepare-priors", help="sample the harmonized catalog")
    sp.add_argument("--n-stars", type=int, default=2000)
    sp.add_argument("--block-size", type=int, default=500)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument(
        "--n-plane",
        type=int,
        default=0,
        help="extra stars with |b| < --plane-b-max (Galactic-plane surveys)",
    )
    sp.add_argument("--plane-b-max", type=float, default=2.0)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_prepare_priors)

    sp = sub.add_parser("download-filters", help="download SVO filter curves")
    sp.add_argument("--lam-min", type=float, default=3000.0)
    sp.add_argument("--lam-max", type=float, default=55000.0)
    sp.add_argument("--resolving-power", type=float, default=300.0)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_download_filters)

    sp = sub.add_parser(
        "plot-filters", help="redraw plots/filters/overview.png from filters.h5"
    )
    sp.set_defaults(func=cmd_plot_filters)

    sp = sub.add_parser("prepare", help="download and crossmatch one survey")
    sp.add_argument("key", choices=[s.key for s in registry.SURVEYS])
    sp.add_argument("--block-size", type=int, default=500)
    sp.add_argument("--max-blocks", type=int, default=None)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--no-plots", action="store_true", help="skip the overview figure")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("prepare-all", help="every registered survey")
    sp.add_argument("--block-size", type=int, default=500)
    sp.add_argument("--max-blocks", type=int, default=None)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--no-plots", action="store_true", help="skip the overview figures")
    sp.set_defaults(func=cmd_prepare_all)

    sp = sub.add_parser("build-observations", help="joint observation table")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_build_observations)

    sp = sub.add_parser("train", help="interlaced Adam + Gauss-Newton")
    sp.add_argument("--run-name", default="debug")
    sp.add_argument("--epochs", type=int, default=None)
    sp.add_argument("--batch-size", type=int, default=None)
    sp.add_argument("--learning-rate", type=float, default=None)
    sp.add_argument("--resolving-power", type=float, default=None)
    sp.add_argument("--max-stars", type=int, default=None)
    sp.add_argument("--observations", default=None)
    sp.add_argument("--tiny", action="store_true")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("predict", help="predict magnitudes for a set of parameters")
    sp.add_argument("--run-dir", default="models/debug")
    sp.add_argument("--teff", type=float, default=5000.0)
    sp.add_argument("--feh", type=float, default=0.0)
    sp.add_argument("--logg", type=float, default=4.5)
    sp.add_argument("--alpha", type=float, default=0.0)
    sp.add_argument("--distance-kpc", type=float, default=1.0)
    sp.add_argument("--extinction", type=float, default=0.0)
    sp.add_argument("--spectrum", default=None, help="write a PNG of the spectrum")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("info", help="what is on disk")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("smoke-test", help="tiny end-to-end run")
    sp.add_argument("--n-stars", type=int, default=64)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_smoke_test)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
