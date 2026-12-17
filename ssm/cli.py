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


def _grid_overrides(args) -> dict:
    """``ModelConfig`` fields for the wavelength-grid flags that were given.

    ``--resolving-power`` replaces the default point count; ``--n-wave`` then
    wins over it if both are passed.
    """
    out = {}
    if getattr(args, "lam_min", None) is not None:
        out["lam_min"] = args.lam_min
    if getattr(args, "lam_max", None) is not None:
        out["lam_max"] = args.lam_max
    if getattr(args, "resolving_power", None) is not None:
        out.update(n_wave=None, resolving_power=args.resolving_power)
    if getattr(args, "n_wave", None) is not None:
        out["n_wave"] = args.n_wave
    return out


def cmd_download_filters(args):
    from .filters import build_band_set, load_band_set

    grid = ModelConfig(**_grid_overrides(args)).wavelength_grid()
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


def cmd_xp_projection(args):
    """Build the BP/RP projection matrices from the instrument-model ensemble."""
    from .xp_projection import (
        build_projection,
        model_wavelengths,
        probe_wavelengths,
    )

    config_ = ModelConfig(**_grid_overrides(args))
    lam_model = model_wavelengths(config_)
    sampling = probe_wavelengths(lam_model)

    if args.dry_run:
        print(f"model grid   : {len(lam_model)} points, 1 column per point")
        print(
            f"probe window : {sampling[0]:.1f}-{sampling[-1]:.1f} nm, "
            f"{len(sampling)} columns"
        )
        print("source       : mean of the DR4 instrument-model ensemble")
        print("writes       : data/gaia_xp/{projection.npz,P_bp.npy,P_rp.npy}")
        return

    path = build_projection(config=config_)
    print(f"wrote {path}")


def cmd_download_xp(args):
    """Download Gaia BP/RP spectra, from the Gaia Archive or the AIP service."""
    from .gaia_xp import SOURCE_ARCHIVE, SOURCE_AIP, download_xp, load_token
    from .priors import load_priors, sample_harmonized_ids
    from .config import RAW_DIR

    if getattr(args, "ids_file", None):
        loaded = np.load(args.ids_file)
        ids = np.asarray(loaded[loaded.files[0]] if hasattr(loaded, "files") else loaded,
                         dtype=np.int64)
        print(f"{len(ids)} ids from {args.ids_file}")
    elif args.sample is not None:
        # A reproducible random draw from the harmonized catalog (DR3 ids).
        ids = sample_harmonized_ids(args.sample, seed=args.seed)
        print(f"sampled {len(ids)} stars from the harmonized catalog (seed {args.seed})")
    else:
        ids = load_priors()["source_id"]
    if args.max_stars is not None:
        ids = ids[: args.max_stars]
    if args.shards > 1:
        # Disjoint, deterministic slices: ``--shard k --shards n`` is independent
        # of every other shard, so several processes can run side by side without
        # sharing a Gaia session.
        ids = ids[args.shard :: args.shards]
        print(f"shard {args.shard}/{args.shards}: {len(ids)} stars")

    out = Path(args.out) if args.out else (
        RAW_DIR / "gaia_xp" / (f"xp_sample_{len(ids)}.h5" if args.sample else f"{args.release}.h5")
    )
    if args.out is None and getattr(args, "ids_file", None):
        # Keep each id list in its own file, so a request cannot silently merge
        # into an unrelated one.
        stem = Path(args.ids_file).stem
        name = stem if stem.startswith("xp") else f"xp_{stem}"
        out = RAW_DIR / "gaia_xp" / f"{name}.h5"
    if args.shards > 1 and args.out is None:
        out = out.with_name(f"{out.stem}_shard{args.shard}{out.suffix}")

    if args.dry_run:
        from .gaia_xp import stored_source_ids

        column = "dr3_source_id" if (args.source == SOURCE_ARCHIVE and args.ids_are == "dr3") else "source_id"
        already = set(stored_source_ids(out, column=column).tolist())
        on_disk = len(already.intersection(int(i) for i in ids))
        print(f"source       : {args.source}")
        print(f"stars        : {len(ids)}")
        print(f"on disk      : {on_disk} (in {out.name})")
        print(f"to fetch     : {len(ids) - on_disk}")
        print(f"providers    : {args.providers or 'sequential'}")
        print(f"blocks       : {-(-(len(ids) - on_disk) // args.block_size)} x {args.block_size}")
        print(f"output       : {out}")
        if args.source == SOURCE_ARCHIVE and args.ids_are == "dr3":
            print("steps        : gaiadr4.dr3_neighbourhood (DR3 -> DR4, gaps only),")
            print("               then MEAN_SPECTRUM_XP via DataLink")
        elif args.source == SOURCE_ARCHIVE:
            print("steps        : MEAN_SPECTRUM_XP via DataLink (ids already DR4)")
        else:
            print("steps        : TAP job for the source ids, then the AIP delivery job")
        return

    kwargs = {}
    if args.source == SOURCE_ARCHIVE:
        kwargs = dict(
            source=SOURCE_ARCHIVE,
            # Only translate when the ids really are DR3 ids; a list taken from an
            # existing XP file is already in the DR4 space.
            map_ids=args.ids_are == "dr3",
            credentials=args.credentials,
        )
    else:
        kwargs = dict(source=SOURCE_AIP, token=load_token(args.token))

    path = download_xp(
        ids,
        release=args.release,
        out=out,
        max_rows=args.block_size,
        force=args.force,
        cancel_pending=args.cancel_pending,
        plan=args.providers or None,
        **kwargs,
    )
    print(f"wrote {path}")


def cmd_merge_xp(args):
    """Merge parallel XP shards into one file."""
    from glob import glob
    from .gaia_xp import merge_xp_files

    paths = sorted(glob(args.pattern))
    if not paths:
        raise SystemExit(f"no files match {args.pattern}")
    print(f"merging {len(paths)} files")
    path = merge_xp_files(paths, Path(args.out), force=args.force)
    print(f"wrote {path}")


def cmd_download_parallaxes(args):
    """Fetch Gaia parallaxes (and errors) for the stars of an XP file."""
    from .gaia_xp import SOURCE_ARCHIVE, GaiaArchive, load_xp
    from . import io as ssm_io
    from .config import RAW_DIR
    import numpy as np

    if getattr(args, "ids_file", None):
        loaded = np.load(args.ids_file)
        ids = np.asarray(
            loaded[loaded.files[0]] if hasattr(loaded, "files") else loaded,
            dtype=np.int64,
        )
    else:
        xp = load_xp(Path(args.xp) if args.xp else None)
        ids = np.asarray(xp["source_id"], dtype=np.int64)
    out = Path(args.out) if args.out else RAW_DIR / "gaia_xp" / "parallaxes.h5"
    if out.exists() and not args.force:
        print(f"{out} exists; use --force to rebuild")
        return

    client = GaiaArchive(credentials=args.credentials)
    pieces = []
    for begin in range(0, len(ids), args.block_size):
        block = ids[begin : begin + args.block_size]
        table = client.parallaxes(block)
        pieces.append(
            {
                "source_id": np.asarray(table["source_id"], dtype=np.int64),
                "parallax": np.asarray(table["parallax"], dtype=float),
                "parallax_error": np.asarray(table["parallax_error"], dtype=float),
                "parallax_over_error": np.asarray(table["parallax_over_error"], dtype=float),
                "ra": np.asarray(table["ra"], dtype=float),
                "dec": np.asarray(table["dec"], dtype=float),
                "phot_g_mean_mag": np.asarray(table["phot_g_mean_mag"], dtype=float),
            }
        )
        print(f"parallaxes {min(begin + len(block), len(ids))}/{len(ids)}")

    data = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    ssm_io.write_h5(
        out, data, attrs={"n_sources": int(len(data["source_id"])), "source": args.source}
    )
    print(f"wrote {out} ({len(data['source_id'])} stars)")


def cmd_prepare(args):
    from .prepare import prepare_survey

    prepare_survey(
        args.key,
        block_size=args.block_size,
        max_blocks=args.max_blocks,
        force=args.force,
        make_plots=not args.no_plots,
        plots_only=args.plots_only,
        workers=args.workers,
    )


def cmd_prepare_all(args):
    from .prepare import prepare_all

    prepare_all(
        block_size=args.block_size,
        max_blocks=args.max_blocks,
        force=args.force,
        make_plots=not args.no_plots,
        plots_only=args.plots_only,
        workers=args.workers,
    )


def cmd_build_observations(args):
    from .dataset import build_observations

    build_observations(force=args.force)


def cmd_fetch_dustmaps(args):
    """Download Bayestar19, DECaPS (mean only) and CSFD into ``data/dustmaps``."""
    import dustmaps.bayestar
    import dustmaps.csfd
    import dustmaps.decaps

    from . import dust

    dust.configure()
    dustmaps.csfd.fetch()
    dustmaps.bayestar.fetch(version="bayestar2019")
    dustmaps.decaps.fetch(mean_only=True, silence_warnings=True)


def cmd_dust_priors(args):
    """Evaluate the dust maps at every star and store the E prior in the table."""
    import json

    import h5py
    import numpy as np

    from . import dust

    path = Path(args.observations or OBSERVATIONS_PATH)
    with h5py.File(path, "r") as handle:
        star = handle["star"]
        table = {
            key: np.asarray(star[key][:])
            for key in ("ra", "dec", "parallax", "parallax_error", "use_parallax")
        }
    args_ = (
        table["ra"],
        table["dec"],
        table["parallax"],
        table["parallax_error"],
        table["use_parallax"],
    )
    ratios = dust.measure_ratios(*args_, max_stars=args.max_stars)
    s_init = dust.initial_scales(ratios)
    print(json.dumps(ratios, indent=2))
    print("initial scales (none, bayestar19, decaps, csfd):", s_init)
    if args.measure_only:
        return
    priors = dust.compute_priors(*args_)
    dust.write_dust_group(path, priors, s_init=np.asarray(s_init), ratios=json.dumps(ratios))
    print(f"wrote {path}:/dust")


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
    overrides.update(_grid_overrides(args))
    if args.stage is not None:
        overrides["stage"] = args.stage
    if args.init_from is not None:
        overrides["init_from"] = args.init_from
    if getattr(args, "n_gn_steps", None) is not None:
        overrides["n_gn_steps"] = args.n_gn_steps
    elif args.stage in ("latent_init", "latent_init_all"):
        overrides.setdefault("n_gn_steps", 8)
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
def _add_grid_flags(sp) -> None:
    """The model wavelength grid, on every command that has to agree on it."""
    sp.add_argument(
        "--n-wave",
        type=int,
        default=None,
        help="grid points, log-spaced over [lam-min, lam-max] "
        f"(default {ModelConfig().n_wave}, R~177 over 0.3-5.4 um)",
    )
    sp.add_argument(
        "--resolving-power",
        type=float,
        default=None,
        help="use this R instead of the default point count; --n-wave wins if both",
    )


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
    sp.add_argument("--lam-min", type=float, default=None)
    sp.add_argument("--lam-max", type=float, default=None)
    _add_grid_flags(sp)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_download_filters)

    sp = sub.add_parser(
        "plot-filters", help="redraw plots/filters/overview.png from filters.h5"
    )
    sp.set_defaults(func=cmd_plot_filters)

    sp = sub.add_parser(
        "download-xp",
        help="Gaia BP/RP mean spectra + covariance via the AIP DDS",
    )
    sp.add_argument("--release", default="gaiadr4")
    sp.add_argument("--max-stars", type=int, default=None)
    sp.add_argument(
        "--source",
        choices=["archive", "aip"],
        default="archive",
        help="Gaia Archive (account, DR3->DR4 mapping) or the AIP service (token)",
    )
    sp.add_argument(
        "--sample",
        type=int,
        default=None,
        help="draw this many stars at random from the harmonized catalog",
    )
    sp.add_argument("--seed", type=int, default=0, help="seed for --sample")
    sp.add_argument(
        "--providers",
        type=str,
        default="aip:3:1000,archive:1:6",
        help="provider plan, name:workers:block per provider, comma separated "
        "(default: aip:3:1000,archive:1:6; use '' to fetch sequentially)",
    )
    sp.add_argument(
        "--ids-are",
        choices=["dr3", "dr4"],
        default="dr3",
        help="id space of --ids-file: DR3 (translated to DR4) or already DR4",
    )
    sp.add_argument("--shard", type=int, default=0, help="this shard's index")
    sp.add_argument("--shards", type=int, default=1, help="split the sample into this many shards")
    sp.add_argument("--out", type=str, default=None, help="output HDF5 path")
    sp.add_argument(
        "--ids-file",
        type=str,
        default=None,
        help=".npy/.npz of DR4 source ids to download instead of sampling",
    )
    sp.add_argument(
        "--credentials", type=str, default=None, help="path to the archive credential file"
    )
    sp.add_argument(
        "--block-size",
        type=int,
        default=1000,
        help="sources per DDS request (the service caps this at 1000)",
    )
    sp.add_argument("--token", type=str, default=None, help="path to the AIP token")
    sp.add_argument(
        "--dry-run", action="store_true", help="print the DDS request and exit"
    )
    sp.add_argument(
        "--cancel-pending",
        action="store_true",
        help="abort this account's unfinished TAP jobs first (they hold one of "
        "the archive's ten connections each)",
    )
    sp.add_argument(
        "--force",
        action="store_true",
        help="re-download everything, ignoring what is already on disk",
    )
    sp.set_defaults(func=cmd_download_xp)

    sp = sub.add_parser("merge-xp", help="merge parallel download-xp shards")
    sp.add_argument("--pattern", required=True, help="glob of shard files")
    sp.add_argument("--out", required=True)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_merge_xp)

    sp = sub.add_parser(
        "download-parallaxes",
        help="Gaia parallaxes and their errors for the stars of an XP file",
    )
    sp.add_argument("--xp", type=str, default=None, help="XP HDF5 to take the source ids from")
    sp.add_argument("--ids-file", type=str, default=None, help=".npy of DR4 ids instead")
    sp.add_argument("--out", type=str, default=None)
    sp.add_argument("--block-size", type=int, default=500)
    sp.add_argument("--credentials", type=str, default=None)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_download_parallaxes, source="archive")

    sp = sub.add_parser(
        "xp-projection",
        help="build the BP/RP projection matrices from the ensemble mean",
    )
    _add_grid_flags(sp)
    sp.add_argument(
        "--dry-run", action="store_true", help="print the plan and exit"
    )
    sp.set_defaults(func=cmd_xp_projection)

    sp = sub.add_parser("prepare", help="download and crossmatch one survey")
    sp.add_argument("key", choices=[s.key for s in registry.SURVEYS])
    sp.add_argument("--block-size", type=int, default=500)
    sp.add_argument("--max-blocks", type=int, default=None)
    sp.add_argument(
        "--workers",
        type=int,
        default=1,
        help="blocks to query concurrently (independent archive jobs)",
    )
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--no-plots", action="store_true", help="skip the overview figure")
    sp.add_argument(
        "--plots-only",
        action="store_true",
        help="redraw the overview from the prepared table; contacts no archive",
    )
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("prepare-all", help="every registered survey")
    sp.add_argument("--block-size", type=int, default=500)
    sp.add_argument("--max-blocks", type=int, default=None)
    sp.add_argument(
        "--workers",
        type=int,
        default=1,
        help="blocks to query concurrently (independent archive jobs)",
    )
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--no-plots", action="store_true", help="skip the overview figures")
    sp.add_argument(
        "--plots-only",
        action="store_true",
        help="redraw the overviews from the prepared tables; contacts no archive",
    )
    sp.set_defaults(func=cmd_prepare_all)

    sp = sub.add_parser("build-observations", help="joint observation table")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_build_observations)

    sp = sub.add_parser(
        "fetch-dustmaps", help="download Bayestar19, DECaPS (mean) and CSFD (~9 GB)"
    )
    sp.set_defaults(func=cmd_fetch_dustmaps)

    sp = sub.add_parser(
        "dust-priors",
        help="evaluate the dust maps at every star and store the E prior",
    )
    sp.add_argument("--observations", default=None, help="observation table to extend")
    sp.add_argument("--measure-only", action="store_true", help="only compare the maps")
    sp.add_argument("--max-stars", type=int, default=60000, help="stars for the comparison")
    sp.set_defaults(func=cmd_dust_priors)

    sp = sub.add_parser("train", help="interlaced Adam + Gauss-Newton")
    sp.add_argument(
        "--stage",
        choices=["frozen", "latent_init", "latent", "latent_init_all", "full"],
        default=None,
        help="frozen: stars+calibration fixed (high-quality subset); "
        "latent_init: one per-star Gauss-Newton pass only (subset); "
        "latent: stars free, calibration fixed (subset); "
        "latent_init_all: one per-star Gauss-Newton pass only (all stars); "
        "full: everything (default)",
    )
    sp.add_argument("--init-from", default=None, help="run directory to start from")
    sp.add_argument("--run-name", default="debug")
    sp.add_argument("--epochs", type=int, default=None)
    sp.add_argument("--batch-size", type=int, default=None)
    sp.add_argument("--learning-rate", type=float, default=None)
    sp.add_argument(
        "--n-gn-steps", type=int, default=None,
        help="Gauss-Newton steps per star per batch (latent_init/latent_init_all default: 8)",
    )
    _add_grid_flags(sp)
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
