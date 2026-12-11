"""Assemble every prepared survey into one joint observation table.

The output, ``data/observations.h5``, is deliberately a *dense* array of shape
``(n_star, n_band)`` for value, sigma and a boolean mask.  With a handful of
surveys that is a few tens of megabytes and it makes the batched forward pass a
single gather; a ragged layout can come later if the band count grows.

Values stay in the catalog's native space: flux (nanomaggies) for a survey that
reports fluxes, AB magnitudes for an AB catalog, Vega magnitudes for a Vega
catalog.  ``obs/space`` records which, and the likelihood is Gaussian in that
space.

It also materialises the Gaussian prior on theta as a whitening matrix
(``prior_chol``, lower Cholesky of the precision), which is what the
Gauss-Newton solver consumes.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from . import io, registry
from .config import (
    N_PARAMS,
    OBSERVATIONS_PATH,
    PHOT_ERROR_FLOOR_FRAC,
    PHOT_ERROR_FLOOR_MAG,
    PRIORS_PATH,
    survey_path,
)
from .priors import load_priors
from .surveys import gaia_phot_astrometry
from .surveys.base import SPACE_FLUX

log = logging.getLogger(__name__)


def _prior_whitening(cov: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor of ``cov^{-1}`` for every star."""
    n = len(cov)
    out = np.empty((n, N_PARAMS, N_PARAMS), dtype=np.float32)
    for i in range(n):
        c = 0.5 * (cov[i] + cov[i].T)
        try:
            prec = np.linalg.inv(c)
        except np.linalg.LinAlgError:
            prec = np.eye(N_PARAMS)
        prec = 0.5 * (prec + prec.T)
        # Guard against tiny negative eigenvalues of a nearly singular block.
        w, v = np.linalg.eigh(prec)
        prec = (v * np.maximum(w, 1e-12)) @ v.T
        out[i] = np.linalg.cholesky(prec)
    return out


def build_observations(
    out_path: Path = OBSERVATIONS_PATH,
    priors_path=None,
    force: bool = False,
) -> Path:
    out_path = Path(out_path)
    if out_path.exists() and not force:
        log.info("%s exists; use --force to rebuild", out_path)
        return out_path

    priors = load_priors(priors_path or PRIORS_PATH)
    bands = registry.all_bands()
    index = registry.band_index()
    space_of = {(survey, name): space for survey, name, _, space, _ in bands}
    n_star = len(priors["source_id"])
    n_band = len(bands)

    value = np.zeros((n_star, n_band), dtype=np.float32)
    error = np.ones((n_star, n_band), dtype=np.float32)
    mask = np.zeros((n_star, n_band), dtype=bool)

    def fill(survey: str, band: str, star_index, v, e, space: int):
        j = index[(survey, band)]
        star_index = np.asarray(star_index, dtype=np.int64)
        v = np.asarray(v, dtype=np.float64)
        e = np.asarray(e, dtype=np.float64)
        good = np.isfinite(v) & np.isfinite(e) & (e > 0)
        if not np.any(good):
            return 0
        si = star_index[good]
        value[si, j] = v[good]
        # A fractional floor in flux is the same as a floor in magnitudes.
        if space == SPACE_FLUX:
            floor = PHOT_ERROR_FLOOR_FRAC * np.abs(v[good])
        else:
            floor = PHOT_ERROR_FLOOR_MAG
        error[si, j] = np.hypot(e[good], floor)
        mask[si, j] = True
        return int(good.sum())

    counts = {}
    # --- each prepared survey ---------------------------------------------
    for spec in registry.SURVEYS:
        path = survey_path(spec.key)
        if not path.exists():
            log.warning("%s not prepared; skipping", spec.key)
            continue
        table = io.read_h5(path)
        table.pop("__attrs__", None)
        for band in spec.bands:
            vkey, ekey = f"value_{band.name}", f"error_{band.name}"
            if vkey not in table:
                continue
            counts[f"{spec.key}_{band.name}"] = fill(
                spec.key,
                band.name,
                table["star_index"],
                table[vkey],
                table[ekey],
                space=space_of[(spec.key, band.name)],
            )

    prior_cov = np.asarray(priors["cov_x"], dtype=np.float64)
    prior_chol = _prior_whitening(prior_cov)
    prior_mean = np.asarray(priors["x"], dtype=np.float32)

    # --- Gaia parallax, from the prepared Gaia survey ----------------------
    # Gaia is a survey like any other, so its astrometry arrives the same way
    # its photometry does.  The mask is the module's: no S/N or positivity cut,
    # only failed solutions (RUWE > 1.4).
    use_parallax = np.zeros(n_star, dtype=bool)
    parallax = np.zeros(n_star, dtype=np.float64)
    parallax_error = np.ones(n_star, dtype=np.float64)
    gaia_path = survey_path("gaia")
    if gaia_path.exists():
        gaia = io.read_h5(gaia_path)
        gaia.pop("__attrs__", None)
        try:
            plx, plx_err, usable = gaia_phot_astrometry.parallax(gaia)
        except KeyError as exc:
            log.warning("gaia table lacks %s; no parallax in the fit", exc)
        else:
            si = np.asarray(gaia["star_index"], dtype=np.int64)
            parallax[si] = plx
            parallax_error[si] = plx_err
            use_parallax[si] = (
                usable & np.isfinite(plx) & np.isfinite(plx_err)
            )
    else:
        log.warning("gaia not prepared; the fit will carry no parallaxes")

    # Unused parallaxes must carry finite numbers: a NaN in the branch that
    # jnp.where discards still produces a NaN in the reverse-mode gradient
    # (0 * NaN), which poisons the parallax zero point.
    parallax = np.where(use_parallax, parallax, 0.0).astype(np.float32)
    parallax_error = np.where(use_parallax, parallax_error, 1.0).astype(np.float32)

    data = {
        "star": {
            "source_id": np.asarray(priors["source_id"], dtype=np.int64),
            "ra": np.asarray(priors["ra"], dtype=np.float64),
            "dec": np.asarray(priors["dec"], dtype=np.float64),
            "prior_mean": prior_mean,
            "prior_cov": prior_cov.astype(np.float32),
            "prior_chol": prior_chol,
            "measured": np.asarray(priors["measured"], dtype=bool),
            "parallax": parallax,
            "parallax_error": parallax_error,
            "use_parallax": use_parallax,
            "params_source": np.asarray(priors["params_source"], dtype=np.int64),
        },
        "obs": {
            "value": value,
            "error": error,
            "mask": mask,
        },
        "bands": {
            "survey": [survey for survey, *_ in bands],
            "name": [name for _, name, *_ in bands],
            "svo_id": [svo for _, _, svo, *_ in bands],
            "space": np.array([space for *_, space, _ in bands], dtype=np.int32),
            "ab_offset": np.array(
                [ab for *_, ab in bands], dtype=np.float32
            ),
            "pivot": np.full(n_band, np.nan, dtype=np.float32),
        },
    }

    io.write_h5(
        out_path,
        data,
        attrs={
            "n_stars": n_star,
            "n_bands": n_band,
            "n_stars_with_any_band": int(np.any(mask, axis=1).sum()),
            "n_stars_with_parallax": int(np.sum(data["star"]["use_parallax"])),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )

    summary = {
        "n_stars": int(n_star),
        "n_bands": int(n_band),
        "n_stars_with_any_band": int(np.any(mask, axis=1).sum()),
        "n_stars_with_parallax": int(np.sum(data["star"]["use_parallax"])),
        "n_observations": int(mask.sum()),
        "per_band": counts,
    }
    with open(out_path.with_suffix(".json"), "w") as f:
        json.dump(summary, f, indent=2)
    log.info(
        "%d stars, %d bands, %d photometric measurements, %d stars with parallax",
        summary["n_stars"],
        summary["n_bands"],
        summary["n_observations"],
        summary["n_stars_with_parallax"],
    )
    return out_path


def load_observations(path: Path = OBSERVATIONS_PATH) -> dict:
    data = io.read_h5(path)
    attrs = data.pop("__attrs__", {})
    star = data["star"]
    obs = data["obs"]
    out = {
        "source_id": star["source_id"],
        "ra": star["ra"],
        "dec": star["dec"],
        "prior_mean": star["prior_mean"],
        "prior_cov": star["prior_cov"],
        "prior_chol": star["prior_chol"],
        "measured": star["measured"],
        "parallax": star["parallax"],
        "parallax_error": star["parallax_error"],
        "use_parallax": star["use_parallax"],
        "value": obs["value"],
        "error": obs["error"],
        "mask": obs["mask"],
        "space": data["bands"]["space"],
        "ab_offset": data["bands"]["ab_offset"],
        "band_names": tuple(
            f"{s}_{n}" for s, n in zip(data["bands"]["survey"], data["bands"]["name"])
        ),
        "attrs": attrs,
    }
    # Gaia XP, when the table carries it.  The covariance is a property of each
    # measurement, so it arrives per star as a packed lower Cholesky factor.
    if "xp" in data:
        from .xp_data import load_xp

        out.update(load_xp(path, len(star["source_id"])))
    # The dust-map prior on E, when ``ssm dust-priors`` has been run.
    from .dust import load_dust

    out.update(load_dust(path))
    return out
