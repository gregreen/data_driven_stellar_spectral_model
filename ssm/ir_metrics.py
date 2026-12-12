"""Numbers that say how a trained model's spectrum behaves, for comparing runs.

Used by the penalty experiments (``scripts/ir_penalty_sweep.py``,
``scripts/ir_wiggle_tests.py``).  All of them look at the *model*, not at the data:

* ``ir_roughness``      the undulations above 1.5 um that remain after removing a
                        straight line in ln(lambda): rms and peak-to-peak of ln F;
* ``hot_line_curvature`` curvature rms of ln F at 0.3-0.4 um for a hot star, which is
                        what a Balmer series makes large -- the line sharpness that
                        a too-strong penalty destroys;
* ``logg_response``     F(log g = 1.55) / F(log g = 4.4) at 0.6 um, a sanity check
                        that the radius-log g dependence has been learned;
* ``feh_response``      F([Fe/H] = -1.5) / F([Fe/H] = 0) at 0.6 um for a solar-type
                        dwarf: a penalty on the stellar-type gradient that flattens the
                        model toward a featureless spectrum shows up here;
* ``theta_d1_std``, ``theta_d2_mean``  the two stellar-type-gradient quantities the
                        ``smooth_theta_*`` penalties act on, measured on 1024 stars.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

IR_LAM_UM = 1.5

#: (Teff K, [Fe/H], log g) of four stars spanning the sample.
REFERENCE_STARS = ((4300.0, -0.5, 2.0), (5000.0, -0.3, 3.5), (5800.0, 0.0, 4.4), (6500.0, -0.5, 4.2))


def ir_roughness(ln_f, lam, lam_min_um: float = IR_LAM_UM):
    """Mean ``(rms, peak-to-peak)`` of the detrended undulations above ``lam_min_um``.

    ``ln_f`` is ``(n_star, n_wave)`` (or one spectrum); ``lam`` in Angstrom.
    """
    lam = np.asarray(lam, dtype=float)
    sel = lam >= lam_min_um * 1.0e4
    x = np.log(lam[sel])
    out = []
    for row in np.atleast_2d(np.asarray(ln_f, dtype=float)):
        resid = row[sel] - np.polyval(np.polyfit(x, row[sel], 1), x)
        out.append((resid.std(), np.ptp(resid)))
    return tuple(np.mean(out, axis=0))


def curvature_rms(ln_f, lam, lo_um: float, hi_um: float) -> float:
    """rms of ``d^2 ln F / d ln(lambda)^2`` over ``[lo_um, hi_um]``."""
    lam = np.asarray(lam, dtype=float)
    dln = np.diff(np.log(lam))
    y = np.atleast_2d(np.asarray(ln_f, dtype=float))
    curv = (y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]) / dln[1:] ** 2
    um = lam[1:-1] / 1.0e4
    sel = (um >= lo_um) & (um <= hi_um)
    return float(np.sqrt(np.mean(curv[:, sel] ** 2)))


def run_metrics(run_dir, *, n_stars: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Spectrum and training-history metrics of a finished (or checkpointed) run."""
    import json

    import jax.numpy as jnp

    from .config import ModelConfig, WavelengthGrid
    from .filters import load_band_set
    from .model import intrinsic_ln_f
    from .train import load_global

    run_dir = Path(run_dir)
    cfg = ModelConfig.load(run_dir / "config.json")
    bandset = load_band_set()
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    gp = load_global(run_dir / "params.npz", cfg, bandset, grid)
    lam = np.asarray(bandset.lam)
    lam_j = jnp.asarray(lam, dtype=jnp.float32)

    def spectra(theta):
        return np.asarray(intrinsic_ln_f(gp, jnp.asarray(theta, dtype=jnp.float32), cfg, lam_j), dtype=float)

    latent = np.load(run_dir / "latents.npz")["latent"]
    pick = np.random.default_rng(seed).choice(len(latent), min(n_stars, len(latent)), replace=False)
    rms, ptp = ir_roughness(spectra(latent[pick, :4]), lam)
    ref = np.array([[5.0 * np.log(t / 5000.0), f, g, 0.0] for t, f, g in REFERENCE_STARS])
    rms4, ptp4 = ir_roughness(spectra(ref), lam)

    hot = spectra([[5.0 * np.log(9000.0 / 5000.0), 0.0, 4.0, 0.0]])
    i6 = int(np.argmin(np.abs(lam - 6000.0)))
    low = spectra([[5.0 * np.log(4383.0 / 5000.0), -0.67, 1.55, 0.0]])[0, i6]
    high = spectra([[5.0 * np.log(4383.0 / 5000.0), -0.67, 4.4, 0.0]])[0, i6]

    solar = np.array([[0.0, 0.0, 4.4, 0.0]])
    metal_poor = np.array([[0.0, -1.5, 4.4, 0.0]])
    feh_response = float(np.exp(spectra(metal_poor)[0, i6] - spectra(solar)[0, i6]))

    from .train import _theta_smoothness

    d1, d2 = _theta_smoothness(gp, cfg, bandset, jnp.asarray(latent[pick[:1024]]))

    history = json.load(open(run_dir / "history.json"))
    tail = history[-200:]
    mean = lambda key: float(np.mean([r[key] for r in tail if key in r]))
    val = [r["val_loss"] for r in history if "val_loss" in r]
    return {
        "steps": len(history),
        "ir_rms_stars": rms, "ir_ptp_stars": ptp, "ir_rms_ref": rms4, "ir_ptp_ref": ptp4,
        "hot_line_curvature": curvature_rms(hot, lam, 0.3, 0.4),
        "logg_response": float(np.exp(low - high)),
        "feh_response": feh_response,
        "theta_d1_std": float(np.std(np.asarray(d1))), "theta_d2_mean": float(np.mean(np.asarray(d2))),
        "loss": mean("loss"), "val_loss": float(val[-1]) if val else float("nan"),
        "dev_photometry": mean("dev_photometry"), "dev_xp_bp": mean("dev_xp_bp"), "dev_xp_rp": mean("dev_xp_rp"),
        "rejected": int(sum(r.get("rejected", 0) for r in history)),
    }
