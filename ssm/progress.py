"""Training progress: the metrics history and the six-panel progress figure.

Two things live here, both called from the training loop while it runs:

* :func:`record` — append one step's metrics to the history list, turning the
  jitted scalars into floats and folding the penalty categories into a total;
* :func:`progress_figure` — the picture that says whether the run is healthy.

The figure is deliberately about *diagnosis*, not decoration:

===============  ==========================================================
panel            question it answers
===============  ==========================================================
top left         is the loss still falling, and are the priors saturating?
                 (loss linear, total penalty log, second axis)
top right        the same for the second half of the run so far, both axes
                 linear, so a fall from 0.62 to 0.58 is visible instead of
                 hidden under the first epoch's drop.  Training and
                 validation are overlaid: the gap is the overfitting signal.
top far right    which observable is driving the fit?  The mean deviance of
                 each observable (photometry, XP BP, XP RP, parallax, priors)
                 over the stars that have it.
bottom left      do the model spectra look like stars?  Eight temperatures
                 along the main sequence, solar composition.
bottom middle    does metallicity do the right thing?  Seven [Fe/H] relative
                 to the solar-abundance spectrum.
bottom right     what extinction curve has the model learned?  ``R(lambda|xi)``
                 for nine values of ``xi``, against CCM89.
===============  ==========================================================

All three bottom panels share the ``x = a - b / lambda**c`` axis used by the survey
overview figures, so the blue end — where the flux actually carries the
temperature and metallicity information — is not crushed into a corner.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

#: Temperatures (K) for the spectrum panel, logarithmic from 3000 to 20000.
SPECTRUM_TEFF = tuple(np.geomspace(3000.0, 20000.0, 8).round(0))

#: Metallicities for the ratio panel.
SPECTRUM_FEH = tuple(np.linspace(-2.5, 0.5, 7))

#: Physical values of ``xi`` for the extinction-curve panel, spanning the
#: central four standard deviations of the prior near the origin.
EXTINCTION_XI = tuple(np.linspace(-2.0, 2.0, 9))

#: Observable deviances in the history, with the colour each is drawn in.
DEVIANCE_SERIES = (
    ("dev_xp_bp", "XP BP", "#1f5fbf"),
    ("dev_xp_rp", "XP RP", "#c02020"),
    ("dev_photometry", "photometry", "k"),
    ("dev_parallax", "parallax", "tab:green"),
    ("dev_prior", "priors", "tab:orange"),
)

#: Solar-like reference for both panels.
TEFF_SOLAR = 5772.0
LOGG_SOLAR = 4.44

#: Main-sequence (Teff, log g) anchor points, interpolated in log10 Teff.
#: A real isochrone would be better, but the point of the panel is to check the
#: spectra move sensibly with temperature, and a smooth monotone relation does
#: that without another data dependency.
_MS_LOGG = (
    (3000.0, 4.90),
    (3500.0, 4.80),
    (4500.0, 4.60),
    (5772.0, 4.44),
    (7000.0, 4.30),
    (9000.0, 4.10),
    (12000.0, 3.95),
    (20000.0, 3.80),
)


def main_sequence_logg(teff):
    """Interpolate ``log g`` along the main sequence at ``teff`` (K)."""
    teff = np.asarray(teff, dtype=float)
    ln_t = np.log10(teff)
    x = np.log10([t for t, _ in _MS_LOGG])
    y = np.array([g for _, g in _MS_LOGG])
    return np.interp(ln_t, x, y)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def record(
    step: int,
    epoch: int,
    metrics: Dict[str, float],
    penalty_groups: Sequence[str],
    *,
    val: Optional[Dict[str, float]] = None,
    seconds: Optional[float] = None,
) -> Dict[str, float]:
    """One row of the history: the pieces, their total, and the validation."""
    row = {"step": int(step), "epoch": int(epoch)}
    row["nll"] = float(metrics["nll"])
    total = 0.0
    for name in penalty_groups:
        value = float(metrics[f"pen_{name}"])
        row[f"pen_{name}"] = value
        total += value
    row["pen_total"] = total
    row["loss"] = float(metrics["loss"])
    # Per-observable mean deviance, and whether the optimizer accepted the step.
    for key, value in metrics.items():
        if key.startswith("dev_"):
            row[key] = float(value)
    if "sane" in metrics:
        row["rejected"] = int(not bool(metrics["sane"]))
    if val is not None:
        row["val_nll"] = float(val["nll"])
        row["val_pen_total"] = float(val["pen_total"])
        row["val_loss"] = float(val["loss"])
    if seconds is not None:
        row["seconds"] = float(seconds)
    return row


def save_history(history: List[Dict[str, float]], path: Path) -> None:
    """Write the metrics history as JSON, atomically enough for a crash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(history, f, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _series(history, key):
    return np.array([row.get(key, np.nan) for row in history], dtype=float)


def _panel_loss(ax, history, penalty_groups, *, linear_penalty: bool, x_min=None):
    """Loss on the left axis, penalties on the right."""
    steps = _series(history, "step")
    loss = _series(history, "loss")
    keep = np.isfinite(loss)
    if x_min is not None:
        keep &= steps >= x_min

    ax.plot(steps[keep], loss[keep], color="tab:blue", lw=1.2, label="loss")
    val = _series(history, "val_loss")
    val_keep = keep & np.isfinite(val)
    if val_keep.any():
        ax.plot(
            steps[val_keep], val[val_keep], color="tab:cyan", lw=1.0,
            ls="--", label="validation",
        )
    ax.set_xlabel("step", fontsize=8)
    ax.set_ylabel("loss (NLL + penalties)", fontsize=8, color="tab:blue")
    ax.tick_params(labelsize=7)

    other = ax.twinx()
    for i, name in enumerate(penalty_groups):
        pen = _series(history, f"pen_{name}")
        pen = np.where(pen > 0, pen, np.nan)  # a log axis cannot show zero
        other.plot(steps[keep], pen[keep], lw=0.9, alpha=0.85,
                   color=f"C{i + 1}", label=name)
    other.set_yscale("linear" if linear_penalty else "log")
    other.set_ylabel("penalty", fontsize=8, color="0.35")
    other.tick_params(labelsize=7)
    ax.grid(alpha=0.1)
    other.grid(alpha=0.1, axis="y", ls=":")
    return ax, other


def _spectrum_panels(fig, gx, gy, axes, gp, cfg, bandset):
    """Bottom row: the model's own spectra, and what [Fe/H] does to them."""
    import jax.numpy as jnp
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from .diagnostics import _wavelength_axis
    from .model import intrinsic_ln_f

    lam = np.asarray(bandset.lam, dtype=float)
    lam_um = lam / 1.0e4

    def spectra(teff, logg, feh, alpha=0.0):
        teff = np.atleast_1d(np.asarray(teff, dtype=float))
        shape = teff.shape
        cols = [
            5.0 * np.log(teff / 5000.0),
            np.broadcast_to(np.asarray(feh, dtype=float), shape),
            np.broadcast_to(np.asarray(logg, dtype=float), shape),
            np.broadcast_to(np.asarray(alpha, dtype=float), shape),
        ]
        theta = jnp.asarray(np.stack(cols, axis=-1), dtype=jnp.float32)
        ln_f = intrinsic_ln_f(gp, theta, cfg, jnp.asarray(lam, dtype=jnp.float32))
        return np.exp(np.asarray(ln_f, dtype=float))

    # -- temperatures -----------------------------------------------------
    ax = axes[0]
    teffs = np.asarray(SPECTRUM_TEFF, dtype=float)
    flux = spectra(teffs, main_sequence_logg(teffs), np.zeros_like(teffs))
    # The colour bar is in units of 1000 K: the interesting range is 3-20 kK and
    # two-digit numbers read faster than four.
    norm = Normalize(vmin=teffs.min() / 1000.0, vmax=teffs.max() / 1000.0)
    cmap = _plt().get_cmap("coolwarm_r")
    for t, f in zip(teffs, flux):
        ax.plot(lam_um, f, lw=1.0, color=cmap(norm(t / 1000.0)))
    _wavelength_axis(ax, float(lam_um.min()), float(lam_um.max()))
    # Log flux: the spectra span more than a decade between the blue end and
    # the Rayleigh-Jeans tail, and the temperature-dependent slope is the whole
    # point of the panel.
    ax.set_yscale("log")
    # The model's internal unit, stated on the axis so the panel is readable
    # without going back to the README: 1e-18 W m^-2 nm^-1 at 1 kpc.
    ax.set_ylabel(
        r"$F_\lambda$ (1 kpc) [$10^{-18}$ W m$^{-2}$ nm$^{-1}$]", fontsize=8
    )
    ax.set_xlabel(r"wavelength [$\mathrm{\mu}$m]", fontsize=8)
    ax.set_title(
        r"solar [Fe/H], [$\alpha$/Fe], main-sequence $\log g$", fontsize=8
    )
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.1)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
        pad=0.10, fraction=0.07, label=r"$T_\mathrm{eff}$ (1000 K)",
    ).ax.tick_params(labelsize=7)

    # -- metallicities ----------------------------------------------------
    ax = axes[1]
    fehs = np.asarray(SPECTRUM_FEH, dtype=float)
    flux = spectra(np.full_like(fehs, TEFF_SOLAR), LOGG_SOLAR, fehs)
    solar = spectra(np.array([TEFF_SOLAR]), LOGG_SOLAR, np.zeros(1))[0]
    ratio = flux / solar[None, :]
    norm = Normalize(vmin=fehs.min(), vmax=fehs.max())
    cmap = _plt().get_cmap("turbo")
    for z, r in zip(fehs, ratio):
        ax.plot(lam_um, r, lw=1.0, color=cmap(norm(z)))
    _wavelength_axis(ax, float(lam_um.min()), float(lam_um.max()))
    # Log, like the panel beside it: the metal lines move the flux by a few per
    # cent and the ratio is not symmetric about one, so equal multiplicative
    # changes should be equal distances.
    ax.set_yscale("log")
    ax.set_ylabel(r"$F_\lambda$ / $F_\lambda(\mathrm{[Fe/H]}=0)$", fontsize=8)
    ax.set_xlabel(r"wavelength [$\mathrm{\mu}$m]", fontsize=8)
    ax.set_title("metallicity, solar-like otherwise", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.1)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
        pad=0.10, fraction=0.07, label="[Fe/H]",
    ).ax.tick_params(labelsize=7)


def _panel_deviances(ax, history) -> None:
    """Mean ``-2 ln L`` of each observable, over the stars that have it."""
    steps = _series(history, "step")
    drawn = False
    for key, label, colour in DEVIANCE_SERIES:
        values = _series(history, key)
        # A log axis cannot show zero, and a held-fixed quantity (the parallax
        # distance in the frozen stage) sits at ~1e-11; both would flatten the rest.
        values = np.where(values > 1.0e-2, values, np.nan)
        if np.isfinite(values).any():
            ax.plot(steps, values, lw=0.9, color=colour, label=label)
            drawn = True
    if drawn:
        ax.set_yscale("log")
        ax.legend(fontsize=6, ncol=2, loc="best")
    else:
        ax.text(0.5, 0.5, "no per-observable history", ha="center", va="center",
                transform=ax.transAxes, fontsize=8)
    ax.set_xlabel("step", fontsize=8)
    ax.set_ylabel(r"mean $-2\ln L$ per star with the observable", fontsize=8)
    ax.set_title("deviance by observable", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.1, which="both", lw=0.4)


def _extinction_panel(fig, ax, gp, bandset) -> None:
    """``R(lambda | xi)`` for nine values of ``xi``, with CCM89 for reference."""
    import jax.numpy as jnp
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from .config import EXTINCTION_REF_WAVELENGTH
    from .diagnostics import _wavelength_axis
    from .extinction import ccm89_a_over_ebv, extinction_ratio

    lam = np.asarray(bandset.lam, dtype=float)
    lam_um = lam / 1.0e4
    xis = np.asarray(EXTINCTION_XI, dtype=float)
    ratio = np.asarray(
        extinction_ratio(
            gp.ln_r0, gp.dln_r, jnp.asarray(xis, dtype=jnp.float32),
            jnp.asarray(lam, dtype=jnp.float32),
        ),
        dtype=float,
    )

    norm = Normalize(vmin=xis.min(), vmax=xis.max())
    cmap = _plt().get_cmap("coolwarm_r")
    for xi, r in zip(xis, ratio):
        ax.plot(lam_um, r, lw=1.0, color=cmap(norm(xi)))

    ccm = ccm89_a_over_ebv(lam, rv=3.1)
    ccm = ccm / np.interp(EXTINCTION_REF_WAVELENGTH, lam, ccm)
    ax.plot(lam_um, ccm, lw=0.9, ls="--", color="k", label=r"CCM89, $R_V=3.1$")
    ax.axhline(1.0, lw=0.5, color="0.5")

    _wavelength_axis(ax, float(lam_um.min()), float(lam_um.max()))
    ax.set_yscale("log")
    ax.set_ylabel(r"$R(\lambda\,|\,\xi) = A(\lambda)/A(5500\,\mathrm{\AA})$", fontsize=8)
    ax.set_xlabel(r"wavelength [$\mathrm{\mu}$m]", fontsize=8)
    ax.set_title(r"extinction curve", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.1, which="both", lw=0.4)
    ax.legend(fontsize=6, loc="upper right")
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
        pad=0.10, fraction=0.07, label=r"$\xi$",
    ).ax.tick_params(labelsize=7)


def progress_figure(
    history: List[Dict[str, float]],
    gp,
    cfg,
    bandset,
    path: Path,
    *,
    penalty_groups: Sequence[str],
    title: str = "",
) -> Optional[Path]:
    """Draw and save the six-panel progress figure.  Never raises."""
    try:
        plt = _plt()
        # Taller, with the extra height given to the spectrum panels: the top row
        # is two loss curves that need only a few inches, while the bottom row is
        # where the model's shape is actually judged.
        fig, axes = plt.subplots(
            2, 3, figsize=(19, 11), gridspec_kw={"height_ratios": [1.0, 1.7]}
        )

        ax, other = _panel_loss(axes[0, 0], history, penalty_groups, linear_penalty=False)
        handles, labels = ax.get_legend_handles_labels()
        h2, l2 = other.get_legend_handles_labels()
        ax.legend(handles + h2, labels + l2, fontsize=6, ncol=2, loc="best")
        ax.set_title("loss and penalties", fontsize=9)

        steps = _series(history, "step")
        half = float(steps.max()) / 2.0 if len(steps) else 0.0
        ax, other = _panel_loss(
            axes[0, 1], history, penalty_groups, linear_penalty=True, x_min=half
        )
        ax.set_title(f"second half so far (step >= {half:.0f})", fontsize=9)

        _panel_deviances(axes[0, 2], history)

        _spectrum_panels(fig, 2, 2, (axes[1, 0], axes[1, 1]), gp, cfg, bandset)
        _extinction_panel(fig, axes[1, 2], gp, bandset)

        if title:
            fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path
    except Exception as exc:  # noqa: BLE001 - a figure must never fail a run
        log.warning("could not draw the progress figure: %s", exc)
        return None
