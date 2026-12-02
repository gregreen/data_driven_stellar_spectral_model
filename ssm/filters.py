"""Filter curves, band integration and the per-band calibration model.

A filter is a sampled response ``T(lambda)`` on the model wavelength grid.  The
predicted AB magnitude in a band is

    m = -2.5 log10( integral f_lambda T lambda dlambda
                    / integral T lambda dlambda )  +  K(lambda_p)  +  z_b,

where ``lambda_p`` is the pivot wavelength of the (perturbed) response and the
constant ``K`` converts a band-averaged ``f_lambda`` to the AB system.  Because
the model spectrum is a vector with bin widths, the integrals are weighted sums,
and the first one is evaluated with ``logsumexp`` (stable in log space).

The learned per-band calibration is

    T'(lambda) = T(lambda) * exp(a_b * x + c_b * x^2),   x = (lambda - lambda_p)/width

plus a magnitude zero point ``z_b``.  The shape terms have no constant term
(that would be degenerate with ``z_b``); the priors on ``a`` and ``c`` are narrow,
so the response may bend but not be reinvented.

Filter curves come from the SVO Filter Profile Service via
``astroquery.svo_fps.SvoFps``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from . import io
from .config import (
    AB_ZERO_JY,
    C_ANGSTROM_PER_S,
    FILTERS_PATH,
    FLUX_UNIT_ERG_S_CM2_AA,
    JY_IN_CGS,
    WavelengthGrid,
)

log = logging.getLogger(__name__)

#: Band-averaged f_lambda (in our units) -> AB magnitude.
#:
#: m = -2.5 log10( f_unit * exp(lnf) * lambda_p^2 / (c * 3631 Jy) )
AB_MAG_CONST = -2.5 * np.log10(
    FLUX_UNIT_ERG_S_CM2_AA / (C_ANGSTROM_PER_S * AB_ZERO_JY * JY_IN_CGS)
)

#: Photometric observations are stored as AB flux densities in nanomaggies:
#: ``m_AB = 22.5 - 2.5 log10(f / nJy)``.  Nanomaggies are the natural unit for
#: surveys that publish fluxes (unWISE, SDSS), and they are additive, so a
#: non-detection remains a finite, possibly negative, measurement.
NANOMAGGIE_ZP = 22.5
NANOMAGGIE_CGS = AB_ZERO_JY * JY_IN_CGS * 1.0e-9  # erg s^-1 cm^-2 Hz^-1


def flux_to_ab_magnitude(flux_nmgy):
    """AB magnitude of a flux density in nanomaggies (JAX-compatible)."""
    import jax.numpy as jnp

    return NANOMAGGIE_ZP - 2.5 * jnp.log10(flux_nmgy)


def ab_magnitude_to_flux(mag_ab):
    """Flux density in nanomaggies from an AB magnitude (JAX-compatible)."""
    import jax.numpy as jnp

    return 10.0 ** ((NANOMAGGIE_ZP - mag_ab) / 2.5)


def ab_magnitude(ln_f, lam_angstrom):
    """AB magnitude of a flux density ``exp(ln_f)`` at wavelength ``lam``."""
    import jax.numpy as jnp

    return -2.5 / jnp.log(10.0) * (
        ln_f + 2.0 * jnp.log(lam_angstrom) + jnp.log(FLUX_UNIT_ERG_S_CM2_AA)
        - jnp.log(C_ANGSTROM_PER_S)
        - jnp.log(AB_ZERO_JY * JY_IN_CGS)
    )


# ---------------------------------------------------------------------------
# SVO download
# ---------------------------------------------------------------------------
def download_transmission(svo_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(wavelength_angstrom, transmission)`` for an SVO filter id."""
    from astroquery.svo_fps import SvoFps

    table = SvoFps.get_transmission_data(svo_id)
    names = {name.lower(): name for name in table.colnames}
    wave_col = names.get("wavelength") or names.get("lambda")
    trans_col = names.get("transmission") or names.get("throughput")
    if wave_col is None or trans_col is None:
        raise ValueError(f"unexpected SVO columns for {svo_id}: {table.colnames}")
    wave = np.asarray(table[wave_col], dtype=float)
    trans = np.asarray(table[trans_col], dtype=float)
    order = np.argsort(wave)
    return wave[order], trans[order]


def resample_onto_grid(
    grid: WavelengthGrid, wave: np.ndarray, trans: np.ndarray
) -> np.ndarray:
    """Linear interpolation of a filter response onto the model grid.

    The response is treated as zero outside the tabulated range; that is the
    right thing for a filter curve, which is already ~1e-4 at its edges.
    """
    out = np.interp(grid.lam, wave, trans, left=0.0, right=0.0)
    out[out < 0] = 0.0
    return out


def pivot_wavelength(lam: np.ndarray, trans: np.ndarray) -> float:
    num = np.sum(lam * trans)
    den = np.sum(trans / lam)
    if num <= 0 or den <= 0:
        return float("nan")
    return float(np.sqrt(num / den))


# ---------------------------------------------------------------------------
# The band set used by the likelihood
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BandSet:
    """Filter bank sampled on the model grid (JAX arrays)."""

    lam: np.ndarray            # (n_wave,)
    dlam: np.ndarray           # (n_wave,)
    transmission: np.ndarray   # (n_band, n_wave)
    pivot: np.ndarray          # (n_band,)
    width: np.ndarray          # (n_band,) characteristic width, for x
    space: np.ndarray          # (n_band,) 0 flux, 1 AB mag, 2 Vega mag
    ab_offset: np.ndarray      # (n_band,) AB - Vega (used only for space 2)
    names: Tuple[str, ...]
    surveys: Tuple[str, ...]

    @property
    def n_band(self) -> int:
        return len(self.names)

    # ------------------------------------------------------------------
    def perturbed(self, shape_a, shape_c):
        """Perturbed responses and their pivot wavelengths (JAX)."""
        import jax.numpy as jnp

        inband = self.transmission > 0.0
        x = (self.lam[None, :] - self.pivot[:, None]) / self.width[:, None]
        # The perturbation is only defined where the response is: outside the
        # band x is huge (the grid reaches 10.5 um, a narrow J-PLUS filter has a
        # width of a few hundred Angstrom), so exp(ln_t) overflows and its
        # gradient is 0 * inf = nan even though ``where`` discards the value.
        # Zeroing x outside the band keeps every quantity finite; the response
        # is masked to zero there anyway.
        x = jnp.where(inband, x, 0.0)
        ln_t = jnp.log(jnp.where(inband, self.transmission, 1.0))
        ln_t = ln_t + shape_a[:, None] * x + shape_c[:, None] * x**2
        t = jnp.where(inband, jnp.exp(ln_t), 0.0)
        num = jnp.sum(self.lam[None, :] * t, axis=1)
        den = jnp.sum(t / self.lam[None, :], axis=1)
        pivot = jnp.sqrt(num / jnp.maximum(den, 1e-300))
        return t, pivot

    # ------------------------------------------------------------------
    def _band_integral(self, ln_f, shape_a, shape_c):
        """Log of the band-averaged ``f_lambda`` (model units) and the pivot."""
        import jax.numpy as jnp

        from jax.scipy.special import logsumexp

        t, pivot = self.perturbed(shape_a, shape_c)
        weight = t * self.lam[None, :] * self.dlam[None, :]

        # logsumexp keeps the band integral stable when the spectrum spans many
        # orders of magnitude, which it does between 3000 A and 5.5 um.
        ln_weight = jnp.log(jnp.maximum(weight, 1e-300))
        ln_num = logsumexp(ln_f[None, :] + ln_weight, axis=1)
        ln_den = jnp.log(jnp.sum(weight, axis=1))
        return ln_num - ln_den, pivot

    # ------------------------------------------------------------------
    def predicted_fluxes(self, ln_f, shape_a, shape_c, zeropoint):
        """Predicted AB flux densities in **nanomaggies**, shape ``(n_band,)``.

        Used for bands whose catalog reports fluxes; a flux is well defined at
        zero and below, so non-detections remain valid measurements.

        ``zeropoint`` is still in magnitudes (an offset against the AB system),
        so it enters as the multiplicative factor ``10**(-0.4 z_b)``.
        """
        import jax.numpy as jnp

        ln_f_band, pivot = self._band_integral(ln_f, shape_a, shape_c)
        ln_f_nmgy = (
            ln_f_band
            + 2.0 * jnp.log(pivot)
            + jnp.log(FLUX_UNIT_ERG_S_CM2_AA)
            - jnp.log(C_ANGSTROM_PER_S)
            - jnp.log(NANOMAGGIE_CGS)
        )
        return jnp.exp(ln_f_nmgy) * 10.0 ** (-0.4 * zeropoint)

    # ------------------------------------------------------------------
    def predicted_magnitudes(self, ln_f, shape_a, shape_c, zeropoint):
        """Predicted AB magnitudes, shape ``(n_band,)``.

        ``zeropoint`` is the learned offset against the AB system.
        """
        import jax.numpy as jnp

        ln_f_band, pivot = self._band_integral(ln_f, shape_a, shape_c)
        mag = -2.5 / jnp.log(10.0) * (
            ln_f_band
            + 2.0 * jnp.log(pivot)
            + jnp.log(FLUX_UNIT_ERG_S_CM2_AA)
            - jnp.log(C_ANGSTROM_PER_S)
            - jnp.log(AB_ZERO_JY * JY_IN_CGS)
        )
        return mag + zeropoint

    def to_dict(self) -> Dict[str, object]:
        return {
            "lam": self.lam,
            "dlam": self.dlam,
            "transmission": self.transmission,
            "pivot": self.pivot,
            "width": self.width,
            "space": self.space,
            "ab_offset": self.ab_offset,
            "names": list(self.names),
            "surveys": list(self.surveys),
        }


def characteristic_width(grid: WavelengthGrid, trans: np.ndarray) -> float:
    """Half-width of the region where the response exceeds 1% of its peak."""
    above = np.where(trans > 0.01 * np.max(trans))[0]
    if len(above) < 2:
        return float(grid.lam[-1] - grid.lam[0])
    return float(0.5 * (grid.lam[above[-1]] - grid.lam[above[0]]))


# ---------------------------------------------------------------------------
# Building / loading the bank
# ---------------------------------------------------------------------------
def build_band_set(
    grid: WavelengthGrid,
    bands: Sequence[tuple],
    path: Path = FILTERS_PATH,
    force: bool = False,
) -> BandSet:
    """Download (or read from cache) every filter and write ``filters.h5``.

    Parameters
    ----------
    bands
        ``(survey_key, band_name, svo_id, space, ab_offset)`` tuples in the
        fixed order that defines the band index everywhere on disk.  Three-tuples
        are accepted and default to AB magnitudes.
    """
    path = Path(path)
    if path.exists() and not force:
        return load_band_set(path)

    transmission = np.zeros((len(bands), len(grid)))
    names, surveys, pivots, widths = [], [], [], []
    spaces, ab_offsets = [], []
    for i, entry in enumerate(bands):
        survey, name, svo_id = entry[:3]
        space = entry[3] if len(entry) > 3 else 1
        ab_offset = entry[4] if len(entry) > 4 else 0.0
        wave, trans = download_transmission(svo_id)
        assert np.all(np.diff(wave) > 0)
        resp = resample_onto_grid(grid, wave, trans)
        if np.all(resp <= 0):
            raise ValueError(f"filter {svo_id} has no overlap with the model grid")
        transmission[i] = resp
        names.append(f"{survey}_{name}")
        surveys.append(survey)
        pivots.append(pivot_wavelength(grid.lam, resp))
        widths.append(characteristic_width(grid, resp))
        spaces.append(int(space))
        ab_offsets.append(float(ab_offset))
        log.info("filter %-28s pivot=%7.1f A", svo_id, pivots[-1])

    bank = BandSet(
        lam=grid.lam,
        dlam=grid.dlam,
        transmission=transmission,
        pivot=np.array(pivots),
        width=np.array(widths),
        space=np.array(spaces, dtype=np.int32),
        ab_offset=np.array(ab_offsets, dtype=np.float32),
        names=tuple(names),
        surveys=tuple(surveys),
    )
    io.write_h5(
        path,
        bank.to_dict(),
        attrs={
            "lam_min": grid.lam_min,
            "lam_max": grid.lam_max,
            "n_wave": len(grid),
        },
    )
    return bank


def load_band_set(path: Path = FILTERS_PATH) -> BandSet:
    data = io.read_h5(path)
    return BandSet(
        lam=np.asarray(data["lam"], dtype=float),
        dlam=np.asarray(data["dlam"], dtype=float),
        transmission=np.asarray(data["transmission"], dtype=float),
        pivot=np.asarray(data["pivot"], dtype=float),
        width=np.asarray(data["width"], dtype=float),
        space=np.asarray(data.get("space", np.ones(len(data["names"]))), dtype=np.int32),
        ab_offset=np.asarray(
            data.get("ab_offset", np.zeros(len(data["names"]))), dtype=np.float32
        ),
        names=tuple(str(x) for x in data["names"]),
        surveys=tuple(str(x) for x in data["surveys"]),
    )
