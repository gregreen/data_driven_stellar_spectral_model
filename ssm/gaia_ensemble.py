"""The Gaia DR4 instrument-model ensemble, read straight out of GaiaXPy.

Gaia does not calibrate BP/RP with a single instrument model.  The DR4 external
calibration delivers an **ensemble** of them -- 1000 MCMC draws over the LSF,
dispersion and response coefficients, bundled in one Avro file per photometer.
``gaiaxpy.simulator.simulate`` evaluates every member and returns the *mean*
coefficient vector plus the covariance across members.  That covariance is the
uncertainty of the projection itself, and it is a property of the instrument, so
it is correlated across the sky rather than independent per star.

This module exposes the ensemble directly, without a simulator probe:

``member_maps``
    the map from rebinned photon flux to coefficients, one per member;
``mean_map`` / ``mean_operator``
    the ensemble mean, on the instrument grid or on any grid we ask for;
``transport``
    the matrix that takes an energy-flux density on our grid to the rebinned
    photon flux the instrument kernel expects.

Why not probe
-------------
``simulate`` never exposes a member: it returns only the mean and the
covariance, so probing can recover moments of $P$ but never the ensemble, and
the covariance it reports for a basis-vector probe is the spread of a single
*column* of $P$ -- the cross-column terms that make an arbitrary spectrum's
covariance are invisible to it.  Reading ``XpEngine.kern`` is exact: it
reproduces ``MiogEngine``'s mean to 2e-16 and its covariance to 2e-14.

The engine map is exactly linear, ``c = d_inv @ kern @ p``, with no affine
constant; the constant that ``simulate`` adds is its DR4 output correction, which
is not part of the projection.

See ``notes/xp_operator_ensemble.md`` for the derivation and the measurements.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

log = logging.getLogger(__name__)

#: Photometers, matching ``xp_projection``'s labels.
XP_ENSEMBLE_BANDS = ("bp", "rp")

#: ``{band: (n_members, n_coefficient, n_instrument_wavelength)}``, once solved.
_MAP_CACHE: Dict[str, np.ndarray] = {}


def _dispatcher_config() -> Dict[str, Path]:
    """The DR4 simulator configuration: basis file, LSF bases, model files."""
    from gaiaxpy.core.config_dispatcher import SimulatorDispatcher

    return SimulatorDispatcher().build("dr4")


def model_path(kind: str) -> Path:
    """Path of this instrument's Avro ensemble."""
    return Path(_dispatcher_config()["model"][kind])


def gaiaxpy_version() -> str:
    """The GaiaXPy version, part of the cache key for anything it produces."""
    try:
        from gaiaxpy import __version__
    except Exception:  # pragma: no cover - only when GaiaXPy is absent
        return "unknown"
    return str(__version__)


def instrument_wavelengths(kind: str) -> np.ndarray:
    """The 1 nm grid the instrument kernel is defined on, in nm.

    691 points for BP (310-1000 nm) and 621 for RP (580-1200 nm).
    """
    from gaiaxpy.simulator.wavelength_density import WavelengthDensity

    grid = getattr(WavelengthDensity, f"{kind.upper()}_WAVE").get_wavelength()
    return np.asarray(grid, dtype=float)


def member_maps(kind: str) -> np.ndarray:
    """``(n_members, n_coefficient, n_instrument)`` photon-flux -> coefficient.

    Each member is one draw of the instrument model.  The maps are what
    ``MiogEngine`` builds internally, except that all of them are kept rather
    than being collapsed into a mean and a covariance.  Memoised per process;
    building a band takes about 15 s.
    """
    if kind in _MAP_CACHE:
        return _MAP_CACHE[kind]

    from gaiaxpy.simulator.instrument.xp_engine import XpEngine
    from gaiaxpy.simulator.model import InstrumentModel
    from gaiaxpy.simulator.sample_density import SampleDensity
    from gaiaxpy.simulator.util.basis_function_util import BasisFunctionUtil
    from gaiaxpy.simulator.util.utils import read_yaml

    config = _dispatcher_config()
    basis_util = BasisFunctionUtil(config["basis_config"])
    bases = read_yaml(config["ext_bases"], key="extlsf")
    model = InstrumentModel(config["model"][kind])
    sampling, d_inv = basis_util.get_configuration(model.band, SampleDensity.HALFPIX)
    instrument = instrument_wavelengths(kind)

    engine = XpEngine(model, bases, d_inv, (sampling, instrument))
    maps = []
    for params in model.iter_parameters():
        engine.set_parameters(params)
        maps.append(d_inv @ engine.kern)

    stacked = np.asarray(maps, dtype=float)
    log.info(
        "%s ensemble: %d members, %d coefficients on %d wavelengths",
        kind.upper(), stacked.shape[0], stacked.shape[1], stacked.shape[2],
    )
    _MAP_CACHE[kind] = stacked
    return stacked


def mean_map(kind: str) -> np.ndarray:
    """``(n_coefficient, n_instrument)``: the ensemble mean map."""
    return member_maps(kind).mean(axis=0)


def transport(wavelengths_nm: np.ndarray, instrument_nm: np.ndarray) -> np.ndarray:
    """``(n_instrument, n_wavelengths)``: energy flux -> rebinned photon flux.

    Column ``j`` is the response to a unit energy-flux density at
    ``wavelengths_nm[j]``: multiply by ``lambda / hc`` to get photon flux, then
    push it through GaiaXPy's own ``FluxRebinner``, so that the rebinning is
    identical to the one ``simulate`` performs.  Wavelengths outside the
    instrument grid give an all-zero column.
    """
    from gaiaxpy.core.nature import HC
    from gaiaxpy.simulator.util.flux_rebinner import FluxRebinner

    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    rebin = FluxRebinner(np.asarray(instrument_nm, dtype=float))
    matrix = np.empty((len(instrument_nm), wavelengths_nm.size), dtype=float)
    photon_per_unit_flux = wavelengths_nm / HC
    for j in range(wavelengths_nm.size):
        basis = np.zeros(wavelengths_nm.size)
        basis[j] = 1.0
        matrix[:, j] = rebin(wavelengths_nm, basis * photon_per_unit_flux)
    return matrix


def mean_operator(kind: str, wavelengths_nm: np.ndarray) -> np.ndarray:
    """``(n_coefficient, n_wavelengths)``: the mean projection on our own grid.

    This is ``mean_map @ transport``: the ensemble mean composed with the
    rebinning, so the result multiplies an energy-flux vector directly with no
    resampling inside the likelihood.
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    instrument = instrument_wavelengths(kind)
    matrix = mean_map(kind) @ transport(wavelengths_nm, instrument)
    return matrix


def ensemble_signature(kind: str) -> Dict[str, object]:
    """What identifies this ensemble, for cache keys and provenance.

    The Avro file is hashed rather than trusted by name: a different calibration
    release changes the file, and the operator built from it must not be
    mistaken for the old one.
    """
    path = model_path(kind)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {
        "band": kind,
        "model_file": path.name,
        "model_digest": digest.hexdigest()[:32],
        "version": gaiaxpy_version(),
    }
