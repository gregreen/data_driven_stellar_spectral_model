"""The Gaia XP projection matrices, built with a Cartesian basis probe.

What the operator is
--------------------
``gaiaxpy.simulator.simulate`` maps a sampled energy-flux spectrum ``f`` (in
W m^-2 nm^-1) to the DR4 BP/RP coefficient vector ``c``.  Measured on real
spectra (see ``scripts/check_simulator_linearity.py``) the map is **affine**::

    S(f) = P f + b ,    |b| ~ 1 coefficient unit

with ``P`` linear to ~1e-9 relative.  ``b`` is about 1e-8 of the coefficient
vector of a G=15 star, so it is negligible and is absorbed by the
per-instrument zero point in ``GlobalParams``.  What the model needs is ``P``,
obtained by probing Cartesian basis vectors::

    P e_j = S(e_j) - S(0)

The probe grid
--------------
The probe runs on the **model's own wavelength grid** (``ModelConfig``), cut to
the simulator's accepted input window of 300-1200 nm.  The columns of ``P`` are
therefore model grid points and the matrix multiplies the model flux vector
directly, with no resampling step inside the likelihood.  Columns outside the
instrument range, where the BP/RP response vanishes, are stored as zeros so that
``P`` has exactly one column per model grid point.

The scaling of the probe does not matter (``P`` is linear).  A unit basis vector
sits in the faintest magnitude bin of the bundled correction; differencing
against ``S(0)``, measured at the same brightness, removes that bin's offset.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DATA_DIR, ModelConfig

log = logging.getLogger(__name__)

#: The simulator accepts input wavelengths only in this window (nm).
XP_INPUT_RANGE_NM = (300.0, 1200.0)

#: Coefficients per band, as delivered by the archive and by the simulator.
XP_N_COEFFICIENTS = {"bp": 51, "rp": 55}

#: Where the matrices live. ``observables.gaia_xp`` reads ``P_<band>.npy`` from
#: the same directory, so a rebuilt probe is picked up without a code change.
XP_DIR = DATA_DIR / "gaia_xp"

#: Basis vectors per ``simulate`` call.  Every call reloads the instrument
#: ensemble, so a very small chunk costs more than it saves.
CHUNK_SIZE = 100


# ---------------------------------------------------------------------------
# The probe grid: the model's own grid, cut to the XP window
# ---------------------------------------------------------------------------
def model_wavelengths(config: Optional[ModelConfig] = None) -> np.ndarray:
    """The model's wavelength grid in Angstrom, the units of the network."""
    config = config or ModelConfig()
    return np.asarray(config.wavelength_grid().lam, dtype=float)


def probe_slice(lam_model: np.ndarray) -> Tuple[int, int]:
    """``[start, stop)`` of the model grid points inside the XP window."""
    lam_nm = np.asarray(lam_model, dtype=float) / 10.0
    lo, hi = XP_INPUT_RANGE_NM
    inside = np.flatnonzero((lam_nm >= lo) & (lam_nm <= hi))
    if len(inside) < 2:
        raise ValueError(
            f"the model grid has {len(inside)} points inside {lo:.0f}-{hi:.0f} nm; "
            "the XP probe needs at least two"
        )
    start, stop = int(inside[0]), int(inside[-1]) + 1
    if stop - start != len(inside):
        raise ValueError("the model grid is not monotonic")  # defensive
    return start, stop


def probe_wavelengths(lam_model: np.ndarray) -> np.ndarray:
    """The probed wavelengths in nm, i.e. the model grid inside the XP window."""
    start, stop = probe_slice(lam_model)
    return np.asarray(lam_model, dtype=float)[start:stop] / 10.0


# ---------------------------------------------------------------------------
# Driving the simulator
# ---------------------------------------------------------------------------
def _simulate(
    fluxes: Sequence[np.ndarray], sampling: np.ndarray
) -> Dict[str, np.ndarray]:
    """``{band: (n_coefficient, n_source)}`` from GaiaXPy, in one call."""
    import pandas as pd
    from gaiaxpy.simulator.simulator import simulate as gaia_simulate

    frame = pd.DataFrame(
        {"source_id": np.arange(1, len(fluxes) + 1), "flux": list(fluxes)}
    )
    table, _ = gaia_simulate(
        frame, np.asarray(sampling, dtype=float), save_file=False, disable_info=True
    )
    return {
        band: np.vstack(
            [np.asarray(value, dtype=float) for value in table[f"{band}_coefficients"]]
        ).T
        for band in ("bp", "rp")
    }


def probe_matrices(
    sampling: np.ndarray,
    *,
    chunk_size: int = CHUNK_SIZE,
    cache_dir: Optional[Path] = None,
    force: bool = False,
    max_columns: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Probe ``sampling`` with Cartesian basis vectors, plus the zero spectrum.

    Returns ``{'bp', 'rp', 'bp_offset', 'rp_offset'}``: column ``j`` of ``bp`` is
    ``S(e_j) - S(0)``, and ``bp_offset`` is ``S(0)`` itself.

    Each chunk of basis vectors is cached in ``cache_dir``, so an interrupted
    build resumes instead of starting over; ``force`` ignores the cache.
    ``max_columns`` probes only the first few columns (a smoke test).
    """
    sampling = np.asarray(sampling, dtype=float)
    n = len(sampling) if max_columns is None else min(len(sampling), max_columns)
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # The affine offset: the response to a zero spectrum.  Cached on its own so
    # that the basis-vector chunks stay a uniform shape.
    zero_path = cache_dir / "zero.npz" if cache_dir is not None else None
    if zero_path is not None and zero_path.exists() and not force:
        with np.load(zero_path) as cached:
            offsets = {key: cached[key] for key in cached.files}
        log.info("zero-spectrum probe reused from %s", zero_path)
    else:
        started = time.time()
        result = _simulate([np.zeros_like(sampling)], sampling)
        offsets = {f"{band}_offset": result[band][:, 0] for band in ("bp", "rp")}
        log.info(
            "zero-spectrum probe: |b| = %.3e (BP), %.3e (RP) in %.1f s",
            np.max(np.abs(offsets["bp_offset"])),
            np.max(np.abs(offsets["rp_offset"])),
            time.time() - started,
        )
        if zero_path is not None:
            np.savez(zero_path, **offsets)

    chunks = [list(range(i, min(i + chunk_size, n))) for i in range(0, n, chunk_size)]
    pieces: List[Dict[str, np.ndarray]] = []
    for index, chunk in enumerate(chunks):
        path = cache_dir / f"chunk_{index:04d}.npz" if cache_dir is not None else None
        if path is not None and path.exists() and not force:
            with np.load(path) as cached:
                piece = {band: cached[band] for band in ("bp", "rp")}
            log.info("probe chunk %d/%d reused from %s", index + 1, len(chunks), path)
            pieces.append(piece)
            continue

        fluxes = []
        for j in chunk:
            vector = np.zeros_like(sampling)
            vector[j] = 1.0
            fluxes.append(vector)

        started = time.time()
        result = _simulate(fluxes, sampling)
        piece = {band: result[band] for band in ("bp", "rp")}
        log.info(
            "probe chunk %d/%d: %d basis vectors in %.1f s",
            index + 1, len(chunks), len(chunk), time.time() - started,
        )
        if path is not None:
            np.savez(path, sampling=sampling, **piece)
        pieces.append(piece)

    matrices = {band: np.hstack([piece[band] for piece in pieces]) for band in ("bp", "rp")}
    # Remove the affine offset, leaving the linear operator.
    for band in ("bp", "rp"):
        matrices[band] = matrices[band] - offsets[f"{band}_offset"][:, None]
    return {**matrices, **offsets}


# ---------------------------------------------------------------------------
# Building and loading
# ---------------------------------------------------------------------------
def build_projection(
    out: Optional[Path] = None,
    *,
    config: Optional[ModelConfig] = None,
    chunk_size: int = CHUNK_SIZE,
    force: bool = False,
    max_columns: Optional[int] = None,
) -> Path:
    """Probe the simulator and write ``projection.npz`` plus ``P_<band>.npy``.

    ``P_<band>.npy`` has one column per *model* grid point, zeros outside the
    instrument window.  That is the layout ``observables.gaia_xp`` already
    loads, so the probability needs a data file rather than a code change.
    """
    config = config or ModelConfig()
    lam_model = model_wavelengths(config)
    start, stop = probe_slice(lam_model)
    sampling = probe_wavelengths(lam_model)
    out = Path(out) if out is not None else XP_DIR / "projection.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    log.info(
        "probing %d of %d model grid points, %.0f-%.0f nm",
        len(sampling), len(lam_model), sampling[0], sampling[-1],
    )
    started = time.time()
    probed = probe_matrices(
        sampling,
        chunk_size=chunk_size,
        cache_dir=out.parent / "probe_cache",
        force=force,
        max_columns=max_columns,
    )
    n_probe = probed["bp"].shape[1]
    stop = start + n_probe
    log.info("probing took %.1f s", time.time() - started)

    np.savez(
        out,
        wavelength_nm=sampling[:n_probe],
        lam_model_angstrom=lam_model,
        model_slice=np.array([start, stop]),
        bp_matrix=probed["bp"],
        rp_matrix=probed["rp"],
        bp_offset=probed["bp_offset"],
        rp_offset=probed["rp_offset"],
        n_coefficients_bp=np.int64(XP_N_COEFFICIENTS["bp"]),
        n_coefficients_rp=np.int64(XP_N_COEFFICIENTS["rp"]),
        created_utc=np.array(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
    )
    log.info("wrote %s", out)

    for band in ("bp", "rp"):
        full = np.zeros((probed[band].shape[0], len(lam_model)))
        full[:, start:stop] = probed[band]
        target = out.parent / f"P_{band}.npy"
        np.save(target, full)
        log.info("wrote %s with shape %s", target, full.shape)
    return out


def load_projection(path: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """The stored probe: grids, matrices and offsets."""
    path = Path(path) if path is not None else XP_DIR / "projection.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist; run `ssm xp-projection` to build it"
        )
    with np.load(path) as stored:
        return {key: stored[key] for key in stored.files}
