"""The Gaia XP projection matrices, taken from the instrument-model ensemble.

What the operator is
--------------------
Gaia's DR4 external calibration does not deliver a single projection: it
delivers an **ensemble** of instrument models, and ``gaiaxpy`` bundles 1000 MCMC
draws of it per photometer.  :mod:`ssm.gaia_ensemble` reads them directly, and
the operator built here is their **mean**:

    P = M_bar @ T

where ``M_bar`` is the mean of the per-member maps from rebinned photon flux to
coefficients, and ``T`` is the transport that takes an energy-flux density on
our grid to that photon flux.  The map is exactly linear -- the affine constant
that ``gaiaxpy.simulator.simulate`` appears to add is its DR4 output correction,
which the archive's coefficients never received (see
``ModelConfig.xp_use_offset``) and which is therefore not part of the projection.

The stored ``offset`` is consequently zero; it is kept so the tuple shape and the
cache layout do not change.

Until this revision the operator was obtained by probing ``simulate`` with
Cartesian basis vectors, ``P e_j = S(e_j) - S(0)``, which recovers the same mean
-- the two agree to ~1e-15 relative (see
``tests/test_xp_projection.py::test_ensemble_mean_matches_the_probe``).  The
probe survives here for exactly that check, because it is the only thing that
exercises GaiaXPy's public entry point end to end.  It is no longer how the
operator is built: reading ``XpEngine.kern`` is one pass instead of hundreds of
simulator calls, and it exposes the individual members, which the probe cannot.

The probe grid
--------------
The probe runs on the **model's own wavelength grid** (``ModelConfig``), cut to
the simulator's accepted input window of 300-1200 nm.  The columns of ``P`` are
therefore model grid points and the matrix multiplies the model flux vector
directly, with no resampling step inside the likelihood.  Columns outside the
instrument range, where the BP/RP response vanishes, are stored as zeros so that
``P`` has exactly one column per model grid point.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import gaia_ensemble
from .config import DATA_DIR, ModelConfig

log = logging.getLogger(__name__)

#: The simulator accepts input wavelengths only in this window (nm).  This sets
#: the stored model-grid operator's support (``projection.npz``); it is *not*
#: the per-instrument window applied by the likelihood, which is
#: ``ModelConfig.xp_range_{bp,rp}_nm``.
XP_INPUT_RANGE_NM = (300.0, 1200.0)

#: Coefficients per band, as delivered by the archive and by the simulator.
XP_N_COEFFICIENTS = {"bp": 51, "rp": 55}

#: Each instrument's own validity range (nm), and the number of points its
#: spectrum is reconstructed on.  The operator is probed on exactly these
#: wavelengths, so its columns *are* the wavelengths the plot draws and nothing
#: is ever resampled: interpolating ``P`` changes the integral, because its
#: columns are basis-function responses that oscillate on the grid scale.
#:
#: These match ``ModelConfig.xp_range_{bp,rp}_nm``.  RP uses the wider
#: 600-1160 nm range because the GaiaXPy instrument model has real response in
#: 600-640 nm and beyond 1050 nm; see ``notes/xp_projection_window.md``.
XP_GRID_NM = {"bp": (330.0, 680.0), "rp": (600.0, 1160.0)}
XP_N_POINTS = 128

#: Where the matrices live. ``observables.gaia_xp`` reads ``P_<band>.npy`` from
#: the same directory, so a rebuilt probe is picked up without a code change.
XP_DIR = DATA_DIR / "gaia_xp"
#: Generated operators, keyed by the request that produced them.
OPERATOR_CACHE_DIR = XP_DIR / "operators"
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
    """``[start, stop)`` of the model grid points inside the simulator window.

    This is the stored operator support (``XP_INPUT_RANGE_NM``), not the
    per-instrument window applied at likelihood time (``ModelConfig``).
    """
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

    **Verification only.**  The operator itself comes from
    :func:`ssm.gaia_ensemble.mean_operator`; this exists to check that against
    GaiaXPy's public simulator, and it is the only place the public entry point
    is exercised end to end.  It cost hundreds of simulator calls, which is why
    it is no longer the production path.

    Returns ``{'bp', 'rp', 'bp_offset', 'rp_offset'}``: column ``j`` of ``bp`` is
    ``S(e_j) - S(0)``, and ``bp_offset`` is ``S(0)`` itself -- the simulator's
    output correction, which the ensemble mean does not contain.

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


def operator_grid(kind: str, n_points: int = XP_N_POINTS) -> np.ndarray:
    """The wavelengths (nm) one instrument's spectrum is reconstructed on."""
    lo, hi = XP_GRID_NM[kind]
    return np.linspace(lo, hi, n_points)


def build_operator(
    kind: str,
    *,
    n_points: int = XP_N_POINTS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(matrix, offset, wavelength_angstrom)`` for one instrument.

    The operator is the ensemble mean, evaluated on the instrument's own range at
    exactly ``n_points`` wavelengths, which are returned with it so the caller
    inverts the same grid it evaluates.  Nothing is resampled.

    The affine constant is zero: the ensemble map is exactly linear, and the
    constant that the simulator adds belongs to its output correction rather than
    to the projection.
    """
    sampling = operator_grid(kind, n_points)
    matrix = np.asarray(gaia_ensemble.mean_operator(kind, sampling), dtype=float)

    expected = XP_N_COEFFICIENTS[kind]
    if matrix.shape != (expected, n_points):
        raise ValueError(
            f"the {kind.upper()} ensemble returned {matrix.shape}, expected "
            f"({expected}, {n_points}); is the simulator delivering DR4 coefficients?"
        )
    offset = np.zeros(expected, dtype=float)
    return matrix, offset, sampling * 10.0



def operator_signature(kind: str, n_points: int = XP_N_POINTS) -> Dict[str, object]:
    """Everything that determines an operator, and nothing else.

    Two requests with equal signatures must produce the same matrix; that is what
    makes a cache safe.  The identity of the instrument-model ensemble is
    included -- GaiaXPy version plus a digest of the Avro file -- because a
    different calibration release is a different instrument.
    """
    if kind not in XP_GRID_NM:
        raise KeyError(f"unknown instrument {kind!r}; expected one of {sorted(XP_GRID_NM)}")
    lo, hi = XP_GRID_NM[kind]
    return {
        "kind": kind,
        "n_points": int(n_points),
        "grid_nm": [float(lo), float(hi)],
        "coefficients": int(XP_N_COEFFICIENTS[kind]),
        "ensemble": gaia_ensemble.ensemble_signature(kind),
    }


def _signature_hash(signature: Dict[str, object]) -> str:
    """A short, stable digest of a signature, used in the cache filename."""
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _content_hash(
    matrix: np.ndarray, offset: np.ndarray, sampling: np.ndarray
) -> str:
    """Digest of the stored numbers, so the file cannot be edited undetected.

    The request hash in the filename proves the file was *named* for this
    request; it says nothing about the numbers inside.  This one is taken over
    the raw little-endian float64 bytes and their shapes, so a truncated,
    overwritten or hand-edited array is rejected rather than silently used.
    """
    digest = hashlib.sha256()
    for array in (matrix, offset, sampling):
        contiguous = np.ascontiguousarray(array, dtype="<f8")
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _cache_matches(
    data, signature: Dict[str, object], digest: str, n_points: int
) -> bool:
    """Check the stored arrays against the request, not merely the filename.

    A filename can be stale, truncated, overwritten or hand-copied; the arrays
    cannot lie.  Everything that the operator's meaning depends on is compared:
    the instrument, the number of rows and columns, the axis the columns are
    sampled on, and the hash of the full signature.
    """
    kind = str(signature["kind"])
    expected_rows = int(signature["coefficients"])
    try:
        if str(data["request_hash"]) != digest:
            return False
        if str(data["kind"]) != kind:
            return False
        if int(data["n_points"]) != int(n_points):
            return False
        matrix = np.asarray(data["matrix"])
        offset = np.asarray(data["offset"])
        sampling = np.asarray(data["wavelength_nm"], dtype=float)
    except (KeyError, ValueError, TypeError):
        return False

    if matrix.shape != (expected_rows, int(n_points)):
        return False
    if offset.shape != (expected_rows,):
        return False
    expected = operator_grid(kind, n_points)
    if sampling.shape != expected.shape:
        return False
    if not np.allclose(sampling, expected, rtol=0.0, atol=1e-9):
        return False
    # Finally the numbers themselves.  A missing record is treated as a
    # mismatch, so files written before this check are rebuilt once.
    stored_content = str(data["content_hash"]) if "content_hash" in data.files else ""
    return _content_hash(matrix, offset, sampling) == stored_content


def build_or_load_operator(
    kind: str,
    *,
    n_points: int = XP_N_POINTS,
    cache_dir: Optional[Path] = None,
    force: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """This instrument's operator, from the cache when it verifiably matches.

    The cache is keyed by a hash of :func:`operator_signature` -- instrument,
    grid size, grid range, coefficient count and simulator version -- so a
    request that differs in any respect gets a different file and cannot pick up
    the wrong matrix.  On a hit the stored arrays are *also* checked against the
    request (see :func:`_cache_matches`); on any mismatch the operator is rebuilt
    and the file replaced.  ``force`` rebuilds unconditionally.

    Returns ``(matrix, offset, wavelength_angstrom)``.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else OPERATOR_CACHE_DIR
    signature = operator_signature(kind, n_points)
    digest = _signature_hash(signature)
    path = cache_dir / f"operator_{kind}_{int(n_points)}_{digest}.npz"

    if path.exists() and not force:
        try:
            with np.load(path) as data:
                if _cache_matches(data, signature, digest, n_points):
                    log.info("operator %s loaded from %s", kind, path)
                    return (
                        np.array(data["matrix"], dtype=float),
                        np.array(data["offset"], dtype=float),
                        np.asarray(data["wavelength_nm"], dtype=float) * 10.0,
                    )
            log.warning("cached operator %s does not match this request; rebuilding", path)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("cached operator %s is unusable (%s); rebuilding", path, exc)

    matrix, offset, wavelength_angstrom = build_operator(kind, n_points=n_points)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sampling = wavelength_angstrom / 10.0
    np.savez(
        path,
        matrix=matrix,
        offset=offset,
        wavelength_nm=sampling,
        kind=kind,
        n_points=np.int64(n_points),
        request_hash=digest,
        content_hash=_content_hash(matrix, offset, sampling),
        signature=json.dumps(signature, sort_keys=True),
        created_utc=np.array(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
    )
    log.info("operator %s written to %s", kind, path)
    return matrix, offset, wavelength_angstrom


# ---------------------------------------------------------------------------
# Building and loading
# ---------------------------------------------------------------------------
def build_projection(
    out: Optional[Path] = None,
    *,
    config: Optional[ModelConfig] = None,
    max_columns: Optional[int] = None,
) -> Path:
    """Write ``projection.npz`` plus ``P_<band>.npy`` from the ensemble mean.

    ``P_<band>.npy`` has one column per *model* grid point, zeros outside the
    instrument window.  That is the layout ``observables.gaia_xp`` already
    loads, so the likelihood needs a data file rather than a code change.

    The affine constants stored alongside are zero, for the reason given in
    :func:`build_operator`.
    """
    config = config or ModelConfig()
    lam_model = model_wavelengths(config)
    start, stop = probe_slice(lam_model)
    sampling = probe_wavelengths(lam_model)
    if max_columns is not None:
        sampling = sampling[:max_columns]
    out = Path(out) if out is not None else XP_DIR / "projection.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    log.info(
        "taking the ensemble mean on %d of %d model grid points, %.0f-%.0f nm",
        len(sampling), len(lam_model), sampling[0], sampling[-1],
    )
    started = time.time()
    probed = {
        band: gaia_ensemble.mean_operator(band, sampling) for band in ("bp", "rp")
    }
    for band in ("bp", "rp"):
        probed[f"{band}_offset"] = np.zeros(probed[band].shape[0], dtype=float)
    n_probe = probed["bp"].shape[1]
    stop = start + n_probe
    log.info("ensemble mean took %.1f s", time.time() - started)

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
