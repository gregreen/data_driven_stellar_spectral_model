"""Verify the affine XP forward model that the Cartesian probe produces.

``ssm xp-projection`` builds two matrices from GaiaXPy's simulator by probing
Cartesian basis vectors on the model's own wavelength grid::

    P e_j = S(e_j) - S(0) ,   b = S(0) ,

which claims the affine identity ``S(f) = P f + b``.  These tests re-run
``gaiaxpy.simulator.simulate`` on random spectra and check that claim, so the
matrices in ``data/gaia_xp`` cannot drift away from the code that produced them.

The GaiaXPy-backed test needs the optional ``gaiaxpy`` dependency and the built
matrices; it skips cleanly when either is absent, so the unit suite stays fast::

    ssm xp-projection                      # build the matrices (about a minute)
    pytest -m "not slow"                   # skip the simulator comparison
"""

from __future__ import annotations

import numpy as np
import pytest

from ssm.config import ModelConfig
from ssm.observables.gaia_xp import PROJECTION_DIR
from ssm.xp_projection import (
    XP_GRID_NM,
    XP_INPUT_RANGE_NM,
    load_projection,
    model_wavelengths,
    probe_slice,
    probe_wavelengths,
)

#: Relative agreement demanded of ``P f + b`` against ``simulate``.  Measured
#: agreement is ~5e-9 (BP) and ~1e-8 (RP); the floor is the source-independent
#: offset of the magnitude-binned DR4 coefficient correction.
GRID_TOL = 1e-6

#: Nominal response ranges of the two instruments (nm).
RESPONSE_RANGE_NM = {"bp": (310.0, 1000.0), "rp": (580.0, 1200.0)}


def _require_matrices():
    if not (PROJECTION_DIR / "projection.npz").exists():
        pytest.skip("run `ssm xp-projection` to build data/gaia_xp/projection.npz")


# ---------------------------------------------------------------------------
# Geometry of the probe (no GaiaXPy needed)
# ---------------------------------------------------------------------------
def test_the_probe_uses_the_model_grid_inside_the_xp_window():
    lam_model = model_wavelengths(ModelConfig())
    start, stop = probe_slice(lam_model)
    sampling = probe_wavelengths(lam_model)
    lo, hi = XP_INPUT_RANGE_NM

    assert np.all(np.diff(sampling) > 0)
    assert sampling.min() >= lo and sampling.max() <= hi
    # The probe columns are a contiguous run of the model grid, in nm.
    assert np.allclose(sampling, lam_model[start:stop] / 10.0)
    assert len(sampling) == stop - start


def test_the_operator_grid_matches_the_configured_likelihood_window():
    """The standalone operator and the model-grid likelihood share one window."""
    config = ModelConfig()
    assert XP_GRID_NM["bp"] == tuple(config.xp_range_bp_nm) == (330.0, 680.0)
    # RP keeps the wider validated window; 640-1050 drops real response weight.
    assert XP_GRID_NM["rp"] == tuple(config.xp_range_rp_nm) == (600.0, 1160.0)


def test_the_stored_matrices_have_one_column_per_model_grid_point():
    _require_matrices()
    lam_model = model_wavelengths(ModelConfig())
    data = load_projection()
    for band in ("bp", "rp"):
        full = np.load(PROJECTION_DIR / f"P_{band}.npy")
        assert full.shape == (data[f"{band}_matrix"].shape[0], len(lam_model))
        start, stop = probe_slice(lam_model)
        assert np.allclose(full[:, start:stop], data[f"{band}_matrix"])
        # Nothing is mapped from wavelengths the instrument never sees.
        assert np.all(full[:, :start] == 0.0)
        assert np.all(full[:, stop:] == 0.0)
        assert data[f"{band}_offset"].shape == (full.shape[0],)


def test_the_response_vanishes_outside_the_instrument_range():
    """Far outside the band the columns are exactly zero.

    Right at the nominal edge a little weight leaks past it, because the rebinner
    integrates over half-bin-extended edges and the LSF has tails; that leakage
    is a part in 1e9 of the total, so the tolerance below is generous.
    """
    _require_matrices()
    lam_model = model_wavelengths(ModelConfig())
    lam_nm = lam_model / 10.0
    for band, (lo, hi) in RESPONSE_RANGE_NM.items():
        matrix = np.load(PROJECTION_DIR / f"P_{band}.npy")
        weight = np.abs(matrix).sum(axis=0)
        total = weight.sum()
        assert total > 0.0

        far = (lam_nm < lo - 20.0) | (lam_nm > hi + 20.0)
        assert np.all(weight[far] == 0.0), band
        outside = (lam_nm < lo) | (lam_nm > hi)
        assert weight[outside].sum() <= 1e-4 * total, band
        inside = ~outside
        assert weight[inside].sum() >= 0.9999 * total, band


# ---------------------------------------------------------------------------
# The affine model against the simulator
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("band", ["bp", "rp"])
def test_ensemble_mean_matches_the_probe(band):
    """The operator comes from the ensemble mean; the probe must agree with it.

    The probe learns an *affine* map, ``S(f) = P f + b``, so only the linear part
    is comparable.  ``b`` is the simulator's DR4 output correction, which the
    ensemble map does not contain and which the archive's coefficients never
    received, so the stored operator is deliberately offset-free.

    This is the check that keeps ``ssm.gaia_ensemble`` honest: it is the only
    test that exercises GaiaXPy's public simulator and compares it with the
    private kernel read, on the same wavelengths.
    """
    pytest.importorskip("gaiaxpy.simulator")
    from ssm.xp_projection import build_operator, probe_matrices

    # A handful of columns spanning the band: one simulator call, and the
    # comparison covers the whole response rather than only its blue end.
    sampling = np.linspace(*XP_GRID_NM[band], 7)
    probed = probe_matrices(sampling)[band]
    matrix, offset, lam_angstrom = build_operator(band, n_points=len(sampling))

    assert np.allclose(lam_angstrom, sampling * 10.0)
    assert np.all(offset == 0.0), "the ensemble map is exactly linear"
    deviation = np.linalg.norm(matrix - probed) / np.linalg.norm(probed)
    assert deviation < 1e-10, f"{band}: ensemble mean differs from the probe"


def random_spectra(count: int, seed: int = 0):
    """Positive spectra on the probe grid, W m^-2 nm^-1, spanning G ~ 13-18.

    Each one is a power-law continuum with one to three Gaussian features, so the
    ensemble exercises different coefficient vectors and different magnitudes.
    """
    rng = np.random.default_rng(seed)
    sampling = probe_wavelengths(model_wavelengths(ModelConfig()))
    spectra = []
    for _ in range(count):
        amplitude = 10.0 ** rng.uniform(-14.0, -12.0)
        continuum = amplitude * (sampling / 600.0) ** (-rng.uniform(0.0, 4.0))
        shape = np.ones_like(sampling)
        for _ in range(rng.integers(1, 4)):
            centre = rng.uniform(sampling.min() + 50.0, sampling.max() - 50.0)
            width = rng.uniform(20.0, 120.0)
            shape = shape * (
                1.0 + rng.uniform(-0.4, 0.4) * np.exp(-0.5 * ((sampling - centre) / width) ** 2)
            )
        spectra.append(np.maximum(continuum * shape, 1e-18))
    return sampling, spectra


def _simulate(fluxes, sampling):
    """GaiaXPy's ``simulate``, imported here so the module imports without it."""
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


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1])
def test_affine_model_reproduces_simulate_on_random_spectra(seed):
    pytest.importorskip("gaiaxpy.simulator")
    _require_matrices()

    sampling, spectra = random_spectra(25, seed=seed)
    # Superposition is part of the affine claim, so include a sum as an extra row.
    spectra.append(spectra[0] + spectra[1])

    simulated = _simulate(spectra, sampling)
    # The stored operator is purely linear.  The constant that ``simulate`` adds
    # is its DR4 output correction, so it is measured here with a zero spectrum
    # instead of being stored -- the archive's coefficients never received that
    # correction, so a stored offset would be wrong for real data.
    zero = _simulate([np.zeros_like(sampling)], sampling)
    lam_model = model_wavelengths(ModelConfig())
    start, stop = probe_slice(lam_model)
    data = load_projection()

    for band in ("bp", "rp"):
        assert np.all(data[f"{band}_offset"] == 0.0), band
        offset = zero[band][:, 0]

        # The production layout: one column per model grid point.
        matrix = np.load(PROJECTION_DIR / f"P_{band}.npy")
        flux = np.zeros((len(spectra), len(lam_model)))
        flux[:, start:stop] = np.vstack(spectra)
        predicted = flux @ matrix.T + offset

        reference = simulated[band].T
        scale = np.max(np.abs(reference))
        deviation = np.max(np.abs(predicted - reference)) / scale
        assert deviation < GRID_TOL, f"{band}: relative deviation {deviation:.2e}"

        # ... and what is left is one constant vector, i.e. an affine offset
        # rather than a model error: identical for every spectrum.
        residual = predicted - reference
        spread = np.max(np.abs(residual - residual[0])) / scale
        assert spread < GRID_TOL, f"{band}: residual varies with the spectrum"


@pytest.mark.slow
def test_scaling_a_spectrum_scales_the_prediction():
    """Homogeneity of the stored operator itself, without calling GaiaXPy."""
    _require_matrices()
    _, spectra = random_spectra(2, seed=3)
    lam_model = model_wavelengths(ModelConfig())
    start, stop = probe_slice(lam_model)
    data = load_projection()

    flux = np.zeros(len(lam_model))
    flux[start:stop] = spectra[0]
    for band in ("bp", "rp"):
        matrix = np.load(PROJECTION_DIR / f"P_{band}.npy")
        single = matrix @ flux
        assert np.allclose(matrix @ (7.5 * flux), 7.5 * single, rtol=1e-12, atol=0.0)
