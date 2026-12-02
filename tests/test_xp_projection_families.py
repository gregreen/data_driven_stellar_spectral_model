"""One test per spectral family: where, if anywhere, does the affine model break?

The projection matrices come from a Cartesian basis probe, which is only valid if
``gaiaxpy.simulator.simulate`` is affine in the input spectrum.  Each family
below is a separate test, so a failure names the kind of spectrum that broke it
instead of hiding among the others:

    smooth      power laws, blackbodies, reddened blackbodies
    structured  sinusoids (from well sampled to sub-sampled), Gaussian combs,
                emission spikes
    noisy       white noise, random-walk (coloured) noise, Poisson photon noise
    in between  spline-random curves and products of the above
    extremes    flat, very steep, and very blue spectra

The families share one batched ``simulate`` call through a module-scoped fixture,
so the whole sweep costs a few ``simulate`` calls rather than one per test::

    pytest tests/test_xp_projection_families.py -v      # the per-family verdict

All of it needs GaiaXPy and the built matrices, and is marked ``slow``.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import pytest

from ssm.config import ModelConfig
from ssm.observables.gaia_xp import PROJECTION_DIR
from ssm.xp_projection import _simulate, load_projection, model_wavelengths, probe_slice

#: Agreement demanded at a common brightness.  The floor is the source-independent
#: affine offset: measured at ~5e-9 (BP) and ~6e-9 (RP).
TOL = 1e-6

#: Below this brightness the bundled DR4 correction switches to a fainter
#: magnitude bin, which moves the offset by a constant vector.  The affine model
#: still describes the data there, just with a different ``b``.
FAINT = 0.1
FAINT_TOL = 1e-4

#: Flux at 600 nm for the reference spectra; about a G = 15 star.
REFERENCE_FLUX = 1.0e-12

#: Brightness scan for one representative shape.
SCALES = tuple(10.0 ** np.arange(-4.0, 4.1, 0.5))

#: Spectra per ``simulate`` call.  A chunk is re-run family by family if it
#: raises, so one pathological spectrum cannot hide the health of the others.
CHUNK = 10


# ---------------------------------------------------------------------------
# Spectral shapes, on the probe grid in nm
# ---------------------------------------------------------------------------
def power_law(lam: np.ndarray, slope: float) -> np.ndarray:
    return (lam / 600.0) ** (-slope)


def blackbody(lam: np.ndarray, teff: float) -> np.ndarray:
    """Planck function in wavelength, normalised at 600 nm."""
    lam_m = lam * 1e-9
    hc_over_k = 1.438776877e-2  # m K
    shape = 1.0 / (lam_m**5 * np.expm1(np.minimum(hc_over_k / (lam_m * teff), 700.0)))
    reference = 1.0 / (
        (600e-9) ** 5 * np.expm1(hc_over_k / (600e-9 * teff))
    )
    return shape / reference


def reddening(lam: np.ndarray, a_v: float) -> np.ndarray:
    """A grey-ish extinction curve, (lambda / 5500 A)^-0.7, in magnitudes."""
    return 10.0 ** (-0.4 * a_v * (lam / 550.0) ** -0.7)


def sinusoid(lam: np.ndarray, amplitude: float, period: float, phase: float) -> np.ndarray:
    return 1.0 + amplitude * np.sin(2.0 * np.pi * lam / period + phase)


def gaussian_comb(
    lam: np.ndarray, n_lines: int, depth: float, width: float
) -> np.ndarray:
    shape = np.ones_like(lam)
    for centre in np.linspace(lam.min() + 60.0, lam.max() - 60.0, n_lines):
        shape *= 1.0 - depth * np.exp(-0.5 * ((lam - centre) / width) ** 2)
    return shape


def emission_spikes(lam: np.ndarray, n_lines: int, height: float, width: float) -> np.ndarray:
    return gaussian_comb(lam, n_lines, -height, width)


def spline_random(lam: np.ndarray, knots: int, seed: int) -> np.ndarray:
    """Smooth random curve: linear knots convolved with a Gaussian kernel."""
    rng = np.random.default_rng(seed)
    rough = np.interp(lam, np.linspace(lam.min(), lam.max(), knots), rng.uniform(0.3, 1.8, knots))
    kernel_x = np.linspace(-3.0, 3.0, 61)
    kernel = np.exp(-0.5 * kernel_x**2)
    kernel /= kernel.sum()
    smooth = np.convolve(rough, kernel, mode="same")
    return smooth * (rough.mean() / smooth.mean())


def white_noise(lam: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(1.0 + sigma * rng.standard_normal(len(lam)), 1e-3, None)


def coloured_noise(lam: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Random walk in log flux: smoothly varying multiplicative noise."""
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.standard_normal(len(lam)) * sigma)
    walk -= walk.mean()
    return np.exp(np.clip(walk, -3.0, 3.0))


def photon_noise(lam: np.ndarray, counts: float, seed: int) -> np.ndarray:
    """Poisson scatter of a spectrum detected with very few counts."""
    rng = np.random.default_rng(seed)
    shape = power_law(lam, 1.0) / power_law(lam, 1.0).max()
    observed = rng.poisson(counts * shape)
    return np.maximum(observed, 0.5) / (counts * shape)


FAMILIES: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    # -- smooth ------------------------------------------------------------
    "power_law_blue_-3": lambda lam: power_law(lam, -3.0),
    "power_law_flat_0": lambda lam: power_law(lam, 0.0),
    "power_law_1": lambda lam: power_law(lam, 1.0),
    "power_law_2": lambda lam: power_law(lam, 2.0),
    "power_law_red_6": lambda lam: power_law(lam, 6.0),
    "blackbody_3000K": lambda lam: blackbody(lam, 3000.0),
    "blackbody_5800K": lambda lam: blackbody(lam, 5800.0),
    "blackbody_12000K": lambda lam: blackbody(lam, 12000.0),
    "blackbody_40000K": lambda lam: blackbody(lam, 40000.0),
    "blackbody_5800K_Av2": lambda lam: blackbody(lam, 5800.0) * reddening(lam, 2.0),
    "blackbody_12000K_Av5": lambda lam: blackbody(lam, 12000.0) * reddening(lam, 5.0),
    # -- structured --------------------------------------------------------
    "sine_P400_a0.8": lambda lam: sinusoid(lam, 0.8, 400.0, 0.0),
    "sine_P200_a0.3": lambda lam: sinusoid(lam, 0.3, 200.0, 1.0),
    "sine_P80_a0.15": lambda lam: sinusoid(lam, 0.15, 80.0, 2.0),
    "sine_P30_a0.05": lambda lam: sinusoid(lam, 0.05, 30.0, 0.5),
    "sine_P12_nyquist": lambda lam: sinusoid(lam, 0.2, 12.0, 0.0),
    "sine_P8_subsampled": lambda lam: sinusoid(lam, 0.2, 8.0, 0.0),
    "sine_two_periods": lambda lam: sinusoid(lam, 0.3, 250.0, 0.0)
    * sinusoid(lam, 0.2, 90.0, 1.5),
    "comb_3_lines": lambda lam: gaussian_comb(lam, 3, 0.6, 25.0),
    "comb_15_lines": lambda lam: gaussian_comb(lam, 15, 0.4, 10.0),
    "comb_40_lines": lambda lam: gaussian_comb(lam, 40, 0.3, 5.0),
    "emission_spikes": lambda lam: emission_spikes(lam, 8, 0.9, 4.0),
    # -- noisy -------------------------------------------------------------
    "white_noise_0.1pct": lambda lam: white_noise(lam, 1e-3, 1),
    "white_noise_1pct": lambda lam: white_noise(lam, 1e-2, 2),
    "white_noise_5pct": lambda lam: white_noise(lam, 5e-2, 3),
    "white_noise_20pct": lambda lam: white_noise(lam, 2e-1, 4),
    "random_walk_0.1pct": lambda lam: coloured_noise(lam, 1e-3, 5),
    "random_walk_2pct": lambda lam: coloured_noise(lam, 2e-2, 6),
    "random_walk_10pct": lambda lam: coloured_noise(lam, 1e-1, 7),
    "photon_noise_30_counts": lambda lam: photon_noise(lam, 30.0, 8),
    "photon_noise_3_counts": lambda lam: photon_noise(lam, 3.0, 9),
    # -- in between --------------------------------------------------------
    "spline_5_knots": lambda lam: spline_random(lam, 5, 10),
    "spline_15_knots": lambda lam: spline_random(lam, 15, 11),
    "spline_40_knots": lambda lam: spline_random(lam, 40, 12),
    "power_law_x_sine": lambda lam: power_law(lam, 2.0) * sinusoid(lam, 0.4, 150.0, 0.0),
    "power_law_x_noise": lambda lam: power_law(lam, 1.0) * white_noise(lam, 5e-2, 13),
    "blackbody_x_comb_x_noise": lambda lam: blackbody(lam, 7000.0)
    * gaussian_comb(lam, 10, 0.5, 12.0)
    * white_noise(lam, 2e-2, 14),
    "spline_x_random_walk": lambda lam: spline_random(lam, 8, 15)
    * coloured_noise(lam, 2e-2, 16),
}

#: One shape, scanned over six decades of brightness.
SCAN_FAMILY = "power_law_x_sine"


# ---------------------------------------------------------------------------
# The shared sweep
# ---------------------------------------------------------------------------
def _normalised(shapes: List[np.ndarray], flux: float) -> List[np.ndarray]:
    """Sanitise and rescale each shape to ``flux`` at its peak."""
    out = []
    for shape in shapes:
        shape = np.asarray(shape, dtype=float)
        shape = np.where(np.isfinite(shape) & (shape > 0.0), shape, 1.0)
        out.append(flux * shape / shape.max())
    return out


@pytest.fixture(scope="module")
def setup():
    """Model grid, matrices and the probe grid, or a skip."""
    pytest.importorskip("gaiaxpy.simulator")
    if not (PROJECTION_DIR / "projection.npz").exists():
        pytest.skip("run `ssm xp-projection` to build data/gaia_xp/projection.npz")
    lam_model = model_wavelengths(ModelConfig())
    start, stop = probe_slice(lam_model)
    data = load_projection()
    matrices = {b: np.load(PROJECTION_DIR / f"P_{b}.npy") for b in ("bp", "rp")}
    return {
        "lam_model": lam_model,
        "start": start,
        "stop": stop,
        "data": data,
        "matrices": matrices,
        "sampling": data["wavelength_nm"],
    }


def _deviations(setup, spectra: List[np.ndarray]) -> Dict[str, np.ndarray]:
    """``{band: (n,), band+'_residual': (n, n_coeff)}`` for these spectra."""
    simulated = _simulate(spectra, setup["sampling"])
    flux = np.zeros((len(spectra), len(setup["lam_model"])))
    flux[:, setup["start"] : setup["stop"]] = np.vstack(spectra)

    out: Dict[str, np.ndarray] = {}
    for band in ("bp", "rp"):
        reference = simulated[band].T
        predicted = flux @ setup["matrices"][band].T + setup["data"][f"{band}_offset"]
        scale = np.abs(reference).max()
        out[band] = np.abs(predicted - reference).max(axis=1) / scale
        out[f"{band}_residual"] = predicted - reference
    return out


def _deviations_per_family(setup, names: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Run the families in chunks, isolating any chunk that the simulator rejects."""
    sampling = setup["sampling"]
    spectra = _normalised([FAMILIES[name](sampling) for name in names], REFERENCE_FLUX)
    result: Dict[str, Dict[str, np.ndarray]] = {}

    for begin in range(0, len(names), CHUNK):
        chunk_names = names[begin : begin + CHUNK]
        chunk_spectra = spectra[begin : begin + CHUNK]
        try:
            measured = _deviations(setup, chunk_spectra)
        except Exception:  # noqa: BLE001 - isolate the offending spectrum
            for name, spectrum in zip(chunk_names, chunk_spectra):
                try:
                    single = _deviations(setup, [spectrum])
                except Exception as exc:  # noqa: BLE001
                    pytest.fail(f"simulate rejected the {name} spectrum: {exc}")
                result[name] = {
                    "bp": single["bp"][:1],
                    "rp": single["rp"][:1],
                    "residual_bp": single["bp_residual"][:1],
                    "residual_rp": single["rp_residual"][:1],
                }
            continue
        for index, name in enumerate(chunk_names):
            result[name] = {
                "bp": measured["bp"][index : index + 1],
                "rp": measured["rp"][index : index + 1],
                "residual_bp": measured["bp_residual"][index : index + 1],
                "residual_rp": measured["rp_residual"][index : index + 1],
            }
    return result


@pytest.fixture(scope="module")
def sweep(setup) -> Dict[str, Dict[str, np.ndarray]]:
    """Deviations of ``P f + b`` from ``simulate``, one entry per family."""
    return _deviations_per_family(setup, list(FAMILIES))


# ---------------------------------------------------------------------------
# One test per family
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("name", list(FAMILIES), ids=list(FAMILIES))
def test_affine_model_holds_for(sweep, name):
    measured = sweep[name]
    worst = max(float(measured["bp"][0]), float(measured["rp"][0]))
    assert worst <= TOL, (
        f"{name}: max relative deviation {worst:.2e} "
        f"(BP {float(measured['bp'][0]):.2e}, RP {float(measured['rp'][0]):.2e})"
    )


@pytest.mark.slow
def test_the_residual_is_one_fixed_vector_for_every_family(sweep):
    """The leftover must not depend on the spectrum, i.e. it is an offset."""
    for band in ("bp", "rp"):
        residual = np.vstack([sweep[name][f"residual_{band}"] for name in sweep])
        scale = np.abs(residual).max()
        spread = np.abs(residual - residual[0]).max() / scale
        assert spread <= TOL, f"{band}: residual varies with the spectrum ({spread:.2e})"


@pytest.mark.slow
def test_every_family_produces_a_finite_prediction(sweep):
    for name, measured in sweep.items():
        assert np.all(np.isfinite(measured["bp"])), name
        assert np.all(np.isfinite(measured["rp"])), name


# ---------------------------------------------------------------------------
# The same shape over six decades of brightness
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def brightness_scan(setup) -> Dict[float, Dict[str, np.ndarray]]:
    sampling = setup["sampling"]
    shape = FAMILIES[SCAN_FAMILY](sampling)
    shape = shape / shape.max()
    spectra = [REFERENCE_FLUX * scale * shape for scale in SCALES]
    measured = _deviations(setup, spectra)
    return {
        scale: {
            "bp": measured["bp"][i],
            "rp": measured["rp"][i],
            "flux": REFERENCE_FLUX * scale,
        }
        for i, scale in enumerate(SCALES)
    }


@pytest.mark.slow
@pytest.mark.parametrize("scale", SCALES, ids=[f"{s:g}" for s in SCALES])
def test_affine_model_across_brightness(brightness_scan, scale):
    """The offset is chosen per magnitude bin, so faint spectra get a looser bound."""
    measured = brightness_scan[scale]
    tolerance = TOL if scale >= FAINT else FAINT_TOL
    worst = max(float(measured["bp"]), float(measured["rp"]))
    assert worst <= tolerance, (
        f"flux {measured['flux']:.1e} W m^-2 nm^-1: deviation {worst:.2e} "
        f"(tolerance {tolerance:g})"
    )
