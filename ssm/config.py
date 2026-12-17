"""Project-wide constants, paths and the model configuration.

Nothing in here imports JAX: this module is safe to import from the data
preparation code, which only needs numpy, astropy and h5py.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
TRAINING_DIR = DATA_DIR / "training"
FILTER_DIR = DATA_DIR / "filters"
PRIORS_DIR = DATA_DIR / "priors"
MODELS_DIR = PROJECT_ROOT / "models"
PLOT_DIR = PROJECT_ROOT / "plots"

#: The harmonized stellar-parameter catalog produced by ``merge_coordinates``
#: (copied here so this project is self-contained).
HARMONIZED_CATALOG = PRIORS_DIR / "harmonized_catalog.h5"
#: The subset actually used for training, with positions and Gaia parallaxes.
#: ``$SSM_PRIORS`` points the whole pipeline at a different sample (for example
#: the 16 384 stars of the XP run) without touching any code.
PRIORS_PATH = Path(
    os.environ.get("SSM_PRIORS", str(PRIORS_DIR / "priors.h5"))
).expanduser()
#: The joint observation table assembled from every prepared survey.
#: ``$SSM_OBSERVATIONS`` keeps a second, differently-sized sample (for example the
#: 232k stars of the XP harvest) from overwriting the default one.
OBSERVATIONS_PATH = Path(
    os.environ.get("SSM_OBSERVATIONS", str(DATA_DIR / "observations.h5"))
).expanduser()
#: The filter bank on the model wavelength grid.
FILTERS_PATH = FILTER_DIR / "filters.h5"
#: Cache for every TAP query (one FITS file per query hash).
TAP_CACHE_DIR = INTERIM_DIR / "tap"


def survey_dir(key: str) -> Path:
    """``data/training/<key>`` unless ``$SSM_TRAINING_DIR`` says otherwise.

    The override exists so a second, larger sample (the 16 384 stars of the XP
    run) can be prepared next to the original 3 246-star one instead of
    overwriting it.
    """
    root = Path(os.environ.get("SSM_TRAINING_DIR", str(TRAINING_DIR))).expanduser()
    return root / key


def survey_path(key: str) -> Path:
    """``data/training/<key>/<key>.h5`` -- the prepared per-survey table."""
    return survey_dir(key) / f"{key}.h5"


def survey_meta_path(key: str) -> Path:
    return survey_dir(key) / f"{key}.meta.json"


def raw_dir(key: str) -> Path:
    return RAW_DIR / key


def diagnostic_dir(key: str) -> Path:
    """``plots/<key>/`` -- the per-survey diagnostic figures."""
    return PLOT_DIR / key


# ---------------------------------------------------------------------------
# Stellar parameters -- the order is frozen
# ---------------------------------------------------------------------------
#: Same four parameters, same order, as the sister ``astrotune`` project.  The
#: index of a parameter is part of every on-disk format.
PARAM_NAMES: Tuple[str, ...] = (
    "5 ln(Teff / 5000 K)",
    "[Fe/H]",
    "logg",
    "[alpha/Fe]",
)
N_PARAMS = len(PARAM_NAMES)

#: Error floors added in quadrature to the harmonized covariances.  These are
#: *regularization*, not physics: they stop a catalog that quotes a nearly zero
#: uncertainty from claiming infinite weight in the prior.
ERROR_FLOORS = np.array([0.01, 0.01, 0.04, 0.02], dtype="f8")

#: Photometric error floors, added in quadrature to every band's sigma in its
#: native space.  Both are now **zero**: the floor is learned per band during
#: training (``Calibration.ln_add``, initialised at 0.01 mag), so baking one in
#: at preparation time would be degenerate with it -- the two could trade
#: against each other without bound.  Kept as named constants because the
#: machinery in ``ssm/dataset`` still applies them, and a hand-set floor is
#: occasionally useful for a diagnostic run.
PHOT_ERROR_FLOOR_FRAC = 0.0
PHOT_ERROR_FLOOR_MAG = 0.0

#: The per-star latent vector.  The first four entries are theta; the rest are
#: the parameters of the observation model.
LATENT_NAMES: Tuple[str, ...] = (
    "theta_0",
    "theta_1",
    "theta_2",
    "theta_3",
    "ln_r",
    "ln_E",
    "xi_raw",
)
N_LATENT = len(LATENT_NAMES)

# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------
#: The spectrum is modeled in natural log of flux density, with flux measured
#: in units of 1e-18 W / (m^2 nm).
FLUX_UNIT_W_M2_NM = 1.0e-18
#: The same unit in cgs: 1e-18 W/(m^2 nm) = 1e-16 erg/(s cm^2 Angstrom).
FLUX_UNIT_ERG_S_CM2_AA = 1.0e-16

C_ANGSTROM_PER_S = 2.99792458e18  # speed of light in Angstrom / s
AB_ZERO_JY = 3631.0  # AB zero point
JY_IN_CGS = 1.0e-23  # erg / (s cm^2 Hz)

#: Reference wavelength at which the extinction curve is normalized to one.
#: ``E`` is therefore the (natural-log) attenuation at this wavelength.
EXTINCTION_REF_WAVELENGTH = 5500.0  # Angstrom

# ---------------------------------------------------------------------------
# Wavelength grid of the underlying model spectrum
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WavelengthGrid:
    """A log-spaced wavelength grid with bin widths.

    ``lam`` holds the bin centers and ``dlam`` the bin widths; the widths sum to
    ``lam[-1] - lam[0]`` and are used for every integral over wavelength.
    """

    lam: np.ndarray
    dlam: np.ndarray

    @classmethod
    def logspace(
        cls,
        lam_min: float = 3000.0,
        lam_max: float = 54000.0,
        resolving_power: float | None = None,
        n_wave: int | None = 512,
    ) -> "WavelengthGrid":
        """Log-spaced grid; ``n_wave`` points, or whatever ``resolving_power`` implies.

        ``n_wave`` wins when both are given, because a point count is what the
        network's output layer and every stored matrix are sized by.
        """
        if n_wave is not None:
            n = max(2, int(n_wave))
        elif resolving_power is not None:
            n = max(2, int(np.ceil(resolving_power * np.log(lam_max / lam_min))) + 1)
        else:
            raise ValueError("give n_wave or resolving_power")
        lam = np.exp(np.linspace(np.log(lam_min), np.log(lam_max), n))
        edges = np.empty(n + 1)
        edges[1:-1] = np.sqrt(lam[:-1] * lam[1:])
        # The first and last bins are half-width, so the bins cover exactly
        # [lam_min, lam_max] and sum(dlam) == lam_max - lam_min.
        edges[0] = lam[0]
        edges[-1] = lam[-1]
        return cls(lam=lam, dlam=np.diff(edges))

    def __len__(self) -> int:
        return len(self.lam)

    @property
    def resolving_power(self) -> float:
        """``lambda / d lambda`` of the log-spaced grid (one bin = one element)."""
        return float((len(self.lam) - 1) / np.log(self.lam_max / self.lam_min))

    @property
    def lam_min(self) -> float:
        return float(self.lam[0])

    @property
    def lam_max(self) -> float:
        return float(self.lam[-1])


# ---------------------------------------------------------------------------
# Model / training configuration
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Everything that defines the model, serialised next to a trained run."""

    # --- wavelength grid ---------------------------------------------------
    #: The model must reach the WISE W2 and IRAC I2 bands (4.5-4.6 um); the red
    #: limit is 5.5 um, where both transmission curves reach zero.  Extend this
    #: (and re-run `download-filters`) if a W3/W4 or IRAC I4 band is added.
    lam_min: float = 3000.0
    lam_max: float = 54000.0
    #: Number of grid points, log-spaced between ``lam_min`` and ``lam_max``;
    #: 512 over 0.3-5.4 um is R ~ 177.  ``None`` falls back to
    #: ``resolving_power``.  The 5.4 um limit clips < 1e-4 of the W2 and I2
    #: response, which reaches zero near 5.5 um.
    n_wave: Optional[int] = 512
    #: Used only when ``n_wave`` is ``None``.
    resolving_power: float = 300.0

    # --- intrinsic spectrum network ---------------------------------------
    width: int = 64
    n_blocks: int = 2
    activation: str = "gelu"
    #: Fixed standardization of the four theta inputs (logg has a large offset).
    theta_mean: Tuple[float, float, float, float] = (0.0, 0.0, 4.0, 0.0)
    theta_scale: Tuple[float, float, float, float] = (1.0, 0.5, 0.5, 0.2)

    # --- latent priors -----------------------------------------------------
    #: ``E`` has **no prior**: the model maximizes the joint likelihood, and the
    #: extinction of each star is determined by its data.  A future version may
    #: add a prior from a 3-D dust map (e.g. Bayestar19) and CSFD.
    #: Gaussian prior width on the unconstrained coordinate ``xi_raw``, where
    #: physical ``xi = xi_max * tanh(xi_raw / xi_max)``.
    xi_scale: float = 1.0
    #: The dust-map prior on ``E`` (see ``ssm/dust.py``): the map value is a
    #: Gaussian observation of ``E / s`` with ``s`` learned per map (index 0,
    #: "no prior", is a placeholder).  The starting scales are nepers of
    #: attenuation at 5500 A per native map unit; the prior on ``ln s`` is the
    #: uncertainty of that conversion.
    dust_s_init: Tuple[float, float, float, float] = (1.0, 2.5256, 2.5256, 2.5256)
    sigma_ln_s_dust: float = 0.15

    # --- hard bounds on the latent ------------------------------------------
    #: A Student-t likelihood is deliberately flat in its tails, so a star whose
    #: prediction is badly wrong can walk a very long way in theta or xi at
    #: almost no cost in deviance.  These bounds keep it where the model still
    #: means something.  Generous on purpose: 10 prior sigmas on theta, and a
    #: flux offset of a factor twenty.
    theta_bound_sigmas: float = 10.0
    #: Saturation scale of the smooth ``xi`` map:
    #: ``xi = xi_max * tanh(xi_raw / xi_max)``.  ``xi_raw`` is unbounded and
    #: has a Gaussian prior; this replaces the old hard clip at ``+-xi_bound``.
    xi_max: float = 3.0

    # --- Gauss-Newton solver for the per-star parameters --------------------
    #: One sweep per batch is enough: the batch is large, so the global step is
    #: taken at an almost-converged star solution, and each extra sweep costs a
    #: spectrum plus seven forward-mode tangents (see notes/model_and_solver.md).
    n_gn_steps: int = 1
    gn_step: float = 1.0
    gn_ridge: float = 1.0e-3
    #: Absolute ridge floor.  The relative term vanishes along a direction the
    #: data do not constrain; without a floor the solve can return whatever the
    #: round-off says.
    gn_ridge_abs: float = 1.0e-6
    #: The trust region is ``gn_trust * (1 + |u|)``: a coordinate may move by
    #: about half its own magnitude per step.  The old bound was absolute on
    #: every coordinate, which still allowed a star to jump many nepers of flux
    #: offset in one iteration.
    gn_trust: float = 0.5

    # --- likelihood: Student-t with a learned scale and floor per band ------
    #: Degrees of freedom all bands start from, and the (tight) prior that keeps
    #: them there.  nu = 2 + softplus(raw), so the prior is on the raw
    #: coordinate, where it is locally linear at nu ~ 25.
    calib_nu_anchor: float = 25.0
    calib_nu_prior_sd: float = 0.5
    #: Prior widths on ln(scale) and ln(additive variance).  Tight on purpose:
    #: the catalogues are broadly right and the calibration absorbs a few per
    #: cent, it does not rewrite the error budget.
    calib_ln_scale_prior_sd: float = 0.1
    calib_ln_add_prior_sd: float = 0.5
    #: Additive *sigma* floor the calibration starts from (as a variance).
    calib_floor_init: float = 0.01
    #: Calibration is frozen for this fraction of training, then ramped linearly
    #: to full strength over the next fraction, at ``calib_lr_mult`` times the
    #: learning rate.  The sister project's production defaults.
    calib_release_frac: float = 0.25
    calib_ramp_frac: float = 0.05
    calib_lr_mult: float = 100.0

    # --- Adam on the global parameters -------------------------------------
    # Adam's step is ~lr per coordinate regardless of the gradient scale, and
    # the extinction curve is much stiffer than the network; 1e-3 was unstable.
    learning_rate: float = 1.0e-4
    #: beta_2 is deliberately not the 0.999 default: averaging over ~1000 steps
    #: keeps a single anomalous step influencing the step size for a long time.
    #: With AMSGrad, a spike becomes a one-step event.
    adam_beta_2: float = 0.99
    adam_amsgrad: bool = True
    grad_clip: float = 100.0
    weight_decay: float = 1.0e-5
    #: ``"constant"`` or ``"cosine"``: linear warmup over ``lr_warmup_frac`` of the
    #: run, then a cosine decay to ``lr_final_frac`` of ``learning_rate``.  The
    #: calibration group follows the same multiplier.
    lr_schedule: str = "constant"
    lr_warmup_frac: float = 0.02
    lr_final_frac: float = 0.01
    n_epochs: int = 200
    #: Stars per batch.  Sized for an A100 with a healthy buffer: the step holds
    #: ~41 kB per star (residuals, the 7-tangent Jacobian, XP whitening factors
    #: and spectrum tangents), so 65 536 stars is ~8-11 GB with XLA temporaries.
    batch_size: int = 65536
    seed: int = 0
    validation_fraction: float = 0.125

    #: The optimizer refuses an update whose result is not finite (one NaN would
    #: otherwise destroy every parameter).  That guard is silent by nature, so
    #: the loop counts the refusals and stops the run after this many *in a row*:
    #: at that point it is not an accident, the gradient is broken.
    max_consecutive_rejections: int = 20

    # --- training stage -------------------------------------------------------
    #: ``"frozen"``: per-star parameters held at their measured values
    #: (theta at the catalog mean, ln r = -ln parallax, E = s * E_map, xi = 0), only
    #: the spectrum network, the extinction curve and the dust scales are
    #: learned, on the high-quality subset.  ``"latent_init"``: the same subset,
    #: one pass over the stars with global parameters frozen and ``n_gn_steps``
    #: Gauss-Newton steps per star to settle the per-star latents (especially xi)
    #: before ``dln_r`` moves.  ``"latent"``: the same subset with the per-star
    #: Gauss-Newton solve switched on, calibration still frozen.
    #: ``"latent_init_all"``: one all-star latent-only pass before ``full``.
    #: ``"full"``: everything free, every star.  See ``ssm.train.STAGES``.
    stage: str = "full"
    #: A run directory whose ``params.npz`` (and latents) this run starts from.
    #: Continue a killed run from its last checkpoint (same run name): parameters, latents
    #: and history are read back and the schedules resume at that step.
    resume: bool = False
    init_from: str = ""

    # --- progress reporting -------------------------------------------------
    #: Validation metrics every this many steps.  The Gauss-Newton refit makes
    #: a validation call cost about as much as a fraction of a training step,
    #: so this is a real budget, not a formatting choice.
    val_every: int = 8
    #: Write the metrics history and a progress figure every this many steps.
    #: Defined in steps rather than seconds so a slow run and a fast run produce
    #: the same sequence of figures.
    progress_every: int = 100

    # --- regularization -----------------------------------------------------
    l2_net: float = 1.0e-5
    #: Multiplier on the output layer's initial weights.  The layer maps
    #: ``width`` features to one value per wavelength bin, so a full-size
    #: Gaussian init makes the model's first spectrum **white noise along the
    #: grid**, not a smooth correction to the blackbody: measured roughness
    #: ``mean|d lnF/d ln lambda|`` of 1e2-1e3 at initialisation.  At 0.01 the
    #: model starts within a few per cent of a blackbody and has to learn the
    #: departure, which is what we want the smoothness prior to allow.
    out_init_scale: float = 0.01
    #: Smoothness of the intrinsic spectrum, in wavelength and in stellar type.
    #: The network only ever sees 40 band integrals, so everything between them
    #: -- including 83 % of the grid, which *is* inside the filter coverage --
    #: is unconstrained unless the function itself is penalised.  All four terms
    #: are integrals over ``ln lambda`` divided by the grid extent, so their
    #: values do not change when the wavelength sampling is refined.
    #:
    #: ``lambda_1`` is the squared log-slope (the "spring" between neighbouring
    #: wavelengths); ``lambda_2`` is the squared curvature.  Their *scales* are
    #: not comparable: on the grid (R = 300, so d ln lambda = 1/300) a spectrum
    #: with roughness 4 has P1 ~ 14 but P2 ~ 3e5, because the curvature of a
    #: grid-scale zigzag carries a factor 1/(d ln lambda)^2.  A 10:1 ratio
    #: between the coefficients is therefore meaningless, and at 1e-2/1e-3 the
    #: split of the resulting penalty was 0.14 (P1) to 312 (P2) -- all of the
    #: distortion came from the curvature term.
    #:
    #: At the weights below, a converged fit at that roughness pays ~0.014 +
    #: ~3, i.e. a few per cent of the likelihood: enough to break ties in the
    #: directions the 40 bands leave free, not enough to reshape the fit.
    #: Raised from 1e-3 to 1e-1.  Frozen-stage sweep (10 000 steps each, from
    #: scratch; ``scripts/ir_penalty_sweep.py``): the curvature term scales as k^4
    #: and the slope term as k^2, so a slope penalty is far more selective between
    #: broad infrared undulations and real absorption lines.  At 1e-1 the IR
    #: undulations of the network fall by 45 % (peak-to-peak 2.38 -> 1.32 in ln F)
    #: while the Balmer-region curvature changes by 3 % and the photometry, XP,
    #: log g response and validation loss are unchanged.  1e-2 does ~6 %.  Combined
    #: with a 10x curvature weight (1e-3) the model no longer learns the log g
    #: dependence (giants ~300x too faint): keep ``smooth_lambda_2`` at 1e-4.
    smooth_lambda_1: float = 1.0
    #: Apply the smoothness penalties (in wavelength and in stellar type) to the
    #: network's departure from the blackbody only, not to baseline + network.
    #: The blackbody is the physical prior shape and should cost nothing.  It made
    #: no measurable difference to the fit (sweep run A1 vs the reference), so this
    #: is a matter of principle.
    smooth_nn_only: bool = True
    #: Raised from 1e-5 to 1e-4.  Measured on the frozen stage (4000 steps):
    #: x1 leaves ringing in the 1.2-5.4 um gaps between bands (curvature rms 335,
    #: peak-to-peak 2.9 in ln F); x10 cuts the optical roughness by 2.3x and the IR
    #: by 1.5x at no cost in photometry; x100 smooths nearly everything but learns
    #: the radius-log g dependence far too slowly (a log g = 1.55 giant stays ~100x
    #: too faint at 4000 steps) and over-smooths the optical.
    smooth_lambda_2: float = 1.0e-4
    #: ``theta_1`` penalizes the *dispersion* of the stellar-type gradient across
    #: the sample (std, not mean, so there is no reward for flattening the model),
    #: ``theta_2`` the rate at which that gradient changes with stellar type.
    #: They keep the model free of sharp changes in stellar-parameter space (as in
    #: the earlier papers in this series).  Sweep on the frozen stage: up to
    #: theta_1 = 1 and theta_2 = 0.1 they cost nothing in fit, and they do not
    #: change the IR ringing either way.  They cost an extra eight tangents per spectrum.
    smooth_theta_1: float = 1.0
    smooth_theta_2: float = 1.0
    #: Fraction of each batch on which the smoothness terms are evaluated.  They
    #: are averages over stars, so a subsample is unbiased and its noise averages
    #: out over steps; this keeps the cost proportional to the batch size.
    smooth_fraction: float = 0.125
    #: The old penalty: second differences in pixel units, which scale as h^2 f''
    #: and make the penalty on a narrow bump negligible (~1e-7 of the loss).  Kept
    #: only so that the control run of the extinction sweep reproduces earlier
    #: runs; the physical-unit terms below replace it.
    smooth_ln_r0: float = 1.0e-2
    #: Slope and curvature penalties on ``ln R0(lambda)`` and ``dln R(lambda)``,
    #: integrals over ln(lambda) divided by the grid extent (as for the spectrum).
    #: A bump of amplitude 0.9 and width 0.02 in ln(lambda) has P1 ~ 12 and P2 ~ 5e4;
    #: a broad feature of amplitude 0.3 and width 0.3 only 0.09 and 1.5.
    #: The values below are the v12 production defaults.
    smooth_r_lambda_1: float = 2.0e-2
    smooth_r_lambda_2: float = 1.0e-5
    #: Coefficient of ``P0[dln R] = (1/L) int dlnR^2 dln(lambda)``.  Unlike
    #: ``smooth_r_lambda_1``/``_2``, which apply to both ``ln R0`` and ``dln R``,
    #: this L2 prior applies to ``dln R`` only; there is no P0 penalty on
    #: ``ln R0``.  ``smooth_r_lambda_0 = 200`` makes the initial smooth
    #: ``dln R`` tilt cost about 1.21 (its ``P0 = 0.00604``), equivalent to a
    #: Gaussian width of ~0.05 in dln R.
    smooth_r_lambda_0: float = 200.0
    sigma_zp: float = 0.02
    sigma_shape: float = 0.05
    #: Prior width on the XP absolute calibration, in magnitudes.  Looser than the
    #: photometric zero point (0.02 mag): the XP absolute calibration is the
    #: weaker link, and a tight prior here would force the discrepancy into the
    #: per-star distances instead.
    sigma_xp_zp: float = 0.05
    #: Gaia XP is a Student-t over each instrument's coefficient vector, with a
    #: learned scale, floor and nu *per instrument* (BP, RP).  The covariance is
    #:     C_eff = scale^2 C_archive + floor^2 diag(c_obs^2),
    #: i.e. the floor is a **fractional** error on each coefficient.  Initial
    #: values and prior widths; the priors are much looser than the photometric
    #: ones, because the model's misfit, not the archive covariance, dominates.
    xp_floor_init: float = 0.02
    xp_nu_init: float = 25.0
    xp_ln_scale_prior_sd: float = 0.3
    xp_ln_add_prior_sd: float = 2.0
    xp_nu_prior_sd: float = 1.0
    #: Whether the XP forward model includes the affine constant measured from the
    #: simulator's zero spectrum.  **Off by default.**
    #:
    #: The constant is real in *simulated* coefficient space -- it is close to the
    #: correction the simulator adds for its faintest magnitude bin, with norm
    #: 1.187 (BP) / 1.205 (RP) -- but the archive's published coefficients never
    #: received that correction.  Scanning all 318,234 stars, 53 (BP) and 37 (RP)
    #: fall inside intervals the forward correction cannot produce, at 87% of the
    #: density of the neighbouring intervals, which rules out the corrected
    #: hypothesis (``scripts/xp_correction_coverage.py``).  Subtracting the
    #: constant from archive data would therefore insert a spurious constant into
    #: every coefficient.
    #:
    #: It is shared by the training likelihood and the reconstruction used for the
    #: diagnostic panels, so both see the same forward model.  Turn it on only
    #: when working with simulated coefficients, e.g. a closure test.
    xp_use_offset: bool = False
    #: The model-wavelength range (nm) each XP operator is applied to.  The
    #: stored matrices cover 300-1200 nm; the likelihood restricts them at load
    #: time to each instrument's useful window.  The RP response outside
    #: 640-1050 nm is not negligible for forward modelling: truncating to the
    #: nominal 640-1050 nm range changes smooth-spectrum predictions by 7-16 %,
    #: so RP is kept at the wider validated 600-1160 nm window.  The BP trim is
    #: negligible (see ``notes/xp_projection_window.md`` and
    #: ``tests/test_xp_range.py``).
    xp_range_bp_nm: Tuple[float, float] = (330.0, 680.0)
    xp_range_rp_nm: Tuple[float, float] = (600.0, 1160.0)
    sigma_parallax_zp: float = 0.02

    # --- bookkeeping --------------------------------------------------------
    run_name: str = "debug"
    notes: str = ""

    def wavelength_grid(self) -> WavelengthGrid:
        return WavelengthGrid.logspace(
            self.lam_min, self.lam_max, self.resolving_power, self.n_wave
        )

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        d = dict(d)
        # A config written before ``n_wave`` existed defined its grid by the
        # resolving power; reading it with the new default would silently
        # change the grid.
        if "n_wave" not in d and "resolving_power" in d:
            d["n_wave"] = None
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: Path) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "ModelConfig":
        import json

        with open(path) as f:
            return cls.from_dict(json.load(f))


#: Small preset used by ``ssm train --tiny`` and the test suite.
TINY_CONFIG = dict(
    n_wave=None,
    resolving_power=100.0,
    width=32,
    n_blocks=1,
    n_epochs=5,
    batch_size=64,
    n_gn_steps=2,
)
