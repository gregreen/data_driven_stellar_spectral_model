"""A prior on each star's extinction from 3-D and 2-D dust maps.

The model's ``E`` is the attenuation at 5500 A in nepers, with a flat latent
``ln E``.  A dust map gives an independent *measurement* of it, so it enters the
star's posterior as one more Gaussian observation of ``E`` (see
``latent.prior_block``).  Following Zhang, Green & Rix (2023), the map value is
evaluated at the star's own parallax distance.

Three maps, tried in this order, the first valid one wins:

1. **Bayestar19** (Green et al. 2019), for a star with a well determined
   parallax inside the map's footprint, at a distance the map considers
   reliable;
2. **DECaPS** (Zucker et al. 2025), for a star with a well determined parallax
   that Bayestar19 does not cover (the southern Galactic plane);
3. **CSFD** (Chiang 2023), the *total* column, for a star that is above the dust
   layer: ``|z| > 400 pc`` at more than 2 sigma, i.e.
   ``|sin b| / (parallax + 2 sigma) > 0.4 kpc``.

Every other star gets no prior (``tier = 0``) and its ``E`` is fixed by its own
data.

Each map has its own units, so the value is stored **in the map's native
units** together with its native uncertainty and the tier, and the conversion to
nepers is a learned global scale per tier (``GlobalParams.ln_s_dust``):

    E_hat_native ~ N(E / s_tier, sigma_native^2).

The scales start from measured ratios between the maps (``measure_ratios``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import DATA_DIR

log = logging.getLogger(__name__)

DUST_DIR = DATA_DIR / "dustmaps"

#: Tier index -> map.  ``0`` means no prior.  Order is part of the file format.
TIER_NAMES = ("none", "bayestar19", "decaps", "csfd")
TIER_NONE, TIER_BAYESTAR, TIER_DECAPS, TIER_CSFD = range(4)

#: A parallax is "well determined" above this signal-to-noise.
MIN_PARALLAX_SNR = 10.0
#: The CSFD tier needs the star to be at least this far from the plane (kpc).
MIN_Z_KPC = 0.4
#: ... at this many sigma of the parallax.
Z_SIGMA = 2.0

#: ``A_V = 2.742 E_Bayestar19`` (Green et al. 2019) and ``E = A ln(10)/2.5``:
#: nepers of attenuation at 5500 A per Bayestar19 unit.  A starting point only;
#: the scale is learned.
NEPER_PER_BAYESTAR_UNIT = 2.742 * np.log(10.0) / 2.5

#: Error model, in each map's native units: ``sigma^2 = sigma_map^2 +
#: (frac E)^2 + floor^2``.  Bayestar19 brings its own per-star scatter (its
#: posterior samples, ~10 %), so ``frac`` there is only a systematic allowance.
#: CSFD has no such scatter, and its measured agreement with Bayestar19 on the
#: same stars is 0.915 +- 29 % (:func:`measure_ratios`, 11 616 stars at
#: ``E > 0.05``), which also contains Bayestar19's own error and the dust beyond
#: the star, so 0.30 is used.  DECaPS is the same until its overlap is measured.
DEFAULT_FRAC = (0.0, 0.05, 0.15, 0.30)
DEFAULT_FLOOR = (1.0, 0.01, 0.02, 0.02)


def configure(data_dir: Optional[Path] = None) -> Path:
    """Point ``dustmaps`` at this project's data directory, not the home dir."""
    import dustmaps.config

    path = Path(data_dir) if data_dir is not None else DUST_DIR
    path.mkdir(parents=True, exist_ok=True)
    dustmaps.config.config["data_dir"] = str(path)
    return path


# ---------------------------------------------------------------------------
# Geometry and tier selection (pure numpy, tested without any map)
# ---------------------------------------------------------------------------
def galactic(ra_deg, dec_deg):
    """``(l, b)`` in degrees from ICRS coordinates."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra=np.asarray(ra_deg) * u.deg, dec=np.asarray(dec_deg) * u.deg)
    g = c.galactic
    return g.l.deg, g.b.deg


def good_parallax(parallax, error, use, min_snr: float = MIN_PARALLAX_SNR):
    """A usable parallax with ``parallax / error > min_snr``."""
    parallax = np.asarray(parallax, dtype=float)
    error = np.asarray(error, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(use, dtype=bool) & (error > 0) & (parallax / error > min_snr)


def above_the_dust(
    parallax, error, b_deg, z_min_kpc: float = MIN_Z_KPC, n_sigma: float = Z_SIGMA
):
    """``|z| > z_min`` at ``n_sigma``: even the nearest allowed distance clears it.

    The distance is ``1 / parallax`` (kpc, parallax in mas), so the *smallest*
    distance consistent with the data is ``1 / (parallax + n_sigma error)`` and
    ``z_min = |sin b| / (parallax + n_sigma error)``.
    """
    parallax = np.asarray(parallax, dtype=float)
    error = np.asarray(error, dtype=float)
    upper = parallax + n_sigma * error
    with np.errstate(divide="ignore", invalid="ignore"):
        z_low = np.abs(np.sin(np.deg2rad(np.asarray(b_deg, dtype=float)))) / upper
    return np.isfinite(z_low) & (upper > 0) & (z_low > z_min_kpc)


def assign_tiers(
    *, ok_bayestar, ok_decaps, ok_csfd, good, high, finite_position
) -> np.ndarray:
    """First valid tier per star: Bayestar19, DECaPS, CSFD, else none.

    ``good`` is the well-determined-parallax mask, ``high`` the |z| > 400 pc one;
    the ``ok_*`` masks say the map produced a usable number there.
    """
    tier = np.full(len(good), TIER_NONE, dtype=np.int8)
    use = np.asarray(finite_position, dtype=bool)
    tier[use & good & ok_bayestar] = TIER_BAYESTAR
    tier[use & good & ok_decaps & (tier == TIER_NONE)] = TIER_DECAPS
    tier[use & high & ok_csfd & (tier == TIER_NONE)] = TIER_CSFD
    return tier


def native_sigma(value, map_sigma, tier, frac=DEFAULT_FRAC, floor=DEFAULT_FLOOR):
    """``sqrt(sigma_map^2 + (frac E)^2 + floor^2)`` in native units; 1 off-tier."""
    tier = np.asarray(tier)
    frac = np.asarray(frac, dtype=float)[tier]
    floor = np.asarray(floor, dtype=float)[tier]
    sigma = np.sqrt(np.nan_to_num(map_sigma) ** 2 + (frac * value) ** 2 + floor**2)
    return np.where(tier > 0, sigma, 1.0)


# ---------------------------------------------------------------------------
# Querying the maps
# ---------------------------------------------------------------------------
def _coords(l, b, d_kpc=None):
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    kwargs = dict(frame="galactic")
    if d_kpc is not None:
        kwargs["distance"] = np.asarray(d_kpc) * u.kpc
    return SkyCoord(np.asarray(l) * u.deg, np.asarray(b) * u.deg, **kwargs)


def query_bayestar(l, b, d_kpc, *, chunk: int = 20000, version="bayestar2019"):
    """``(mean, std, ok)`` in Bayestar19 units; ``ok`` needs a converged pixel and
    a distance the map considers reliable."""
    from dustmaps.bayestar import BayestarQuery

    configure()
    query = BayestarQuery(version=version, max_samples=None)
    n = len(l)
    mean = np.full(n, np.nan)
    std = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)
    for lo in range(0, n, chunk):
        s = slice(lo, lo + chunk)
        samples, flags = query(
            _coords(l[s], b[s], d_kpc[s]), mode="samples", return_flags=True
        )
        mean[s] = np.nanmean(samples, axis=-1)
        std[s] = np.nanstd(samples, axis=-1)
        ok[s] = flags["converged"] & flags["reliable_dist"]
    ok &= np.isfinite(mean)
    return mean, std, ok


def query_decaps(l, b, d_kpc, *, chunk: int = 20000):
    """``(mean, ok)`` in E(B-V) magnitudes from the mean-only DECaPS map."""
    import h5py
    from dustmaps.decaps import DECaPSQuery

    path = configure() / "decaps" / "decaps_mean.h5"
    n = len(l)
    mean = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)
    # A map still in the published layout is read ~240 MB per sightline; until
    # ``dustmaps.decaps.fetch`` has repacked it, DECaPS answers nothing.
    repacked = False
    if path.exists():
        with h5py.File(path, "r") as handle:
            repacked = bool(handle.attrs.get("repacked", False))
    if not repacked:
        log.warning("the DECaPS map is missing or not yet repacked: no DECaPS tier")
        return mean, ok
    query = DECaPSQuery(mean_only=True)
    for lo in range(0, n, chunk):
        s = slice(lo, lo + chunk)
        value, flags = query(
            _coords(l[s], b[s], d_kpc[s]), mode="mean", return_flags=True
        )
        mean[s] = value
        ok[s] = flags["converged"] & flags["reliable_dist"]
    ok &= np.isfinite(mean)
    return mean, ok


def query_csfd(l, b):
    """CSFD total reddening on the SFD scale, and its validity (finite)."""
    from dustmaps.csfd import CSFDQuery

    configure()
    value = np.asarray(CSFDQuery()(_coords(l, b)), dtype=float)
    return value, np.isfinite(value)


# ---------------------------------------------------------------------------
# The prior for a table of stars
# ---------------------------------------------------------------------------
def compute_priors(
    ra,
    dec,
    parallax,
    parallax_error,
    use_parallax,
    *,
    frac=DEFAULT_FRAC,
    floor=DEFAULT_FLOOR,
) -> Dict[str, np.ndarray]:
    """Per-star ``E_hat`` (native units), ``E_sigma`` (native) and ``tier``.

    Also returns every map's raw value (``raw_bayestar``, ``raw_decaps``,
    ``raw_csfd``, NaN where not evaluated) so that the tiers can be compared with
    each other where they overlap.
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    parallax = np.asarray(parallax, dtype=float)
    parallax_error = np.asarray(parallax_error, dtype=float)
    n = len(ra)

    finite = np.isfinite(ra) & np.isfinite(dec)
    l = np.zeros(n)
    b = np.zeros(n)
    l[finite], b[finite] = galactic(ra[finite], dec[finite])

    good = good_parallax(parallax, parallax_error, use_parallax)
    high = np.asarray(use_parallax, dtype=bool) & above_the_dust(
        parallax, parallax_error, b
    )

    d_kpc = np.where(good, 1.0 / np.where(parallax > 0, parallax, 1.0), 1.0)
    raw = {key: np.full(n, np.nan) for key in ("bayestar", "decaps", "csfd")}
    sigma_map = np.zeros(n)
    ok = {key: np.zeros(n, dtype=bool) for key in ("bayestar", "decaps", "csfd")}

    sel = finite & good
    if sel.any():
        m, s, o = query_bayestar(l[sel], b[sel], d_kpc[sel])
        raw["bayestar"][sel], sigma_map[sel], ok["bayestar"][sel] = m, s, o
        log.info("bayestar19: %d of %d stars with a usable value", o.sum(), sel.sum())
        # DECaPS only where Bayestar19 does not already answer.
        need = sel & ~ok["bayestar"]
        if need.any():
            m, o = query_decaps(l[need], b[need], d_kpc[need])
            raw["decaps"][need], ok["decaps"][need] = m, o
            log.info("decaps: %d of %d remaining stars", o.sum(), need.sum())
    sel = finite & high
    if sel.any():
        m, o = query_csfd(l[sel], b[sel])
        raw["csfd"][sel], ok["csfd"][sel] = m, o
        log.info("csfd: %d of %d stars above the dust", o.sum(), sel.sum())

    tier = assign_tiers(
        ok_bayestar=ok["bayestar"],
        ok_decaps=ok["decaps"],
        ok_csfd=ok["csfd"],
        good=good,
        high=high,
        finite_position=finite,
    )
    value = np.zeros(n)
    for index, key in ((TIER_BAYESTAR, "bayestar"), (TIER_DECAPS, "decaps"), (TIER_CSFD, "csfd")):
        value[tier == index] = raw[key][tier == index]
    sigma = native_sigma(value, np.where(tier == TIER_BAYESTAR, sigma_map, 0.0), tier, frac, floor)

    for index, name in enumerate(TIER_NAMES):
        log.info("tier %d %-10s %d stars", index, name, int((tier == index).sum()))
    return {
        "E_hat": value.astype(np.float32),
        "E_sigma": sigma.astype(np.float32),
        "E_tier": tier,
        "l": l.astype(np.float32),
        "b": b.astype(np.float32),
        "raw_bayestar": raw["bayestar"].astype(np.float32),
        "raw_decaps": raw["decaps"].astype(np.float32),
        "raw_csfd": raw["csfd"].astype(np.float32),
        "sigma_bayestar": sigma_map.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# The observation file
# ---------------------------------------------------------------------------
#: What the training loop reads; the raw per-map values stay in the file for
#: diagnostics and for :func:`measure_ratios`.
STORED_KEYS = (
    "E_hat",
    "E_sigma",
    "E_tier",
    "l",
    "b",
    "raw_bayestar",
    "raw_decaps",
    "raw_csfd",
    "sigma_bayestar",
)


def write_dust_group(observations_path, priors: Dict[str, np.ndarray], **attrs) -> None:
    """Replace the ``dust/`` group of an observation file (table order)."""
    import h5py

    with h5py.File(observations_path, "a") as handle:
        n_star = len(handle["star"]["source_id"])
        if len(priors["E_tier"]) != n_star:
            raise ValueError("dust priors and the observation table differ in length")
        if "dust" in handle:
            del handle["dust"]
        group = handle.create_group("dust")
        for key in STORED_KEYS:
            group.create_dataset(key, data=priors[key], compression="gzip")
        group.attrs["tier_names"] = np.array(TIER_NAMES, dtype="S")
        for key, value in attrs.items():
            group.attrs[key] = value


def load_dust(observations_path) -> Dict[str, np.ndarray]:
    """The training-time arrays (``E_hat``, ``E_sigma``, ``E_tier``), or ``{}``."""
    import h5py

    with h5py.File(observations_path, "r") as handle:
        if "dust" not in handle:
            return {}
        group = handle["dust"]
        out = {key: np.asarray(group[key][:]) for key in ("E_hat", "E_sigma", "E_tier")}
        if "s_init" in group.attrs:
            out["dust_s_init"] = tuple(float(v) for v in group.attrs["s_init"])
        return out


# ---------------------------------------------------------------------------
# Putting the maps on one scale
# ---------------------------------------------------------------------------
def _robust_ratio(num, den, floor):
    """Median ``num/den`` and the MAD-based fractional scatter around it."""
    keep = np.isfinite(num) & np.isfinite(den) & (den > floor)
    if keep.sum() < 20:
        return {"n": int(keep.sum()), "ratio": np.nan, "scatter": np.nan}
    r = num[keep] / den[keep]
    med = float(np.median(r))
    mad = float(1.4826 * np.median(np.abs(r - med)))
    return {"n": int(keep.sum()), "ratio": med, "scatter": mad / abs(med)}


def measure_ratios(
    ra, dec, parallax, parallax_error, use_parallax, *, max_stars: int = 60000, seed: int = 0
) -> Dict[str, dict]:
    """How the three maps compare where they overlap, on the same stars.

    * ``csfd_over_bayestar``: stars that are above the dust (the total column is
      then the column to the star) and inside Bayestar19's footprint;
    * ``decaps_over_bayestar``: the same stars where DECaPS also answers, which
      is the region where the two 3-D maps meet.

    ``ratio`` is the native-unit ratio (map / Bayestar19), ``scatter`` the robust
    fractional width around it.  Only stars with ``E > 0.05`` enter, so the ratio
    is not dominated by the noise of the near-zero columns.
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    parallax = np.asarray(parallax, dtype=float)
    parallax_error = np.asarray(parallax_error, dtype=float)
    finite = np.isfinite(ra) & np.isfinite(dec)
    l = np.zeros(len(ra))
    b = np.zeros(len(ra))
    l[finite], b[finite] = galactic(ra[finite], dec[finite])
    good = finite & good_parallax(parallax, parallax_error, use_parallax)
    high = good & above_the_dust(parallax, parallax_error, b)

    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(good)
    if len(pool) > max_stars:
        pool = np.sort(rng.choice(pool, max_stars, replace=False))
    d_kpc = 1.0 / parallax[pool]

    b19, b19_sigma, b19_ok = query_bayestar(l[pool], b[pool], d_kpc)
    dec_val, dec_ok = query_decaps(l[pool], b[pool], d_kpc)
    csfd_val, csfd_ok = query_csfd(l[pool], b[pool])
    b19 = np.where(b19_ok, b19, np.nan)
    out = {
        "csfd_over_bayestar": _robust_ratio(
            np.where(csfd_ok & high[pool], csfd_val, np.nan), b19, 0.05
        ),
        "decaps_over_bayestar": _robust_ratio(np.where(dec_ok, dec_val, np.nan), b19, 0.05),
    }
    # The same comparison restricted to the clean case: stars past the dust.
    out["decaps_over_bayestar_above_dust"] = _robust_ratio(
        np.where(dec_ok & high[pool], dec_val, np.nan), b19, 0.05
    )
    out["n_pool"] = int(len(pool))
    return out


def initial_scales(ratios: Dict[str, dict]) -> tuple:
    """``(1, s_B19, s_DECaPS, s_CSFD)`` in nepers per native unit.

    ``map = rho * Bayestar19`` for the same column, so ``s_map = s_B19 / rho``.
    A map whose ratio could not be measured falls back to ``rho = 1``.
    """
    def rho(key):
        value = ratios.get(key, {}).get("ratio", np.nan)
        return value if np.isfinite(value) and value > 0 else 1.0

    s0 = NEPER_PER_BAYESTAR_UNIT
    return (
        1.0,
        s0,
        s0 / rho("decaps_over_bayestar_above_dust"),
        s0 / rho("csfd_over_bayestar"),
    )
