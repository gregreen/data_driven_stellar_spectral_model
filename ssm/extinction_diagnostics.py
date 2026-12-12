"""What constrains the learned extinction curve, and which stars support its sharp features.

Two questions about ``R(lambda | xi) = exp(ln R0 + xi dln R)``:

1. **How well do the data constrain it?**  :func:`information_map` accumulates the
   Gauss-Newton information of every observable on the curve's parameters
   ``(ln R0, dln R)`` -- ``J^T W J`` with the same residuals and Student-t weights
   the per-star solve uses -- and :func:`posterior_sigma` turns it, together with the
   penalties on the curve, into a conditional 1-sigma uncertainty per wavelength.
   Everything else (network, latents, calibration) is held fixed, so this is a lower
   bound: wiggles in the spectrum can trade against wiggles in the curve.
2. **Which stars and bands want a feature?**  :func:`feature_test` replaces the
   curve by a smoothed one and records, star by star, what happens to the deviance
   of each observable, with the stars' latents held fixed and again after a refit.

Both only look at a trained run; nothing here changes the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .calibration import effective_sigma, student_t_deviance
from .config import EXTINCTION_REF_WAVELENGTH
from .extinction import extinction_ratio
from .latent import prior_block, solve_batch
from .model import latent_ln_f
from .observables import gaia_xp, photometry
from .observables.base import Spectrum

BLOCKS = ("xp_bp", "xp_rp", "photometry")


def _batch(obs: dict, idx) -> dict:
    from .train import DUST_KEYS, OBS_KEYS, XP_KEYS

    idx = np.asarray(idx)
    return {
        key: jnp.asarray(np.asarray(obs[key])[idx])
        for key in (*OBS_KEYS, *XP_KEYS, *DUST_KEYS)
        if key in obs
    }


def _blocks(spectrum: Spectrum, obs: dict, cfg, bandset) -> dict:
    """The blocks that read the spectrum, by name (parallax and priors do not)."""
    out = {}
    if "c_bp" in obs:
        for kind in ("bp", "rp"):
            projection = gaia_xp.load_projection(kind, config=cfg)
            out[f"xp_{kind}"] = gaia_xp.block(spectrum, obs, projection)
    out["photometry"] = photometry.block(spectrum, obs, bandset)
    return out


def _normalisation_matrix(lam) -> np.ndarray:
    """``M = d ln R / d ln R0`` at fixed shape: ``R`` is pinned to 1 at 5500 A."""
    lam = np.asarray(lam, dtype=float)
    n = len(lam)
    j = int(np.clip(np.searchsorted(lam, EXTINCTION_REF_WAVELENGTH) - 1, 0, n - 2))
    t = (EXTINCTION_REF_WAVELENGTH - lam[j]) / (lam[j + 1] - lam[j])
    w = np.zeros(n)
    w[j], w[j + 1] = 1.0 - t, t
    return np.eye(n) - np.ones((n, 1)) @ w[None, :]


# ---------------------------------------------------------------------------
# Part 1: information
# ---------------------------------------------------------------------------
@dataclass
class Information:
    """Per-block mean over the full star table of ``J^T W J`` on ``(ln R0, dln R)``, from ``n_used`` sampled stars."""

    lam: np.ndarray            # (n_wave,)
    info: dict                 # block -> (2 n_wave, 2 n_wave)
    band_diag: np.ndarray      # (n_band, n_wave): photometry information on ln R0, by band
    n_used: int
    n_total: int


def information_map(gp, cfg, bandset, obs, latent, indices, weights=None, *, batch_size: int = 32) -> Information:
    """Mean over *all* stars of ``J^T W J`` on ``(ln R0, dln R)``, split by observable.

    ``indices`` is a sample; ``weights`` (default: equal) is how many stars of the full
    table each sampled star stands for, so a stratified sample can over-represent
    the rare, heavily reddened stars that carry most of the information.

    Chain rule: the curve enters only through ``ln f = ln f_0 - E R(lambda | xi)``, so
    ``d ln f / d ln R0_k = -E R_k`` (and ``xi`` times that for ``dln R``); the
    Jacobian of the residuals with respect to ``ln f`` is taken once per star.
    """
    lam = jnp.asarray(bandset.lam)
    n_wave = len(bandset.lam)
    m_norm = jnp.asarray(_normalisation_matrix(bandset.lam))

    def star(u, ob):
        ln_f = latent_ln_f(gp, u, cfg, lam)
        spectrum = Spectrum(ln_f=ln_f, lam=lam, latent=u, gp=gp)

        def residual(delta):
            blocks = _blocks(Spectrum(ln_f + delta, lam, u, gp), ob, cfg, bandset)
            return {k: b.r for k, b in blocks.items()}

        jac = jax.jacrev(residual)(jnp.zeros(n_wave))
        wts = {k: b.w for k, b in _blocks(spectrum, ob, cfg, bandset).items()}
        # ``E R(lambda | xi)``: the sensitivity of ln f to ln R, per wavelength
        s = jnp.exp(u[5]) * extinction_ratio(gp.ln_r0, gp.dln_r, u[6][None], lam)[0]
        g = jnp.stack([s, u[6] * s])                                  # (2, n_wave)
        out = {}
        for name, j in jac.items():
            a = (j * wts[name][:, None]).T @ j                    # (n_wave, n_wave)
            out[name] = jnp.einsum("ai,bj,ij->aibj", g, g, a).reshape(2 * n_wave, 2 * n_wave)
        # per-band diagonal on ln R0 (photometry only)
        jb = jac["photometry"] * s[None, :]
        band = wts["photometry"][:, None] * jb**2
        return out, band

    @jax.jit
    def run(u, ob, wt):
        out, band = jax.vmap(star)(u, ob)
        return (
            {k: jnp.tensordot(wt, v, axes=1) for k, v in out.items()},
            jnp.tensordot(wt, band, axes=1),
        )

    indices = np.asarray(indices)
    n_total = len(obs["source_id"])
    weights = np.full(len(indices), n_total / len(indices)) if weights is None else np.asarray(weights, dtype=float)
    keep = len(indices) // batch_size * batch_size                   # whole batches: fixed jitted shapes
    indices, weights = indices[:keep], weights[:keep]
    total, band_total = None, None
    for lo in range(0, len(indices), batch_size):
        idx = indices[lo : lo + batch_size]
        out, band = run(jnp.asarray(latent[idx]), _batch(obs, idx), jnp.asarray(weights[lo : lo + batch_size], dtype=jnp.float32))
        out = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
        band = np.asarray(band, dtype=np.float64)
        total = out if total is None else {k: total[k] + out[k] for k in out}
        band_total = band if band_total is None else band_total + band

    # to the parameters (ln R0, dln R): both blocks go through the normalisation M
    mm = np.kron(np.eye(2), np.asarray(m_norm, dtype=np.float64))
    info = {k: mm.T @ v @ mm / n_total for k, v in total.items()}
    return Information(
        lam=np.asarray(bandset.lam), info=info,
        band_diag=band_total / n_total, n_used=len(indices), n_total=n_total,
    )


def penalty_hessian(cfg, n_wave: int) -> np.ndarray:
    """Hessian of the curve's penalties (as they appear in the training loss)."""
    d2 = np.diff(np.eye(n_wave), 2, axis=0)
    h = np.zeros((2 * n_wave, 2 * n_wave))
    h[:n_wave, :n_wave] = 2.0 * cfg.smooth_ln_r0 / (n_wave - 2) * d2.T @ d2
    h[n_wave:, n_wave:] = 2.0 * cfg.l2_dln_r / n_wave * np.eye(n_wave)
    return h


def posterior_sigma(information: Information, cfg, prior_sigma: float = 2.0) -> dict:
    """Conditional 1-sigma on ``ln R0`` and on ``dln R`` (all else fixed).

    The training loss is a *mean* over stars, so the Hessian is ``mean(J^T W J) +
    penalty`` and the covariance of the minimum is its inverse over ``n_total``.
    Directions that neither the data nor the (second-difference) penalty see -- the
    gaps between bands, and any straight line -- would have infinite variance, so a
    weak ridge, equivalent to a Gaussian prior of width ``prior_sigma`` on each
    parameter, caps them: a reported sigma near ``prior_sigma`` means "unconstrained".
    The result is for ``ln R`` itself (``R(5500 A) = 1`` removes the overall level).
    """
    n_wave = len(information.lam)
    total = sum(information.info.values())
    hess = total + penalty_hessian(cfg, n_wave)
    hess = 0.5 * (hess + hess.T) + np.eye(2 * n_wave) / (prior_sigma**2 * information.n_total)
    cov = np.linalg.inv(hess) / information.n_total
    mm = np.kron(np.eye(2), _normalisation_matrix(information.lam))
    cov_r = mm @ cov @ mm.T
    var = np.clip(np.diag(cov_r), 0.0, None)
    return {
        "sigma_ln_r0": np.sqrt(var[:n_wave]),
        "sigma_dln_r": np.sqrt(var[n_wave:]),
        "cov": cov,
        "hessian": hess,
    }


def feature_vector(curve, lam, window_um=(2.5, 5.4), median_dex: float = 0.12, gauss_pix: float = 6.0):
    """The sharp structure of ``curve``: it minus a median-filtered, lightly smoothed copy.

    ``median_dex`` is the median window in ``ln lambda``; the feature is kept only
    inside ``window_um``.  Returns ``(feature, smooth)`` with ``smooth = curve - feature``.
    """
    from scipy.ndimage import gaussian_filter1d, median_filter

    lam = np.asarray(lam, dtype=float)
    dln = np.median(np.diff(np.log(lam)))
    size = int(2 * round(median_dex / dln / 2) + 1)
    base = gaussian_filter1d(median_filter(np.asarray(curve, dtype=float), size=size, mode="nearest"),
                             gauss_pix, mode="nearest")
    inside = (lam >= window_um[0] * 1e4) & (lam <= window_um[1] * 1e4)
    feature = np.where(inside, curve - base, 0.0)
    return feature, np.asarray(curve) - feature


def amplitude_uncertainty(information: Information, cfg, vector, *, which: str = "ln_r0") -> dict:
    """1-sigma on the amplitude ``a`` of ``vector`` added to the curve, two ways.

    ``conditional``: every other curve parameter fixed, ``1 / sqrt(N v^T H v)``;
    ``marginal``: the others free, ``sqrt(v^T C v) / v^T v`` with the covariance of
    :func:`posterior_sigma`.  Both are in units of the amplitude (1 = the feature as is).
    """
    n_wave = len(information.lam)
    post = posterior_sigma(information, cfg)
    v = np.zeros(2 * n_wave)
    v[(0 if which == "ln_r0" else n_wave) :][:n_wave] = vector
    return {
        "conditional": 1.0 / np.sqrt(max(information.n_total * float(v @ post["hessian"] @ v), 1e-300)),
        "marginal": np.sqrt(max(float(v @ post["cov"] @ v), 0.0)) / float(v @ v),
    }


# ---------------------------------------------------------------------------
# Part 2: who wants the feature?
# ---------------------------------------------------------------------------
def _parts(gp, u, obs, cfg, bandset):
    """Per-observable deviance and per-band photometry deviance for one star."""
    lam = jnp.asarray(bandset.lam)
    spectrum = Spectrum(ln_f=latent_ln_f(gp, u, cfg, lam), lam=lam, latent=u, gp=gp)
    blocks = _blocks(spectrum, obs, cfg, bandset)
    pred = photometry.predicted_values(spectrum, bandset)
    sigma = effective_sigma(obs["error"], gp.calib)
    r = (obs["value"] - pred) / sigma
    per_band = jnp.where(obs["mask"], student_t_deviance(r**2, 1.0, gp.calib.nu), 0.0)
    prior = prior_block(gp, obs, u, cfg).deviance
    return {k: b.deviance for k, b in blocks.items()}, per_band, prior


def feature_test(gp, gp_smooth, cfg, bandset, obs, latent, indices, *, refit_steps: int = 4,
                 batch_size: int = 512) -> dict:
    """Per-star change in deviance when ``gp`` is replaced by ``gp_smooth``.

    Returns arrays over ``indices``: ``fixed[block]`` (latents held), ``refit[block]``
    (``refit_steps`` Gauss-Newton sweeps under each curve, the difference of the two),
    ``band_fixed`` and ``band_refit`` (photometry, per band), ``prior_refit`` (the
    prior's deviance, which moves when ``E`` and ``xi`` do).  Positive means that the
    *smoothed* curve fits worse, i.e. the star supports the feature.
    """
    parts = jax.vmap(_parts, in_axes=(None, 0, 0, None, None))

    @jax.jit
    def fixed(u, ob):
        a, ba, pa = parts(gp, u, ob, cfg, bandset)
        b, bb, pb = parts(gp_smooth, u, ob, cfg, bandset)
        return {k: b[k] - a[k] for k in a}, bb - ba, pb - pa

    @jax.jit
    def refit(u, ob):
        ua, ub = u, u
        for _ in range(refit_steps):
            ua = solve_batch(gp, ua, ob, cfg, bandset)
            ub = solve_batch(gp_smooth, ub, ob, cfg, bandset)
        a, ba, pa = parts(gp, ua, ob, cfg, bandset)
        b, bb, pb = parts(gp_smooth, ub, ob, cfg, bandset)
        return {k: b[k] - a[k] for k in a}, bb - ba, pb - pa, ua, ub

    indices = np.asarray(indices)
    out = {"fixed": {}, "refit": {}, "band_fixed": [], "band_refit": [], "prior_fixed": [],
           "prior_refit": [], "u_learned": [], "u_smooth": []}
    for lo in range(0, len(indices), batch_size):
        idx = indices[lo : lo + batch_size]
        ob, u = _batch(obs, idx), jnp.asarray(latent[idx])
        d, band, pr = fixed(u, ob)
        for k, v in d.items():
            out["fixed"].setdefault(k, []).append(np.asarray(v))
        out["band_fixed"].append(np.asarray(band))
        out["prior_fixed"].append(np.asarray(pr))
        d, band, pr, ua, ub = refit(u, ob)
        for k, v in d.items():
            out["refit"].setdefault(k, []).append(np.asarray(v))
        out["band_refit"].append(np.asarray(band))
        out["prior_refit"].append(np.asarray(pr))
        out["u_learned"].append(np.asarray(ua))
        out["u_smooth"].append(np.asarray(ub))
    return {
        k: ({kk: np.concatenate(vv) for kk, vv in v.items()} if isinstance(v, dict) else np.concatenate(v))
        for k, v in out.items()
    }
