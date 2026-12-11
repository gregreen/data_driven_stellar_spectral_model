"""A star is scored on the observables it has, and on nothing else.

The failure these tests pin down: a star without a BP (or RP) spectrum stores an
all-zero Cholesky factor.  Masking the *output* of the XP block left the
``log(0)`` and the singular triangular solve in the backward pass, where
``where`` multiplies their infinite derivatives by zero -- NaN, in every
parameter the XP wavelength range touches, on every step of the run.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import latent, model, train  # noqa: E402
from ssm.config import TINY_CONFIG, ModelConfig  # noqa: E402
from ssm.filters import BandSet  # noqa: E402
from ssm.observables import gaia_xp  # noqa: E402

N_COEFF = {"bp": 4, "rp": 5}


def _bandset(grid):
    transmission = np.zeros((2, len(grid)))
    transmission[0] = ((grid.lam > 4000) & (grid.lam < 6000)).astype(float)
    transmission[1] = ((grid.lam > 6000) & (grid.lam < 9000)).astype(float)
    return BandSet(
        lam=grid.lam,
        dlam=grid.dlam,
        transmission=transmission,
        pivot=np.array([5000.0, 7500.0]),
        width=np.array([1000.0, 1500.0]),
        space=np.ones(2, dtype=np.int32),
        ab_offset=np.zeros(2),
        names=("a", "b"),
        surveys=("x", "x"),
    )


def _projection(kind, grid, seed):
    rng = np.random.default_rng(seed)
    start, stop = 10, 60
    return gaia_xp.Projection(
        kind=kind,
        matrix=rng.normal(size=(N_COEFF[kind], stop - start)) * 1e-3,
        start=start,
        stop=stop,
        offset=np.zeros(N_COEFF[kind]),
    )


def _factor(kind, rng):
    n = N_COEFF[kind]
    lower = np.tril(rng.normal(size=(n, n)) * 0.1, -1) + np.diag(rng.uniform(0.5, 1.5, n))
    return lower[np.tril_indices(n)].astype(np.float32)


def _star(rng, *, bp=True, rp=True, band_b=True):
    """One star's observation dict; absent instruments carry zeros, as on disk."""
    obs = {
        "value": jnp.asarray([20.0, 21.0]),
        "error": jnp.asarray([0.1, 0.1]),
        "mask": jnp.asarray([True, band_b]),
        "parallax": jnp.asarray(1.0),
        "parallax_error": jnp.asarray(0.05),
        "use_parallax": jnp.asarray(True),
        "prior_mean": jnp.asarray([0.0, 0.0, 4.0, 0.0]),
        "prior_chol": jnp.asarray(np.eye(4), dtype=jnp.float32),
    }
    for kind, present in (("bp", bp), ("rp", rp)):
        n = N_COEFF[kind]
        obs[f"c_{kind}"] = jnp.asarray(
            rng.normal(size=n) if present else np.zeros(n), dtype=jnp.float32
        )
        obs[f"chol_{kind}"] = jnp.asarray(
            _factor(kind, rng)
            if present
            else np.zeros(n * (n + 1) // 2, dtype=np.float32)
        )
        obs[f"has_xp_{kind}"] = jnp.asarray(present)
    return obs


@pytest.fixture
def setup(monkeypatch):
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    projections = {k: _projection(k, grid, i) for i, k in enumerate(("bp", "rp"))}
    monkeypatch.setattr(
        gaia_xp, "load_projection", lambda kind, path=None, config=None: projections[kind]
    )
    u = jnp.asarray([0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.2), 0.1])
    return cfg, bandset, gp, u


def _batch(stars):
    return {k: jnp.stack([s[k] for s in stars]) for k in stars[0]}


def _without_xp(obs):
    return {k: v for k, v in obs.items() if "xp" not in k and not k.startswith(("c_", "chol_"))}


@pytest.mark.parametrize(
    "bp,rp", [(True, True), (False, True), (True, False), (False, False)]
)
def test_gradient_is_finite_whatever_instruments_are_missing(setup, bp, rp):
    cfg, bandset, gp, u = setup
    obs = _star(np.random.default_rng(1), bp=bp, rp=rp)

    grad_gp = jax.grad(latent.star_deviance, argnums=0)(gp, u, obs, cfg, bandset)
    grad_u = jax.grad(latent.star_deviance, argnums=1)(gp, u, obs, cfg, bandset)
    leaves = jax.tree_util.tree_leaves(grad_gp) + [grad_u]
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)

    r, w, dev = latent.star_blocks(gp, u, obs, cfg, bandset)
    assert np.isfinite(float(dev)) and bool(jnp.all(jnp.isfinite(r)))


def test_a_missing_instrument_contributes_exactly_nothing(setup):
    """A star without XP scores like a star from a table that has no XP at all."""
    cfg, bandset, gp, u = setup
    obs = _star(np.random.default_rng(2), bp=False, rp=False)

    with_keys = float(latent.star_deviance(gp, u, obs, cfg, bandset))
    without = float(latent.star_deviance(gp, u, _without_xp(obs), cfg, bandset))
    assert with_keys == pytest.approx(without, rel=1e-6)

    parts = latent.star_deviance_parts(gp, u, obs, cfg, bandset)
    assert float(parts["xp_bp"]) == 0.0 and float(parts["xp_rp"]) == 0.0


def test_a_missing_instrument_leaves_the_others_alone(setup):
    """Dropping BP changes nothing in RP, photometry, parallax or the priors."""
    cfg, bandset, gp, u = setup
    full = _star(np.random.default_rng(3))
    no_bp = {**full, "has_xp_bp": jnp.asarray(False),
             "c_bp": jnp.zeros_like(full["c_bp"]), "chol_bp": jnp.zeros_like(full["chol_bp"])}

    a = latent.star_deviance_parts(gp, u, full, cfg, bandset)
    b = latent.star_deviance_parts(gp, u, no_bp, cfg, bandset)
    for name in ("xp_rp", "photometry", "parallax", "prior"):
        assert float(a[name]) == pytest.approx(float(b[name]), rel=1e-6)
    assert float(b["xp_bp"]) == 0.0 and float(a["xp_bp"]) > 0.0


def test_a_missing_photometric_band_is_ignored(setup):
    cfg, bandset, gp, u = setup
    rng = np.random.default_rng(4)
    obs = _star(rng, band_b=False)
    obs_changed = {**obs, "value": jnp.asarray([20.0, 1.0e6])}  # junk in the masked band
    a = float(latent.star_deviance(gp, u, obs, cfg, bandset))
    b = float(latent.star_deviance(gp, u, obs_changed, cfg, bandset))
    assert a == pytest.approx(b, rel=1e-6)


def test_a_mixed_batch_gives_a_finite_global_gradient(setup):
    """The case that killed ``xp318k_v8``: a batch with a few XP-less stars."""
    cfg, bandset, gp, u = setup
    rng = np.random.default_rng(5)
    stars = [
        _star(rng),
        _star(rng, bp=False),
        _star(rng, rp=False),
        _star(rng, bp=False, rp=False),
        _star(rng, band_b=False),
    ]
    obs = _batch(stars)
    u_batch = jnp.tile(u, (len(stars), 1))

    def loss(gp):
        parts = jax.vmap(latent.star_deviance_parts, in_axes=(None, 0, 0, None, None))(
            gp, u_batch, obs, cfg, bandset
        )
        return 0.5 * jnp.mean(sum(parts.values()))

    grad = jax.grad(loss)(gp)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(grad))


def test_the_per_observable_means_use_the_stars_that_have_the_observable(setup):
    cfg, bandset, gp, u = setup
    rng = np.random.default_rng(6)
    stars = [_star(rng), _star(rng, bp=False)]
    obs = _batch(stars)
    parts = jax.vmap(latent.star_deviance_parts, in_axes=(None, 0, 0, None, None))(
        gp, jnp.tile(u, (2, 1)), obs, cfg, bandset
    )
    mean = train.observable_deviances(parts, obs)["dev_xp_bp"]
    only = float(parts["xp_bp"][0])  # the single star that has a BP spectrum
    assert float(mean) == pytest.approx(only, rel=1e-6)


# ---------------------------------------------------------------------------
# The XP Student-t: separate BP and RP calibration
# ---------------------------------------------------------------------------
def _with_xp_calib(gp, kind, **changes):
    """``gp`` with one instrument's calibration entry replaced."""
    import dataclasses

    from ssm import calibration as cal

    i = {"bp": 0, "rp": 1}[kind]
    c = gp.xp_calib
    fields = {
        "ln_scale": c.ln_scale,
        "ln_add": c.ln_add,
        "raw_nu": c.raw_nu,
    }
    for name, value in changes.items():
        fields[name] = fields[name].at[i].set(value)
    return dataclasses.replace(gp, xp_calib=cal.Calibration(**fields))


def test_bp_and_rp_have_separate_calibration(setup):
    cfg, bandset, gp, u = setup
    obs = _star(np.random.default_rng(7))
    base = latent.star_deviance_parts(gp, u, obs, cfg, bandset)
    moved = latent.star_deviance_parts(
        _with_xp_calib(gp, "bp", ln_add=jnp.log(0.1**2)), u, obs, cfg, bandset
    )
    assert float(moved["xp_bp"]) != pytest.approx(float(base["xp_bp"]), rel=1e-3)
    assert float(moved["xp_rp"]) == pytest.approx(float(base["xp_rp"]), rel=1e-6)


def test_each_instrument_has_its_own_nu(setup):
    cfg, bandset, gp, u = setup
    obs = _star(np.random.default_rng(8))
    obs["c_rp"] = obs["c_rp"] * 1.0e3  # a wild outlier in RP only
    base = latent.star_deviance_parts(gp, u, obs, cfg, bandset)
    heavy = latent.star_deviance_parts(
        _with_xp_calib(gp, "rp", raw_nu=-3.0), u, obs, cfg, bandset
    )  # nu ~ 2.05: very heavy tails
    assert float(heavy["xp_rp"]) < float(base["xp_rp"])
    assert float(heavy["xp_bp"]) == pytest.approx(float(base["xp_bp"]), rel=1e-6)


def test_the_xp_block_is_a_student_t_over_the_whole_vector(setup):
    """Weight is (nu + d)/(nu + chi^2), one number for all d coefficients."""
    cfg, bandset, gp, u = setup
    obs = _star(np.random.default_rng(9))
    spectrum = latent.evaluate_spectrum(gp, u, cfg, bandset.lam)
    blk = gaia_xp.block(spectrum, obs, gaia_xp.load_projection("bp", config=cfg))
    d = N_COEFF["bp"]
    nu = float(gp.xp_calib.nu[0])
    chi2 = float(jnp.sum(blk.r**2))
    assert np.allclose(np.asarray(blk.w), (nu + d) / (nu + chi2), rtol=1e-5)


def test_the_gaussian_limit_is_recovered(setup):
    """nu -> infinity and no floor: whitened chi^2 + ln det C + d ln 2 pi."""
    import dataclasses

    from ssm import calibration as cal

    cfg, bandset, gp, u = setup
    obs = _star(np.random.default_rng(10), rp=False)
    gp = dataclasses.replace(
        gp,
        xp_calib=cal.Calibration(
            ln_scale=jnp.zeros(2),
            ln_add=jnp.full(2, -60.0),  # the floor vanishes, XP_FLOOR_MIN aside
            raw_nu=jnp.full(2, 1.0e4),  # nu ~ 1e4
        ),
    )
    spectrum = latent.evaluate_spectrum(gp, u, cfg, bandset.lam)
    projection = gaia_xp.load_projection("bp", config=cfg)
    blk = gaia_xp.block(spectrum, obs, projection)

    factor = np.zeros((4, 4))
    factor[np.tril_indices(4)] = np.asarray(obs["chol_bp"])
    flux = np.exp(np.asarray(spectrum.ln_f)) * 1e-18
    pred = projection.matrix @ flux[projection.start : projection.stop]
    diff = np.asarray(obs["c_bp"]) - pred
    cov = factor @ factor.T + np.diag(gaia_xp.XP_FLOOR_MIN * np.asarray(obs["c_bp"]) ** 2)
    # The t's normalisation tends to d ln(2 pi) as nu -> infinity.
    expected = (
        diff @ np.linalg.solve(cov, diff)
        + np.linalg.slogdet(cov)[1]
        + 4 * np.log(2 * np.pi)
    )
    assert float(blk.deviance) == pytest.approx(expected, rel=2e-3)
