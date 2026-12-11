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
