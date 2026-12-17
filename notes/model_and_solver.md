# Model and solver notes

## Sign convention (easy to get wrong)

The per-star residual is

```
r(u) = data - prediction(u)
```

so

```
J = dr/du = -d(prediction)/du .
```

The objective is `f(u) = 0.5 |r|^2 (+ priors)`, whose gradient is

```
grad f = J^T r .
```

A Gauss-Newton step on `0.5 |r|^2` therefore solves

```
(J^T J) delta = -J^T r ,     u <- u + delta .
```

The right-hand side is **minus** `J^T r`.  Writing `+J^T r` (the form that is
correct when the residual is defined as `prediction - data`, or when `J` is the
Jacobian of the *prediction*) makes every step run uphill.  The symptom is
subtle: the objective increases, and shrinking the trust region does not help,
because the *direction* is wrong, not the step length.

The prior on `theta` is part of the same stack:

```
r_theta = L^T (theta - m),      P = L L^T = C_prior^{-1}
J_theta = [L^T, 0]
```

so `J_theta^T J_theta = P` and `-J_theta^T r_theta = -P (theta - m)`, which is
the correct restoring step.

## No prior on E

The model maximizes the joint **likelihood**, so `E` enters the residual stack
with no prior term: it is fixed by each star's own data.  Maximizing over
`E = exp(e)` is the same as maximizing over `e`, so no Jacobian term is added
either.  If a star's data leave `E` undetermined (one band, no parallax), that
direction of the normal matrix is flat and the ridge drives the Gauss-Newton
step to zero there rather than sending it anywhere.

A future version may add a prior from a 3-D dust map (e.g. Bayestar19) and
CSFD.  That would be one more residual row for `ln E`, with the map's value and
uncertainty at the star's distance, and it is the right way to constrain stars
whose photometry alone cannot separate `E` from distance.

Diagnostic: on an under-trained model `E` absorbs spectral-shape error (a
blackbody is bluer than a real star, so the fit reddens it).  A large median
`E` therefore usually means the intrinsic spectrum has not converged yet.

## Extinction-curve regularization and `xi_raw`

On the model grid, define the log-wavelength integrals normalized by the grid
extent $L = \int d\ln\lambda$:

$$
P_0[f] = \frac{1}{L}\int f^2\,d\ln\lambda,
\qquad
P_1[f] = \frac{1}{L}\int\left(\frac{df}{d\ln\lambda}\right)^2 d\ln\lambda,
\qquad
P_2[f] = \frac{1}{L}\int\left(\frac{d^2f}{d\ln\lambda^2}\right)^2 d\ln\lambda .
$$

`ln_r0` and `dln_r` both receive the slope and curvature penalties
$smooth_r_lambda_1 P_1 + smooth_r_lambda_2 P_2$.  Only `dln_r` receives the
L2 penalty `smooth_r_lambda_0` $P_0[\Delta\ln R]$, with `smooth_r_lambda_0 = 200` in the config.
The initial `dln_r` tilt has $P_0 = 0.00604$, so its initial penalty is about
1.21; this corresponds to a Gaussian width of roughly 0.05 in $\Delta\ln R$.
There is no $P_0$ penalty on `ln_r0`.  `smooth_ln_r0` remains the legacy
pixel-space second-difference penalty; it is not grid-spacing independent.

Physical $\xi$ is derived from the unconstrained latent coordinate `xi_raw`
by

$$
\xi = \xi_{\max}\tanh\left(\frac{\xi_{\mathrm{raw}}}{\xi_{\max}}\right),
\qquad
\xi_{\mathrm{raw}} \sim \mathcal{N}(0, \xi_{\mathrm{scale}}^2),
$$

with $\xi_{\max} = 3$ and $\xi_{\mathrm{scale}} = 1$.  The Gaussian prior on
`xi_raw` prevents the dimensionless coordinate from diverging where the
likelihood becomes flat near saturation.  `xi_raw` is not hard-clipped by
`clip_latent`; the other six latent coordinates retain their bounds.  The
degeneracy $\ln R_0 \to \ln R_0 + c\,\Delta\ln R$, $\xi \to \xi - c$
is broken jointly by the Gaussian prior on `xi_raw` (which centers it) and the
L2 penalty on `dln_r` (which fixes the amplitude of the shape response).

## Units

* Photometric likelihoods stay in the catalog's native space: flux
  (nanomaggies), AB magnitude, or Vega magnitude (`BandSet.space`).  A single
  band is never converted just to fit a different convention.
* `ln f_lambda` is the natural log of `f_lambda` in `1e-18 W m^-2 nm^-1`
  (`1e-16 erg s^-1 cm^-2 A^-1`).
* `A = E R` is a log-flux attenuation in nepers.  `E` is not `E(B-V)`; at
  5500 A `A_V ~ 0.92 E` if `R ~ 1`, but no conversion is applied anywhere.
* `r` is in kpc, so `varpi [mas] = 1/r[kpc]` and `ln r = 0` at 1 kpc.
* AB magnitudes: `m = -2.5 log10( f_lambda lambda_p^2 / (c * 3631 Jy) )` with
  `lambda_p` the pivot wavelength of the perturbed response.

## Filter-shape calibration

```
T'(lambda) = T(lambda) exp(a x + c x^2),   x = (lambda - lambda_p)/width
```

There is no constant term: it would be exactly degenerate with the band zero
point `z_b`.  `a` and `c` have 0.05 priors in `ln T`; `z_b` has 0.02 mag.

The pivot wavelength is recomputed from `T'`, because the AB conversion uses it.

## Training schedule

Per batch: `n_gn_steps` Gauss-Newton iterations for every star, then one Adam
step on the global parameters with the latents held fixed.

Latents are stored in a single `(n_star, 7)` array; a batch update is
`u_all.at[idx].set(u_batch)`, which copies the whole array.  That is fine for
10^5 stars and is the first thing to change for a 10^6-star run.

## The likelihood

Every photometric band is a **Student-t**, with its own degrees of freedom
`nu_b`, and a calibrated uncertainty.  For `d` measured axes with whitened
residual `r` and `chi^2 = |r|^2`,

```
-2 ln L = (nu+d) ln(1 + chi^2/nu) + ln det Sigma + norm(nu, d)
norm(nu, d) = -2 [ ln Gamma((nu+d)/2) - ln Gamma(nu/2) - (d/2) ln(nu pi) ]
```

The `nu -> infinity` limit is `chi^2 + ln det Sigma`, i.e. the Gaussian we had.

**The log-determinant is not optional.**  It was a constant while the
uncertainties were fixed data, but once the scale is a free parameter it is the
only term that penalises a large one.  Drop it and every band drives its scale
to the clamp, because enlarging `sigma` shrinks `chi^2` without cost — an
improper likelihood that still looks like it is converging.  There is a unit
test for exactly this (`test_log_det_stops_the_scale_running_away`).

**Gauss-Newton weights.**  For the per-star step the IRLS weight

```
w = (nu + d) / (nu + chi^2)
```

is frozen at the current latent value, and the step solves
`(J^T W J + ridge) delta = -J^T W r`.  With `w` fixed, `0.5 sum w r^2` minorises
the t deviance and the normal equations stay positive definite; the exact
Hessian carries a subtracted rank-one term that does not.  The harmonized-
parameter prior and the `xi` prior are Gaussian, so they enter with `w = 1`:
the GN step maximises likelihood **times** prior.

Observables return a `Block(r, w, deviance)` (`ssm/observables/base.py`), so a
new observable declares its own normalisation instead of assuming Gaussianity.

## The Gaia XP likelihood

Each instrument (BP, RP) is a Student-t over its whole coefficient vector
(`d = 51`, `55`), with the covariance

```
C_eff = scale^2 C_archive + floor^2 diag(c_obs^2)
```

and its **own** `scale`, `floor` and `nu` (`GlobalParams.xp_calib`) plus its own
magnitude offset (`xp_zp`): BP and RP are different observables.  The floor is a
fractional error on each coefficient, which is what the model's misfit looks like
at XP's ~0.1 % precision; `c_obs` rather than the prediction keeps `C_eff`
independent of the latent, so the Jacobian does not see it.  Initial floor 2 %,
`nu = 25`; the priors (ln scale sd 0.3, ln floor-variance sd 2, raw-nu sd 1) are
looser than the photometric ones for the same reason.  A fixed lower bound of
`1e-6` on the floor variance (`XP_FLOOR_MIN`) keeps the float32 Cholesky alive:
the archive covariances reach condition numbers of 1e12, and without it 12 of
3000 stars failed.  A star with no spectrum in one instrument contributes
exactly nothing for that instrument and is still scored on all its other
observables.

## Uncertainty calibration

Per band, in log space:

```
ln_scale_b   : sigma -> exp(ln_scale) * sigma
ln_add_b     : floor^2 = exp(ln_add)          (additive *variance*)
raw_nu_b     : nu = 2 + softplus(raw_nu)      (structurally > 2)

sigma_eff^2 = (scale * sigma_reported)^2 + floor^2
```

Initialised to `scale = 1`, `floor = 0.01`, `nu = 25`, which reproduces the old
hard-coded floor, so step zero is the model we already had.  The floor is no
longer added at preparation time (`PHOT_ERROR_FLOOR_*` are zero) — leaving it
there would be degenerate with the learned one.

Priors, deliberately tight — the catalogues are broadly right and the
calibration absorbs a few per cent, it does not rewrite the error budget:

| parameter | prior |
|---|---|
| `ln_scale` | `N(0, 0.1^2)` |
| `ln_add` | `N(ln 0.01^2, 0.5^2)`, unbounded below |
| `raw_nu` | `N(anchor, 0.5^2)`, shared anchor `nu = 25` |

At `nu = 25` the softplus is locally linear, so a one-sigma excursion moves
`nu` by about 0.5: all bands stay near 25 unless the likelihood strongly
prefers otherwise.

**Freeze and ramp.**  The calibration is a separate `optax` group
(`multi_transform`, labelled by `ssm.train.param_labels`): frozen for
`calib_release_frac = 0.25` of the run, then ramped linearly over
`calib_ramp_frac = 0.05` to `calib_lr_mult = 100` times the base learning rate.

The ramp multiplies the **updates**, not the gradients.  Adam's step is
`lr m / sqrt(v)`, invariant to a constant rescaling of the gradient, so scaling
gradients — as the sister project does — only bites through `eps`; the update
scale is what actually turns the calibration on.

Freezing early matters because the network and the extinction curve are still
moving by large amounts in the first epochs; letting per-band scales chase those
transients would bake them in.

## Batch size and the GN sweep

One GN sweep per batch (`n_gn_steps = 1`).  Each sweep costs one spectrum plus
seven forward-mode tangents, and at a large batch the star solution is already
near its optimum when the global step is taken; the sister project measured a
second sweep moving the softened `chi^2` by only ~2 %.  More sweeps belong in
the offline "refit stars at fixed model" pass, not in the training loop.  Adding
sweeps under a t is also adding IRLS iterations with a changing `w`, which is a
second reason to be conservative.

`batch_size = 65536` stars, sized for an A100 with a healthy buffer.  Per star
the step holds roughly, in float32:

| block | floats |
|---|---|
| stacked residual (40 bands + parallax + 5 prior + 51 BP + 55 RP) | 152 |
| Jacobian, 7 forward-mode tangents | 1 064 |
| XP whitening factors (BP 1 326 + RP 1 540) | 2 866 |
| model spectrum tangent, 7 x ~873 grid points | 6 111 |
| **total** | **~10 200 (41 kB)** |

With XLA temporaries at 3-4x that, 65 536 stars is about 8-11 GB peak.  The
largest single term is the *spectrum* tangent, not the XP covariances.  The last
short batch should be padded so the shape never changes and the step is not
recompiled.

## Flux-dependent zero points (not implemented)

It should eventually be possible to let the calibration depend on how bright the
star is.  Design, recorded so the API can stay compatible:

* the offset is defined **in magnitudes** and applied as
  `m_pred -> m_pred - Delta(b, m_pred)`, so a band whose catalogue quotes fluxes
  sees `Delta` as a multiplicative scale on the predicted flux;
* linear form `Delta(b, m) = z_b + s_b (m - m_ref_b)`, with `s_b` starting at 0
  and tightly regularised;
* the useful extension is a per-band **faint turn-off**,
  `+ t_b softplus(m - m_turn_b)`, for the well-known failure mode where a
  pipeline is well calibrated until low S/N and then acquires large non-zero
  offsets.

Caveat to settle first: a magnitude-dependent zero point is degenerate at first
order with the filter-shape terms (`a_b`, `c_b`), since both are a linear
perturbation of the band's effective wavelength.  Any implementation has to fix
one or constrain the combination.

The seam is already there: every band passes through
`photometry.predicted_values`, so the change is local to that function plus one
new parameter array in `GlobalParams`.
