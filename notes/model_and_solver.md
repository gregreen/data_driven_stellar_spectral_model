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

## Why the E prior is log-normal

A flat prior on `E >= 0` is the obvious choice and is what the Science paper
uses (with a dust-map prior alongside it).  In the variable `e = ln E` it
becomes

```
-ln p(e) = -e + const,
```

a constant gradient of `-1` and zero curvature.  There is no restoring force:
for any star the model cannot fit, `E` grows until the trust region or the hard
clip stops it, and the global extinction curve is dragged along.

The prior used here is

```
ln E ~ N(ln 0.1, 0.8^2),
```

which contributes `(e - ln 0.1)/0.8` to the residual stack.  It is a placeholder
for a 3-D dust-map prior (Bayestar / Edenhofer), which is the right long-term
solution: the map gives `E` per sight line and distance, and the model then
constrains only the *shape* family.

Diagnostic: if the median fitted `E` sits several sigma from `ln 0.1`, the
intrinsic spectrum has not converged.  A blackbody is bluer than a real star, so
an under-trained network gets reddened by `E` instead of by its own output.

## Units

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
step on the global parameters with the latents held fixed.  Gradient clipping
(global norm 10) and a learning rate of `1e-4` are needed: Adam's step is ~`lr`
per coordinate whatever the gradient, and at `1e-3` the extinction curve and the
per-band shape coefficients walk away within a few epochs.

Latents are stored in a single `(n_star, 7)` array; a batch update is
`u_all.at[idx].set(u_batch)`, which copies the whole array.  That is fine for
10^5 stars and is the first thing to change for a 10^6-star run.
