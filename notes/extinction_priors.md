# Extinction priors: where they come from, and why we need an anchor

Code: `ssm/dust.py` (maps and tiers), `ssm/latent.py:prior_block` (the row in the
posterior), `ssm/train.py` (`STAGES`, `fix_latents`), `ssm/subset.py`.

## What the prior is

The latent is `ln E`, with `E` the attenuation at 5500 A in nepers.  A dust map is
treated as an independent **measurement of E**, not of `ln E`:

    E_hat_native ~ N(E / s_map, sigma_native^2)

(near zero extinction a map's error is as large as its value, so a log-normal
would mean nothing).  `E_hat` is the map evaluated at the star's parallax
distance `1/parallax`, in the map's *native* units; `s_map` is a learned scale
(nepers per native unit, `GlobalParams.ln_s_dust`) with a prior of 0.15 in
`ln s`.  `sigma^2 = sigma_map^2 + (frac E_hat)^2 + floor^2`
(`dust.DEFAULT_FRAC`, `DEFAULT_FLOOR`).

## The three maps, in order of precedence

| tier | map | used for | independent of Gaia XP? |
|---|---|---|---|
| 1 | Bayestar19 (Green et al. 2019) | parallax S/N > 10, inside the footprint, distance flagged reliable | yes (Pan-STARRS + 2MASS + DR2 parallaxes) |
| 2 | DECaPS (Zucker, Saydjari, Speagle et al. 2025), mean map | parallax S/N > 10, outside Bayestar19 (southern plane) | yes |
| 3 | CSFD (Chiang 2023), total column | star above the dust: `abs(sin b) / (parallax + 2 sigma) > 0.4 kpc` | yes (dust emission) |
| 0 | none | everything else; `E` is fixed by the star's own data | -- |

The Edenhofer et al. (2023) map is **not** used: it was trained on earlier
XP-based extinction estimates, which would make the prior circular.

Native units: Bayestar19 is in its own arbitrary units (`A_V = 2.742 x`), DECaPS
and CSFD are E(B-V)-like.  The scales start at `2.742 ln(10)/2.5 = 2.525` nepers
per Bayestar19 unit, and at the ratio to Bayestar19 measured on stars the two
maps share, for the others.

### Measured agreement, and what it does not mean

`ssm dust-priors` compares CSFD with Bayestar19 on stars behind the dust.  The
numbers need care:

* The first estimate (0.915) was the median of CSFD/Bayestar19 over stars with
  Bayestar19 > 0.05.  Selecting on the denominator biases it low.  Selecting on
  CSFD gives 1.03, on the mean of the two 0.97, ratio of sums 1.05.  The two maps
  agree at the ~5 % level overall.
* The ratio is **not** constant: about 0.88 at E ~ 0.07 and 1.2 at E > 0.4, and
  1.26 at |b| < 10 deg against 0.81 at |b| > 40 deg.  This is expected: the maps are
  calibrated to different reddening laws, so the variation is R(V) variation.  A
  single learned scale per map absorbs the mean only; the rest is why the CSFD
  tier carries a 30 % fractional error.
* Still to do: replace the median-of-ratios by an estimator that does not select
  on one map (errors-in-variables fit, or a ratio of sums in bins of the *mean*
  of the two), cap the range of E, and measure DECaPS/Bayestar19 in their overlap
  at low extinction and beyond all the dust.

## The degeneracy that makes an anchor necessary

With theta and distance fixed, the model is

    ln f = ln F(theta) - 2 ln r - E R(lambda | xi) .

For `xi = 0`, add `delta(theta)` to every star's `E` and multiply the network's
spectrum by `exp(+delta(theta) R(lambda))`: the predicted fluxes do not change.
So without external information on E there is a free **zero point of E, as a
function of stellar type**, and not just one global offset, because the network is
free in theta.

What constrains it without a prior is weak: `E >= 0` (the log parametrisation),
the network's L2 and smoothness penalties, and the blackbody baseline -- which
biases the answer, because real stars look "reddened" relative to a blackbody for
the same reason (line blanketing).  Expect a stage that learns F(theta), R(lambda)
and E together to land on an arbitrary point of this manifold, with an E that
correlates with theta.  A free `xi` breaks it only for stars with `xi != 0`.

The dust-map prior pins `E` per star, independently of theta, which is why it is a
scaffold for the first stages.

## Training options we discussed

**Current plan (adopted): priors in the early stages.**

1. `frozen`: high-quality subset, theta / ln r / E held at their measured values
   (`E = s E_map`), `xi = 0`, calibration frozen; learn the network, `ln R0` and
   the dust scales.
2. `latent`: the same subset with the per-star Gauss-Newton solve on, all priors
   (theta, parallax, E) active, calibration still frozen.
3. `full`: all stars, everything free.  The E prior is still on at present; whether
   to drop it here is the open question below.

**Option A: no E prior at all.**  Freeze `R(lambda)` to CCM89 in the first stage
and let Gauss-Newton fit E, holding the other per-star parameters fixed.  Fully
self-consistent, but it runs straight into the degeneracy above.  It would need an
anchor that is not a map: for example `E ~ 0` for stars inside the Local Bubble.
Only 1 840 stars have a good parallax at d < 100 pc (1 618 with good theta) and
7 708 at d < 200 pc, with Teff between about 3 600 and 6 500 K, which would pin a
global zero point but probably not a theta-dependent one.

**Option B: priors early, dropped late.**  Use the maps to anchor stages 1-2 and
drop them in stage 3.  The zero point then stays where it was anchored (the
degenerate direction is flat: no restoring force, but nothing drives a drift
either), and the fitted E becomes an independent check against all three maps.
The caveat: its zero point and scale still descend from the maps.

**Suggested test, not yet run:** train the same ~20k-star subset with and without
the prior, and compare the fitted E with the maps as a function of Teff, [Fe/H],
log g, |b| and E.  A theta-dependent offset in the no-prior run settles it.

## Diagnostics to keep

* Fitted E against each map, by tier, versus theta, l, b and E (the validation
  plot, and the early warning for the degeneracy).
* The learned `s_map`, against their starting values.
