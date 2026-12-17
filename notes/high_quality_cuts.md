# High-quality subset cuts

Status: **adopted** 2026-12-17.  Implemented in `ssm/subset.py:high_quality`.

The first training phases (`_s1a`, `_s1b`, `_s1c`) hold the stellar parameters
$\theta$, the distance $\ln r$ and the extinction $E$ at their measured values,
so the catalog uncertainties and the parallax must be reliable.  The original
flat cuts ($\sigma_{T_\mathrm{eff}} < 200$ K, $\sigma_{[\mathrm{Fe/H}]} < 0.2$,
$\varpi/\sigma_\varpi > 10$) are replaced by continuous functions of
$T_\mathrm{eff}$ and $\log g$.

## Thresholds

With $T = 5000 \exp(\theta_0 / 5)$ (K), $\log g = \theta_2$, and the clamped
smoothstep

$$s(x) = \begin{cases}
0, & x \le 0,\\
3x^2 - 2x^3, & 0 < x < 1,\\
1, & x \ge 1,
\end{cases}$$

the accepted region is:

| Quantity | Limit |
|---|---|
| $\sigma_{T_\mathrm{eff}}$ | $< 100\ \mathrm{K} + 0.05\,T$ |
| $\sigma_{[\mathrm{Fe/H}]}$ | $< 0.2 + 0.3\,s\big((T - 8000)/7000\big)$ dex |
| $\sigma_{\log g}$ | $< 0.2$ dex |
| Parallax S/N, hot stars | $> 10 - 5\,s\big((T - 8000)/7000\big)$ |
| Parallax S/N, giants | $> 10 - 5\,s(3 - \log g)$ |
| Dust prior | $E_\mathrm{tier} > 0$ and $E_\sigma < 0.1$ |

The effective parallax S/N limit is the minimum of the hot-star and giant
limits, so a star can relax through either route.  The S/N floor is 5: it
reaches 5 at $T \ge 15000$ K and at $\log g \le 2$, and never goes lower.
The `measured` Teff/[Fe/H]/logg flags, `use_parallax` (includes the RUWE > 1.4
veto), and `parallax_error > 0` are still required.

## Why

- Hot stars have larger fractional temperature uncertainties.  Of the 895
  stars with prior-mean $T_\mathrm{eff} > 15000$ K, only 196 have a tight
  prior ($\sigma_{\theta_0} < 10$); the other 699 have effectively
  unconstrained temperatures and cannot pass any reasonable cut.  A flat 200 K
  cut keeps 6 of the 196; $100 + 0.05\,T$ keeps 159 before the other cuts and
  71 after them.
- Hot stars are also limited by [Fe/H] uncertainty and parallax S/N.
- Low-$\log g$ giants have systematically noisier parallaxes: among upper-RGB
  stars passing all other cuts, the median parallax S/N is much lower than for
  dwarfs.

## Expected effect on `data/observations_xp318k.h5`

| Configuration | Total HQ | Hot stars ($>15000$ K) | Upper RGB ($\log g<2.5$, $T<6000$ K) |
|---|---:|---:|---:|
| Old flat cuts (200 K, 0.2 dex, S/N 10) | 152,503 | 6 | 16,750 |
| New temperature cut only | 153,528 | 71 | 16,750 |
| New temperature + [Fe/H] ramp | 153,568 | 86 | 16,750 |
| New temperature + giant S/N ramp | 154,528 | 72 | 17,604 |
| **All new cuts (S/N floor 5)** | **154,568** | **87** | **17,604** |

An S/N floor of 3 would give 155,022 total, 87 hot stars and 18,007 upper-RGB
stars; the floor of 5 is used instead as the conservative choice.  All differences
from the old mask are additions except for a hypothetical $T<2000$ K star, where
the new temperature limit would be below 200 K; none are present in the current
sample.

## Tests

`tests/test_stages.py` checks the endpoint values and monotonic ramp behavior
of each limit, the minimum rule for a hot giant, and sample membership at
selected temperatures, $\log g$, [Fe/H] uncertainties and parallax S/N values.
