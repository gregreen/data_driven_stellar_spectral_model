# The instrument-model ensemble as a systematic in the XP likelihood

Status: **plan only**. Nothing in `ssm/` has been changed. The numbers below were
measured with throwaway scripts (`/tmp/probe_*.py`).

We currently treat the projection as a fixed matrix $P$ and the per-star
covariance as independent. Gaia does not have a single $P$: the DR4 external
calibration delivers an **ensemble of instrument models**, and the projection
that maps a spectrum to coefficients is uncertain. Because that uncertainty is a
property of the *instrument*, not of the star, it is **correlated across the
catalogue**. Ignoring the correlation means that any population-level inference
(a mean spectrum, a calibration offset, a colour-dependent residual) is quoted
as far more precise than it is, even if we inflate each star's error bar by the
right amount.

---

## 1. What the code actually does

Reading `gaiaxpy/simulator/`:

| Object | What it holds |
|---|---|
| `InstrumentModel(path)` | one photometer's ensemble; `parameters` is a sequence of 1000 MCMC draws over LSF + dispersion + response coefficients |
| `InstrumentModel.iter_parameters()` | yields the 1000 distinct draws, deduplicated, as `(lsf, dispersion, response)` |
| `XpEngine` | holds the *kernel* for the currently set draw |
| `XpEngine.set_parameters(params)` | rebuilds `self.kern`, shape $(n_{\rm pseudo}, n_\lambda)$ |
| `XpEngine.get_value(p)` | returns `d_inv @ (kern @ p)` |
| `MiogEngine.apply(...)` | loops over draws, returns **mean** and **sample covariance** (divisor $n-1$) only |

The map is **exactly linear** with no affine constant:

$$c = d_{\rm inv}\,\mathrm{kern}_m\,p \;\equiv\; M_m\,p .$$

The model file names (`..._1000_1000.avro`) confirm 1000 draws; they are MCMC
posterior samples of the calibration, so the ensemble spread is the *posterior
uncertainty of the instrument model*.

The flux chain in `simulator._simulate` is
`energy flux → photon flux (× λ/hc) → FluxRebinner → 1 nm instrument grid`,
then $M_m$ acts. `FluxRebinner` is linear (linear interpolation plus trapezoid),
so the whole chain is linear.

---

## 2. Verdict on the two suggested approaches

**Approach 1 (probe `simulate()` repeatedly with basis vectors) cannot work.**
`simulate()` never exposes a member: `MiogEngine.apply` returns only the mean and
the covariance. Probing can therefore only ever recover *moments of $P$*, never
the ensemble, and only two of the moments:

* the mean — which we already have (our stored $P$);
* the covariance of $Mf$ **for the probe vectors used**, which for basis probes
  gives $\mathrm{Cov}\big[(M)_{:,i}\big]$ — the covariance of the $i$-th *column*
  of $M$ across the ensemble.

**Approach 2 (probe with $X\,e_i$ and read the returned covariance) is not
sufficient.** For a general input $x=\sum_i x_i e_i$,

$$\mathrm{Cov}(Mx)=\sum_{ij} x_i x_j\,\Gamma_{ij},\qquad
\Gamma_{ij}=\frac{1}{n-1}\sum_m (\Delta M_m)_{:,i}\,(\Delta M_m)_{:,j}^{\!\top},$$

and a probe with $e_i$ alone measures only $\Gamma_{ii}$. The cross terms
$\Gamma_{ij}$, $i\neq j$, are what actually produce the correlation structure,
and they are invisible to single-coordinate probes. Two measured consequences:

| | BP | RP |
|---|---|---|
| relative error in $\mathrm{Cov}(Mx)$ if cross terms are dropped | **1.97** | **2.60** |
| probes needed to recover every $\Gamma_{ij}$ | 239 086 | 193 131 |
| probes needed by direct extraction | **1** (one pass, 1000 members) | **1** |

i.e. the "diagonal" reconstruction is 200 % wrong, and the exact version costs
~$n_\lambda^2/2$ probes each of which internally runs 1000 ensemble members.

**Recommendation: neither.** Both are workarounds for an API that is hiding data
we can read directly. The ensemble is a plain Avro file and the kernel is a
public-ish attribute; extraction is exact, costs ~15 s per band, and is about
40 lines.

---

## 3. Proposed extraction ("approach 3": read the ensemble)

```python
config = SimulatorDispatcher().build("dr4")
basis  = BasisFunctionUtil(config["basis_config"])
bases  = read_yaml(config["ext_bases"], key="extlsf")
model  = InstrumentModel(config["model"][band])          # 1000 draws
sampling, d_inv = basis.get_configuration(model.band, SampleDensity.HALFPIX)
instr  = getattr(WavelengthDensity, f"{model.band}_WAVE").get_wavelength()
engine = XpEngine(model, bases, d_inv, (sampling, instr))
maps = []
for params in model.iter_parameters():
    engine.set_parameters(params)
    maps.append(d_inv @ engine.kern)                     # (n_c, n_lambda)
maps = np.array(maps)
```

**Verified exact.** Against `MiogEngine.apply` on the same rebinned photon flux:

| | BP | RP |
|---|---|---|
| relative error in the mean | 1.9e-16 | 1.2e-16 |
| relative error in the covariance | 1.6e-14 | 2.6e-14 |

and against the full public `simulate()` (which additionally applies the
end-of-run output correction): coefficient **errors** agree to 1.6e-14, so the
output correction is a deterministic shift and does **not** perturb the
covariance; only the mean moves (by 1.5e-6 relative).

Nothing here is fitted, inverted, or noise-limited.

---

## 4. The math

### 4.1 Notation

**Two grids.** GaiaXPy works on a 1 nm instrument grid; our model works on a
128-point grid. Most symbols are "the same object on one grid or the other", and
that is the main source of confusion in this note.

```
f_i  --T-->  p_i  --M_m-->  c_i          f_i  --P = M_bar T-->  c_i
128 pts      n_lambda        n_c          (one step, our grid)
```

| symbol | meaning | size |
|---|---|---|
| $f_i$ | model spectrum of star $i$, energy flux density, **our** grid, model units | $n_p = 128$ |
| $\lambda$ | instrument grid, 1 nm (310–1000 BP, 580–1200 RP) | $n_\lambda = 691$ / 621 |
| $p_i$ | rebinned **photon** flux on $\lambda$ | $n_\lambda$ |
| $T$ | transport, $p_i = T f_i$: interpolate, multiply by $\lambda/hc$, rebin | $n_\lambda\times n_p$ |
| $M_m$ | **member map**: one instrument model's projection, from `d_inv @ engine.kern` | $n_c\times n_\lambda$ |
| $\bar M$ | ensemble mean, $\frac1n\sum_m M_m$ | $n_c\times n_\lambda$ |
| $\Delta M_m$ | $M_m-\bar M$ | $n_c\times n_\lambda$ |
| $P$ | the operator we use today, on our grid | $n_c\times n_p$ |
| $\Delta M(\xi)$ | perturbation on the **instrument** grid, acts on $p$ | $n_c\times n_\lambda$ |
| $\Delta P(\xi)$ | the same perturbation on **our** grid, $\Delta M(\xi)T$, acts on $f$ | $n_c\times n_p$ |
| $c_i$ | star $i$'s observed coefficient vector | $n_c = 51$ / 55 |
| $\epsilon_i,\ C_i$ | measurement noise and its covariance | $n_c$, $n_c\times n_c$ |
| $\delta_i$ | coefficient error caused by the operator being wrong, $\delta_i = \Delta P f_i$ | $n_c$ |
| $n$ | number of **ensemble members** | 1000 |
| $N$ | number of **stars** | 318 290 |
| $D$ | the ensemble as a matrix, row $m$ = $\mathrm{vec}(\Delta M_m)$ | $n \times n_c n_\lambda$ |
| $s_k,\ V_k$ | singular values and **mode operators** of $D$ | scalar, $n_c\times n_\lambda$ |
| $r$ | number of modes kept | 150 |
| $\xi$ | global nuisance vector, one scalar per mode | $r$ |
| $I_r$ | identity, i.e. the prior $\xi\sim N(0,I_r)$ | $r\times r$ |
| $\mathcal F$ | factor of the systematic covariance, $\mathcal F_{i,k}=\frac{s_k}{\sqrt n}V_k f_i$ | $(Nn_c)\times r$ |

Two things about $\xi$ that are easy to misread: it is **one vector shared by the
whole catalogue**, not a per-star quantity (that is where the correlation comes
from), and it is **linear in the residual** while $f_i$ is also free, so the two
are bilinear — see §6.

$T$ is built by pushing each unit vector of our grid through
`FluxRebinner(λ)` after multiplying by $\lambda/hc$.

**Consistency check already passed:** our stored operator *is* the ensemble mean,

$$\big\|P-\bar M\,T\big\|/\|P\| = 5.3\times10^{-15}\;(\text{BP}),\qquad 9.1\times10^{-15}\;(\text{RP}).$$

That is a strong end-to-end validation of the operator builder and the
extraction, and it means the systematic can be written as a perturbation of the
operator we already have.

### 4.2 The generative model

Per star, with a *shared* operator error:

$$c_i=(P+\Delta P)\,f_i+\epsilon_i,\qquad \epsilon_i\sim N(0,C_i), \text{ independent across } i .$$

The ensemble supplies the law of $\Delta P$ through its second moment in
operator space,

$$\mathrm{Cov}[\Delta P]=\frac{1}{n-1}\sum_{m}\mathrm{vec}(\Delta M_m)\,\mathrm{vec}(\Delta M_m)^{\!\top},
\qquad \Delta M_m=M_m-\bar M .$$

Induced coefficient perturbation $\delta_i=\Delta P f_i$, so

$$\mathrm{Cov}(\delta_i,\delta_j)=\frac{1}{n-1}\sum_m(\Delta M_m f_i)(\Delta M_m f_j)^{\!\top}
\;\neq\;0 \quad (i\neq j).$$

### 4.3 The joint covariance is exactly low rank

Stack all stars' coefficients into $\mathbf c\in\mathbb{R}^{Nn_c}$. Then

$$\mathrm{Cov}(\mathbf c)=\mathrm{blockdiag}(C_1,\dots,C_N)+\Sigma_{\rm sys},
\qquad
\Sigma_{\rm sys}[i,j]=\mathrm{Cov}(\delta_i,\delta_j),$$

and the second term factorises. With the SVD of the scaled ensemble matrix
$D$ (rows $\sqrt{n/(n-1)}\,\mathrm{vec}(\Delta M_m)^\top$, size $n\times n_cn_\lambda$),
$D=USV^\top$, define the *mode operators* $V_k$ (row $k$ of $V^\top$ reshaped to
$n_c\times n_\lambda$). Then

$$\boxed{\;\Sigma_{\rm sys}=\mathcal{F}\,\mathcal{F}^{\top},\qquad
\mathcal{F}_{i,k}=\frac{s_k}{\sqrt n}\,V_k f_i\;}$$

so the entire $Nn_c\times Nn_c$ systematic covariance has **rank $\le r$**, with
$i$-th block row $\mathcal F_i$ of size $n_c\times r$.

### 4.4 Why that gives a cheap likelihood

Because $\Sigma_{\rm sys}=\mathcal F\mathcal F^\top$, no big covariance is ever
needed. Introduce a single global nuisance vector $\xi\in\mathbb R^r$:

$$\Delta P(\xi)=\sum_{k=1}^{r}\xi_k\,\frac{s_k}{\sqrt n}\,V_k,
\qquad \xi\sim N(0,I_r),$$

$$\log p=-\tfrac12\|\xi\|^2-\tfrac12\sum_i r_i^{\top}C_i^{-1}r_i,\qquad
r_i=c_i-\big(P+\Delta P(\xi)\big)f_i .$$

This reproduces the ensemble covariance exactly up to the rank truncation:

$$\mathrm{Cov}[\Delta P(\xi)]=\sum_k\frac{s_k^2}{n}V_kV_k^{\top}
=V\,\frac{S^2}{n}\,V^{\top}\Big|_{\le r}\;\approx\;\mathrm{Cov}[\Delta P].$$

**The cost is negligible and the per-star code does not change.** Build
$\Delta P(\xi)$ once per likelihood evaluation
($r\,n_c n_p\approx150\cdot55\cdot128\approx10^6$ flops), then every star uses
$\tilde P=P+\Delta P(\xi)$ exactly as it uses $P$ today. There is no
per-star overhead, no $N\times N$ matrix, and it is the same JAX matmul that
already runs.

Gradient, also trivial:

$$\frac{\partial}{\partial\xi_k}\Big[-\tfrac12\sum_i r_i^\top C_i^{-1}r_i\Big]
=\sum_i \frac{s_k}{\sqrt n}\,\big(V_kf_i\big)^{\!\top}C_i^{-1}r_i .$$

An alternative that preserves non-Gaussianity is to draw a *member index*
$m^\star$ uniformly and set $\Delta P=\sqrt{n/(n-1)}\,\Delta M_{m^\star}$; its
covariance is exactly the sample covariance (divisor $n-1$). It is not
differentiable, so use it for validation and importance-weighting rather than for
the sampler.

### 4.5 Rank needed, measured on our own grid

Truncating in the space we actually use — i.e. SVD of
$\mathrm{vec}(\Delta M_m T)$ rather than of $\mathrm{vec}(\Delta M_m)$ — measured
as the relative error in $\mathrm{Cov}(\delta_i)$ for a real bright star:

| $r$ | BP error | RP error | cache (one band) |
|---|---|---|---|
| 20 | 5.2e-1 | 1.4e-2 | 1.1 MB |
| 50 | 1.4e-3 | 1.0e-4 | 2.8 MB |
| **100** | **5.9e-5** | **6.4e-6** | **5.6 MB** |
| 150 | 5.0e-6 | 4.5e-7 | 8.4 MB |
| 200 | 1.6e-7 | 5.0e-8 | 11.3 MB |

Recommendation: **$r=150$**, ~8 MB per band stored as
`(r, n_c, n_p)` float64 — the modes live on our 128-point grid, so the stored
object is $\tilde V_k=V_kT$ and no rebinning is needed at likelihood time.

### 4.6 Gaussianity

The projected fluctuations are close to Gaussian: over all coefficients,
max $|$skew$|$ = 0.25 and max $|$excess kurtosis$|$ = 0.54 (BP and RP). The
ensemble is an MCMC posterior sample, so a Gaussian treatment is defensible; the
member-draw of §4.4 is the exact fallback.

### 4.7 Sampling $\xi$ and averaging over members are the same model

From $D=USV^\top$, ensemble member $m$ is *exactly* the latent point
$\xi^{(m)}=\sqrt{n-1}\,U_m$. So "project with $P_m$" and "perturb with $\xi$" are
the same arithmetic; they differ only in the prior over $\xi$ — the empirical
cloud of $n$ atoms versus its moment-matched Gaussian. This matters because it
means the choice is not between two implementations, and because it makes the
mixture of §6 directly comparable.

---

## 5. How much does it matter? (measured, bright star 42933)

Median $\sigma_{\rm sys}/\sigma_{\rm archive}$ per coefficient:

| star | $G$ | BP | RP |
|---|---|---|---|
| 42933 | 12.96 | 1.25 | 2.60 |
| 184616 | 13.80 | 0.67 | 1.77 |
| 46811 | 16.99 | 0.08 | 0.30 |
| 238014 | 18.18 | 0.05 | 0.08 |

The trend is exactly that of a calibration systematic and is a strong
independent check on the extraction: the systematic is *brightness-independent in
absolute flux terms* (it scales with the flux), so it is negligible for faint
stars and equal to or larger than the quoted coefficient errors for bright ones.

Two consequences worth stopping on:

1. For bright stars the instrument-model uncertainty is **comparable to or
   larger than** the archive error. Any population inference at the bright end is
   currently over-confident.
2. This is *not* an explanation of the bright-RP $\chi^2/n\approx2\times10^3$
   anomaly: to explain it the errors would have to be ~40× larger, not 2.6×. It
   does mean that the anomaly should be re-measured after this change.

### Double-counting warning

If the archive's per-star $C_i$ *already* contains the calibration systematic,
adding the shared term counts it twice. The brightness trend above suggests it
does not (a purely systematic $C_i$ would keep $\sigma/|c|$ constant with
magnitude), but this must be checked explicitly before the term is switched on in
training. Proposed diagnostic in §8.

---

## 6. Marginalising the likelihood over members (measured, not adopted)

A third option, and on paper the most correct of all: keep $\xi$ out of the
parameter vector and average the **likelihood** over ensemble members,

$$p\big(\{c_i\}\,|\,\theta\big)=\frac1n\sum_{m=1}^{n}\exp\!\Big(\sum_i \log p(c_i\,|\,\theta,P_m)\Big).$$

This is exactly the marginal likelihood under the empirical prior
$\frac1n\sum_m\delta(P-P_m)$: no Gaussian approximation, no rank truncation, no
sampler. By §4.7 it is the same model as sampling $\xi$, with the prior being the
empirical cloud instead of its moment-matched ellipsoid.

**It is the right definition and the wrong estimator at this $N$.** Two measured
obstacles.

### 6.1 The average collapses to a single member

The weight of member $m$ is $w_m=\exp(\sum_i\log p_i^{(m)})$, so the effective
number of contributing members is $\mathrm{ESS}=(\sum_m w_m)^2/\sum_m w_m^2$.
Measured on real RP stars with all 1000 members, as a function of how many stars
are summed (median over random subsets):

| stars summed | ESS, faint | ESS, bright |
|---|---|---|
| 1 | 41.0 | 1.000 |
| 2 | 5.9 | 1.000 |
| 3 | 1.9 | 1.000 |
| 5 | 1.1 | 1.000 |
| 8 | 1.00 | 1.000 |
| 20 | 1.000 | 1.000 |

For faint stars the average is healthy on one star and dead by eight. For bright
stars a **single star** already selects one member (log-likelihood spread across
members for one star: $6.8\times10^4$). The catalogue has 318 290.

The mechanism is intrinsic: $\sum_i\log p_i^{(m)}$ is **extensive in $N$**, so the
weight ratio of two members is roughly $\exp(-N\varepsilon)$ for a per-star
mismatch $\varepsilon>0$. Unless $\varepsilon$ were exactly zero, the average
becomes a maximum. This is the textbook failure of importance sampling with a
proposal much wider than the posterior — the estimator is unbiased, but its
variance is useless. The fix is not more members; it is a better *proposal*,
which is what sampling $\xi$ from the posterior does.

*Caveat on the measurement*: $f_i$ was held fixed at the $\xi=0$ solution rather
than re-fitted per member, so these numbers are an upper bound on the
discrimination. Re-fitting lets each spectrum absorb part of the member's error,
which softens the per-star figures — but it cannot rescue the full catalogue.
$f_i$ has 128 parameters against 51 constraints and still cannot fit
(bright RP sits at $\chi^2/n\approx1830$), so any residual $\varepsilon>0$ survives
and is amplified by $N$.

### 6.2 The cost is ~$10^3\times$

Averaging over 1000 members means 1000 projections of every star:

| | flops per full-catalogue likelihood | wall clock |
|---|---|---|
| $\xi$ sampling | $\sim10^9$ (one pass) $+\,10^6$ (rebuild $\Delta P$) | ~1 s |
| member average | $\sim10^{12}$ (1000 passes) | ~$10^3$ s |

and the per-star work is launch-bound, so the FLOP ratio understates it.

### 6.3 Where the mixture *is* the right tool

* **Validation.** On a handful of stars ($S\lesssim5$, where ESS is still
  healthy) or with sequential Monte Carlo / annealing over $\xi$, the mixture is
  exact and affordable. That is the natural acceptance test for the
  Gaussian/rank-150 treatment.
* **Per-star inference only.** If the correlation across stars is not wanted, the
  per-star average is legitimate and gives heavier tails than covariance
  inflation would.

If exactness is ever needed at catalogue scale, the algorithm is SMC over $\xi$
(temper prior → posterior), not naive averaging; it is the principled version of
this mixture and does not collapse.

---

## 7. Decision

**Use the mean operator $\bar M$ for now.** The ensemble machinery is understood
and cheap to add later, but switching the forward model to a perturbed operator
touches the latent state, the training loop and the double-counting question all
at once. So:

* the operator builder now extracts $\bar M$ directly from the ensemble instead
  of probing `simulate()` — same matrix, verified to $10^{-15}$, but obtained in
  one pass with no simulator calls, and it no longer needs an affine offset
  because the ensemble map is exactly linear;
* the per-star covariance stays as it is; no systematic term is added to the
  likelihood yet;
* the rank-$r$ $\xi$ representation (§4.4) and the mixture (§6) remain the two
  options for later, with the numbers above as the trade-off.

---

## 8. Implementation plan

**Done** (§7): `ssm/gaia_ensemble.py` extracts the ensemble and
`xp_projection.build_operator` now takes its matrix from the mean rather than
from a simulator probe. Verified against the probed operator.

**Not started** — everything below.

1. **`ssm/gaia_ensemble.py`** (new)
   * `extract(band) -> (modes, singular_values, instr_grid)` using the code in §3.
   * `truncate(maps, transport, r)` → operator-space SVD on our grid, returns
     `(r, n_c, n_p)` modes + $s_k$; asserts reconstruction error against a target
     tolerance.
   * `save/load` to `data/gaia_xp/ensemble_{band}_r{r}.npz`, with the same
     request-hash/verification discipline as `xp_projection.build_or_load_operator`
     (hash the gaiaxpy version, model file bytes, $n_p$, grid, $r$).
   * A `scripts/xp_ensemble_extract.py` driver mirroring
     `scripts/xp_projection_build.py`.
2. **`ssm/observables/gaia_xp.py`**: add a `systematic` block that builds
   $\Delta P(\xi)$ from a `jax` array $\xi$ and adds it to the projection block.
   Must stay jittable, and must accept $\xi=0$ to reproduce today's behaviour.
3. **`ssm/latent.py`**: add the global $\xi$ to the latent state (one vector per
   band), with the standard-normal prior; `star_blocks` uses
   $P+\Delta P(\xi)$.
4. **`ssm/config.py`**: `xp_systematic: bool = False` plus `xp_systematic_rank`.
   Default off until the double-counting test in §9 has passed, mirroring how
   `xp_use_offset` was introduced.
5. **Minibatching caveat**: the likelihood is no longer a sum of independent
   per-star terms. $\xi$ is global, so (a) its gradient estimated from a
   minibatch is unbiased but noisier; (b) the effective sample size for $\xi$ is
   the *whole* catalogue, so $\xi$ will need its own learning rate or a
   separate, less frequently updated schedule. This is the one place where the
   existing training loop needs care.

## 9. Validation plan

1. `P = \bar M T` to $10^{-13}$ — ported as a test. Guards both the operator
   builder and the extraction simultaneously.
2. Extraction reproduces `MiogEngine.apply` (mean $10^{-15}$, covariance
   $10^{-13}$) — ported as a test, skipped if `gaiaxpy` is absent.
3. `simulate()` errors equal the ensemble $\sigma$ to $10^{-13}$, i.e. the output
   correction does not touch the covariance.
4. **Marginal consistency**: with $\xi\sim N(0,I)$, a Monte-Carlo estimate of
   $\mathrm{Cov}(c_i)$ must equal $C_i+\Sigma_{\rm sys}(f_i)$ to sampling error.
   This is the test that would catch a wrong $\sqrt{n}$ or $n-1$.
5. **Cross-star correlation** is recovered: for two different spectra $f_i,f_j$,
   the empirical $\mathrm{Cov}(\delta_i,\delta_j)$ from the full ensemble matches
   $\mathcal F_i\mathcal F_j^\top$ from the truncated modes.
6. **Double-counting diagnostic** (`scripts/xp_covariance_budget.py`): across a
   magnitude bin sweep, plot $\sigma_{\rm arch}/|c|$ and $\sigma_{\rm sys}/|c|$
   per coefficient. If $\sigma_{\rm arch}/|c|$ is flat in magnitude, the archive
   covariance is already dominated by systematics and the shared term must not be
   added naively.
7. Re-run the `bright_*`/`faint_*` panels with the systematic switched on and
   compare $\chi^2/n$; the bright-RP number is the interesting one.

## 10. Open questions for you

* Do we want the systematic in the *training* likelihood (a global $\xi$), or
  only in downstream population inference? The former is more correct but
  couples every star in the likelihood.
* Is a Gaussian/low-rank $\xi$ acceptable, or do you want the discrete
  member-draw (exact, but needs importance weighting)?
* Should $\xi$ be shared across BP **and** RP (one instrument, one calibration),
  or kept independent per band? The two ensembles come from separate model files,
  so empirically they are independent draws; physically they share the telescope.
