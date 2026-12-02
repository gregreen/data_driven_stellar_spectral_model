# Build plan

Status of the scaffold, in the order it was built.  Phases 0–4 are implemented;
phase 5 is partially implemented; phases 6–7 are the scale-up and the spectral
observables.

## Phase 0 — repository and conventions (done)

- [x] Python package `ssm`, `pip install -e .`, console script `ssm`.
- [x] `master` as the default branch.
- [x] `data/{priors,raw,interim,training,filters}`, `models/`, `notes/`,
      `tests/`.
- [x] Copy the harmonized catalog to `data/priors/harmonized_catalog.h5`
      (~1 GB, untracked).
- [x] Frozen parameter order (`config.PARAM_NAMES`) and band order
      (`registry.all_bands`).
- [x] Minimal nested-dict HDF5 I/O (`ssm.io`).
- [x] `ModelConfig` with every hyperparameter, saved next to each run.

## Phase 1 — training stars and their prior (done)

- [x] `ssm prepare-priors`: sample `n_stars` rows of the harmonized catalog.
- [x] Fetch `ra, dec, parallax, parallax_error` and integrated `G/BP/RP` from
      GAVO `gaia.dr3lite`, **in blocks of source ids** (500 per query).
      The Gaia Science Archive is down for the DR4 release; GAVO is the
      fallback and the default (`ssm.tap.GAIA_ARCHIVE` / `GAIA_MIRROR` are kept
      for a one-line switch).
- [x] Floored covariance `cov_x + diag(ERROR_FLOORS²)`; unmeasured axes keep
      their 1e9 sigma and vanish from the quadratic form.
- [x] Cache every TAP query as a FITS file keyed by a hash of
      service + ADQL + upload contents (`data/interim/tap/`).

Acceptance: 299/300 stars returned for a 300-star sample (one source is not in
`gaia.dr3lite`).

## Phase 2 — filter bank (done)

- [x] `ssm download-filters`: `astroquery.svo_fps.SvoFps` for each registered
      band, resampled onto the model grid.
- [x] Model grid 3000–55000 Å, log-spaced (default R = 300); the red limit is
      set by WISE W2 / IRAC I2 at 4.5–4.6 µm (curves out to 5.5 µm).
- [x] Pivot wavelengths and characteristic widths stored with the curves.
- [x] Band integration as a weighted sum with `logsumexp`.
- [x] Unit test: a flat spectrum reproduces the analytic AB magnitude.

## Phase 3 — survey modules (done for eight surveys)

- [x] Generic driver `ssm/prepare.py`:
  - block of training stars → ADQL;
  - Gaia-id path (`WHERE source_id IN (...)`), Gaia-crossmatch-join path
    (`gaia_id_from`/`gaia_id_link`), positional path (TAP upload) or a
    module `fetch` hook for non-TAP services;
  - nearest-match reduction, separation cut, per-band quality masks,
    native-space extraction;
  - `data/training/<key>/<key>.h5` + provenance JSON.
- [x] `sdss` (GAVO `sdssdr16.main`, ugriz, model magnitudes).
- [x] `twomass` (IRSA `fp_psc`, JHKs, Vega → AB).
- [x] `panstarrs` (GAVO `gps1.main`, grizy).
- [x] `unwise` (IRSA `unwise_2019`, W1/W2, nanomaggies; **not AllWISE**).
- [x] `jplus` (CEFCA `jplus-dr4`, 12 bands, array columns sliced client-side,
      Gaia id through `jplus.xmatch_gaia_dr3`).
- [x] `decaps` (Data Lab `decaps_dr2.object`, grizY in maggies; Gaia id through
      the 1.5" crossmatch table, because Data Lab uploads are broken).
- [x] `vvv` (VizieR II/376/vvv4 through the Harvard ASU endpoint, JHKs; one
      cached cone per star inside the footprint).
- [x] `glimpse` (IRSA `glimpse360c` + `glimpse3d_v1cat_tbl` + `deepglimpsec`,
      IRAC 3.6 and 4.5 µm, merged per band with an inverse-variance weighted
      mean; the 5.8 and 8.0 µm channels are too sparse to keep).
- [x] Gaia `G/BP/RP` attached from the prior table, no extra download.
- [x] One diagnostic overview per survey (`plots/<key>/overview.png`): Galactic
      sky distribution/density, sources per band, filter profiles restricted to
      their nonzero range, color-color diagrams, color-absolute-magnitude
      diagram for stars with a good parallax.

Decisions that came out of testing:

* **Quality cuts are client-side.**  On GAVO, adding `WHERE mode=1 AND class=6`
  to the geometric join turns it into a full scan and times out; the join alone
  returns in ~1 s.  Keep ADQL to the geometric constraint and filter afterwards.
* **FITS caching needs fixed-width strings.**  TAP returns variable-length
  strings (`ph_qual`) that astropy writes as the invalid `P3A()`; `_fits_safe`
  converts them.
* **Service-specific routes are metadata, not code.**  J-PLUS and DECaPS2 put
  the Gaia id in a crossmatch table (`gaia_id_from`/`gaia_id_link`), VVV is not
  TAP at all and GLIMPSE needs to merge three catalogues, so both define a
  `fetch` hook; everything downstream stays generic.

Acceptance for the 3246-star sample (3000 field + 246 plane): SDSS 1588,
Pan-STARRS1 2140, 2MASS 2985, unWISE 3029, J-PLUS 504, DECaPS2 98, VVV 45,
GLIMPSE 105, median separation ~0.1–0.2″.

## Phase 4 — joint table and training (done, smoke-tested)

- [x] `ssm build-observations`: dense `(n_star, n_band)` magnitudes/sigmas/mask,
      parallax, prior mean/covariance/Cholesky.
- [x] Intrinsic-spectrum ResNet: a blackbody at the star's own $T_{\rm eff}$
      plus a learned residual.
- [x] Extinction `R(λ|ξ)` with CCM89 initialization and `R(5500 Å)=1`.
- [x] Per-band zero point and quadratic filter-shape correction.
- [x] Gauss-Newton per-star solve (7 latent parameters, trust region, ridge).
- [x] Interlaced Adam step on the global parameters.
- [x] `ssm train --tiny` writes `models/<run>/{config.json,params.npz,
      latents.npz,history.json,training_curve.png}`.

Acceptance: the loss decreases monotonically on the tiny sample; no NaNs; the
per-band residuals are centered.

Observed on the 299-star, 18-band sample (tiny network, 40 epochs): mean
`-ln p` per star falls from 7.5e5 to 1.8e3, and the validation curve tracks the
training curve.  The residual scale is still dominated by the model's
spectral-shape error, which `E` partly absorbs (see
`notes/model_and_solver.md`); a converged run needs the production network and
the full sample.

## Phase 5 — diagnostics and validation (next)

- [ ] Residual maps versus $T_\mathrm{eff}$, $\log g$, $[\mathrm{Fe/H}]$,
      $E$; per-band $\chi^2$ and its scatter.
- [ ] Zero-point and filter-shape correction plots, with their priors.
- [ ] Recovered extinction curve versus CCM89 and versus the Science-paper
      curve.
- [ ] Held-out-star validation: refit the latent parameters of a star the
      global model never saw and compare $\theta$ with the catalog prior.
- [ ] Cross-survey consistency: for stars observed by two surveys, the
      predictions must agree within the combined errors.
- [ ] Self-cleaning: flag binaries/outliers by $\Delta\theta/\sigma$ and by
      flux residuals, as in Zhang, Green & Rix (2023).

## Phase 6 — scale-up (after phase 5)

- [ ] `prepare-priors --n-stars 2e6` (block size 500 → 4000 queries; run
      asynchronously, cache each block).
- [ ] Ragged observation storage (per-survey `star_index`), replacing the dense
      matrix, once the band count or star count makes it worthwhile.
- [ ] Sharded training across devices (`jax.pmap`/`shard_map`) and
      checkpoint/resume.
- [ ] Student-t data term and per-survey systematic variance (the sister
      project's `--calibrate` analogue).
- [ ] Export the trained model as a SavedModel/Flax module for inference.

## Phase 7 — spectral observables

- [ ] Gaia BP/RP coefficients (`observables/gaia_xp.py` has the full design):
      project the spectrum onto the 55+55 Hermite basis with GaiaXPy, use the
      full coefficient covariance, learn a BP and an RP zero point.
- [ ] Euclid NISP spectra: resample to the native pixel grid, per-grism zero
      point, full covariance when available.
- [ ] Optionally treat the XP coefficient covariance as low-rank to keep the
      per-star solve cheap.

## Open questions

1. **Extinction family.**  One $\xi$ with a linear $\Delta\ln R$ is the
   Science-paper model.  A second shape parameter (e.g. a 2175 Å bump) is a
   natural extension; it requires a second $\Delta\ln R$ vector and a prior on
   each coefficient.
2. **$E$ prior.**  Deliberately none: the model maximizes the joint
   likelihood, so $E$ is fixed by each star's data.  A future 3-D dust-map prior
   (Bayestar19 and CSFD) would be added as one more residual row for $\ln E$,
   using the map value and uncertainty at the star's distance.
3. **Absolute flux scale.**  With parallaxes present the flux scale is pinned.
   For a run without parallaxes there is a global degeneracy between the network
   output bias and the distance scale; document this before using such a run.
4. **Gaia DR4.**  When the archive returns, switch `GAIA_ARCHIVE` and add the
   XP coefficients; DR4's astrometry also changes the parallax prior.
