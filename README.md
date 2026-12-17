# stellar_spectral_model

An empirical forward model of stellar spectra.

The model describes **one** underlying, moderately high-resolution spectrum and
then attaches a small module per observable that maps that spectrum into the
observable's own space and returns a likelihood.  A star's flux is a function of
four stellar parameters, its distance, and two dust parameters:

$$
\ln f_\lambda(\lambda \mid \theta, \ln r, E, \xi)
  = \ln F_\lambda(\lambda \mid \theta) -
    2\ \ln\left(\frac{r}{1\ \mathrm{kpc}}\right) -
    A(\lambda \mid E, \xi),
\qquad
$$

$$
A(\lambda \mid E,\xi) = E\ R(\lambda\mid\xi),
$$

$$
R(\lambda \mid \xi) = \exp\big[\ln R_0(\lambda) + \xi\,\Delta\ln R(\lambda)\big].
$$

* $\theta = \big(5\ln(T_\mathrm{eff}/5000\,\mathrm{K}),\ [\mathrm{Fe/H}],\ \log g,\ [\alpha/\mathrm{Fe}]\big)$
  is the stellar type.  The order is frozen (`ssm.config.PARAM_NAMES`).
* $\ln F_\lambda(\lambda\mid\theta)$ is the **intrinsic** log flux density at a
  distance of 1 kpc, in units of $10^{-18}\ \mathrm{W\,m^{-2}\,nm^{-1}}$.  It is
  produced by a small residual MLP (a ResNet) that takes the four-parameter
  vector and emits one number per model wavelength.
* $r$ is the distance in kpc, so a parallax of 1 mas is $\ln r = 0$.
* $E$ is a scalar extinction amount in *nepers* at the reference wavelength
  (5500 Å); $R$ is normalized to $R(5500\,\text{\AA}) = 1$, so $E$ and the
  overall scale of $R_0$ cannot trade off against each other.  $E$ is similar in
  spirit to $E(B-V)$ but is not the same quantity: it is a natural-log
  attenuation, not a magnitude difference.
* $\xi$ controls the *shape* of the extinction curve within a one-parameter
  family, as in Zhang & Green (2025, *Science*).  $\Delta\ln R$ is initialized to
  a smooth tilt rather than to zero so that $\xi$ has a gradient from step one.

Each star also carries the Gaia parallax as an observable, predicted as
$\varpi\,[\mathrm{mas}] = \varpi_0 + 1/r\,[\mathrm{kpc}]$ with a learned global
zero point $\varpi_0$.

## Relationship to the previous papers

This project continues a series:

1. **Green et al. (2021), "Data-Driven Stellar Models"** — learned absolute
   magnitudes and a reddening vector from photometry, with a neural network for
   the stellar model and a strongly regularized extinction vector.
2. **Zhang, Green & Rix (2023), "Parameters of 220 million stars from Gaia
   BP/RP spectra"** — the same idea applied to XP spectra, with a full
   coefficient covariance and latent per-star parameters.
3. **Zhang & Green (2025, Science)** — let the *shape* of the extinction curve
   vary through a single parameter $\xi$, trained on the subset of Gaia XP
   sources with high-resolution spectroscopic parameters.

What is new here:

* **The spectrum is modeled once, at higher resolution, and every survey is a
  projection of it.**  The previous papers baked the observable grid into the
  model output (61 XP wavelengths plus five photometric bands).  Here the
  network emits the underlying spectrum, and each survey module integrates it
  against its own response.  Adding a survey does not change the spectrum
  model.
* **Calibration is explicit.**  Gaia BP/RP get a learned zero point; every
  photometric band gets a zero point *and* a low-order multiplicative
  correction to its filter curve.  This is how the model absorbs filter-response
  errors instead of folding them into the stellar parameters.
* **The priors on $\theta$ come from the `merge_coordinates` harmonized
  catalog**, a joint fit of twenty spectroscopic catalogs.  The catalog's full
  4×4 covariance is used, and during training $\theta$ is a latent parameter with
  that covariance as its prior.

## Repository layout

```
ssm/
  config.py        paths, frozen parameter/band orders, units, ModelConfig
  io.py            minimal nested-dict <-> HDF5 helpers
  tap.py           cached pyvo TAP client, block queries, upload tables
  priors.py        sample the harmonized catalog + GAVO Gaia positions/parallax
  registry.py      FROZEN survey order and band order
  surveys/
    base.py        SurveySpec / BandSpec + the AB conversion helpers
    sdss.py        SDSS DR16 ugriz (GAVO TAP)
    panstarrs.py   Pan-STARRS1 DR2 grizy (MAST Catalogs API)
    twomass.py     2MASS JHKs (IRSA TAP)
    unwise.py      unWISE W1/W2 (IRSA TAP)
    jplus.py       J-PLUS DR4 twelve bands (CEFCA TAP)
    decaps.py      DECaPS2 grizY (NOIRLab Data Lab TAP)
    vvv.py         VVV JHKs (VizieR ASU, not TAP)
    glimpse.py     GLIMPSE IRAC 3.6/4.5 um, 360+3D+Deep merged (IRSA TAP)
  prepare.py       the generic download -> crossmatch -> table driver
  gaia_xp.py       Gaia BP/RP spectra via the Gaia@AIP data delivery service
  xp_projection.py the c = P f_lambda matrices, probed with GaiaXPy
  filters.py       SVO filter download, band integration, band calibration
  extinction.py    CCM89 initialization, R(lambda|xi)
  network.py       ResNet, blackbody baseline, pytree helpers
  model.py         GlobalParams and the forward model
  latent.py        per-star residual stack and the Gauss-Newton solve
  observables/
    base.py        the observable contract (one shared Spectrum)
    photometry.py  one value per band, in the catalog's native space
    parallax.py    Gaia parallax
    gaia_xp.py     linear projection c = P f_lambda, whitened by the covariance
    euclid.py      contract + notes (not implemented)
  dataset.py       joint dense observation table + whitening of the theta prior
  train.py         interlaced Adam / Gauss-Newton loop
  diagnostics.py   per-survey overview figure (sky, bands, filters, colors, CMD)
  plots.py         training-curve plots
  cli.py           `ssm ...`
data/
  priors/harmonized_catalog.h5   copy of the merge_coordinates output (~1 GB)
  priors/priors.h5               sampled stars with positions and parallaxes
  raw/<survey>/                  cached TAP downloads (never tracked)
  raw/gaia_xp/<release>.h5       BP/RP coefficients + errors + correlations
  interim/tap/                   query cache, one FITS file per query hash
  training/<survey>/<survey>.h5  prepared per-survey tables
  filters/filters.h5             filter curves on the model grid
  observations.h5                the joint training table
models/<run>/                    config.json, params.npz, latents.npz, history
notes/                           derivations and design notes
  data_sources_and_cuts.md       every survey's quality cuts, and the evidence
  gaia_dr4_migration.md          why Gaia moved from DR3 to a DR4 survey module
  vvv_zk2019_transition.md       plan for switching VVV to Z&K (2019) PSF photometry
PLAN.md                          the build plan and current status
TODO.md                          open ends, and what is blocking them
```

Two orders are **frozen** because they are baked into on-disk files and trained
checkpoints:

* `registry.SURVEYS` — the survey index;
* `registry.all_bands()` — the band index.  The same array index selects the
  column of `obs/flux` and the filter in `filters.h5`.

Append, never insert.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# 1. a training sample: a few thousand field stars plus ~300 with |b| < 2 deg,
#    so the Galactic-plane surveys (VVV, GLIMPSE) have something to observe
ssm prepare-priors --n-stars 3000 --n-plane 300 --block-size 500

# 2. filter curves from the SVO Filter Profile Service
ssm download-filters

# 3. download and crossmatch surveys against that sample
ssm prepare-all

# 4. assemble the joint table
ssm build-observations

# 5. Gaia BP/RP spectra (needs an API token, see below)
ssm download-xp --max-stars 1000
ssm xp-projection                      # the c = P f_lambda matrices
# 6. a tiny end-to-end fit
ssm train --run-name debug --tiny
```

`ssm info` prints what exists on disk, and `ssm smoke-test` runs steps 1–5 on a
handful of stars (useful as a first check after checkout).

## Gaia BP/RP spectra

Gaia DR4 publishes the two low-resolution spectra as a **continuous
representation**: 51 coefficients per band for BP and 55 for RP, with
per-coefficient errors and the coefficient correlation matrix.  `ssm
download-xp` fetches them through the Gaia@AIP data delivery service:

1. a TAP job on `https://gaia.aip.de/tap` that selects the `source_id`s (at most
   **1000 per request**, so the code chunks), then
2. a delivery job on `https://gaia.aip.de/uws/data-delivery` with
   `table_name=xp_continuous_mean_spectrum`, polled as a UWS job.

Output: `data/raw/gaia_xp/gaiadr4.h5` with `source_id`, `bp_coefficients`,
`bp_errors`, `bp_correlations` (and the RP equivalents) plus the bookkeeping
columns.  The correlations arrive packed as the row-major lower triangle and are
squared up on load, so `gaia_xp.coefficient_covariance` returns a full
positive-definite covariance.  Each block is cached in
`data/raw/gaia_xp/<stem>_blocks/` (keyed by the block's own ids) and the raw
VOTables are kept under `data/raw/gaia_xp/<release>/`, so an interrupted run
resumes where it stopped; `--force` re-downloads.

**Two services, one product.**  `--source aip` uses the Gaia@AIP delivery service
(token, above); `--source archive` uses the ESA Gaia Archive (an account, see
below).  Both return the same 27-column continuous representation.  The archive
needs a **DR3 -> DR4 translation** first, because a `source_id` is only unique
within a release: `gaiadr4.dr3_neighbourhood` supplies it, and ids without a
`probable_match` are kept but flagged.  `--source archive` runs the mapping
automatically and stores both `source_id` (DR4) and `dr3_source_id`.

```bash
ssm download-xp --sample 16384 --seed 0        # 16 384 random harmonized stars
ssm download-xp --sample 16384 --shards 4 --shard 0 --block-size 6
ssm merge-xp --pattern 'data/raw/gaia_xp/xp_sample_*_shard*.h5' --out data/raw/gaia_xp/xp_sample_16384.h5
ssm download-parallaxes --ids-file data/raw/gaia_xp/xp_sample_16384_ids.npy
```

**It only asks for what is missing.**  The output file and its per-block caches
are treated as one store: each run compares the requested sources against what is
already there and requests the difference, so an interrupted download resumes by
itself and a later, larger sample only pays for the new stars.  Asking for a set
that is already complete makes no request at all.  `--dry-run` prints the
arithmetic before anything happens:

```console
$ ssm download-xp --sample 16384 --dry-run
stars        : 16384
on disk      : 15241 (in xp_sample_16384.h5)
to fetch     : 1143
```

`--force` throws that away and re-downloads everything.  When the ids in
`--ids-file` are already Gaia DR4 (for example a top-up list taken from an
existing file), add `--ids-are dr4` so they are not run through the DR3 -> DR4
translation.

**Speed, measured.**  The archive serves DR4 XP only through DataLink and costs
**30-60 s per spectrum** (43 s for one star, 143 s for five, a 5-minute gateway
timeout for twenty) whatever the file format or data structure, so 16 384 stars
is a 140-hour job there.  The AIP delivery service returned 20 spectra in ~10 s,
so it is the path to use when it is up.  The account's result space is capped (20
GB), so the client deletes every asynchronous job as soon as it has the rows.

**The token.**  Create one at `https://gaia.aip.de` and keep it **outside the
repository**:

```bash
mkdir -p ~/.config/ssm
printf '%s' 'YOUR_TOKEN' > ~/.config/ssm/aip_token
chmod 600 ~/.config/ssm/aip_token
```

Lookup order: `--token PATH`, then `$AIP_TOKEN`, then
`~/.config/ssm/aip_token`, then `data/secrets/aip_token` (git-ignored as a
safety net).  `ssm download-xp --dry-run` prints the request without sending it.

**When the archive is busy.**  429/502/504 answers are routine around a data
release, but the *jobs* still finish: a gateway timeout while polling is not a
failed query.  The client therefore polls only `<job>/phase` (retrying that one
request), adopts or reuses a job whose ADQL matches instead of resubmitting,
and never abandons a job that may still be running.  Unfinished jobs hold one of
the archive's ten database connections each; when they are all taken every
request is refused with `429 max connections reached: 10`, and

```bash
ssm download-xp --cancel-pending     # abort this account's unfinished jobs
```

drains them before starting.

**The window.**  The stored operators cover 300-1200 nm, but each instrument is
applied only to its useful window (`ModelConfig.xp_range_bp_nm = (330, 680)`,
`xp_range_rp_nm = (600, 1160)`): 128 of 245 columns for BP and 117 for RP.  The
BP trim changes the predicted coefficients by ~3e-4 of their size.  RP is kept
at the wider validated 600-1160 nm range because the GaiaXPy instrument model
has real response in 600-640 nm and beyond 1050 nm; truncating RP to 640-1050
changes smooth-spectrum predictions by 7-16% and visibly distorts the fit (see
`notes/xp_projection_window.md` and `tests/test_xp_range.py`).

**The observable.**  `observables/gaia_xp.py` implements the linear projection
`c = P f_lambda` with a whitening by the coefficient covariance, and the
matrices are now **measured**, not guessed:

```bash
ssm xp-projection            # about a minute, writes data/gaia_xp/
```

That probes GaiaXPy's DR4 simulator (`gaiaxpy.simulator.simulate`, installed
from git; it needs Python >= 3.11) with Cartesian basis vectors on the model's
own wavelength grid, giving one column per model grid point:

* the map is **affine**, `S(f) = P f + b`, with `P` linear to ~1e-9 relative and
  `|b| ~ 1` coefficient unit -- about 1e-8 of a G=15 star's coefficient vector,
  so `b` folds into the per-instrument zero point and `P` is all the likelihood
  needs (`scripts/check_simulator_linearity.py` verifies the three defining
  properties: zero response fails, homogeneity and additivity hold to ~1e-9);
* columns outside the instrument range (310-1000 nm for BP, 580-1200 nm for RP)
  are zero, so `P` has one column per model grid point and no resampling step is
  needed inside the likelihood;
* `tests/test_xp_projection.py` re-simulates random spectra and checks
  `c = P f + b` to better than 1e-6 relative (measured: 5e-9 BP, 1e-8 RP);
* `tests/test_xp_projection_families.py` repeats that check **one test per
  spectral family** -- power laws, blackbodies, reddened blackbodies, sinusoids
  from well sampled to sub-sampled, Gaussian combs, emission spikes, white and
  random-walk noise, Poisson photon noise, spline-random curves and their
  products -- so a failure names the kind of spectrum that broke it:

  ```bash
  pytest tests/test_xp_projection_families.py -v   # 37 families + a brightness scan
  ```

  Measured agreement: 5.8e-9 to 9.1e-9 for every family, and the leftover is the
  same constant vector in each case.

`data/gaia_xp/projection.npz` keeps the grids and matrices;
`P_bp.npy`/`P_rp.npy` are the matrices in the layout the observable loads.  Both
are the **mean of the DR4 instrument-model ensemble**, read straight out of
GaiaXPy (1000 members per photometer) rather than probed through `simulate`; the
stored offsets are therefore zero, because the mean map is exactly linear.  The
Cartesian-basis probe is retained only as the test that pins the two together
(`test_ensemble_mean_matches_the_probe`), where they agree to 1e-15 relative.
See `notes/xp_operator_ensemble.md` for the ensemble itself and what it implies
for the error budget.

## Data flow

### Stage 1 — `prepare-priors`

`data/priors/harmonized_catalog.h5` holds one row per Gaia DR3 source with
`params_est`, `params_cov`, `params_measured` and `params_source`, but **no
positions**.  `ssm prepare-priors`:

1. samples `n_stars` row indices from the catalog;
2. queries GAVO's `gaia.dr3lite` table **in blocks of source ids**
   (`WHERE source_id IN (...)`; 500 ids per query works well);
3. attaches `ra`, `dec`, parallax, and integrated G/BP/RP magnitudes;
4. writes `data/priors/priors.h5` with the floored covariance
   `cov_x + diag(ERROR_FLOORS²)`.

The Gaia Science Archive is down while DR4 is being released, so GAVO is the
default provider.  `ssm.tap` keeps `GAIA_ARCHIVE` and `GAIA_MIRROR` so switching
is a one-line change.

We never query a sky region: a block of training stars is always the driver.
This keeps the volume of a survey download proportional to the training set
rather than to the survey.

### Stage 2 — `prepare <survey>`

For each block of training stars (`registry.SURVEYS`, `--block-size`):

* if the survey table carries a Gaia DR3 id (`SurveySpec.gaia_id_col`), query
  `WHERE source_id IN (...)` and match by id;
* otherwise **upload** the block's `(sid, ra, dec, radius)` table and let the
  service do a positional join:
  `CONTAINS(POINT('ICRS', t.ra, t.dec), CIRCLE('ICRS', p.ra, p.dec, p.radius)) = 1`.

The upload echoes `p.sid`, so the association is already known when the rows
come back; the client only keeps the **nearest** match per star inside the
tolerance, applies the survey's quality cuts, and keeps the photometry in the
catalog's **native space**: flux for a flux catalog, AB magnitude for an AB
catalog, Vega magnitude for a Vega catalog.  Quality cuts judge each *band*
rather than each row, so partial photometry survives (see *Partial photometry
is the norm* below).

Output: `data/training/<survey>/<survey>.h5` with
`star_index, ra, dec, sep_arcsec, value_<band>, error_<band>` and a sidecar
`<survey>.json` (counts, query provenance, reference).  It also writes an
overview figure to `plots/<survey>/overview.png` — sky distribution/density,
sources per band, filter profiles, color–color diagrams, and a
color–absolute-magnitude diagram — which `--no-plots` skips.

### Stage 3 — `download-filters`

For every registered band, `astroquery.svo_fps.SvoFps` fetches the SVO
transmission curve, which is resampled onto the model grid and stored in
`data/filters/filters.h5` together with pivot wavelengths and characteristic
widths.  The model grid is defined by this file: the network emits one number
per filter-bank bin.

### Stage 4 — `build-observations`

`data/observations.h5` contains

* `star/*` — source id, positions, `prior_mean` (4), `prior_cov` (4×4),
  `prior_chol` (4×4 lower Cholesky of the prior precision), parallax and its
  error, a `use_parallax` mask;
* `obs/value`, `obs/error`, `obs/mask` — dense `(n_star, n_band)` arrays in
  each band's native space;
* `bands/*` — the frozen band order, SVO ids, and the native `space`
  (0 flux, 1 AB, 2 Vega) with the `ab_offset` needed to predict Vega
  magnitudes.

Gaia G/BP/RP are attached here directly from the prior table (the same GAVO
query fetched them), so there is no separate Gaia photometry download.

### Stage 5 — `train`

See *Training* below.

## The survey contract

What each survey is, which service serves it, and exactly which flags cut it --
with the measurements behind each choice -- is in
[`notes/data_sources_and_cuts.md`](notes/data_sources_and_cuts.md).  Read that
document before changing a `cuts` or `band_masks` function.  Unfinished work and
the services it is waiting on are tracked in [`TODO.md`](TODO.md).

A new survey is one module in `ssm/surveys/` plus one line in
`ssm/registry.py`.  The module declares a `SurveySpec` and, optionally, `cuts`,
`band_masks` and `band_values`:

```python
SPEC = SurveySpec(
    key="desi",
    label="DESI (DR1)",
    tap_url="https://dc.g-vo.org/tap",
    tap_table="desi_dr1.photometry",
    bands=(BandSpec("g", "BASS/DESI.g", "g_mag", "g_err"), ...),
    ra_col="ra", dec_col="dec",
    gaia_id_col="source_id",       # omit if absent -> positional upload join
    max_separation_arcsec=1.0,
    where="",                      # server-side quality cuts, if any
    extra_columns=("flags_g", "flags_r"),
    reference="DESI Collaboration 2024",
)
```

What the driver guarantees:

* the ADQL is built for you (`prepare.positional_adql` / `gaia_id_adql`);
* the crossmatch, including the nearest-match rule and the separation cut;
* extraction of each band's native observable (`surveys.base.to_band_values`):
  flux, AB magnitude, or Vega magnitude, with the space recorded in the band
  metadata;
* HDF5 output, provenance, and the observation-table join.

What the module must guarantee:

* the band list is in a fixed order and every `svo_id` exists in SVO;
* `cuts(raw, spec)` returns a boolean mask of **rows** to throw away, for
  quality problems that disqualify the object itself (not a star, bad
  astrometry, unusable crowding);
* `band_masks(raw, spec)` returns a boolean mask **per band**, for flags that
  apply to one measurement only.  A band that fails becomes `nan` while the
  other bands of the same row are kept;
* its magnitudes are tagged correctly (AB, or Vega through
  `BandSpec.ab_offset`), so the model can predict in the same space.

### Surveys that do not speak TAP

Three escape hatches cover the real services:

| route | when |
|---|---|
| `gaia_id_col` | the photometry table carries a Gaia DR3 id |
| `gaia_id_from` / `gaia_id_link` | the id lives in a separate crossmatch table (`jplus`, `decaps`) |
| `fetch(client, star_index, ra, dec, spec, force=...)` | the service is not TAP, or several catalogues must be merged (`vvv`, `glimpse`) |

A module that defines `fetch` returns an astropy table with `sid`, `ra`, `dec`
and the columns its `BandSpec`s name; everything after that (association,
quality masks, native space, HDF5, diagnostics) is the generic driver.
`glimpse.py` is the worked example: it queries three catalogues with the
upload join and combines each band with an inverse-variance weighted mean,
inflated by the Birge ratio because the catalogues share IRAC data.

### Partial photometry is the norm

A survey contributes whatever valid measurements it has, band by band.  PS1
*gri* without *zy*, or W1 without W2, is better than nothing, so no row is
discarded because a band is missing or because a flag failed in one band.  The
only row-level rejection after the crossmatch is a row in which *every* band
failed the quality mask, since such a row carries no information.

### Non-detections are measurements

Zero and negative fluxes are not a reason to discard a source.  Near the
detection limit, fluxes scatter around zero, and a value of $-0.8 \pm 1.2$ nJy is
a legitimate constraint on the spectrum.  Quality flags (`ph_qual`,
`flags_unwise`, `fracflux`, the reported uncertainty) are what separate a real,
if faint, measurement from a broken one; the sign of the flux never is.

## The observable contract

Any observable answers one question: *given the underlying spectrum, what is
the whitened residual?*  The spectrum is evaluated **once** per star per
Gauss-Newton iteration and passed to every observable:

```python
@dataclass
class Spectrum:
    ln_f: array      # (n_wave,) model spectrum, evaluated once
    lam: array       # model wavelength grid
    latent: array    # (7,) theta, ln r, ln E, xi
    gp: GlobalParams

def residual(spectrum, data, **static) -> array   # C^{-1/2} (data - prediction)
```

An observable must **never** call the spectral model itself; it only reads
`spectrum.ln_f` (and, for the parallax, `spectrum.latent`).  With ~20 bands plus
XP coefficients and Euclid spectra, recomputing the ResNet per observable would
multiply the cost of every iteration by the number of observables.

The Gauss-Newton solver differentiates the *stacked* residual with
`jax.jacfwd`.  Because every observable shares one `spectrum.ln_f`, forward mode
costs about seven spectrum evaluations per star per iteration (one per latent
dimension), however many observables there are.  A new observable is *one more
concatenated block*:

```python
r = concat([r_phot, r_parallax, r_theta_prior, r_xi_prior])
```

`ssm/latent.py:star_residual` builds the `Spectrum` and stacks the blocks;
`tests/test_latent.py::test_spectrum_evaluated_once` enforces the contract.

Observables that carry a non-diagonal covariance (Gaia XP, Euclid) return
`L (data - prediction)` with `L^T L = C^{-1}`.  The placeholders
`observables/gaia_xp.py` and `observables/euclid.py` describe the intended
implementation; the XP route is to project `spectrum.ln_f` onto the 55 + 55
Hermite coefficients with the GaiaXPy basis functions and to use the archive's
full coefficient covariance.

## Photometric calibration

For a band with response $T(\lambda)$ and pivot wavelength $\lambda_p$,

$$
T'(\lambda) = T(\lambda)\,\exp\!\big[a\,x + c\,x^2\big],
\qquad x = \frac{\lambda - \lambda_p}{\Delta\lambda},
$$

$$
m_\mathrm{AB} = -2.5\log_{10}
  \frac{\int f_\lambda\,T'(\lambda)\,\lambda\,d\lambda}
       {\int T'(\lambda)\,\lambda\,d\lambda}
  \;+\; K(\lambda_p) \;+\; z_b .
$$

The band integral is a weighted sum over the model bins and is evaluated with
`logsumexp` (the spectrum spans ten orders of magnitude between 3000 Å and
5.4 µm, the red edge of WISE W2 and IRAC I2).  `a` and `c` are zero-centered
with narrow priors (0.05 in $\ln T$);
`z_b` is a magnitude zero point with a 0.02 mag prior.  There is deliberately no
constant term in the shape correction: it would be exactly degenerate with
$z_b$.

**Each band's likelihood is evaluated in the space the catalog reports.**
`BandSet.space` (0 flux, 1 AB magnitude, 2 Vega magnitude) and
`BandSet.ab_offset` carry the choice:

* flux catalog (unWISE, DECaPS2): $r_b = (f_{\mathrm{obs}} - f_b)/\sigma_{f,b}$ with
  $f_b$ the band-averaged AB flux in nanomaggies;
* AB catalog (SDSS, Pan-STARRS): $r_b = (m_{\mathrm{obs}} - m_b)/\sigma_m$;
* Vega catalog (2MASS): $m_b$ is shifted by $AB - \mathrm{Vega}$ first.

A flux is well defined at zero and below, so a non-detection in a flux catalog
stays in the likelihood instead of being lost to `log10(<= 0)`.  `z_b` is
always an offset against the AB system, so the learned zero points stay
comparable across surveys.

## Training

The global parameters (network weights, $\ln R_0$, $\Delta\ln R$, per-band
$z_b,a,c$, the parallax zero point) are trained with Adam.  The per-star
parameters $u=(\theta,\ln r,\ln E,\xi)$ are solved with Gauss-Newton.  Both are
interlaced inside every batch:

1. **Per-star solve.**  With the global parameters fixed,
   $A = J^\top J + \lambda\,\mathrm{diag}(\overline{\mathrm{diag}\,J^\top J})$,
   $b = J^\top r$, $\delta = A^{-1}b$, and
   $u \leftarrow u + \tau\,\mathrm{clip}(\delta, \pm\Delta)$.
   `J = ∂r/∂u` is the Jacobian of the *whitened* residual, so `JᵀJ` is already
   the Fisher matrix.  The ridge is diagonal on purpose: a parameter no survey
   constrains has a flat direction, and the ridge sends the step to zero there.
3. **Global step.**  One Adam step on
   $$
   \mathcal{L} = \Big\langle \tfrac12 \textstyle\sum_i r_i^2 \Big\rangle
   + \mathcal{L}_\mathrm{reg},
   $$
   with the per-star values held fixed.

The prior on $\theta$ enters the residual stack as
$\|L^\top(\theta - m)\|^2$ with $LL^\top = C_\mathrm{prior}^{-1}$, and `LL^T`
is precomputed once per star in `dataset.py`.

**A dust-map prior on $E$** (`ssm/dust.py`).  The latent is $\ln E$, but the
prior is a Gaussian *observation of $E$* (near zero extinction a map's error is
as large as its value, so a log-normal would mean nothing):
$\hat E_\mathrm{map} \sim \mathcal N(E/s,\ \sigma^2)$, with the map evaluated at
the star's parallax distance $1/\varpi$.  Each map has its own units, so $s$ (nepers
per native unit) is a learned scale per map, started at $2.742\ln 10/2.5$ per
Bayestar19 unit and at the *measured* ratio to Bayestar19 for the others
(CSFD/Bayestar19 = 0.915 ± 29 % on 11 616 stars).  Three maps, the first valid one
wins:

1. **Bayestar19**: $\varpi/\sigma_\varpi > 10$, inside the footprint, at a distance
   the map flags reliable;
2. **DECaPS** (mean map): the same parallax quality, outside Bayestar19;
3. **CSFD** (total column): the star is above the dust, $|z| > 400$ pc at 2σ, i.e.
   $|\sin b|/(\varpi + 2\sigma_\varpi) > 0.4$ kpc;
4. otherwise no prior, and $E$ is fixed by the star's own data.

```bash
ssm fetch-dustmaps                          # ~9 GB; DECaPS is repacked afterwards (~1.5 h)
ssm dust-priors --observations data/observations_xp318k.h5
```

`dust-priors` writes `dust/{E_hat,E_sigma,E_tier,...}` into the observation file;
`ssm train` reads it when present.  (`ssm` defaults to `data/observations.h5`
unless `$SSM_OBSERVATIONS` or `--observations` says otherwise.)

### Training stages

`ssm train --stage ...` (`ssm.train.STAGES`):

| run tag | stage | per-star parameters | trained | stars |
|---|---|---|---|---|
| `_s1a` | `frozen` | fixed: $\theta$ at the catalog mean, $\ln r = -\ln\varpi$, $E = s\hat E_\mathrm{map}$, $\xi = 0$; no Gauss-Newton | network, $\ln R_0$, dust scales $s$ | high-quality subset |
| `_s1b` | `latent_init` | free (Gauss-Newton only), all priors on; one pass with 8 GN steps per star | nothing global (all global parameters frozen) | high-quality subset |
| `_s1c` | `latent` | free (Gauss-Newton), all priors on | the same plus $\Delta\ln R$; calibration frozen | high-quality subset |
| `_s2a` | `latent_init_all` | free (Gauss-Newton only), all priors on; one pass with 8 GN steps per star | nothing global (all global parameters frozen) | all stars |
| `_s2b` | `full` | free | everything, calibration on its freeze/ramp schedule | all stars |

The high-quality subset (`ssm/subset.py`, after Zhang, Green & Rix 2023) uses
continuous threshold functions rather than three flat cuts:
$\sigma_{T_\mathrm{eff}} < 100\,\mathrm{K} + 0.05\,T_\mathrm{eff}$,
$\sigma_{\log g} < 0.2$, and
$\sigma_{[\mathrm{Fe/H}]} < 0.2 + 0.3\,s((T_\mathrm{eff}-8000)/7000)$ dex,
where $s$ is a clamped smoothstep.  The parallax requirement is
$\varpi/\sigma_\varpi > 10 - 5\,s((T_\mathrm{eff}-8000)/7000)$ for hot stars
and $> 10 - 5\,s(3-\log g)$ for giants, i.e. it relaxes smoothly to a floor of
5 for $T_\mathrm{eff} \ge 15000$ K or $\log g \le 2$, with a clean RUWE and a
dust-map prior still required.  Each stage starts from the previous one with
`--init-from models/<run>`.  The `_s1*` phases use the high-quality subset; the
`_s2*` phases use all stars.

The whole chain runs with `scripts/train_pipeline.py --prefix <name> --observations
<file> --epochs <frozen> <latent> <full>`: five runs (`<name>_s1a`, `_s1b`, `_s1c`, `_s2a`, `_s2b`),
each warm-started from the last, with a warmup + cosine learning-rate schedule per stage
(`lr_schedule="cosine"`) and a checkpoint (`params.npz`, `latents.npz`,
`history.json`, written atomically) at every progress step.  `_s1b` and `_s2a` are
always one epoch with `--s1b-gn-steps` / `--s2a-gn-steps` (default 8) Gauss-Newton
steps per star and no global updates.  The validation split is
a hash of the star's id, so the same stars are held out in every stage.  The
spectrum is regularized by a slope penalty (`smooth_lambda_1` = 1) and a curvature penalty
(`smooth_lambda_2` = 1e-4) on the network's departure from the blackbody
(`smooth_nn_only`), and by penalties on the stellar-type gradient (`smooth_theta_1` =
`smooth_theta_2` = 1); see the notes in `ModelConfig` for the sweeps behind them
(`scripts/ir_penalty_sweep.py`).  The extinction curve has no tie to CCM89 (that only
supplies the starting point): `ln R0` and `dln R` have slope and curvature
penalties, and `dln R` has the L2 penalty `smooth_r_lambda_0` $P_0[\Delta\ln R]$,
where $P_0[f] = (1/L)\int f^2\,d\ln\lambda$ and `smooth_r_lambda_0 = 200` was
calibrated so the initial smooth `dln R` tilt pays about 1.2.  There is no $P_0$ penalty on
`ln R0`.  The physical extinction-shape coordinate is
$\xi = \xi_{\max}\tanh(\xi_{\mathrm{raw}}/\xi_{\max})$ with a Gaussian prior on
`xi_raw`; `xi_max = 3`.

`scripts/extinction_curve_diagnostics.py <run>` says what constrains the learned
extinction curve: the information each observable puts on it, band by band, and which stars
and bands support its sharp features (`ssm/extinction_diagnostics.py`).

### Progress figures

Every `progress_every` steps (and at the end) the run directory gets three figures:

* `progress_{step:06d}.png` (`progress.png` at the end): loss and penalties, the
  second half of the run, the mean deviance of each observable, the model spectra
  against $T_\mathrm{eff}$ and against [Fe/H], and the extinction curve
  $R(\lambda|\xi)$ for nine values of $\xi$ next to CCM89;
* `stars_{step:06d}.png` (`stars.png`): a 4 x 4 grid of fixed stars, four per column, each
  column a selection on the catalog values: `T < 4000 K`, `5000 K < T < 8000 K`,
  `T > 15000 K`, and `E (prior) > 0.5` (nepers: the dust-map value times the scale the
  prior was built with).  Every star has both XP spectra, at least ten bands and
  G < 14.5 (stars above 15 000 K are too rare for a brighter common limit), and is drawn
  pseudorandomly with a fixed seed -- one generator per column -- so the same stars appear
  every time.  Each panel shows the model spectrum in black over the BP and RP spectra
  (inverted with the curvature + slope regularisation of
  `plots/xp_check/bright_*_smooth_m0.png`, with 1-sigma envelopes; RP at 100x the
  default weights, to suppress its oscillations) and every photometric band (a dot, the FWHM,
  the uncertainty).  The XP inversions are solved once, at the start, in double precision
  *inside* a scoped `jax.enable_x64` block -- never as a global switch, which would turn
  the whole run into float64;
* `parameters_{step:06d}.png` (`parameters.png` at the end): a 4 x 4 grid of per-star
  latent diagnostics for the active stage pool: Kiel diagram with prior-density
  contours, 1D histograms of the four stellar parameters and of distance, extinction
  and $\xi$ (with the smooth saturation limits marked), the marginal prior scores
  $(\theta_i-m_i)/\sigma_i$ against $N(0,1)$, 2D densities $(\xi,E)$ and
  $(s_{\log g},s_{\rm parallax})$, the dust-prior $E$ score, and the fraction of the
  pool at each hard latent bound plus the near-saturation fraction of $\xi$.

*Diagnostic:* on a small or under-trained model, $E$ absorbs any spectral-shape
error the network has not yet learned (a blackbody is bluer than a real star, so
the fit reddens it).  A large fitted $E$ therefore usually means the intrinsic
spectrum has not converged, not that the stars are dusty.

Rotation, binarity and other model errors are not handled beyond the Gaussian
likelihood; a Student-t data term is the natural next extension and mirrors the
sister project.

## Conventions and gotchas

* **Flux units.**  `ln f_λ` is the natural log of $f_\lambda$ in
  $10^{-18}\ \mathrm{W\,m^{-2}\,nm^{-1}}$.  In cgs that is
  $10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$.  `filters.ab_magnitude`
  converts between the two and is unit-tested against a flat spectrum.
* **Photometry stays native.**  Each band's likelihood is Gaussian in the
  space its catalog reports: flux (nanomaggies), AB magnitude, or Vega
  magnitude.  `obs/space` and `bands/ab_offset` record the choice; the learned
  zero point is always an offset against the AB system.
* **$E$ is in nepers, not magnitudes.**  $A = E R$ is a log-flux attenuation.
  A factor of $1/0.921$ converts an $E$ at 5500 Å to a $V$-band magnitude, but
  no such conversion is applied anywhere: the model is defined in log flux.
* **The model grid is owned by the filter bank.**  `train` and `predict` build
  their `WavelengthGrid` from `filters.h5`, not from `ModelConfig`, so a change
  to `n_wave` (default 512 points over 3000–54000 Å, R ≈ 177) or to
  `resolving_power` requires rebuilding the filters **and** the XP projection
  (`ssm download-filters`, `ssm xp-projection`, with the same grid flags).  The
  W2/I2 curves lose < 1e-4 of their weight to the 5.4 µm limit.  The previous
  874-point (R = 300, 55000 Å) grid is kept as
  `data/filters/filters_grid874.h5` and `data/gaia_xp/grid874/`.
* **Unmeasured parameters.**  The harmonized catalog stores unmeasured axes with
  $\sigma = 10^9$; after adding `ERROR_FLOORS` the prior precision is ~1e-18,
  so they drop out of the quadratic form without a mask.
* **Caching.**  TAP queries are cached by hash of service + ADQL + upload
  contents.  A failed run cannot silently change the training set; use
  `--force` to refetch.
* **Band order.**  Never reorder `registry.all_bands()`; the band index is a
  column index in `observations.h5`.

## Current status

Working end to end:

* prior sample + Gaia positions/parallax/photometry (GAVO, block queries),
  optionally enriched with Galactic-plane stars (`--n-plane`);
* SVO filter bank (40 bands over 3000–54000 Å, i.e. 0.3–5.4 µm, 512 points);
* SDSS, Pan-STARRS1, 2MASS, unWISE, J-PLUS DR4, DECaPS2, VVV and GLIMPSE
  preparation, with the Gaia-id, Gaia-crossmatch-join, upload-join and
  non-TAP (VizieR ASU) routes, and a diagnostic overview figure per survey;
* joint observation table and the intrinsic-spectrum network;
* Gauss-Newton per-star solve and the interlaced Adam trainer;
* `predict` for a set of stellar parameters.

Not yet implemented:

* Euclid NISP spectra (`observables/euclid.py`);
* checkpoint/resume and multi-GPU sharding;
* posterior sampling / error propagation through the Fisher matrix.

Known data limitations, in the order they will bite:

* **VVV** (VizieR II/376) is a *variability-selected* catalogue of merged
  detections; the VizieR TAP service has been unreachable from this machine, so
  the module uses the ASU endpoint of the Harvard mirror with one cached cone
  search per star.  Only plane stars are queried, and the bright end is
  saturated, so a sample of bright spectroscopic stars matches only a handful.
* **GLIMPSE** carries only the 3.6 and 4.5 µm channels: the 5.8 and 8.0 µm
  channels are far shallower and are absent for almost every bright source
  (3 of 105 matched stars had 8.0 µm), so they were dropped.
* **DECaPS2** and **J-PLUS** cover the southern and northern sky respectively,
  so each sees a few dozen of the 338 stars.

## Environment

Python 3.9, JAX 0.4.30 on CPU by default.  The machine has an A100; install
`jax[cuda12]` to use it (the code is device-agnostic).  TensorFlow is not used:
JAX gives cheap forward-mode Jacobians of a 7-parameter latent and
`vmap` over star blocks, which is exactly what the Gauss-Newton step needs.

## References

* Green, Rix, Tschesche, Finkbeiner, Zucker, Schlafly, Rybizki, Rix (2021),
  *Data-Driven Stellar Models*, ApJ 907, 57.  arXiv:2006.16258.
* Zhang, Green & Rix (2023), *Parameters of 220 million stars from Gaia BP/RP
  spectra*, MNRAS 524, 1855.  arXiv:2303.03420.
* Zhang & Green (2025), *Three-dimensional maps of the interstellar dust
  extinction curve within the Milky Way galaxy*, Science 387, 1209.
  arXiv:2407.14594.
