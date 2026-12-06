# Data sources and their quirks

Everything below was verified from this machine in December 2026.  The Gaia
Science Archive was down for the DR4 release, so GAVO is the default Gaia
provider.

**The quality cuts each survey is subjected to are documented separately, with
the evidence behind them, in [`data_sources_and_cuts.md`](data_sources_and_cuts.md).**
This file is only about reaching the services.

## Gaia

| purpose | service | table | notes |
|---|---|---|---|
| positions, parallax, G/BP/RP | `https://dc.g-vo.org/tap` | `gaia.dr3lite` | default |
| same, if GAVO fails | `https://gaia.aip.de/tap` | `gaiadr3.gaia_source` | full archive mirror |
| the archive itself | `https://gea.esac.esa.int/tap-server/tap` | `gaiadr3.gaia_source` | down during DR4 release |

* Query **by blocks of source ids**, never by sky region:
  `WHERE source_id IN (...)` with 500 ids takes ~4 s and returns ~99% of them.
* Spatial `WHERE ra BETWEEN ... AND dec BETWEEN ...` queries time out even for
  one square degree on GAVO's copy.
* `gaia.dr3lite` has `phot_*_mean_flux_over_error`, from which
  `sigma_mag = 1.0857 / snr`; it has no `phot_*_mean_flux` columns.

## SDSS

* `https://dc.g-vo.org/tap`, table `sdssdr16.main`.
* Scalar `u,g,r,i,z` + `err_*` (model magnitudes); ADQL cannot index the
  `psfmags` array.
* **Do not add a `WHERE` clause to the geometric join.**  With
  `WHERE t.mode=1 AND t.class=6` the query becomes a full scan and times out;
  without it the upload join returns in ~1 s.  The same cuts run client-side in
  `surveys/sdss.py:cuts`.

## Pan-STARRS1

* Official PS1 DR2 from MAST, table `dbo.MeanObjectView` (mean PSF magnitudes),
  reachable at the Catalogs API `catalogs.mast.stsci.edu` and, for TAP, at
  `https://mast.stsci.edu/vo-tap/api/v0.1/ps1dr2`.
* MAST's PS1 **TAP** endpoint does not accept `TAP_UPLOAD` tables ("Unknown
  table TAP_UPLOAD.<name>"), caps a cone at 0.25 deg, and its sync path is a
  GET, so long queries fail with "414 Request-URI Too Large".
* Positions therefore go up through the Catalogs **crossmatch upload**
  endpoint (`/panstarrs/dr2/mean/crossmatch/upload.csv`, form fields `file`,
  `resolve`, `radius`, `header`, `columns`).  It was returning HTTP 500 in
  December 2026, so `panstarrs.fetch` falls back to one cached cone per star.
* **Numeric nulls are `-999`, not NaN.**
* The table carries no Gaia id, so the positional path is used.
* GAVO's `gps1.main` (the previous source) is a blind Gaia x PS1 crossmatch with
  **no quality columns**, which is why it was dropped.

## 2MASS

* `https://irsa.ipac.caltech.edu/TAP`, table `fp_psc`.
* Vega magnitudes (`j_m`, `h_m`, `k_m`) with `*_cmsig`; AB offsets
  J+0.91, H+1.39, Ks+1.85.
* `ph_qual` is a 3-character string (`'AAB'`), one letter per band in JHK
  order, so it is indexed per band in `surveys/twomass.py:band_masks`; a J
  detection with an H upper limit keeps J.  Only A/B/C are accepted (see the
  cuts document); the letters already encode the S/N, so `*_snr` is no longer
  queried.

## unWISE

* `https://irsa.ipac.caltech.edu/TAP`, table `unwise_2019`
  (Schlafly, Meisner & Green 2019).
* **Not AllWISE.**  Fluxes are **Vega** nanomaggies, rescaled to AB on the way
  in (2.699 mag for W1, 3.339 mag for W2), and they stay in flux space: the
  likelihood for W1/W2 is Gaussian in flux, so non-detections (flux <= 0)
  remain valid measurements.
* `flags_unwise_1/2`, `fracflux_1/2`, `rchi2_1/2` and `nm_1/2` exist and carry
  the cuts.  `qf` is a continuous pixel fraction, not a flag: do not test it
  for equality.
* `primary` is a reserved word in IRSA's ADQL parser: selecting
  `t.primary AS primary` fails with `Invalid or unsupported ADQL query string`.
  The `qf_*`, `nm_*` and `fracflux_*` flags are used instead, per band, in
  `surveys/unwise.py:band_masks`.
* The join returns ~1.1 rows per star and takes ~20 s for 300 stars.

## Quality cuts: rows versus bands

Two hooks, with strictly different scope:

* `cuts(raw, spec)` returns a **row** mask: the object itself is unusable (not
  a star, bad astrometry, too crowded).  Everything is thrown away at once.
* `band_masks(raw, spec)` returns a **band** mask: this measurement is unusable
  but the others are fine.  The failing band becomes `nan`.

The driver (`prepare.prepare_survey`) keeps a row as long as one band
survives (`surveys.base.any_band_valid`) and picks the nearest match among
rows that have usable photometry.  Measured effect on the 300-star sample:
2MASS 256 -> 275 stars and 768 -> 804 band measurements; unWISE 301 -> 307
stars and 602 -> 608 measurements.

Never cut on `flux > 0`: a negative flux is a measurement, and the flags
(`qf`, `fracflux`, `ph_qual`, the reported sigma) are what reject broken
photometry.

## J-PLUS (DR4)

* `https://archive.cefca.es/catalogues/vo/tap/jplus-dr4`, table
  `jplus.MagABDualObj`.  DR4 (Nov 2025) supersedes DR3 at the same URL shape.
* The 12 magnitudes are **array columns** (`mag_auto`, `mag_err_auto`, `flags`,
  `mask_flags`, 12 wide).  ADQL cannot index an array, so the vectors are
  selected whole and sliced client-side with `BandSpec.mag_index`; the order is
  frozen in `jplus.Filter` (filter_id 1..12 → rSDSS, gSDSS, iSDSS, zSDSS,
  uJAVA, J0378, J0395, J0410, J0430, J0515, J0660, J0861).
* The Gaia DR3 id lives in `jplus.xmatch_gaia_dr3`, joined on
  `(tile_id, number)`; hence `gaia_id_from`/`gaia_id_link` in `SurveySpec`.
* `flags` is the SExtractor bitmask (per band): bits 1/4/8/16 (neighbour or bad
  pixels, saturation, truncation, incomplete aperture) reject the band, bit 2
  (deblended) is accepted.

## DECaPS2

* `https://datalab.noirlab.edu/tap`, table `decaps_dr2.object` (Saydjari+ 2023).
* **TAP uploads are broken there.**  Any inline upload (VOTable from pyvo, a
  form field, a file part) fails with `failed to read table ... Content is not
  allowed in prolog.` -- and it fails identically for an empty file and for a
  file of plain text, i.e. the content is never parsed.  `pyvo`'s
  `submit_job(query, uploads={...})` therefore ends in phase ERROR.
* Route used instead: the pre-computed 1.5 arcsec crossmatch
  `gaia_dr3.x1p5__gaia_source__decaps_dr2__object`, filtered by `id1 IN (...)`
  and joined to the photometry on `obj_id`.  Same block-of-ids idea as the
  Gaia-id route, a handful of rows per query.
* Fluxes are **maggies** (1 maggy = 3631 Jy), verified against `mean_mag_*`;
  `BandSpec.flux_scale = 1e9` converts to nanomaggies.
* `err_*` is the uncertainty of the *mean* flux, so the matched pair is
  `mean_*` +- `err_*`.
* Data Lab's job-status endpoint takes longer than pyvo's 10 s poll timeout, so
  `ssm/tap.py` raises `DEFAULT_JOB_POLL_TIMEOUT` before submitting.

## VVV

* VizieR **II/376/vvv4** (Minniti+ 2023, DR4.2) -- note `vvv4`, not `vvv1`.
* The VizieR TAP service (`tapvizier.cds.unistra.fr`) has been unreachable from
  this machine for the whole session, as are WFAU/VSA and every VizieR mirror
  except `vizier.cfa.harvard.edu`, and CDS returns "Page unavailable" for
  `asu-tsv`.  So the module uses the ASU/TSV endpoint of the Harvard mirror,
  one cached cone search per star (`data/interim/vizier/`).
* ASU quirks, all learned the hard way:
  - `-c` wants `RA±DEC` **concatenated without a space** (`-c=266.211-23.627`);
    a space or `%20` returns an empty answer.
  - `PriOrSec` is not selectable: adding it silently empties the answer.  Use
    `Prim` (1 = primary detection) to drop tile-seam duplicates.
  - Keep `-c.rm` **small** (0.1 arcmin).  The server caps the answer at
    `-out.max` rows in index order, so a 1 arcmin cone in a crowded field is
    truncated before it reaches the star: the true 0.14 arcsec counterpart was
    missing from a 100-row answer.
* Only the footprint is queried (`|b| < 2.5`, `-65 < Dec < -17`, `173 < RA <
  282`); the rest of the sample would only produce empty queries.
* Vega magnitudes (VISTA JHKs), AB-Vega offsets taken from 2MASS since the
  filters were designed to match.

## GLIMPSE

* IRSA TAP, three catalogues with the same columns: `glimpse360c` (full plane),
  `glimpse3d_v1cat_tbl` (inner Galaxy, deeper), `deepglimpsec` (selected
  fields, deepest).
* Merged, not stacked: per band the measurements are combined with an
  inverse-variance weighted mean, inflated by the Birge ratio
  `sqrt(max(1, chi2/(n-1)))` because the catalogues are reductions of
  overlapping IRAC data.  A band measured once passes through unchanged.
* Per-band quality: `sn_* >= 5` and `m* >= 2` (number of detections).  The SQF
  bitmask is only documented by reference and is not decoded.
* The magnitude error column is `d3_6m` / `d4_5m`.
* Only 3.6 and 4.5 um are used: the 5.8 and 8.0 um channels are much shallower
  and are missing for almost every bright source (3 of 105 matched stars had
  8.0 um), so keeping them only added two nearly empty bands.

## Gaia BP/RP spectra (Gaia@AIP)

* Token: `~/.config/ssm/aip_token` (or `$AIP_TOKEN`), sent as
  `Authorization: Token <token>`.  Never commit it; `data/secrets/` is ignored
  as a fallback location.
* Two services, in sequence:
  1. TAP `https://gaia.aip.de/tap` — any query returning a `source_id` column,
     at most **1000 ids per request**;
  2. UWS `https://gaia.aip.de/uws/data-delivery` — `POST job_id=<TAP job id>`
     with `table_name=xp_continuous_mean_spectrum`, then poll the returned job
     URL (`pyvo.dal.AsyncTAPJob`) and `fetch_result()`.
* `datalink/links` is **not** the data path: it returns documentation and
  auxiliary links.  POSTing a query there gives 405, and the DR3-era
  "POST query -> JSON link" flow no longer exists.
* The delivered product is the continuous representation: for each band
  `{bp,rp}_coefficients`, `{bp,rp}_coefficient_errors`,
  `{bp,rp}_coefficient_correlations`, plus `*_n_relevant_bases`,
  `*_chi_squared`, `basis_function_id` and `spec_proc_flag`.  There are no
  sampled-flux columns unless the delivery is asked for a different structure.
* Delivered widths (DR4, 2026-12): **BP 51 coefficients, RP 55**.  Read the
  width off the data; do not assume 55 for both.
* `{bp,rp}_coefficient_correlations` is **packed**, not a full matrix: the flat
  list is the row-major lower triangle below the unit diagonal, so it has
  `n(n-1)/2` values (1275 for BP, 1485 for RP).  Unpacking it that way and then
  symmetrising gives positive-definite covariances for every star in the pilot
  block; the upper-triangle reading does not.  `gaia_xp._unpack_correlations`
  does this, accepting a full `n**2` block too.
* The columns arrive as VOTable **variable-length arrays**, which astropy reads
  as an object column of masked arrays; `np.asarray(col, dtype=float)` raises
  `ValueError: setting an array element with a sequence`.
* `C = diag(sigma) corr diag(sigma)`; `gaia_xp.coefficient_covariance` builds it.
* Around a release the service is overloaded: 429/502/504 are routine.
  **The jobs themselves succeed** — a 504 on `GET /tap/async/<id>` is a gateway
  time-out while polling, not a failed query.  Consequences, all now handled:
  - poll only `<job>/phase` and retry that one request; never resubmit a job
    that may be running;
  - after a failed submission, look for the job in `/tap/async` (its `query`
    parameter is in the job document) and adopt it;
  - reuse an already `COMPLETED` job with the identical ADQL instead of
    resubmitting (`tap_query` does this automatically).
* Leftover `PENDING`/`EXECUTING` jobs each hold one of the server's **ten**
  database connections.  Once they are all taken every request is refused with
  `429 max connections reached: 10`, including `GET /tap/capabilities`'s
  siblings.  `ssm download-xp --cancel-pending` aborts them (`POST <job>/phase`
  with `PHASE=ABORT`).
* Timing on a healthy service: TAP job ~30 s end to end, delivery job ~10-15 s
  for 20 spectra (1.3 MB), so a 1000-star block is minutes.

## The XP forward operator (GaiaXPy's DR4 simulator)

`gaiaxpy.simulator.simulate` (GaiaXPy 3, **Python >= 3.11**, installed from
`git+https://github.com/gaia-dpci/GaiaXPy.git`) maps a sampled energy flux in
W m^-2 nm^-1 to the 51 BP / 55 RP DR4 coefficients.

* Input grid: any strictly increasing array in **300-1200 nm** (nm, not
  Angstrom).  The simulator rebins onto fixed 1 nm grids, BP 310-1000 nm and
  RP 580-1200 nm, with a trapezoidal bin average.
* The map is **affine**, verified by `scripts/check_simulator_linearity.py`:
  - zero response **fails**: `S(0) = b`, `|b| = 0.71` (BP) / `1.00` (RP);
  - homogeneity holds to 4e-9 (BP) / 8e-9 (RP), additivity to 3e-9 / 5e-9;
  - the faint end (flux < 1e-1 of a G~15 star) drifts to 1.5e-5 because
    `anti_correct_data` subtracts a correction **binned by magnitude**.
  So `S(f) = P f + b`, with `P e_j = S(e_j) - S(0)` and `b` ~1e-8 of a real
  coefficient vector.
* The cheap way to get `P` is the basis probe in `ssm/xp_projection.py`
  (`ssm xp-projection`): 416 model-grid points for the default R=300 grid,
  about 70 s, cached per chunk in `data/gaia_xp/probe_cache/`.
* Cost note: a `simulate` call reloads the instrument ensemble (~4 s), so pass
  many spectra per call; each additional spectrum is a couple of matvecs.

## Filters
* `astroquery.svo_fps.SvoFps`, IDs like `PAN-STARRS/PS1.g`, `SLOAN/SDSS.u`,
  `2MASS/2MASS.J`, `WISE/WISE.W1`, `OOJ/JPLUS.J0395`, `CTIO/DECam.g`,
  `Paranal/VISTA.J`, `Spitzer/IRAC.I1`, `GAIA/GAIA3.G` (case-sensitive;
  lowercase `PanSTARRS/PS1.g` is not found, and J-PLUS lives under `OAJ/`, not
  `J-PLUS/`).
* The grid must reach **5.5 um**: WISE W2 (4.6 um) and IRAC I2 (4.5 um) have
  transmission out to ~5.4 um, and any band whose curve does not overlap the
  grid is silently dropped with "filter has no overlap with the model grid"
  (this is how 5.5 um was noticed to be too short when IRAC I4 was included).

## TAP table uploads

The syntax that works on both GAVO and IRSA is the comma join with an explicit
`= 1`:

```sql
SELECT p.sid AS sid, t.ra AS ra, t.dec AS dec
FROM <table> AS t, TAP_UPLOAD.<name> AS p
WHERE CONTAINS(POINT('ICRS', t.ra, t.dec),
               CIRCLE('ICRS', p.ra, p.dec, p.radius)) = 1
```

IRSA also requires at most one geometric constraint per query, so any additional
selection must be a plain SQL constraint (and, on GAVO, must not force a scan --
see SDSS above).

Uploads are sent as VOTables by `pyvo`; the `sid` column comes back unchanged,
so the association needs no second crossmatch.

## Caching

`ssm.tap.TAPClient` writes one FITS file per hash of service + ADQL + upload
contents under `data/interim/tap/`.  TAP returns variable-length strings
(`ph_qual`) that astropy cannot write; `_fits_safe` converts them to fixed-width
bytes.
