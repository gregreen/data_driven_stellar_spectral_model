# Data sources and quality cuts

What we download, what we reject, and why.  This complements
[`data_sources.md`](data_sources.md), which covers the *connection* quirks of
each service (reserved words, timeouts, which column is spatially indexed).
This document covers the **cuts**.

The rules below are enforced in `ssm/surveys/<survey>.py`, so a fresh
`ssm prepare <survey>` reproduces them exactly.  Nothing here needs a second
pass over the data.

## Principles

1. **Judge a measurement, not a row.**  A survey contributes the bands it has.
   PS1 *gri* without *zy*, or W1 without W2, still constrains a spectrum.  A
   per-band veto is `band_masks(raw, spec) -> {band: keep}`; a row-level veto
   is `cuts(raw, spec) -> keep`, and is reserved for problems that disqualify
   the object itself (not a star, extended, bad astrometry).

   Per band means per band: a quantity that exists once per measurement (SDSS
   `flags[:, k]`, 2MASS `ph_qual[k]`, GLIMPSE `m3_6` versus `m4_5`) is never
   aggregated into one number for the star.
2. **Prefer flags that say *this flux is wrong* over flags that say *some pixel
   was flagged*.**  The SDSS investigation below is the worked example: two
   bits did essentially all the work, and the obvious "bad pixel" bits cost
   half the sample for no benefit.
3. **Beware continuous quantities tested for equality.**  Several catalogues
   call something a "quality factor" and report it as a fraction in [0, 1].
   `qf == 1.0` is an exact float comparison that silently discards good data.
   This mistake was made twice here (unWISE `qf`, PS1 `QfPerfect`) before being
   caught by looking at the actual values.
4. **Beware null sentinels.**  PS1 writes `-999`, not NaN.  A test like
   `err < 0.2` then *accepts* a missing measurement, so every numeric test
   needs an explicit guard.
5. **Verify cuts against an independent survey where possible.**  The SDSS cuts
   were derived by comparing colours to Pan-STARRS; the same stars in two
   surveys make the artefacts obvious.

## Summary

| survey | service / table | row cut (`cuts`) | per-band cut (`band_masks`) |
|---|---|---|---|
| **SDSS DR16** | GAVO `sdssdr16.main` | `mode==1 & class==6 & clean==1` | `flags` bits `SATURATED`, `BADSKY`, `PSF_FLUX_INTERP` |
| **Pan-STARRS1 DR2** | MAST `dbo.MeanObjectView` | — | `flags` bits `SECF_STAR_FEW`, `SECF_STAR_POOR`, `SECF_USE_SYNTH`, `SECF_OBJ_EXT` all clear; `QfPerfect >= 0.85`, `err < 0.2`, `mag > -900` |
| **2MASS** | IRSA `fp_psc` | `gal_contam == 0` | `ph_qual` letter in `{A,B,C}` |
| **unWISE** | IRSA `unwise_2019` | — | `flags_unwise == 0`, `fracflux > 0.5`, `rchi2 < 5`, `nm > 0` |
| **DECaPS2** | NOIRLab `decaps_dr2.object` | — | `nmag_cflux_ok > 0`, `fracflux_avg > 0.75`, magnitude error `< 0.1` |
| **J-PLUS DR4** | CEFCA `jplus.MagABDualObj` | `class_star > 0.5` | SExtractor `flags` bits 1, 4, 8, 16 all clear; `mask_flags == 0` |
| **GLIMPSE** | IRSA `glimpse360c` + 3D + Deep | Galactic-plane footprint only | `sn >= 5` (no detection-count cut) |
| **VVV** | VizieR ASU `II/376` (DR4.2) | — | `pstar > 0.5`, `prim == 1`; per band `mag > BRIGHT_LIMIT` (J 12.0, H 13.0, Ks 12.5) and `err < 0.15` |
| **Gaia** | ESA TAP `gaiadr4.gaia_source` | — | G: finite mag, `flux_over_error > 0`; BP/RP: the same **and** `ipd_frac_multi_peak <= 10 %` |

## SDSS DR16

The `flags` column is **five words wide, one per filter**.  It is not
`photo_flags`, which is a single object-level word: asking for that throws away
the only information that says *which* band is broken.

Bit numbers follow the `PhotoFlags` enum as listed in GAVO's note on the
column.  That numbering was confirmed against the data: `CANONICAL_BAND` (bit
52) is set in the `r` word and nowhere else.

We keep three bits:

| bit | name | why |
|---|---|---|
| 18 | `SATURATED` | the flux is wrong, not merely imprecise |
| 22 | `BADSKY` | the local sky is unusable |
| 47 | `PSF_FLUX_INTERP` | >20% of the PSF flux comes from interpolated pixels |

Deliberately **excluded**:

* **Every Petrosian and radial-profile bit** — `NOPROFILE` (7), `NOPETRO` (8),
  `MANYPETRO` (9), `NOPETRO_BIG` (10), `MANYR50` (13), `MANYR90` (14),
  `BAD_RADIAL` (15), `INCOMPLETE_PROFILE` (16), `PETROFAINT` (23),
  `TOO_LARGE` (24).  They describe a fit we do not use; vetoing them discards
  good photometry because the Petrosian radius was awkward.
* **Object-level bits** (`BRIGHT`, `EDGE`, `BLENDED`, `CHILD`, `NOSTOKES`,
  `BAD_COUNTS_ERROR`, ...).  This table stores them identically in all five
  words, so they cannot discriminate between bands; the row-level `clean` cut
  covers them.
* **`INTERP` (17) and `COSMIC_RAY` (12)**, despite being enriched in the
  artefact.  Adding them removed the last few percent of the artefact but cut
  the stellar locus from 95% to 54% of its stars.

### Evidence

Comparing SDSS to PS1 for the 73,093 stars in both: where the two disagree on
`r-i` by more than 0.3 mag, the band word carries `SATURATED` 96.5% of the time
and `PSF_FLUX_INTERP` 97.1%, against 0.3% and 1.6% for stars that agree.

The effect on the `g-r` vs `r-i` diagram, measured on the 232k training sample:

| | off-locus cloud | stellar locus |
|---|---|---|
| before | 1,871 (2.90%) | 37,062 |
| after | 7 (0.01%) | 35,067 |

Per-band cost: `u` 2.6%, `g` 1.7%, `r` 0%, `i` 7.5%, `z` 1.5%.  `i` pays the
most, which is expected: it saturates first.

**A signal-to-noise cut does not help here.**  The stars in the artefact cloud
have median S/N 245 in `r`; not one of them is below S/N 3.  They are the
brightest stars in the sample, and the problem is saturation, not noise.

## Pan-STARRS1 DR2

Official PS1 DR2 at MAST, `MeanObjectView`, mean PSF magnitudes.  This replaced
GAVO's `gps1.main`, a blind Gaia x PS1 crossmatch that carries **no quality
columns at all**, so every per-band flag PS1 measures was being discarded.  The
official catalogue is also the better long-term source once the training set
includes stars without a Gaia counterpart.

Per band, following Green et al. (2021) §3.2 — exclude photometry flagged as
unphotometric, saturated or containing bad pixels:

| criterion | meaning |
|---|---|
| `flags & 0x00000001` (`SECF_STAR_FEW`) | too few measurements; the release says to skip |
| `flags & 0x00000002` (`SECF_STAR_POOR`) | poor measurement; release says to skip |
| `flags & 0x00000004` (`SECF_USE_SYNTH`) | *synthetic* magnitude, i.e. not measured in this band — PS1's form of "unphotometric" |
| `flags & 0x01000000` (`SECF_OBJ_EXT`) | extended in this band |
| `QfPerfect >= 0.85` | PSF-weighted fraction of unmasked pixels |
| `err < 0.2` | uncertainty limit |
| `mag > -900` | PS1's null sentinel is `-999`, not NaN |

`QfPerfect` is continuous: a clean bright star reads 0.9995–0.9998 and **0.0%**
of rows are exactly 1.0, so an equality test rejects the entire catalogue.
That mistake was made and caught here.

Note the epoch difference: PS1's mean epoch is 2010–2014 and Gaia DR4 is ~2016,
so a high-proper-motion star can sit most of an arcsecond from its Gaia
position.  Propagating Gaia proper motions before the final run would tighten
the match.

**The `training_xp318k` dataset does not get these cuts.**  It was built while
the MAST crossmatch endpoint was down, so `scripts/reuse_panstarrs_gavo.py`
copied the earlier GAVO table instead: 151,412 stars, with only the old
row-level `d_ps1 < 0.5` / `n_obsps1 > 1` cut baked in and **no per-band
quality veto at all**.  PS1 is therefore the one survey in that dataset whose
bands have not been vetted; expect more PS1 colour outliers than for the other
surveys, and re-prepare it once MAST is healthy.

## 2MASS

The **high-reliability** subset, which is what Green et al. (2021) use:

* `ph_qual` letter in `{A, B, C}`.  A/B/C already encode S/N ≥ 10 / 7 / 5, so
  no separate S/N cut is needed.  **`D` is excluded**, and it is the one that
  matters: `D` means "S/N ≥ 3 **or** confused".
* `gal_contam == 0`: the point source is not inside the boundary of a known
  extended source, where its photometry is contaminated by structured emission.

`ph_qual` is a 3-character string in JHK order, so it is indexed per band; a
solid J detection is kept when H is only an upper limit.

## unWISE

Following Green et al. (2021) §3.2, per band:

* `flags_unwise == 0` — none of the bright-star mask bits (core and wings,
  diffraction spike, ghost, first and second latent, circular halo,
  **saturated**).  This is the bit that matters in the plane and it was
  previously not tested at all.
* `fracflux > 0.5` — at least half the PSF flux belongs to the object.
* `rchi2 < 5` — the single-epoch measurements agree with the mean.
* `nm > 0` — the pixel has coverage (a coverage guard, not a quality cut).

**`qf` is not used.**  It is a continuous PSF-weighted pixel fraction in [0, 1]
("good detections close to one"), not a categorical flag; testing `qf == 1.0`
is the exact-float trap from above, and only 90% of detections are exactly 1.0.

**Flux scale.**  unWISE reports **Vega** nanomaggies.  Each flux is rescaled by
`10**(-0.4 * offset)` (2.699 mag for W1, 3.339 mag for W2) so that what we store
is AB.  Without it every W1/W2 magnitude is labelled AB while being Vega.

## DECaPS2

Following arXiv:2503.02657, on the **CloudCovErr-corrected** `cflux`
photometry (the full background covariance is modelled, which gives better
errors where the background is structured), per band:

* `nmag_cflux_ok > 0` — an "OK" detection in at least one epoch;
* `fracflux_avg > 0.75` — at least 75% of the PSF-weighted flux at the star's
  position comes from the star, not its neighbours;
* magnitude error `< 0.1`, i.e. flux S/N > 10.86.

The detection count is deliberately **not** cut hard: much of DECaPS2 was
observed only once per band, so requiring several epochs would remove most of
the survey.  `nmag_cflux_ok > 0` is the intended one-epoch rule.

## J-PLUS DR4

* Per band: SExtractor `flags` bits `1|4|8|16` clear and `mask_flags == 0`.
* Row level: `class_star > 0.5`.  `class_star` is a single score per object, not
  per band, so it cannot discriminate between bands.  The threshold matches the
  `pstar > 0.5` used for VVV; since the sample is already matched to Gaia stars
  this is a safety net, not the primary star/galaxy separation.

## GLIMPSE

Per band: `sn >= 5`, and **no cut on the number of detections** (the `m`
columns are not even queried).

`sn` is measured on the coadd and is therefore weak: in `glimpse360c` the
median 3.6 µm S/N is 14.9 at 15–16 mag and still 10.3 at 16–17 mag.  So this is
a permissive cut, and that is a deliberate choice.

The detection count was examined and rejected as a criterion.  On 20,000
`glimpse360c` rows, `ndet >= 1` holds for **100%** of catalogue sources at every
magnitude, and `ndet >= 2` for 99.98% — so a cut at two removes about four stars
in twenty thousand and buys nothing.  A cut at three would remove 11% of the
3.6 µm and 17% of the 4.5 µm measurements overall (15%/37% at 16–17 mag), which
is a real cost for no clear gain.  Faint sources are instead confirmed by the
requirement that the final sample be detected in several independent surveys,
so a marginal single-survey detection is not a concern here.

Note that this applies to *each band separately*: had there been a count cut it
would have been applied to `m3_6` and `m4_5` independently, never to their sum.

A hard faint magnitude limit was considered and rejected: the three merged
catalogues (`deepglimpsec`, `glimpse3d_v1cat_tbl`, `glimpse360c`) have very
different depths, so a single limit would discard genuine detections in the
deep fields.

Only the 3.6 and 4.5 µm channels are used.  The 5.8 and 8.0 µm channels are
much shallower and absent for almost every source in a bright-star sample.

## VVV

VizieR `II/376` **is** the standard DR4.2 catalogue (Minniti et al. 2023: *"VISTA
Variable in the Via Lactea Survey (VVV) DR4.2"*), so no catalogue change was
needed.  What changed is the cut.

`pstar > 0.5` and `prim == 1` are kept (object-level, hence the same for every
band), and two per-band tests are added:

* `mag > BRIGHT_LIMIT[band]`, with limits **J 12.0, H 13.0, Ks 12.5**;
* `err < 0.15` mag.

### Evidence

DR4.2 holds two independent photometric passes per band (`J1ap3`/`J2ap3`, from
MJD ~55 250-55 900 and ~56 750-57 300).  Both behave identically; the module
uses pass 1.

**Saturation is the dominant defect, and nothing flags it.**  Comparing VVV
with 2MASS *for the same stars* (`scripts/vvv_cc_analysis.py`), the VVV
magnitudes are systematically too faint at the bright end, by an amount that
grows with brightness while the quoted errors stay at millimagnitudes:

| 2MASS mag bin | J offset | H offset | Ks offset |
|---|---|---|---|
| 9-10 | +1.74 | +1.95 | +1.27 |
| 10-11 | +0.84 | +1.02 | +0.57 |
| 11-12 | +0.23 | +0.47 | +0.18 |
| 12-13 | +0.01 | +0.15 | +0.05 |
| 13-14 | -0.03 | +0.06 | +0.02 |
| 14-16 | -0.04 | +0.03 | +0.00 |

In colours that is a systematic **J-H too blue by 0.23 mag and H-Ks too red by
0.14 mag** (medians over the matched sample), with 77 % of stars at Ks < 10
disagreeing with 2MASS by more than 0.15 mag, against 6 % at Ks 13-14.  The
median VVV error at Ks < 12 is 2-3 mmag.  Half of a Gaia-XP-selected sample
sits in this regime, so an unbounded VVV band is worse than no VVV band: a
precise, wrong measurement with 2 mmag error dominates the fit.

**`ppErrBits` does not help.**  The single-bit contrast over 200 000 rows shows
no bit that marks the artefact; every bit's incidence is flat with magnitude.
The most informative bit is the *baseline* one, 4 (value 16), whose presence
means the measurement is **cleaner** (off-locus 19 % with it, 28 % without in
J).  Bit 22 (4 194 304) carries a small penalty (+4.6 % off-locus in all three
bands at once, i.e. it is a row-level condition), and bits 7 (128), 12 (4 096)
and 23 (8 388 608) are inert.  There is nothing worth cutting on.

Nor does `pStar` carry the burden: on the colour-colour plane `pStar > 0.5`
keeps 77 % of colour-complete rows and moves the off-locus fraction from 23.2 %
to 21.6 %.  It is retained because it is cheap and the sample is stellar anyway,
not because it removes contamination.

The limits above are where the median offset falls below ~0.05 mag, i.e. the
measured saturation turnoff, and they come out in the physical order for VIRCAM
(H faintest, Ks brightest).  With `pStar`, `Prim`, the brightness limit and the
error cap together, the off-locus fraction of a position-sampled DR4.2 sample
drops from 23.2 % to 13.3 % at 44 % retention.

The cost on a Gaia-XP-selected sample is large but lands exactly where the
measurements are wrong: of 3 579 stars with a VVV counterpart, 2 756 keep usable
photometry and the per-band counts become J 2 703, H 1 247, Ks 1 381.  H loses
the most because our stars are bright in H (12-13), precisely where VVV H is
0.15-0.5 mag too faint.  Nothing is lost in practice: 2MASS observes the same
three filters for the same stars, and is the correct measurement there.

### Known follow-up

A better catalogue exists -- Zhang & Kainulainen (2019) PSF photometry, ~1 mag
deeper with fewer spurious detections -- and does not have this problem.  It is
blocked on the CDS outage; see
[`vvv_zk2019_transition.md`](vvv_zk2019_transition.md) and `TODO.md`.

The AB-Vega offsets are still the 2MASS ones (0.91/1.39/1.85), justified by the
filters having been designed to match 2MASS.  Recomputing them from the SVO
VISTA curves is a small, outstanding refinement.

## Gaia

**DR4**, from the ESA archive (`gaiadr4.gaia_source`), fetched by `source_id`
through :mod:`ssm.surveys.gaia_phot_astrometry`.  Until 2026-12-06 the pipeline
took parallaxes and G/BP/RP from **DR3** (GAVO `gaia.dr3lite`) while using DR4 XP
spectra; see [`gaia_dr4_migration.md`](gaia_dr4_migration.md).

The three bands are judged individually, and **BP/RP are cut hard** because they
are built from slitless spectra:

* G: finite magnitude and `phot_g_mean_flux_over_error > 0`.
* BP, RP: the same, and `ipd_frac_multi_peak <= 10 %`.  Overlapping windows blend
the dispersers, and a blended BP-RP is a *wrong* colour rather than a noisy one.

Magnitude errors come from the flux signal-to-noise ratio, since Gaia reports no
magnitude error.

### Parallax: no signal-to-noise cut

The parallax is an observable, and the model is a likelihood, so a noisy or
slightly negative value is used as measured -- it is weighted by its own error.
Only a **failed astrometric solution** is rejected: `ruwe > 1.4`.  A positivity
test or a `parallax/parallax_error` cut would be a prior applied to the data, and
the old rule (S/N > 5) discarded 74,000 stars, including every negative value.
`astrometric_excess_noise` is fetched and stored but not used in the cut.

## Deliberately not done

* **No cut on a band's uncertainty.**  Green et al. treat any band with
  σ > 0.2 mag as unobserved; we do not.  The per-band flag masks are the only
  guard, so a formally precise but wrong measurement still enters the fit.
  This is the most likely remaining source of photometric outliers, and the
  natural place to add it is `ssm/dataset.py:fill`, next to the existing error
  floor.
* **No SNR cut on SDSS**, for the reason given above.
* **No cut on the number of DECaPS2 epochs**, for the reason given above.
* **No detection-count cut on GLIMPSE**, for the reason given above.

Note that a photometric **error floor is** applied, but downstream of the
survey modules: `ssm/dataset.py` adds 0.01 mag (or 1% of the flux) in quadrature
to every band's uncertainty when it assembles the observation table, so a
catalogue that quotes a nearly zero uncertainty cannot claim infinite weight.
That is a noise floor, not a quality cut, which is why it does not live here.

## Operational notes

These are transient service conditions, not design decisions:

* **MAST's PS1 crossmatch endpoint** (`.../panstarrs/dr2/mean/crossmatch/upload.csv`)
  returns HTTP 500 for every documented calling convention, while the rest of
  that API is healthy.  `panstarrs.fetch` therefore falls back automatically to
  one cached cone query per star (≈10 queries/s with 8 threads).  It will switch
  back to one upload request per 2,000 stars as soon as the endpoint works.
* **NOIRLab's TAP service** (DECaPS2) was returning a Postgres cast error on
  plain cone searches, which is why the module goes through the Gaia crossmatch
  table.  An async run also died partway with `502 Bad Gateway`; the service
  recovered on 2026-12-06 and the run resumed from its cached blocks (9 831 of
  318 290 stars matched).
* MAST's PS1 **TAP** endpoint does not accept `TAP_UPLOAD` tables at all, caps a
  cone at 0.25°, and uses a GET-based sync path (hence "414 Request-URI Too
  Large" on long queries).  This is why the Catalogs crossmatch API exists.

## References

* Ahumada et al. 2020, ApJS 249, 3 — SDSS DR16.
* Chambers et al. 2016, arXiv:1612.05560; Flewelling et al. 2020, ApJS 251, 7 —
  PS1 DR2.  Flag meanings: PS1 *Object Flags* / *Detection Flags* pages at MAST.
* Skrutskie et al. 2006, AJ 131, 1163 — 2MASS; explanatory supplement for
  `ph_qual`.
* Schlafly, Meisner & Green 2019, ApJ 886, 100 — unWISE.
* Saydjari et al. 2023, ApJS 264, 28 and arXiv:2503.02657 — DECaPS2.
* Cenarro et al. 2019, A&A 622, A176 — J-PLUS.
* Churchwell et al. 2009, PASP 121, 213 — GLIMPSE.
* Green, Rix, Tschesche, Finkbeiner, Zucker, Schlafly & Rybizki 2021,
  ApJ 907, 57 (arXiv:2006.16258) — the source of the 2MASS, PS1 and unWISE cuts.
