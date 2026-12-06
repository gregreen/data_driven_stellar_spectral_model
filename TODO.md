# TODO

Open ends in this project, grouped by what is blocking them.  Each entry says
what is missing, why it is missing, and what the next concrete action is.

Cut decisions themselves live in [`notes/data_sources_and_cuts.md`](notes/data_sources_and_cuts.md);
this file only tracks what is *not* finished.

## Blocked on an external service

### VVV: switch to the Zhang & Kainulainen (2019) PSF catalogue

*Status: shelved until CDS is reachable again.*

Z&K 2019 (A&A 632, A85; arXiv:1910.08384) is a better VVV catalogue than the
WFAU aperture photometry we use now: DaoPHOT PSF fitting on stacked deep
images, ~1 mag deeper, fewer spurious detections, better in crowded fields.
We decided to adopt it; we cannot download it.

**Why it is blocked.** VizieR registers only the 348-row tile list for
`J/A+A/632/A85`.  The 926 M rows live in `fitstab/*.fit` (348 per-tile FITS
tables) inside the CDS FTP tree, and CDS is offline after a security incident.
Every mirror we can reach mirrors only `ReadMe` + `list.dat`: China-VO
(`vizier.china-vo.org`, `data.bao.ac.cn`) returns HTTP 403 for `fitstab/` and
`tab/`, CfA carries a 40 KB `j.tar` manifest only, and NAO Japan / IUCAA / HIA /
AstCam / INASAN are unreachable from this network.  FTP (port 21) is blocked
outright.

**Next action.** Run `scripts/fetch_vvv_zk.py probe`; when a mirror reports
`FITS` rather than `fitstab/b201.fit HTTP 403`, run
`scripts/fetch_vvv_zk.py download --coords …`.  Implementation detail, including
the column mapping, the flag semantics, the bright-end 2MASS substitution and
the matching strategy, is in
[`notes/vvv_zk2019_transition.md`](notes/vvv_zk2019_transition.md).

### DECaPS2 for the 318k training set

*Status: done 2026-12-06 -- 9 831 of 318 290 stars matched, 7 000-9 100 per band.*

The first full run died at block 67/160 with `502 Server Error` from
`datalab.noirlab.edu/tap/async`.  Earlier the same service had rejected plain
cone searches with a Postgres cast error, which is why the module uses the Gaia
crossmatch table instead.  The service recovered and the run resumed from its
cached blocks:

```bash
export SSM_PRIORS=data/priors/priors_xp318k.h5 SSM_TRAINING_DIR=data/training_xp318k
.venv/bin/ssm prepare decaps --block-size 2000
.venv/bin/ssm build-observations --force      # re-assemble after it finishes
```

Note that `ssm prepare <survey>` silently falls back to the *default* priors
file (3,246 stars) if `SSM_PRIORS` is not exported — this is easy to do by
accident and produces a plausible-looking but useless table.

### Pan-STARRS1 crossmatch endpoint

*Status: degraded upstream; the code copes.*

MAST's `.../panstarrs/dr2/mean/crossmatch/upload.csv` returns HTTP 500 for
every documented calling convention, so `panstarrs.fetch` uses one cached cone
query per star.  The GAVO table on disk is currently reused via
`scripts/reuse_panstarrs_gavo.py`, which means **PS1 enters the 318k set with no
per-band quality flags**.  Re-run `ssm prepare panstarrs` once the endpoint is
back.

## Cuts still to decide

### VVV DR4.2 quality cuts

*Status: done 2026-12-06; one refinement outstanding.*

The colour-colour analysis (`scripts/vvv_cc_analysis.py`, plots in
`plots/vvv/`) found that the junk is a **saturated bright end**, not a flagged
population: VVV reads up to 2 mag too faint for stars brighter than
J≈12.0/H≈13.0/Ks≈12.5 while quoting millimagnitude errors, and no `ppErrBits`
bit marks it.  `ssm/surveys/vvv.py` now applies a per-band `BRIGHT_LIMIT` plus
`err < 0.15`; see `notes/data_sources_and_cuts.md`.

Outstanding refinement: the AB–Vega offsets are still borrowed from 2MASS
(0.91/1.39/1.85).  Recompute them from the SVO VISTA JHKs curves and check
whether the small residual `+0.05` mag offset in H at faint magnitudes (visible
in the same analysis) disappears.

### Gaia DR4 astrometry — done

*Resolved 2026-12-06.*  Gaia now has a real module,
`ssm/surveys/gaia_phot_astrometry.py`, which fetches DR4 parallaxes, G/BP/RP and
the astrometric flags (RUWE, `astrometric_excess_noise`, `ipd_frac_multi_peak`).
The priors module no longer touches Gaia except for positions.  See
[`notes/gaia_dr4_migration.md`](notes/gaia_dr4_migration.md).

Left open: whether `astrometric_excess_noise` should join the RUWE veto, whether
the 10 % BP/RP blending threshold is right once the BP-RP distribution has been
looked at, and rebuilding `filters/filters.h5` for the GAIA4 passbands.

### Spectroscopic modules: Gaia XP, SPHEREx, Euclid

*Not started.*  Gaia XP is currently a first-class *observable*
(`ssm/observables/gaia_xp.py`), not a survey module, and it has no quality cuts.
The plan is to give each low-resolution spectroscopic source its own module under
`ssm/surveys/` -- `gaia_xp.py` first, then `spherEx.py` and `euclid.py` -- each
owns its downloading and its cuts, in the same style as
`gaia_phot_astrometry.py`.  At least three independent low-resolution spectra
would then cross-calibrate each other.

### σ > 0.2 mag means "unobserved"

Green et al. treat a band with σ > 0.2 mag as unobserved; we do not.  The
per-band flag masks are the only guard, so a formally precise but wrong
measurement still enters the fit.  This is the most likely remaining source of
photometric outliers, and the natural place to add it is `ssm/dataset.py:fill`,
next to the existing 0.01 mag error floor.

## Data bookkeeping

### SDSS `flags` for the whole DR16 catalogue

`scripts/sdss_flags.py` and `scripts/sdss_stripe_flags.py` fetch per-band
`flags` for the 232k set and for the full catalogue respectively
(`data/interim/sdss_flags/`).  The 232k fetch joined 64,479 of 70,479 matched
stars into the spurious-artefact analysis that produced the current two-flag
cut; the catalogue-wide run was started for a wider stratification but its
completion was never confirmed.

### DECaPS2 association has a `dec > -20` hole

*Status: open, discovered 2026-12-06 while reconciling the two DECaPS runs.*

Both the xp232k and xp318k DECaPS tables agree with each other but match **0.0 %**
of stars with `dec > -20` and `|b| < 10` (11 581 stars in the 318k set), against
59-77 % at `dec < -20`:

| dec range (`|b|<10`) | stars | match |
|---|---|---|
| +0 … +10 | 5 449 | 0.0 % |
| −10 … 0 | 4 120 | 0.0 % |
| −20 … −10 | 2 012 | 0.7 % |
| −30 … −20 | 3 355 | 59.2 % |
| −45 … −30 | 2 937 | 76.9 % |
| −90 … −45 | 7 342 | 72.7 % |

A 0.5° box query on `decaps_dr2.object` at l=+20, b=0 (dec −11.5) *does* return
objects, and the same box at l=+5 (dec −24.6) does too, so DECaPS covers at least
part of the "0 %" region.  That points at the association rather than at survey
coverage — most likely the `gaia_dr3.x1p5__gaia_source__decaps_dr2__object`
crossmatch table, which the module relies on because Data Lab rejects TAP
uploads.

Next step: check a handful of `dec > -20` stars individually (crossmatch row
versus a 30 arcsec positional cone).  If the crossmatch table is the problem, add
a per-star cone fallback in `ssm/surveys/decaps.py`, in the same spirit as the
PS1 module.  Until then any DECaPS result in that part of the plane is missing,
not empty.

### Non-detections and the error floor

Worth re-reading once the 318k set is final: whether the 0.01 mag error floor in
`ssm/dataset.py` is the right scale for the bright stars, now that most bands
come from catalogues whose own errors are already floor-free.
