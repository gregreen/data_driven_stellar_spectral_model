# Gaia: moving astrometry and broad-band photometry to DR4

The dataset is built on **Gaia DR4 XP spectra**, but until 2026-12-06 it took its
*parallaxes* and its *G/BP/RP magnitudes* from **DR3**, through GAVO's
`gaia.dr3lite`.  Gaia was also the only survey with no module: `registry`
declared a hard-coded `GAIA_BANDS` block (SVO ids `GAIA/GAIA3.*`) and
`dataset.py` filled those three bands straight out of the priors table, which is
why it had no `cuts`, no `band_masks`, and no stored quality columns.

This note records the replacement: **`ssm/surveys/gaia_phot_astrometry.py`** owns
everything Gaia, and the priors module keeps only positions.

NOTE: Never use the `WHERE source_id in (...)` pattern. This pattern is strictly verboten,
      as it produces very slow queries. Use TAP uploads instead.

## Decisions

| question | decision |
|---|---|
| Which passbands in SVO? | SVO publishes `GAIA/GAIA4.G/Gbp/Grp`, so those are used. `filters/filters.h5` must be rebuilt. |
| Parallax quality cut | **Only `ruwe > 1.4`.** No S/N cut, no `parallax > 0` test. |
| `astrometric_excess_noise` | Fetched and stored, **not** used in the cut yet. |
| BP/RP blending | Aggressive cut on `ipd_frac_multi_peak` (> 10 % vetoes BP and RP; G unaffected). |

### Why no S/N or positivity cut on the parallax

The model works in likelihood space.  A noisy or slightly negative parallax is a
legitimate measurement and the Gaussian likelihood already weights it by its own
error; discarding it is a **prior**, and it biases the distance distribution of
the faint half of the sample.  Previously the rule was
`parallax > 0 and parallax/parallax_error > 5`, which silently threw away 74,000
stars (24 % of the sample) and every negative value.

The only thing that disqualifies a parallax is a *failed astrometric solution*:
`ruwe > 1.4` means the single-star model does not describe the source (unseen
companion, confusion in a crowded field), so the number is not a parallax of this
star.  A missing RUWE does not veto a finite parallax — reject only on evidence.

### Why BP/RP get an aggressive blending cut

G, BP and RP are all extracted from the same slitless windows, but G integrates a
narrow band while BP/RP disperse the light, so overlapping windows blend the
spectra and corrupt the colour.  `ipd_frac_multi_peak` is the fraction of windows
flagged with more than one peak.  A blended BP−RP is a **wrong** colour rather
than a noisy one, and a wrong colour pulls much harder on the extinction fit than
a missing band costs, so the threshold is deliberately tight (10 %).  G is
judged only on its own S/N.

Cuts, per band:

| band | rule |
|---|---|
| G | finite magnitude, `phot_g_mean_flux_over_error > 0` |
| BP, RP | the same, **and** `ipd_frac_multi_peak <= 10 %` |

Magnitude errors are derived from the flux signal-to-noise ratio
($\sigma_m = 2.5/\ln 10 \cdot \sigma_f/f$), because Gaia reports no magnitude
error column.

## How it is wired

* The survey table carries the star's own `source_id`, so
  `SurveySpec.gaia_id_col = "source_id"` makes the generic driver query and associates
  on the id (separation 0). DR4 does not use the same source IDs as DR3, so caution
  is required here!
  `data/raw/gaia_xp/dr3_to_dr4.npz` remains for the exceptions.
* `SurveySpec.module` (new field) names the implementing file, because the survey
  key stays `gaia` while the file is `gaia_phot_astrometry.py`.
* `gaia.SPEC` is **appended** to `registry.SURVEYS`.  Its bands were already last
  in `all_bands()` (after `GAIA_BANDS`), so the frozen band order is unchanged
  and existing `star_index` values in the other surveys' tables stay valid.
* `prepare.py` now **stores `extra_columns`** in the prepared table.  Without
  that, `_apply_band_masks` could never re-apply a module's cuts to the overview
  figure, and the parallax could not be reconstructed from the table.
* `dataset.py` reads the parallax from the prepared Gaia survey
  (`gaia_phot_astrometry.parallax`) instead of from the priors, and the
  `GAIA_FIELDS` special case is gone — Gaia goes through the same
  `for spec in registry.SURVEYS` loop as everything else.
* `ssm/priors.py` queries **DR4** for `source_id, ra, dec` only.  No DR3 quantity
  remains anywhere in the pipeline.

## Rebuild required

```bash
export SSM_PRIORS=data/priors/priors_xp318k.h5
export SSM_TRAINING_DIR=data/training_xp318k
export SSM_OBSERVATIONS=data/observations_xp318k.h5

.venv/bin/python -u scripts/build_xp_priors.py --out "$SSM_PRIORS" --force
.venv/bin/ssm prepare gaia
.venv/bin/ssm build-observations --force
.venv/bin/ssm download-filters       # GAIA4 passbands changed the filter file
```

The priors rebuild is safe for the other surveys: the id list is
`sorted(unique(ids))`, so `star_index` does not move.  Verify anyway —
`np.array_equal(new["source_id"], old["source_id"])`.

## Verification

Expected once the run completes:

* G ≈ 318,284 stars, BP/RP a few hundred fewer (unchanged availability).
* `use_parallax` rises from **244,862** to roughly **313,000**: everything with a
  measured parallax except sources with `ruwe > 1.4`.
* `star/parallax` now contains negative values; that is intended.

## Open items

* `astrometric_excess_noise` is stored but unused — decide whether it should join
  the RUWE veto.
* The 10 % blending threshold was chosen before seeing the data; check the
  BP−RP distribution of the rejected stars once the table exists.
* `filters/filters.h5` must be rebuilt for the GAIA4 curves before any training
  run; there are no trained checkpoints yet, so nothing is invalidated.
