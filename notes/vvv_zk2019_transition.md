# Switching VVV to Zhang & Kainulainen (2019)

Implementation plan for replacing the WFAU aperture photometry of VVV DR4.2
(VizieR `II/376`) with the PSF photometry of Zhang & Kainulainen (2019, A&A
632, A85; arXiv:1910.08384).

**Status: shelved.** The catalogue exists but cannot be downloaded right now —
see [Access](#2-access). This document is written so that the switch can be made
in one sitting once the data are on disk. Everything here was verified against
the published ReadMe, the paper, and the live VizieR service on 2026-12-05/06.

---

## 1. Why switch

Z&K ran DaoPHOT PSF fitting on the **stacked** VVV images (all epochs combined)
rather than fitting individual epochs and averaging aperture magnitudes as WFAU
does. Consequences, from the paper:

* 5σ limiting magnitudes ≈ 20.8 / 19.5 / 18.7 (J/H/Ks) for high-reliability
  sources, depending on crowding — on average **~1 mag deeper** than the DoPHOT
  catalogue previously released by the VVV collaboration.
* **Fewer spurious detections** than the previous release, and the authors state
  the catalogue is "beneficial especially for science goals that require high
  limiting magnitudes", i.e. fields with relatively uniform source density.
* 926 M sources; ~10 % are flagged as possible spurious detections (5–27 % per
  tile), leaving 853 M after flag removal.

For a spectroscopic training set this matters in a specific way: our VVV band
errors enter the likelihood, so a catalogue whose errors are *systematically
underestimated in crowded fields* (the WFAU aperture magnitudes, whose errors
assume isolated sources) produces over-confident VVV constraints. PSF fitting on
stacks is the better measurement of the same photons.

Note that the known weakness of `pStar` (CLASS_STAR) at the faint end — the
current cut — simply disappears: Z&K do not use shape classification at all,
they use magnitude-error relations (see §4).

---

## 2. Access

**The catalogue is not a queryable VizieR table.** `-meta=1` on `J/A+A/632/A85`
lists exactly one table:

| column | meaning |
| --- | --- |
| `recno` | VizieR record number |
| `RAJ2000`, `DEJ2000` | tile centre |
| `GLON`, `GLAT` | tile centre, galactic |
| `NRows` | rows in that tile's FITS table |
| `FitsName` | e.g. `b201.fit`, in subdirectory `fitstab` |
| `DataName` | e.g. `b201.dat`, in subdirectory `tab` |

348 rows = 348 tiles of ~1.5 × 1.1 deg². Any query of the form
`-source=J/A+A/632/A85/b201` fails with *"Table 'b201' does not exist"*: the
photometry is distributed as **files**, not as tables.

The files live in the CDS FTP tree `pub/cats/J/A+A/632/A85/{fitstab,tab}/` and
are not mirrored anywhere we can reach (2026-12: CDS offline after a security
incident; China-VO mirrors `ReadMe` + `list.dat` only and returns HTTP 403 on
`fitstab/`; CfA has a 40 KB `j.tar` manifest; NAO Japan / IUCAA / HIA / AstCam /
INASAN unreachable; FTP port 21 blocked).

Volume: 926 M rows × ~29 columns ≈ **120 GB** for the FITS set. Disk has room;
a coordinate-restricted subset is much smaller.

**Tooling already written:** `scripts/fetch_vvv_zk.py`

```bash
python scripts/fetch_vvv_zk.py probe      # which mirrors serve fitstab/ ?
python scripts/fetch_vvv_zk.py plan       # 348 tiles, row counts, size estimate
python scripts/fetch_vvv_zk.py download --workers 6
python scripts/fetch_vvv_zk.py download --coords stars.csv   # subset by sky position
```

It probes every mirror with a 1-byte range request on a real tile (so it never
starts a 120 GB pull against a mirror that only has the ReadMe), resumes
`.part` files with HTTP `Range`, verifies sizes, and writes
`data/raw/vvv_zk/fitstab/<tile>.fit`. Pass `--mirror <name>` to force one.

---

## 3. Contents of one tile

29 columns per row:

* `RAJ2000`, `DEJ2000` — 70 mas rms astrometry (paper §4.1), well inside our
  1 arcsec association radius.
* Per band `{J,H,Ks}`:
  * `{J,H,Ks}_mag_VISTA` — magnitude in the **VISTA** system
  * `{J,H,Ks}_mag_2MASS` — the same star transformed to the **2MASS** system
  * `{J,H,Ks}_err` — magnitude error
  * `{J,H,Ks}_niter` — DaoPHOT iterations
  * `{J,H,Ks}_sharpness` — DaoPHOT sharpness
  * `{J,H,Ks}_chi` — DaoPHOT χ
* Nine flag columns, all 0/1:
  `JJ_flag`, `HH_flag`, `KsKs_flag`, `JH_flag`, `JKs_flag`, `HJ_flag`,
  `HKs_flag`, `KsJ_flag`, `KsH_flag`.

**Every source has all three bands.** The catalogue only contains sources
detected in J, H *and* Ks, so there is no "band present / absent" logic — unlike
every other survey in `ssm/surveys/`.

**Use `*_mag_VISTA`.** Our filter bank is `Paranal/VISTA.J/H/Ks`
(`ssm/surveys/vvv.py`), and the VISTA-system magnitudes are the direct output of
the fit; the 2MASS-system columns are a colour transformation of it.

### Flag semantics

Each flag is defined by a magnitude-error relation: Z&K fit

$$\sigma_{m_1}(m_2) = a + \exp(b\, m_2 - c)$$

to the scatter of `err_1` as a function of `m_2`, and set the flag when the
source lies more than 3σ above that relation. Only the three **diagonal**
relations (`JJ`, `HH`, `KsKs`) are actually fitted; the six cross flags copy the
corresponding threshold, so `JH_flag` and `HJ_flag` are two names for the same
decision boundary applied to a different error.

Z&K's own conservative definition of "spurious" is **any of the nine set**. They
explicitly note that users may prefer to use only the three diagonal flags.

---

## 4. Cuts

Recommended, per band $b \in \{J, H, K_s\}$:

1. **All flags involving $b$ are zero** — the diagonal flag `bb` plus the four
   cross flags pairing $b$ with each of the other two bands. This is exactly
   Zucker et al.'s rule: *"no source is flagged as spurious in any
   magnitude-error relation using that band"*, which is also the per-band
   philosophy of this project (a band is judged on its own measurement).
2. **`err_b < 0.15` mag.** This is the deliberate deviation from Zucker et al.,
   who use 0.05 mag for VVV/2MASS/unWISE because those uncertainties "may be
   underestimated" (by a factor of two or more in extreme crowding). 0.15 mag is
   a middle ground that keeps faint-but-usable stars.

Do **not** cut on `chi` or `sharpness` to begin with. Both are fit diagnostics
whose distributions have not been characterised for this catalogue; add them only
if the colour-colour analysis (§7) shows residual junk after the flag cuts.

Also worth deciding at implementation time: whether to take Z&K's stricter
**any-of-nine** rule instead. It is a row-level cut, so it disqualifies the star
from all three bands rather than one; measure the cost on our own stars before
choosing.

---

## 5. Bright-end caveat: duplicated 2MASS photometry

For sources brighter than

| region | J | H | Ks |
| --- | --- | --- | --- |
| disk tiles | 13.8 | 12.8 | 12.8 |
| bulge tiles | 13.0 | 11.8 | 11.8 |

Z&K **replace** the VVV magnitudes with 2MASS photometry (saturated in the VVV
stacks). Those rows therefore duplicate our 2MASS band exactly.

This is not merely redundant: our per-band covariance is diagonal, so the model
would count one 2MASS measurement twice and derive a √2 too-small error. The
thresholds also differ between disk and bulge tiles, so the population is not
even identifiable from magnitude alone.

Options, in order of preference:

1. **Drop the VVV band** for affected stars, per band (J, H, Ks judged
   separately, consistent with project principles). This requires knowing
   whether the tile is disk or bulge — the `glat`/`glon` of the tile centre from
   `list.dat` identifies it (`|b| < 2` and `|l| < 10` ⇒ bulge).
2. Keep the band and record the duplication so `ssm/dataset.py` can drop the
   2MASS counterpart instead.
3. Keep both and document the correlation as a modelling error. Not recommended:
   it biases the fit on the brightest stars, which carry the most weight.

Whichever is chosen, note it in `notes/data_sources_and_cuts.md`.

---

## 6. Matching, done locally

There is no server-side crossmatch: all 348 tiles are on disk, so the
association is a local operation and can be made far more efficient than the
current per-star cone search.

Recommended algorithm:

1. Read `data/raw/vvv_zk/list.dat` (cached by the fetch script) → 348 tile
   centres.
2. For every star in the training catalogue, assign the **nearest tile centre**.
   Tiles are 1.5 × 1.1 deg², so the nearest centre is correct except within a
   few arcmin of a corner; keep the two nearest centres and fall back to the
   second when the first yields no counterpart inside the match radius.
3. Process **one tile at a time**: open the FITS table with
   `astropy.table.Table.read(..., memmap=True)`, build a `cKDTree` on its
   (RA·cos δ, Dec), query all stars assigned to that tile at 1 arcsec, and keep
   the nearest neighbour. Memory is then one tile (~1.2–1.6 M rows × 29 columns,
   ≈ 150–250 MB), not the whole catalogue.
4. Emit the same long-format rows the other surveys emit (`sid`, `ra`, `dec`,
   `sep`, then one row per band) so `ssm.prepare` needs no changes.

Caching: cache per **tile**, not per star. The current module caches one FITS
file per star (`data/interim/vizier/<sha1>.fits`), which for 318 k stars is
318 k small files and 1 query per star; per-tile caching removes both the
network traffic and the 0.1 arcmin cone-radius constraint that exists only
because ASU truncates crowded answers at `-out.max`.

Expected yield: the current `II/376` run matches ~? stars inside the footprint;
the Z&K catalogue is deeper, so the matched fraction should rise. Record the
number per band as the acceptance check.

---

## 7. Validation

Before adopting the module, run the same colour-colour check that
`scripts/vvv_cc_analysis.py` performs on DR4.2:

1. Build `J-H` vs `H-Ks` from `*_mag_VISTA` for a sample of tiles.
2. Compare the off-locus fraction and the locus width against the 2MASS diagram
   of the same stars. Expect the Z&K diagram to be visibly tighter than the
   DR4.2 one; if it is not, the flag cuts are wrong.
3. Cross-check against DR4.2 for bright, uncrowded stars
   (Ks < 14, `err < 0.05`): `*_mag_VISTA` and `Ks1ap3` should agree to a few
   hundredths of a magnitude. A systematic offset is a zero-point issue, not a
   cut issue.

---

## 8. Code changes

1. **`ssm/surveys/vvv.py`** — rewrite `fetch()`. Keep `SPEC.key = "vvv"`,
   `SPEC.label`, and the three `BandSpec`s (`Paranal/VISTA.J/H/Ks`): `key` and
   band names are baked into existing `.h5` files and checkpoints, and
   `registry.SURVEYS` / `registry.all_bands()` are frozen (append, never
   insert). Only the data behind them changes.
2. **AB–Vega offsets.** The module currently reuses the 2MASS offsets
   (0.91 / 1.39 / 1.85) on the grounds that VISTA's filters were designed to
   match 2MASS. That is an approximation. With a Z&K switch, recompute from the
   SVO VISTA JHKs curves; the difference is a few hundredths of a magnitude and
   will otherwise show up as a small zero-point step between the DR4.2 and Z&K
   datasets.
3. **`band_masks(raw, spec)`** — implement §4 as a per-band mask, mirroring
   `ssm/surveys/sdss.py`: assert the flag columns exist, return
   `{band: (err_b < 0.15) & (flag_bb == 0) & (flag_bx == 0 for x != b)}`.
4. **`extra_columns`** — carry the nine flags plus the three errors, so the
   masks are reproducible from the stored table and a later re-cut needs no
   refetch (this is the lesson from the current dataset, which had to be
   re-downloaded because the flag columns were not stored).
5. **`CONE_ARCMIN` / `MAX_ROWS` / `_parse_tsv` / `_cache_path`** all disappear
   with the ASU path.
6. **Tests** — `tests/test_surveys.py`: a synthetic tile exercising the per-band
   flag logic (a source flagged only in `JH` must lose J and H but keep Ks), the
   `err < 0.15` boundary, and the bright-end duplication rule if implemented.

---

## 9. Documentation to update

* `notes/data_sources_and_cuts.md` — replace the VVV section (currently "we are
  probably not using the best VVV catalogue … to be revisited") with the Z&K
  source, the flag rule, the error cut, and the bright-end decision.
* `notes/data_sources.md` — the connection notes for `II/376`/ASU stay relevant
  for other surveys; add the local-file route for VVV.
* `TODO.md` — remove the entry.
* `README.md` — no change beyond the existing pointer to the cuts document.

---

## 10. Effort

Roughly half a day once the files are on disk:

| step | estimate |
| --- | --- |
| download + verify (120 GB, or a footprint subset) | hours, unattended |
| local matcher + per-tile cache | 2–3 h |
| per-band masks + tests | 1–2 h |
| validation plots and comparison to DR4.2 | 1 h |
| docs | 1 h |
