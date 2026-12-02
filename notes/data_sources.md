# Data sources and their quirks

Everything below was verified from this machine in December 2026.  The Gaia
Science Archive was down for the DR4 release, so GAVO is the default Gaia
provider.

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

* `https://dc.g-vo.org/tap`, table `gps1.main` (Gaia x PS1 value-added table).
* Spatially indexed on `(ra, dec)` (Gaia positions), **not** on
  `(ra_ps1, dec_ps1)`; joining on the latter times out.  `d_ps1` carries the
  PS1-Gaia offset and is cut client-side.
* No Gaia id column, so the positional upload path is used.
* There is no reachable PS1 DR2 TAP service; when one appears (MAST), swapping
  it in means changing only `SPEC`.

## 2MASS

* `https://irsa.ipac.caltech.edu/TAP`, table `fp_psc`.
* Vega magnitudes (`j_m`, `h_m`, `k_m`) with `*_cmsig`; AB offsets
  J+0.91, H+1.39, Ks+1.85.
* `ph_qual` is a 3-character string (`'AAB'`), one letter per band in JHK
  order, so it is indexed per band in `surveys/twomass.py:band_masks`; a J
  detection with an H upper limit keeps J.
* `j_snr`, `h_snr`, `k_snr` exist and are applied per band (> 3).

## unWISE

* `https://irsa.ipac.caltech.edu/TAP`, table `unwise_2019`
  (Schlafly, Meisner & Green 2019).
* **Not AllWISE.**  Fluxes are nanomaggies (AB), and they stay in flux space:
  the likelihood for W1/W2 is Gaussian in flux, so non-detections (flux <= 0)
  remain valid measurements.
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

## Filters

* `astroquery.svo_fps.SvoFps`, IDs like `PAN-STARRS/PS1.g`, `SLOAN/SDSS.u`,
  `2MASS/2MASS.J`, `WISE/WISE.W1`, `GAIA/GAIA3.G` (the ID is case-sensitive;
  lowercase `PanSTARRS/PS1.g` is not found).
* The grid must reach 5.5 um for W2; using 25 um silently drops W1/W2 with
  "filter has no overlap with the model grid".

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
