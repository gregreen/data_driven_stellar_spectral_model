# The XP projection wavelength window

Status: **adopted** 2026-12-16 for the likelihood defaults.

The Gaia DR4 BP/RP calibration paper (De Angeli et al. 2026,
arXiv:2612.18888) quotes the instrument operating ranges as **330-680 nm for BP**
and **640-1050 nm for RP**.  The likelihood now applies each XP operator only
over its own range.  The change is in `ModelConfig.xp_range_bp_nm` and
`ModelConfig.xp_range_rp_nm`; the stored matrices are unchanged.

## Where the ranges live

| object | range | role |
|---|---|---|
| `xp_projection.XP_INPUT_RANGE_NM` | 300-1200 nm | simulator input window and stored `projection.npz` support |
| `xp_projection.XP_GRID_NM` | 330-680 / 640-1050 nm | standalone 128-point operator; matches the DR4 ranges |
| `ModelConfig.xp_range_bp_nm` / `xp_range_rp_nm` | 330-680 / 640-1050 nm | columns used by the model-grid likelihood (`observables.gaia_xp.load_projection`) |

`ssm/observables/gaia_xp.py:load_projection` calls `restrict_to_range`, so the
applied window is a column slice of the stored model-grid operator.  The stored
matrix remains the full ensemble mean over 300-1200 nm, which is the object
validated against `gaiaxpy.simulator.simulate` to ~1e-9 by
`tests/test_xp_projection.py` and `tests/test_xp_projection_families.py`.  It is
deliberately not zeroed or rebuilt: restricting columns at load time is
mathematically equivalent to applying the operator only to that interval, and
keeping the full matrix preserves the simulator-equivalence tests.

## Measured impact

On the current 512-point model grid (`projection.npz`, 245 stored columns,
301.7-1199.4 nm):

| instrument | old window | new window | columns kept | dropped abs. weight | blackbody coefficient change |
|---|---|---|---|---|---|
| BP | 300-700 nm (149 cols) | 330-680 nm (128 cols, 330.3-677.4 nm) | 128 | 1.2e-4 | 2-6e-4 relative |
| RP | 600-1160 nm (117 cols) | 640-1050 nm (88 cols, 640.2-1047.1 nm) | 88 | 4.2% | ~2% scale + ~11% shape |

The RP trim is dominated by 600-640 nm (4.0% of the absolute operator weight,
plus ~0.1% beyond 1050 nm).  It is therefore a deliberate forward-model change,
not a rounding cleanup like the BP trim.  The residuals on a 6000 K blackbody
are larger than the archive's per-coefficient precision, so existing model
checkpoints calibrated with the old window are stale for XP forward modeling and
should be refit or retrained before final use.

The grid is discrete: `restrict_to_range` keeps model grid points whose centers
lie inside the inclusive bounds, which gives the effective edges listed above.

## Validation

- `tests/test_xp_range.py` checks the window geometry, verifies the restricted
  matrix equals the explicit column slice, and pins the measured prediction
  change to band-specific bounds.
- `tests/test_xp_projection.py` asserts that `XP_GRID_NM` and the configured
  likelihood windows agree.
- Before production training, compare old and new windows on a sample of real
  DR4 coefficients and check the whitened residual and the quoted `xp_zp`.
