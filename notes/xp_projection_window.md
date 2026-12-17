# The XP projection wavelength window

Status: **RP restored to 600-1160 nm** on 2026-12-17; BP remains 330-680 nm.

The Gaia DR4 BP/RP calibration paper (De Angeli et al. 2026,
arXiv:2612.18888) quotes nominal instrument operating ranges of 330-680 nm for
BP and 640-1050 nm for RP.  Those are *not* the support of the forward operator:
the GaiaXPy instrument model has real response below 640 nm and above 1050 nm.
Truncating the model input to the nominal range biases the predicted archive
coefficients.

## Where the ranges live

| object | range | role |
|---|---|---|
| `xp_projection.XP_INPUT_RANGE_NM` | 300-1200 nm | simulator input window and stored `projection.npz` support |
| `xp_projection.XP_GRID_NM` | 330-680 / 600-1160 nm | standalone 128-point operator; matches the likelihood windows |
| `ModelConfig.xp_range_bp_nm` / `xp_range_rp_nm` | 330-680 / 600-1160 nm | columns used by the model-grid likelihood (`observables.gaia_xp.load_projection`) |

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

| instrument | adopted window | columns kept | dropped abs. weight vs full | blackbody coefficient change |
|---|---|---|---|---|
| BP | 330-680 nm (128 cols, 330.3-677.4 nm) | 128 | 1.2e-4 | 2-6e-4 relative |
| RP | 600-1160 nm (117 cols, 601.5-1159.4 nm) | 117 | 5e-5 | <1e-4 relative |

The RP truncation to 640-1050 nm was the cause of the v11 RP pathology: it
removed 4.2% of the absolute operator weight and changed smooth-spectrum
predictions by 6.9% (3500 K), 11.2% (6000 K), and 15.5% (17500 K).  A scan of
the RP edges showed that widening the blue end from 640 to 630 still leaves ~7%
coefficient error, 620 recovers 99.8% of the operator weight, and 610-600 nm
adds little further; the red end contributes only ~0.24% from 1050 to 1160 nm
(but matters at the 1e-3 level).  `600-1160 nm` captures the full response to
~1e-4 relative.

The grid is discrete: `restrict_to_range` keeps model grid points whose centers
lie inside the inclusive bounds, which gives the effective edges listed above.

## Validation

- `tests/test_xp_range.py` checks the window geometry, verifies the restricted
  matrix equals the explicit column slice, and pins the prediction-change
  bounds for the alternative windows.
- `tests/test_xp_projection.py` asserts that `XP_GRID_NM` and the configured
  likelihood windows agree.
- Before production training, compare old and new windows on a sample of real
  DR4 coefficients and check the whitened residual and the quoted `xp_zp`.
