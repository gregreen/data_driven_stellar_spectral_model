"""Gaia BP/RP spectra -- contract and implementation notes.

**Status: not implemented.**  This module is the specification the rest of the
code is written against, so that adding XP is a local change.

Prediction
----------
The underlying spectrum ``ln f_lambda`` on the model grid is projected onto the
55 + 55 Hermite basis functions through the instrument response, giving a
predicted coefficient vector ``c_pred`` of length 110.  The cleanest way to do
the projection is GaiaXPy:

* ``gaiaXPy`` ships the BP/RP basis functions (sampled on wavelength) and the
  inverse response; ``gaiaxpy.calibrator`` / ``gaiaxpy.spectrum`` convert
  coefficients <-> sampled spectra and propagate the coefficient covariance to
  wavelength space.
* Because the map from ``ln f_lambda`` to ``c`` is *linear*, one can instead
  pre-compute the 110 x n_wave projection matrix once at start-up (sample the
  basis, apply the response, integrate against the model bins) and use it as a
  matrix multiply.  That is the recommended implementation: it is exact, cheap,
  and keeps the likelihood in coefficient space, where the archive's covariance
  lives.

Likelihood
----------
Gaia publishes a 110 x 110 coefficient covariance per source (often stored as a
low-rank factor).  The likelihood must use the full matrix:

    r = L (c_obs - c_pred),   C^{-1} = L^T L,
    -ln L = 0.5 |r|^2 + ln det L.

The whitening factor ``L`` is stored per star in the observation table.

Calibration
-----------
Two learnable offsets, one for BP and one for RP, in the AB magnitude system
(the same role as the per-band ``zp`` in ``photometry.py``).  They are global
parameters of the model and must be declared in ``GlobalParams``.

What to add
-----------
1. ``ssm/surveys/gaia_xp.py``: download coefficients + covariance by block of
   source ids from the Gaia archive / the Flatiron HDF5 mirror.
2. A ``gaia_xp`` observable implementing
   ``residual(spectrum, data, **static)`` -- it must read
   ``spectrum.ln_f`` and never call the spectral model itself.
3. Two entries in ``GlobalParams`` and their priors in
   ``train.regularization``.
"""

from __future__ import annotations

NOT_IMPLEMENTED = True


def residual(*args, **kwargs):  # pragma: no cover - placeholder
    raise NotImplementedError(
        "Gaia XP is not implemented yet; see the module docstring for the plan."
    )
