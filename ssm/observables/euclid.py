"""Euclid NISP spectra -- contract and implementation notes.

**Status: not implemented.**

Euclid NISP slitless spectroscopy covers 1.1-2.0 um at R ~ 380 in three
grisms (Blue, Red, and the combination).  The archive provides, per object, a
flux-calibrated spectrum on a native wavelength grid with a per-pixel variance
(and, for coadded spectra, a covariance).  The intended implementation is
therefore the simplest possible one:

    r = (f_obs - f_pred) / sigma,     -ln L = 0.5 sum r^2,

with ``f_pred`` obtained by integrating the model spectrum against the NISP
line-spread function.  A learnable multiplicative zero point (one per grism)
plays the role of the per-band ``zp``.

If the archive supplies a full covariance, use ``numpy.linalg.cholesky`` on the
whitening of that block and store it alongside the spectrum; the residual is
then ``L (f_obs - f_pred)`` exactly as in ``gaia_xp.py``.

What to add
-----------
1. ``ssm/surveys/euclid.py``: download the spectra and their errors for the
   training block.
2. A resampling operator from ``spectrum.lam`` to the NISP pixel grid, applied
   to ``spectrum.ln_f`` (the observable must not re-evaluate the model).
3. One learned zero point per grism.
"""

from __future__ import annotations

NOT_IMPLEMENTED = True


def residual(*args, **kwargs):  # pragma: no cover - placeholder
    raise NotImplementedError(
        "Euclid spectra are not implemented yet; see the module docstring."
    )
