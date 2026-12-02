"""ssm -- an empirical forward model of stellar spectra.

The package is organised around one idea: model *one* underlying spectrum,
``ln f_lambda(lambda | theta, ln r, E, xi)``, and attach one small module per
observable that maps that spectrum into the observable's own space and returns a
likelihood.  See ``README.md`` for the philosophy and ``PLAN.md`` for the build
plan.
"""

__version__ = "0.1.0"

from . import config  # noqa: F401

__all__ = ["config", "__version__"]
