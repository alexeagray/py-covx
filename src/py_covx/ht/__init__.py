# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""Heffernan-Tawn conditional extremes + HTDns contour for py-covx.

D = 2 only: one conditioning variable (e.g. Hs) plus one associated
variable (e.g. Tp) with a single 1-D covariate. Pure NumPy/SciPy port of
covXtreme's MATLAB ``HeffernanTawn`` and ``Contour`` (HTDns), compared
in its source repository with covXtreme results from Octave.

Module layout (MATLAB seams):

- :mod:`~py_covx.ht.margins` — Laplace / GP / Gamma / composite Gamma-GP
  transforms (``MarginalModel.m`` transform methods).
- :mod:`~py_covx.ht.fit` — penalised likelihood, Newton-Raphson /
  Nelder-Mead fitters, CV-on-λ (``HeffernanTawn.m`` fitting half).
- :mod:`~py_covx.ht.simulate` — importance-sampled simulation +
  residual/covariate resampling (``HeffernanTawn.m`` simulation half).
- :mod:`~py_covx.ht.contour` — lock points + KDE iso-density curve
  (``Contour.m`` + ``MarginalModel.sample_RV_MC``).
- :mod:`~py_covx.ht.conditional` / :mod:`~py_covx.ht.paired` — the
  user-facing class API and the paired-marginal helper.
- :mod:`~py_covx.ht._mat_io` — offline ``.mat`` export for running
  covXtreme directly in Octave on py-covx marginals.

Public API
----------
- :func:`paired_marginals` — paired-peak helper that returns aligned
  ``(mrg_x, mrg_y)`` from two timeseries.
- :class:`HTConditional` — H&T fit.
- :func:`htdns_contour` — HTDns environmental contours from a fitted H&T.
- :class:`HTSimulation`, :class:`HTDnsContourResult` — result dataclasses.
- :class:`HTSolverConfig` — H&T solver options, including
  ``HTSolverConfig.legacy_v011()``.
- :class:`HTFitDiagnostic`, :class:`HTCVDiagnostic` — fit records.
- ``HTScaleConvention``, ``SCALE_CONVENTIONS``, ``DEFAULT_SCALE_CONVENTION`` —
  the likelihood scale options.
"""
from py_covx.ht._solver_config import (
    DEFAULT_SCALE_CONVENTION,
    SCALE_CONVENTIONS,
    HTCVDiagnostic,
    HTFitDiagnostic,
    HTScaleConvention,
    HTSolverConfig,
)
from py_covx.ht.conditional import HTConditional, HTSimulation
from py_covx.ht.contour import HTDnsContourResult, htdns_contour
from py_covx.ht.paired import paired_marginals

__all__ = [
    "DEFAULT_SCALE_CONVENTION",
    "HTCVDiagnostic",
    "HTConditional",
    "HTDnsContourResult",
    "HTFitDiagnostic",
    "HTScaleConvention",
    "HTSimulation",
    "HTSolverConfig",
    "SCALE_CONVENTIONS",
    "htdns_contour",
    "paired_marginals",
]
