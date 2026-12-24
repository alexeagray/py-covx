# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
"""py-covx: Python port of the covXtreme marginal model + Heffernan-Tawn.

Pure NumPy/SciPy throughout: PPC marginal (Gamma body + shared-shape
penalised GP tail with bootstrap), Heffernan-Tawn conditional extremes,
and the HTDns environmental contour. Compared in its source repository with
covXtreme results from Octave. Those results are not included here.
"""

from py_covx._gp_solver import (
    DEFAULT_GP_SOLVER,
    GPSolveDiagnostic,
    GPSolverConfig,
    GPSolverName,
    GPStartRecord,
    NelderMeadConfig,
)
from py_covx.bins import Bins
from py_covx.ht import (
    DEFAULT_SCALE_CONVENTION,
    SCALE_CONVENTIONS,
    HTConditional,
    HTCVDiagnostic,
    HTDnsContourResult,
    HTFitDiagnostic,
    HTScaleConvention,
    HTSimulation,
    HTSolverConfig,
    htdns_contour,
    paired_marginals,
)
from py_covx.marginal import PPCMarginal, covxtreme_peaks, decluster_peaks
from py_covx.outputs import save_outputs
from py_covx.return_values import (
    ReturnValueResult,
    return_value,
    return_value_analytic,
)

__all__ = [
    "Bins",
    "DEFAULT_GP_SOLVER",
    "DEFAULT_SCALE_CONVENTION",
    "GPSolveDiagnostic",
    "GPSolverConfig",
    "GPSolverName",
    "GPStartRecord",
    "HTCVDiagnostic",
    "HTConditional",
    "HTDnsContourResult",
    "HTFitDiagnostic",
    "HTScaleConvention",
    "HTSimulation",
    "HTSolverConfig",
    "NelderMeadConfig",
    "PPCMarginal",
    "SCALE_CONVENTIONS",
    "covxtreme_peaks",
    "decluster_peaks",
    "htdns_contour",
    "paired_marginals",
    "ReturnValueResult",
    "return_value",
    "return_value_analytic",
    "save_outputs",
]
