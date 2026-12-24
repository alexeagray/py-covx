# Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
#
# Modified work: a Python port of parts of covXtreme (HeffernanTawn.m),
# https://github.com/covXtreme/covXtreme, commit 016a69aefaf8aa92307a8a9ff7a014d0c357e464.
# Changes: translated class interface for two variables. New constructors and tables.
# See NOTICE.md.
"""HTConditional: Heffernan-Tawn conditional extremes for paired PPCMarginals.

D = 2 only: one conditioning variable X (e.g. Hs) plus one associated
variable Y (e.g. Tp or Tz), with a single 1-D covariate. Pure
NumPy/SciPy port of covXtreme's ``HeffernanTawn``, compared in its
source repository with covXtreme results from Octave.

Two construction styles:

- **Low-level** — :class:`HTConditional` directly from two fitted
  :class:`~py_covx.PPCMarginal` instances (typically via
  :func:`~py_covx.ht.paired_marginals`).
- **High-level** — :meth:`HTConditional.from_timeseries`, which locks in
  paired peaks from raw conditioning + associated timeseries, then lets
  you step through ``fit_marginals → fit_ht → contour`` and ask
  ``design_conditions`` for the headline ``(Hs_T-yr, Tp/Tz associated)``
  table.

The fit produces a bootstrap ensemble of (α, β, μ, σ) plus residuals,
exactly as covXtreme's ``HeffernanTawn`` does. Downstream contour code
(``py_covx.ht.contour``) consumes both the marginals and this object.
"""
from __future__ import annotations

import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, TYPE_CHECKING

import numpy as np

from py_covx.bins import Bins
from py_covx.marginal import (
    YEAR,
    CovariateKind,
    CvMode,
    PPCMarginal,
    decluster_peaks,
)

from py_covx.ht import _mat_io

if TYPE_CHECKING:
    import pandas as pd

    from py_covx.ht.contour import HTDnsContourResult


@dataclass(frozen=True)
class HTSimulation:
    """Importance-sampled / Monte Carlo realisations from the fitted H&T model.

    Mirrors covXtreme's ``HT.Sml`` struct, restricted to the fields we need.

    Attributes
    ----------
    A
        Bin allocation per realisation. ``(n_rls,)`` for stacked layout, or
        ``(n_bins+1, n_rls)`` in the importance-sampled per-bin layout
        covXtreme emits — preserved exactly as MATLAB sent it.
    i_bt
        Bootstrap-replicate index per realisation. Same shape as ``A``.
    org
        Realisations on the original (physical) scale, shape
        ``(n_dim, n_rls)`` or ``(n_bins+1, n_rls, n_dim)`` matching MATLAB.
    stn_mrg
        Same realisations on the standard (Laplace / Gumbel) scale.
    unf
        Same realisations on uniform [0, 1] scale.
    """

    A: np.ndarray
    i_bt: np.ndarray
    org: np.ndarray
    stn_mrg: np.ndarray
    unf: np.ndarray


class HTConditional:
    """Heffernan-Tawn conditional extremes model for a paired (X, Y) pair.

    Parameters
    ----------
    mrg_x, mrg_y
        Fitted :class:`~py_covx.PPCMarginal` instances, typically from
        :func:`~py_covx.ht.paired_marginals`. Must share ``n_bins``,
        ``bin_labels``, ``n_boot``, ``bs_ind``, and ``peaks_bin``.
    ht_nep
        Non-exceedance-probability range for the conditional threshold;
        sampled uniformly per bootstrap replicate. Default ``(0.70, 0.85)``.
    non_stationary
        Length-4 flags for (α, β, μ, σ). ``True`` means the parameter is
        fitted per covariate bin (PPC); ``False`` means stationary across
        bins. Default ``(True, False, False, False)``, matching covXtreme's
        recommendation.
    sample_local_resid
        If True, simulation resamples residuals from the same bin as the
        synthetic conditioning value.
    margin_type
        ``"Laplace"`` (covXtreme's Gumbel branch is unported and raises).
    cv
        Cross-validation settings dict for the α smoothness penalty:
        keys ``CVMth``, ``nCV``, ``nSmth``, ``SmthLB``, ``SmthUB``. Defaults
        to covXtreme's defaults (``CVMth=0, nCV=10, nSmth=10,
        SmthLB=-4, SmthUB=4`` — HeffernanTawn.m:60-67).
    penalty_form
        α-smoothness penalty convention for the Newton-Raphson
        fitter. covXtreme's MATLAB source is internally inconsistent:
        its *likelihood* defines the penalty in centred form
        ``L·mean((α_k − mean α)²)`` (HeffernanTawn.m:1147), while its
        *gradient* applies the ridge form ``+L·α_k``
        (HeffernanTawn.m:1219) — different objectives with different
        minimisers.

        - ``"centred"`` (default): the NR gradient/Fisher use the
          derivative of the penalty the likelihood reports, so the
          optimiser converges to a stationary point of the reported
          objective. Sparse/empty bins pull α toward the across-bin
          mean. Does **not** byte-match MATLAB NR when λ matters.
        - ``"ridge"``: **matches the as-executed MATLAB / Octave
          Newton-Raphson code exactly** (gradient ``+L·α_k``, Fisher
          diagonal ``+L``). Sparse/empty bins pull α toward 0, and the
          converged α does not minimise the reported penalised NLL —
          MATLAB's own inconsistency, reproduced deliberately for
          like-for-like comparison or regulator review.

        Newton-Raphson only (raises with ``algo="nelder-mead"``, whose
        MATLAB analogue ``fminsearch`` minimises the centred-penalty
        likelihood). covXtreme itself, run directly in MATLAB/Octave,
        always behaves like ``"ridge"``.
    """

    def __init__(
        self,
        mrg_x: PPCMarginal,
        mrg_y: PPCMarginal,
        *,
        ht_nep: tuple[float, float] = (0.70, 0.85),
        non_stationary: tuple[bool, bool, bool, bool] = (True, False, False, False),
        sample_local_resid: bool = True,
        margin_type: Literal["Laplace", "Gumbel"] = "Laplace",
        cv: dict | None = None,
        algo: Literal["nelder-mead", "newton-raphson"] = "newton-raphson",
        penalty_form: Literal["centred", "ridge"] = "centred",
        lam: float | None = None,
        lambda_grid: np.ndarray | None = None,
        cv_mode: Literal["once", "per_replicate"] = "once",
        cv_seed: int = 0,
        conditioning_label: str = "X",
        associated_label: str = "Y",
        _require_fitted_marginals: bool = True,
    ):
        self._validate_pair(mrg_x, mrg_y,
                            require_fitted=_require_fitted_marginals)

        if not (0.0 <= ht_nep[0] <= ht_nep[1] <= 1.0):
            raise ValueError(
                f"ht_nep must satisfy 0 <= lo <= hi <= 1, got {ht_nep}"
            )
        if margin_type not in ("Laplace", "Gumbel"):
            raise ValueError(
                f"margin_type must be 'Laplace' or 'Gumbel', got {margin_type!r}"
            )
        if margin_type == "Laplace" and ht_nep[0] < 0.5:
            raise ValueError(
                "with margin_type='Laplace', ht_nep lower bound must be >= 0.5"
            )
        if len(non_stationary) != 4:
            raise ValueError(
                f"non_stationary must be length 4 (α, β, μ, σ); got {non_stationary}"
            )
        if algo not in ("nelder-mead", "newton-raphson"):
            raise ValueError(
                f"algo must be 'nelder-mead' or 'newton-raphson', got {algo!r}"
            )
        if cv_mode not in ("once", "per_replicate"):
            raise ValueError(
                f"cv_mode must be 'once' or 'per_replicate', got {cv_mode!r}"
            )

        self.mrg_x = mrg_x
        self.mrg_y = mrg_y
        self.conditioning_label = str(conditioning_label)
        self.associated_label = str(associated_label)
        self.ht_nep = (float(ht_nep[0]), float(ht_nep[1]))
        self.non_stationary = tuple(bool(b) for b in non_stationary)
        self.sample_local_resid = bool(sample_local_resid)
        self.margin_type = margin_type
        self.cv = self._normalise_cv(cv)
        if penalty_form not in ("centred", "ridge"):
            raise ValueError(
                f"penalty_form must be 'centred' or 'ridge', got {penalty_form!r}"
            )
        if penalty_form == "ridge" and algo != "newton-raphson":
            raise ValueError(
                "penalty_form='ridge' replicates MATLAB's Newton-Raphson "
                "gradient and requires algo='newton-raphson'"
            )
        self.algo = algo
        self.penalty_form = penalty_form
        self.lam = lam
        self.lambda_grid = (
            np.asarray(lambda_grid, dtype=float) if lambda_grid is not None
            else None
        )
        self.cv_mode = cv_mode
        self.cv_seed = int(cv_seed)

        # Filled by .fit()
        self._fitted = False
        self._alpha: np.ndarray | None = None
        self._beta: np.ndarray | None = None
        self._mu: np.ndarray | None = None
        self._sigma: np.ndarray | None = None
        self._residuals: list[np.ndarray] | None = None
        self._threshold: np.ndarray | None = None
        self._nep_per_replicate: np.ndarray | None = None
        self._raw: object | None = None    # raw fit-state dict from fit_native

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_pair(
        mrg_x: PPCMarginal, mrg_y: PPCMarginal,
        *, require_fitted: bool = True,
    ) -> None:
        # Structural attributes that must be present after peak-locking.
        for attr in ("peaks_bin", "n_bins"):
            for side_name, side in (("mrg_x", mrg_x), ("mrg_y", mrg_y)):
                if not hasattr(side, attr):
                    raise ValueError(
                        f"{side_name} is missing `{attr}` — both marginals "
                        "must at least have peaks locked in"
                    )
        if mrg_x.n_bins != mrg_y.n_bins:
            raise ValueError(
                f"n_bins mismatch: {mrg_x.n_bins} vs {mrg_y.n_bins}"
            )
        if list(mrg_x.bin_labels) != list(mrg_y.bin_labels):
            raise ValueError(
                "bin_labels mismatch between marginals — they were not paired"
            )
        if not np.array_equal(mrg_x.peaks_bin, mrg_y.peaks_bin):
            raise ValueError(
                "peaks_bin mismatch — paired marginals must share bin allocation"
            )

        if require_fitted:
            for attr in ("xi", "bs_ind", "n_boot"):
                for side_name, side in (("mrg_x", mrg_x), ("mrg_y", mrg_y)):
                    if not hasattr(side, attr):
                        raise ValueError(
                            f"{side_name} is missing `{attr}` — both marginals "
                            "must be fitted (call .fit_marginals() or "
                            "use paired_marginals)"
                        )
            if mrg_x.n_boot != mrg_y.n_boot:
                raise ValueError(
                    f"n_boot mismatch: {mrg_x.n_boot} vs {mrg_y.n_boot}"
                )
            if not np.array_equal(mrg_x.bs_ind, mrg_y.bs_ind):
                raise ValueError(
                    "bs_ind mismatch between marginals — fit them via "
                    "paired_marginals(...) or .fit_marginals() to align"
                )

    @staticmethod
    def _normalise_cv(cv: dict | None) -> dict:
        defaults = {"CVMth": 0, "nCV": 10, "nSmth": 10, "SmthLB": -4.0, "SmthUB": 4.0}
        if cv is None:
            return defaults
        out = defaults.copy()
        out.update(cv)
        return out

    def _x_at_peaks(self, mrg: PPCMarginal) -> np.ndarray:
        """Return the per-peak covariate vector covXtreme expects in MM.X.

        Falls back to bin-centre lookup if the paired-fit provenance isn't
        attached (i.e. caller used PPCMarginal.from_peaks directly).
        """
        cov = getattr(mrg, "_covariate_at_peaks", None)
        if cov is not None:
            return np.asarray(cov, dtype=float)
        edges, is_periodic = _mat_io._bins_edges(mrg.bins)
        if is_periodic:
            width = float(mrg.bins._bin_width_deg)
            centres = (edges + width / 2.0) % 360.0
        else:
            centres = 0.5 * (edges[:-1] + edges[1:])
        return centres[mrg.peaks_bin].astype(float)

    def _build_mm_structs(self) -> tuple[dict, dict]:
        """covXtreme MM-struct dicts for the offline .mat export workflow.

        They hand the fitted marginals to covXtreme run directly in Octave.
        """
        x_at = self._x_at_peaks(self.mrg_x)
        if self.mrg_x.covariate_kind == "directions":
            cvr_lbl = "Direction"
        elif self.mrg_x.covariate_kind == "months":
            cvr_lbl = "Month"
        else:
            cvr_lbl = "Covariate"
        mm1 = _mat_io.ppc_to_mm_struct(
            self.mrg_x, x_at,
            response_label="X", covariate_label=cvr_lbl,
        )
        mm2 = _mat_io.ppc_to_mm_struct(
            self.mrg_y, x_at,
            response_label="Y", covariate_label=cvr_lbl,
        )
        # MATLAB expects the same MarginType on both marginals.
        mm1["MarginType"] = self.margin_type
        mm2["MarginType"] = self.margin_type
        return mm1, mm2

    # ------------------------------------------------------------------ fit

    def fit(self, *, seed: int = 1) -> "HTConditional":
        """Fit the conditional extremes model.

        ``seed`` drives threshold sampling and bootstrap residual draws.
        """
        return self._fit_native(seed=seed)

    def _fit_native(self, *, seed: int) -> "HTConditional":
        from py_covx.ht import fit

        if self.margin_type != "Laplace":
            raise NotImplementedError(
                "only Laplace margins are implemented; "
                f"margin_type={self.margin_type!r} is unported (covXtreme's "
                "Gumbel branch, incl. its α >= 0 domain constraint — run "
                "covXtreme directly in MATLAB/Octave if Gumbel is needed)"
            )

        # Default λ-grid mirrors covXtreme: logspace(SmthLB, SmthUB, nSmth).
        if self.lambda_grid is not None:
            lambda_grid = np.asarray(self.lambda_grid, dtype=float)
        else:
            lb = float(self.cv.get("SmthLB", -4.0))
            ub = float(self.cv.get("SmthUB", 4.0))
            n_s = int(self.cv.get("nSmth", 10))
            lambda_grid = np.logspace(lb, ub, n_s)

        n_cv = int(self.cv.get("nCV", 10))
        # covXtreme CVMth: 0 → "once" (CV on rep 1 only), 1 → "per_replicate".
        # If the user supplied an explicit cv_mode on the HTConditional,
        # honour that; otherwise derive from the cv dict.
        cv_mode = self.cv_mode
        if cv_mode == "once" and self.cv.get("CVMth", 0) == 1:
            cv_mode = "per_replicate"

        result = fit.fit_native(
            self.mrg_x, self.mrg_y,
            ht_nep=self.ht_nep,
            non_stationary=self.non_stationary,
            n_boot=self.n_boot,
            seed=seed,
            lam=self.lam,                   # None → run CV; scalar → use directly
            delta=fit.DEFAULT_DELTA,
            algo=self.algo,
            penalty_form=self.penalty_form,
            lambda_grid=lambda_grid,
            n_cv_folds=n_cv,
            cv_mode=cv_mode,
            cv_seed=self.cv_seed,
        )
        self._alpha = result["Alp"]
        self._beta = result["Bet"]
        self._mu = result["Mu"]
        self._sigma = result["Sig"]
        self._threshold = result["Thr"]
        self._nep_per_replicate = result["NEP"]
        self._residuals = result["Rsd"]
        self._raw = result            # for downstream simulate/contour
        self._fitted = True
        return self

    # --------------------------------------------------------------- accessors

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "HTConditional has not been fitted; call .fit() first"
            )

    @property
    def alpha(self) -> np.ndarray:
        self._require_fitted()
        assert self._alpha is not None
        return self._alpha

    @property
    def beta(self) -> np.ndarray:
        self._require_fitted()
        assert self._beta is not None
        return self._beta

    @property
    def mu(self) -> np.ndarray:
        self._require_fitted()
        assert self._mu is not None
        return self._mu

    @property
    def sigma(self) -> np.ndarray:
        self._require_fitted()
        assert self._sigma is not None
        return self._sigma

    @property
    def residuals(self) -> list[np.ndarray]:
        self._require_fitted()
        assert self._residuals is not None
        return self._residuals

    @property
    def threshold(self) -> np.ndarray:
        self._require_fitted()
        assert self._threshold is not None
        return self._threshold

    @property
    def nep(self) -> np.ndarray:
        self._require_fitted()
        assert self._nep_per_replicate is not None
        return self._nep_per_replicate

    @property
    def n_boot(self) -> int:
        return int(self.mrg_x.n_boot)

    @property
    def n_bins(self) -> int:
        return int(self.mrg_x.n_bins)

    @property
    def bin_labels(self) -> list[str]:
        return list(self.mrg_x.bin_labels)

    # --------------------------------------------------------------- simulate

    def simulate(self, n_sml: int, *, seed: int = 0) -> HTSimulation:
        """Importance-sampled / MC realisations from the fitted H&T model.

        Runs the full contour pipeline and returns the contained
        simulation. This is wasteful if you also need a contour; use
        :func:`~py_covx.ht.contour.htdns_contour` instead — it does both
        in one call.
        """
        from py_covx.ht.contour import htdns_contour

        result = htdns_contour(
            self,
            self.mrg_x,
            self.mrg_y,
            return_periods=[100.0],
            n_sml=n_sml,
            seed=seed,
        )
        return result.simulation

    # ====================================================================
    # High-level class-based workflow
    # ====================================================================
    # The methods below let you step through the analysis with the same
    # rhythm as :class:`~py_covx.PPCMarginal`: construct from raw timeseries, fit
    # marginals, fit H&T, draw the contour, then read off the headline
    # design conditions table — all on one stateful object.

    @classmethod
    def from_timeseries(
        cls,
        conditioning,        # pd.Series — the conditioning variable (e.g. Hs)
        associated,          # pd.Series — the associated variable (e.g. Tp/Tz)
        covariate_kind: CovariateKind,
        *,
        covariate=None,            # pd.Series or None (defaults to month-of-year)
        n_bins: int | None = None,
        decluster: str = "72h",
        barrier_quantile: float = 0.70,
        ht_nep: tuple[float, float] = (0.70, 0.85),
        non_stationary: tuple[bool, bool, bool, bool] = (True, False, False, False),
        sample_local_resid: bool = True,
        margin_type: Literal["Laplace", "Gumbel"] = "Laplace",
        cv: dict | None = None,
        algo: Literal["nelder-mead", "newton-raphson"] = "newton-raphson",
        penalty_form: Literal["centred", "ridge"] = "centred",
        lam: float | None = None,
        lambda_grid: np.ndarray | None = None,
        cv_mode: Literal["once", "per_replicate"] = "once",
        cv_seed: int = 0,
        conditioning_label: str = "Hs",
        associated_label: str = "Tp",
    ) -> "HTConditional":
        """Lock in paired peaks from raw timeseries; **do not yet fit**.

        Mirrors :meth:`PPCMarginal.__init__` (peak-picking + binning, no
        fit yet). Use :meth:`fit_marginals` then :meth:`fit_ht` to step
        through the workflow; or call :meth:`fit` for the chained
        convenience.

        Parameters
        ----------
        conditioning
            The conditioning variable timeseries (e.g. ``Hs``), a
            ``pandas.Series`` with a ``DatetimeIndex``.
        associated
            The associated variable timeseries (e.g. ``Tp`` or ``Tz``);
            must share the same ``DatetimeIndex`` as ``conditioning``.
        covariate_kind
            ``"directions"`` (degrees) or ``"months"`` (1..12).
        covariate
            Aligned per-observation covariate (degrees for directional).
            Defaults to month-of-year for ``covariate_kind="months"``.
        n_bins
            Bin count. Defaults to 8 (directions) or 12 (months).
        decluster, barrier_quantile
            Peak-picking parameters forwarded to :func:`decluster_peaks`.
            Peaks are picked on the **conditioning** variable only;
            the associated value is read at the same timestamps.
        ht_nep, non_stationary, sample_local_resid, margin_type, cv
            See :class:`HTConditional` (forwarded verbatim).
        conditioning_label, associated_label
            Used by the design-conditions table and plot titles
            (e.g. ``"Hs"`` and ``"Tz"`` show up as column / axis labels).

        Returns
        -------
        HTConditional
            With paired-peak data locked in. ``.fit_marginals(...)`` is
            the next call.
        """
        import pandas as pd
        if not isinstance(conditioning.index, pd.DatetimeIndex):
            raise TypeError("conditioning must have a DatetimeIndex")
        if not isinstance(associated.index, pd.DatetimeIndex):
            raise TypeError("associated must have a DatetimeIndex")
        if not conditioning.index.equals(associated.index):
            raise ValueError(
                "conditioning and associated must share the same DatetimeIndex"
            )

        # Resolve the covariate kind → Bins instance.
        if covariate_kind == "directions":
            if covariate is None:
                raise ValueError(
                    "covariate is required when covariate_kind='directions'"
                )
            bins = Bins.directions(n=n_bins or 8)
        elif covariate_kind == "months":
            if covariate is None:
                covariate = pd.Series(
                    conditioning.index.month.values,
                    index=conditioning.index, name="month",
                )
            if n_bins not in (None, 12):
                raise ValueError(
                    f"monthly bins must be 12, got n_bins={n_bins}"
                )
            bins = Bins.months()
        else:
            raise ValueError(f"unknown covariate_kind: {covariate_kind!r}")

        if len(covariate) != len(conditioning):
            raise ValueError(
                f"covariate length {len(covariate)} != "
                f"series length {len(conditioning)}"
            )

        # Peak-pick on the conditioning series; pair the associated value.
        pk_pos = decluster_peaks(
            conditioning, sep=decluster, barrier_quantile=barrier_quantile,
        )
        peak_times = conditioning.index[pk_pos]
        x_peaks = conditioning.values[pk_pos].astype(float)
        y_peaks = associated.values[pk_pos].astype(float)
        cov_at_peaks = np.asarray(covariate)[pk_pos]
        peaks_bin = bins.bin_index(cov_at_peaks)
        record_years = float(
            (conditioning.index[-1] - conditioning.index[0]) / YEAR
        )

        mrg_x = PPCMarginal.from_peaks(
            x_peaks, peaks_bin,
            n_bins=bins.n_bins, record_years=record_years,
            bin_labels=bins.labels,
        )
        mrg_y = PPCMarginal.from_peaks(
            y_peaks, peaks_bin,
            n_bins=bins.n_bins, record_years=record_years,
            bin_labels=bins.labels,
        )

        for side in (mrg_x, mrg_y):
            side.bins = bins
            side.covariate_kind = covariate_kind
            side.decluster_window = decluster
            side.barrier_quantile = float(barrier_quantile)
            side._peak_times = peak_times
            side._covariate_at_peaks = cov_at_peaks.copy()

        instance = cls(
            mrg_x, mrg_y,
            ht_nep=ht_nep,
            non_stationary=non_stationary,
            sample_local_resid=sample_local_resid,
            margin_type=margin_type,
            cv=cv,
            algo=algo,
            penalty_form=penalty_form,
            lam=lam,
            lambda_grid=lambda_grid,
            cv_mode=cv_mode,
            cv_seed=cv_seed,
            conditioning_label=conditioning_label,
            associated_label=associated_label,
            _require_fitted_marginals=False,
        )
        # Stash so .design_conditions / plots can show the raw timeseries.
        instance._source_conditioning = conditioning
        instance._source_associated = associated
        instance._source_covariate = covariate
        instance._last_contour: "HTDnsContourResult | None" = None
        return instance

    # ------------------------------------------------- two-stage fit

    def fit_marginals(
        self,
        *,
        nep_range: tuple[float, float] = (0.70, 0.90),
        n_boot: int = 100,
        n_cv_folds: int = 10,
        lambda_grid: np.ndarray | None = None,
        cv_mode: CvMode = "once",
        seed: int = 1,
        gp_solver: str = "powell",
        gp_solver_options=None,
    ) -> "HTConditional":
        """Fit both marginals (same hyperparameters, aligned bootstrap RNG).

        Equivalent to :func:`paired_marginals` for an instance built via
        :meth:`from_timeseries`. Both marginals are fitted in place and
        their bootstrap indices are checked for alignment; the Y side's
        threshold-NEP stream is salted so the two sides draw independent
        NEP sequences (see ``py_covx.ht.paired.NEP_SEED_SALT``). Defaults
        explicitly to ``gp_solver="powell"`` for legacy parity while
        supporting optional forwarding.
        """
        from py_covx._gp_solver import validate_solver_and_options
        from py_covx.ht.paired import NEP_SEED_SALT

        solver_name, _, resolved_opts = validate_solver_and_options(
            gp_solver, gp_solver_options
        )
        fit_kwargs = dict(
            nep_range=nep_range, n_boot=n_boot, n_cv_folds=n_cv_folds,
            lambda_grid=lambda_grid, cv_mode=cv_mode, seed=seed,
            gp_solver=solver_name, gp_solver_options=resolved_opts,
        )
        self.mrg_x.fit(**fit_kwargs)
        self.mrg_y.fit(**fit_kwargs, nep_seed=seed + NEP_SEED_SALT)
        if not np.array_equal(self.mrg_x.bs_ind, self.mrg_y.bs_ind):
            raise RuntimeError(
                "post-fit bs_ind mismatch between paired marginals — "
                "internal invariant broken"
            )
        # Wire up the paired-with cross-references.
        self.mrg_x._paired_with = weakref.ref(self.mrg_y)
        self.mrg_y._paired_with = weakref.ref(self.mrg_x)
        return self

    def fit_ht(self, *, seed: int = 1) -> "HTConditional":
        """Fit the H&T conditional model. Alias for :meth:`fit`."""
        # Validate the marginals are fitted now (deferred from __init__).
        self._validate_pair(self.mrg_x, self.mrg_y, require_fitted=True)
        return self.fit(seed=seed)

    # ------------------------------------------------- contour

    def contour(
        self,
        return_periods: Sequence[float],
        *,
        n_sml: int = 1_000_000,
        n_pnt: int = 200,
        n_grd: int = 50,
        bnd_wdt_scl: float = 0.02,
        seed: int = 0,
    ) -> "HTDnsContourResult":
        """HTDns environmental contour at the given return periods.

        Caches the result on the instance (``.last_contour``) so downstream
        plot methods can use it without recomputing.
        """
        from py_covx.ht.contour import htdns_contour

        result = htdns_contour(
            self, self.mrg_x, self.mrg_y,
            return_periods=return_periods,
            n_sml=n_sml, n_pnt=n_pnt, n_grd=n_grd,
            bnd_wdt_scl=bnd_wdt_scl, seed=seed,
        )
        self._last_contour = result
        return result

    @property
    def last_contour(self) -> "HTDnsContourResult | None":
        """The most recent :meth:`contour` result, or None."""
        return getattr(self, "_last_contour", None)

    # ====================================================================
    # Design conditions — the headline deliverable
    # ====================================================================

    def design_conditions(
        self,
        return_periods: Sequence[float],
        *,
        bins: Sequence[str | int] | None = None,
        include_omni: bool = True,
        n_sml: int = 1_000_000,
        n_grd: int = 50,
        bnd_wdt_scl: float = 0.02,
        seed: int = 0,
    ) -> "pd.DataFrame":
        """Headline deliverable: ``(Hs_T-yr, associated T-yr)`` per sector.

        Returns a table with one row per ``(sector, return_period)`` giving
        the **lock point** — the median ``T``-year conditioning value and
        the conditional median associated value at that conditioning level.
        The associated value is the answer to *"what's the Tp/Tz at the
        100-year Hs?"*.

        Columns
        -------
        - ``sector``           : bin label (or "Omni")
        - ``return_period``    : years
        - ``<conditioning_label>``  : T-year median (e.g. ``Hs``)
        - ``<associated_label>``    : associated T-year median (e.g. ``Tp``)
        - ``n_peaks``          : peaks in this sector

        Parameters
        ----------
        return_periods
            Years.
        bins
            Sector labels or integer indices to include. Default: all bins.
        include_omni
            Whether to append an "Omni" row. Default True.
        n_sml, n_grd, bnd_wdt_scl, seed
            Forwarded to :meth:`contour` (only used if no cached contour
            covers the requested return periods).

        Returns
        -------
        pandas.DataFrame
        """
        import pandas as pd

        self._require_fitted()
        rtr = np.asarray(return_periods, dtype=float).ravel()
        cached = self.last_contour
        needs_compute = (
            cached is None
            or list(cached.return_periods) != list(rtr)
        )
        if needs_compute:
            cached = self.contour(
                rtr.tolist(),
                n_sml=n_sml, n_grd=n_grd, bnd_wdt_scl=bnd_wdt_scl, seed=seed,
            )

        # Resolve bin selection
        all_labels = self.mrg_x.bin_labels
        if bins is None:
            bin_indices = list(range(len(all_labels)))
        else:
            bin_indices = []
            for b in bins:
                if isinstance(b, str):
                    if b not in all_labels:
                        raise ValueError(
                            f"unknown bin label {b!r}; available: {all_labels}"
                        )
                    bin_indices.append(all_labels.index(b))
                else:
                    bin_indices.append(int(b))

        rows: list[dict] = []
        for k in bin_indices:
            label = all_labels[k]
            n_peaks = int(np.sum(self.mrg_x.peaks_bin == k))
            for il, T in enumerate(rtr):
                lp = cached.lock_points[k, il, :]
                rows.append({
                    "sector":              label,
                    "return_period":       float(T),
                    self.conditioning_label: float(lp[0]),
                    self.associated_label:   float(lp[1]),
                    "n_peaks":             n_peaks,
                })
        if include_omni:
            for il, T in enumerate(rtr):
                lp = cached.lock_points[-1, il, :]
                rows.append({
                    "sector":              "Omni",
                    "return_period":       float(T),
                    self.conditioning_label: float(lp[0]),
                    self.associated_label:   float(lp[1]),
                    "n_peaks":             int(self.mrg_x.peaks.size),
                })
        return pd.DataFrame(rows)

    def associated_value(
        self,
        return_period: float,
        *,
        bin: str | int | None = None,
        n_sml: int = 1_000_000,
        n_grd: int = 50,
        bnd_wdt_scl: float = 0.02,
        seed: int = 0,
    ) -> tuple[float, float]:
        """One-liner: ``(Hs_T-yr, associated T-yr)`` for a single sector.

        ``bin=None`` (default) returns the omni-directional lock point.
        ``bin="W"`` (label) or ``bin=6`` (index) returns the W sector's.

        This is the answer to "what's the Tp/Tz at the 100-year Hs?"::

            ht.associated_value(return_period=100.0)
            # → (Hs, Tp) lock point at omni

            ht.associated_value(return_period=100.0, bin="W")
            # → (Hs, Tp) lock point of the W sector
        """
        if bin is None:
            sector = "Omni"
        elif isinstance(bin, str):
            sector = bin
        else:
            sector = self.mrg_x.bin_labels[int(bin)]

        # Reuse design_conditions to do the heavy lifting
        df = self.design_conditions(
            return_periods=[return_period],
            n_sml=n_sml, n_grd=n_grd, bnd_wdt_scl=bnd_wdt_scl, seed=seed,
        )
        row = df[df["sector"] == sector]
        if row.empty:
            raise ValueError(f"sector {sector!r} not in design_conditions output")
        return (
            float(row[self.conditioning_label].iloc[0]),
            float(row[self.associated_label].iloc[0]),
        )

    def return_value_conditioning(
        self,
        return_period: float,
        *,
        bin: str | int | None = None,
        n_mc: int = 10_000,
        quantiles: tuple[float, ...] = (0.025, 0.5, 0.975),
        seed: int = 0,
    ) -> dict:
        """Marginal T-year conditioning return value with bootstrap CIs.

        Delegates to ``self.mrg_x.return_value(...)``. Useful when you
        only want the conditioning RV (e.g. ``Hs_100yr``) and don't need
        the joint contour.
        """
        if bin is None:
            spec = None
        elif isinstance(bin, str):
            spec = bin
        else:
            spec = int(bin)
        return self.mrg_x.return_value(
            T=float(return_period), bins=spec,
            n_mc=n_mc, quantiles=quantiles, seed=seed,
        ).quantiles

    # ====================================================================
    # Diagnostic plots — thin shims over py_covx.ht.plots
    # ====================================================================

    def plot_peaks_overview(self, **kwargs):
        """Conditioning timeseries + paired scatter + sector histogram."""
        from py_covx.ht import plots
        return plots.plot_peaks_overview(self, **kwargs)

    def plot_return_values(self, **kwargs):
        """Per-sector + omni marginal return-value curves with CI fans."""
        from py_covx.ht import plots
        return plots.plot_return_values(self, **kwargs)

    def plot_parameter_distributions(self, **kwargs):
        """Bootstrap histograms of α (per-bin), β, μ, σ."""
        from py_covx.ht import plots
        return plots.plot_parameter_distributions(self, **kwargs)

    def plot_standard_scatter(self, **kwargs):
        """Paired peaks on Laplace margins with H&T mean ±σ envelope."""
        from py_covx.ht import plots
        return plots.plot_standard_scatter(self, **kwargs)

    def plot_contours_with_peaks(self, **kwargs):
        """HTDns contours overlaid on the actual paired peaks per sector."""
        from py_covx.ht import plots
        return plots.plot_contours_with_peaks(self, **kwargs)
