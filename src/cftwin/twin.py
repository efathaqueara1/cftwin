"""Convenience facade tying the filter and the prognosis functions together.

:class:`CorrosionFatigueTwin` is a thin wrapper: everything it does can be
done with :class:`cftwin.filter.ParticleFilter` and the functions in
:mod:`cftwin.prognosis` directly.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from .filter import ParticleFilter, ParticleSet
from .materials import CrackGrowthPrior
from .mechanics import CrackGrowthModel, Loading, LoadSpectrum
from . import prognosis as _prog

__all__ = ["CorrosionFatigueTwin"]


class CorrosionFatigueTwin:
    """Digital twin of one flaw: model + particle filter + prognosis.

    Parameters
    ----------
    model, prior:
        Crack-growth model and prior on ``(log10 C, m)``.
    loading:
        Loading history and assumed future loading: a constant
        :class:`~cftwin.mechanics.Loading` or a
        :class:`~cftwin.mechanics.LoadSpectrum` indexed by cycle count (its
        last block is assumed to continue indefinitely).
    a0_median, a0_log_sd:
        Lognormal prior on the initial crack size [m].
    a_crit:
        Critical (allowable) crack size [m] used for exceedance, RUL and
        inspection planning. It is an input: derive it from the governing
        flaw-evaluation rules, not from this package.
    sizing_sd:
        Standard deviation of the NDE sizing error [m].
    detection_threshold:
        Optional reporting threshold [m] of the NDE system.
    **filter_options:
        Passed to :class:`~cftwin.filter.ParticleFilter` (``n_particles``,
        ``env_mult_log_sd``, ``seed``, ...).
    """

    def __init__(
        self,
        model: CrackGrowthModel,
        prior: CrackGrowthPrior,
        loading: Union[Loading, LoadSpectrum],
        *,
        a0_median: float,
        a0_log_sd: float = 0.1,
        a_crit: float,
        sizing_sd: float,
        detection_threshold: Optional[float] = None,
        **filter_options,
    ) -> None:
        if a_crit <= 0.0:
            raise ValueError("a_crit must be positive")
        if sizing_sd <= 0.0:
            raise ValueError("sizing_sd must be positive")
        self.model = model
        self.loading = loading
        self.a_crit = float(a_crit)
        self.sizing_sd = float(sizing_sd)
        self.detection_threshold = detection_threshold
        self.filter = ParticleFilter(model, prior, a0_median, a0_log_sd, **filter_options)
        self._rul: Optional[np.ndarray] = None

    # -- state --------------------------------------------------------------
    @property
    def cycles(self) -> float:
        """Cycle count the twin has been advanced to."""
        return self.filter.cycles

    @property
    def particles(self) -> ParticleSet:
        """Snapshot of the current particle ensemble."""
        return self.filter.snapshot()

    def advance_to(self, cycle: float) -> None:
        """Propagate the ensemble to an absolute cycle count (no measurement)."""
        if cycle < self.cycles:
            raise ValueError("cannot move the twin backwards in cycles")
        self.filter.predict(cycle - self.cycles, self.loading)
        self._rul = None

    def assimilate(self, cycle: float, measured_a: Optional[float]) -> float:
        """Advance to ``cycle`` and assimilate an inspection result.

        ``measured_a`` is the reported crack size [m], or ``None`` when the
        inspection reported no indication (requires a detection threshold).
        Returns the effective sample size after re-weighting.
        """
        self.advance_to(cycle)
        ess = self.filter.update(measured_a, self.sizing_sd, self.detection_threshold)
        self._rul = None
        return ess

    # -- prognosis ----------------------------------------------------------
    def _rul_samples(self) -> np.ndarray:
        if self._rul is None:
            self._rul = _prog.rul_samples(self.particles, self.model, self.loading, self.a_crit)
        return self._rul

    def crack_size(self, level: float = 0.90) -> _prog.CrackSizeSummary:
        """Posterior mean and credible interval of the current crack size."""
        return _prog.crack_size_summary(self.particles, level)

    def exceedance_probability(self, horizon):
        """Probability of reaching ``a_crit`` within ``horizon`` further cycles."""
        return _prog.exceedance_from_rul(self._rul_samples(), self.filter.weights, horizon)

    def remaining_life(self, level: float = 0.90) -> _prog.RULSummary:
        """Remaining-useful-life distribution (cycles to ``a_crit``)."""
        return _prog.rul_summary(
            self.particles, self.model, self.loading, self.a_crit, level, rul=self._rul_samples()
        )

    def recommend_inspection(self, p_max: float = 0.05, safety_factor: float = 2.0) -> _prog.InspectionRecommendation:
        """Risk-informed next-inspection interval (see :func:`cftwin.prognosis.recommend_inspection`)."""
        return _prog.recommend_inspection(
            self.particles, self.model, self.loading, self.a_crit,
            p_max=p_max, safety_factor=safety_factor, rul=self._rul_samples(),
        )
