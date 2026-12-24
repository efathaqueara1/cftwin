"""From a particle ensemble to decision-relevant quantities.

* posterior mean and credible interval of the current crack size,
* probability that the crack exceeds a critical size ``a_crit`` within a
  horizon of ``N`` further cycles,
* remaining-useful-life (RUL) distribution = cycles until ``a_crit``,
* a risk-informed next-inspection interval.

All of these are statements *under the model and the prior supplied by the
user*. They inform, and do not replace, a code flaw evaluation (for example
under ASME Boiler and Pressure Vessel Code Section XI) and the judgment of
the responsible engineer.

Resolution caveat: a probability estimated from a weighted ensemble cannot be
resolved much below ``1 / ESS`` (ESS = effective sample size). Asking for an
exceedance probability of 1e-4 from a few thousand particles returns a number
dominated by Monte Carlo noise; :func:`recommend_inspection` says so in its
rationale when that is the case.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from .filter import ParticleSet
from .mechanics import CrackGrowthModel, Loading, LoadSpectrum

__all__ = [
    "CrackSizeSummary",
    "RULSummary",
    "InspectionRecommendation",
    "weighted_quantile",
    "crack_size_summary",
    "rul_samples",
    "rul_summary",
    "exceedance_probability",
    "exceedance_from_rul",
    "recommend_inspection",
]

LoadingLike = Union[Loading, LoadSpectrum]


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q):
    """Weighted quantile (inverse-CDF definition).

    Returns the smallest value ``v`` such that the total weight of samples
    ``<= v`` is at least ``q``. ``q`` may be a scalar or an array; infinite
    values are allowed and sort last.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if np.any((q_arr < 0.0) | (q_arr > 1.0)):
        raise ValueError("quantile levels must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    v = values[order]
    cw = np.cumsum(weights[order])
    cw /= cw[-1]
    idx = np.minimum(np.searchsorted(cw, q_arr - 1e-12, side="left"), v.size - 1)
    out = v[idx]
    return float(out) if out.ndim == 0 else out


# --------------------------------------------------------------------------
# Crack size
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CrackSizeSummary:
    """Posterior summary of crack size [m]."""

    mean: float
    median: float
    lower: float
    upper: float
    level: float

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper


def crack_size_summary(particles: ParticleSet, level: float = 0.90) -> CrackSizeSummary:
    """Posterior mean, median and equal-tailed credible interval of crack size."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    tail = 0.5 * (1.0 - level)
    lo, med, hi = weighted_quantile(particles.a, particles.weights, [tail, 0.5, 1.0 - tail])
    return CrackSizeSummary(
        mean=particles.mean("a"), median=float(med), lower=float(lo), upper=float(hi), level=level
    )


# --------------------------------------------------------------------------
# Remaining useful life and exceedance probability
# --------------------------------------------------------------------------
def rul_samples(
    particles: ParticleSet,
    model: CrackGrowthModel,
    loading: LoadingLike,
    a_crit: float,
) -> np.ndarray:
    """Cycles until ``a_crit`` for every particle (0 if already exceeded).

    ``loading`` describes the *future* loading: a constant
    :class:`~cftwin.mechanics.Loading`, or a
    :class:`~cftwin.mechanics.LoadSpectrum` that is followed from the
    particles' current cycle count onwards. ``inf`` marks particles whose
    crack never reaches ``a_crit`` (zero growth rate).
    """
    if a_crit <= 0.0:
        raise ValueError("a_crit must be positive")
    return np.asarray(
        model.cycles_to_size(
            particles.a, a_crit, loading, particles.C, particles.m,
            particles.env_mult, start_cycle=particles.cycles,
        ),
        dtype=float,
    )


def exceedance_from_rul(rul: np.ndarray, weights: np.ndarray, horizon):
    """``P(a >= a_crit within horizon cycles)`` from per-particle RUL values.

    Non-decreasing in ``horizon`` by construction and always in ``[0, 1]``.
    """
    rul = np.asarray(rul, dtype=float)
    weights = np.asarray(weights, dtype=float)
    h = np.asarray(horizon, dtype=float)
    if np.any(h < 0.0):
        raise ValueError("horizon must be non-negative")
    p = np.sum(weights * (rul <= h[..., None]), axis=-1)
    p = np.clip(p, 0.0, 1.0)
    return float(p) if p.ndim == 0 else p


def exceedance_probability(
    particles: ParticleSet,
    model: CrackGrowthModel,
    loading: LoadingLike,
    a_crit: float,
    horizon,
):
    """Probability that the crack reaches ``a_crit`` within ``horizon`` cycles.

    ``horizon`` may be a scalar or an array of cycle counts measured from the
    particles' current state.
    """
    return exceedance_from_rul(rul_samples(particles, model, loading, a_crit), particles.weights, horizon)


@dataclass(frozen=True)
class RULSummary:
    """Summary of the remaining-useful-life distribution [cycles].

    ``quantiles`` maps probability level to cycles. ``p_exceeded_now`` is the
    posterior probability that the crack is already at or beyond ``a_crit``;
    ``p_never`` is the weight of particles that never reach it. The mean is
    not reported because it is infinite whenever ``p_never > 0``.
    """

    median: float
    lower: float
    upper: float
    level: float
    quantiles: dict
    p_exceeded_now: float
    p_never: float

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper


def rul_summary(
    particles: ParticleSet,
    model: CrackGrowthModel,
    loading: LoadingLike,
    a_crit: float,
    level: float = 0.90,
    quantiles=(0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99),
    rul: Optional[np.ndarray] = None,
) -> RULSummary:
    """Remaining-useful-life distribution summarised by quantiles."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if rul is None:
        rul = rul_samples(particles, model, loading, a_crit)
    w = particles.weights
    tail = 0.5 * (1.0 - level)
    lo, med, hi = weighted_quantile(rul, w, [tail, 0.5, 1.0 - tail])
    qs = weighted_quantile(rul, w, list(quantiles))
    return RULSummary(
        median=float(med),
        lower=float(lo),
        upper=float(hi),
        level=level,
        quantiles={float(q): float(v) for q, v in zip(quantiles, qs)},
        p_exceeded_now=float(np.sum(w * (rul <= 0.0))),
        p_never=float(np.sum(w * np.isinf(rul))),
    )


# --------------------------------------------------------------------------
# Inspection planning
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class InspectionRecommendation:
    """Result of :func:`recommend_inspection`.

    Attributes
    ----------
    interval_cycles:
        Recommended number of cycles until the next inspection
        (``cycles_at_p_max / safety_factor``); ``inf`` if the exceedance
        probability never reaches ``p_max`` under the model.
    cycles_at_p_max:
        Cycles after which the exceedance probability first reaches
        ``p_max``.
    next_inspection_cycle:
        Absolute cycle count of the recommended inspection.
    p_exceeded_now:
        Probability that the crack is already at or beyond ``a_crit``.
    rationale:
        Plain-English explanation.
    """

    interval_cycles: float
    cycles_at_p_max: float
    next_inspection_cycle: float
    p_max: float
    safety_factor: float
    p_exceeded_now: float
    rationale: str


def recommend_inspection(
    particles: ParticleSet,
    model: CrackGrowthModel,
    loading: LoadingLike,
    a_crit: float,
    p_max: float = 0.05,
    safety_factor: float = 2.0,
    rul: Optional[np.ndarray] = None,
) -> InspectionRecommendation:
    """Risk-informed next-inspection interval.

    The interval is the number of cycles at which the probability of
    exceeding ``a_crit`` first reaches ``p_max``, divided by
    ``safety_factor``. Smaller ``p_max`` and larger ``safety_factor`` both
    give an earlier inspection.

    This is a decision aid computed from the model and prior supplied; it
    does not replace the inspection intervals and flaw-evaluation rules of
    the governing code or the judgment of the responsible engineer.
    """
    if not 0.0 < p_max < 1.0:
        raise ValueError("p_max must be in (0, 1)")
    if safety_factor < 1.0:
        raise ValueError("safety_factor must be >= 1")
    if rul is None:
        rul = rul_samples(particles, model, loading, a_crit)
    w = particles.weights
    p_now = float(np.sum(w * (rul <= 0.0)))
    n_star = weighted_quantile(rul, w, p_max)
    ess = particles.ess

    caveat = ""
    if p_max * ess < 10.0:
        caveat = (
            f" Caution: with an effective sample size of about {ess:.0f}, a probability "
            f"of {p_max:g} rests on fewer than 10 effective particles and is poorly "
            "resolved; use more particles."
        )
    closing = (
        " This is a model-based decision aid; it does not replace code flaw "
        "evaluation or engineering judgment."
    )

    if p_now >= p_max:
        interval = 0.0
        text = (
            f"The probability that the crack already equals or exceeds the critical size "
            f"({a_crit * 1e3:.2f} mm) is {p_now:.3f}, which is at or above the limit "
            f"p_max = {p_max:g}. Inspect or evaluate now."
        )
    elif math.isinf(n_star):
        interval = math.inf
        text = (
            f"Under the model the probability of reaching the critical size "
            f"({a_crit * 1e3:.2f} mm) never reaches p_max = {p_max:g} (the crack is "
            "predicted not to grow for most of the ensemble). No model-based limit on "
            "the interval results; the interval required by the governing code applies."
        )
    else:
        interval = n_star / safety_factor
        text = (
            f"The probability of reaching the critical size ({a_crit * 1e3:.2f} mm) first "
            f"reaches p_max = {p_max:g} after about {n_star:,.0f} further cycles. Dividing "
            f"by the safety factor {safety_factor:g} gives a recommended interval of about "
            f"{interval:,.0f} cycles (next inspection at about cycle "
            f"{particles.cycles + interval:,.0f})."
        )

    return InspectionRecommendation(
        interval_cycles=float(interval),
        cycles_at_p_max=float(n_star),
        next_inspection_cycle=float(particles.cycles + interval),
        p_max=float(p_max),
        safety_factor=float(safety_factor),
        p_exceeded_now=p_now,
        rationale=text + caveat + closing,
    )
