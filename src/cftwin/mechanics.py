"""Linear-elastic fracture mechanics core: Paris-Walker fatigue crack growth.

Units (used consistently throughout the package)
-------------------------------------------------
* crack size ``a``: metres [m]
* stress range ``dsigma``: megapascals [MPa]
* stress intensity range ``dK``: MPa*sqrt(m)
* growth rate ``da/dN``: metres per cycle [m/cycle]
* Paris coefficient ``C``: (m/cycle) / (MPa*sqrt(m))**m
* cycles ``N``: dimensionless count (may be fractional in the integrator)

Model
-----
::

    dK      = Y * dsigma * sqrt(pi * a)                 stress intensity range
    dK_eff  = dK / (1 - R)**(1 - gamma)                 Walker mean-stress correction
    da/dN   = C * F_env * dK_eff**m   if dK_eff > dK_th Paris law with environment factor
            = 0                       otherwise

``Y`` is a geometry factor (a constant, or a callable of crack size), ``R`` is
the stress ratio (min/max), ``gamma`` is the Walker exponent (``gamma = 1``
means no mean-stress effect) and ``F_env`` is a dimensionless environment
acceleration factor (see :mod:`cftwin.environment`).

References
----------
* Paris, P. and Erdogan, F. (1963). A critical analysis of crack propagation
  laws. Journal of Basic Engineering, 85(4), 528-533.
* Walker, K. (1970). The effect of stress ratio during crack propagation and
  fatigue for 2024-T3 and 7075-T6 aluminum. In Effects of Environment and
  Complex Load History on Fatigue Life, ASTM STP 462.

The model is plain LEFM. It has no plasticity correction, no crack closure
model beyond the Walker term, no load-sequence (retardation) effects, no
small-crack behaviour and no time-dependent (stress corrosion) growth term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np

from .environment import EnvironmentFactor, NoEnvironment

__all__ = [
    "GeometryFactor",
    "Loading",
    "LoadBlock",
    "LoadSpectrum",
    "CrackGrowthModel",
    "stress_intensity_range",
    "walker_effective_range",
    "growth_rate",
    "integrate_crack_growth",
    "cycles_to_size",
    "cycles_to_size_closed_form",
    "size_after_cycles_closed_form",
]

#: Geometry factor: a constant, or a callable mapping an array of crack sizes
#: [m] to an array of Y values of the same shape.
GeometryFactor = Union[float, Callable[[np.ndarray], np.ndarray]]

_MAX_STEPS = 200_000


# --------------------------------------------------------------------------
# Point-wise relations
# --------------------------------------------------------------------------
def _geometry(Y: GeometryFactor, a: np.ndarray):
    if callable(Y):
        return np.asarray(Y(a), dtype=float)
    return float(Y)


def _unwrap(x: np.ndarray):
    """Return a Python float for 0-d results, otherwise the array."""
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x


def _walker_denominator(R: float, gamma: float) -> float:
    if not R < 1.0:
        raise ValueError("stress ratio R must be < 1")
    return (1.0 - R) ** (1.0 - gamma)


def stress_intensity_range(a, dsigma: float, Y: GeometryFactor = 1.0):
    """Stress intensity range ``dK = Y * dsigma * sqrt(pi * a)`` [MPa*sqrt(m)].

    Parameters
    ----------
    a:
        Crack size [m], scalar or array.
    dsigma:
        Stress range [MPa].
    Y:
        Geometry factor: constant or callable of ``a`` (vectorised).
    """
    a_arr = np.asarray(a, dtype=float)
    if np.any(a_arr < 0.0):
        raise ValueError("crack size must be non-negative")
    return _unwrap(_geometry(Y, a_arr) * dsigma * np.sqrt(np.pi * a_arr))


def walker_effective_range(dK, R: float = 0.0, gamma: float = 1.0):
    """Walker effective range ``dK_eff = dK / (1 - R)**(1 - gamma)``.

    At ``R = 0`` (or ``gamma = 1``) this is the identity, so the growth law
    reduces to the plain Paris law. The relation is normally used for
    ``0 <= R < 1``; the formula is applied as written for negative ``R`` and
    it is the user's responsibility to decide whether that is appropriate.
    """
    return _unwrap(np.asarray(dK, dtype=float) / _walker_denominator(R, gamma))


def growth_rate(
    dK,
    C,
    m,
    R: float = 0.0,
    gamma: float = 1.0,
    F_env=1.0,
    dK_th: float = 0.0,
):
    """Crack growth rate ``da/dN = C * F_env * dK_eff**m`` [m/cycle].

    The rate is zero when the Walker-effective range ``dK_eff`` does not
    exceed the threshold ``dK_th``.
    """
    if np.any(np.asarray(F_env) < 0.0):
        raise ValueError("F_env must be non-negative")
    dK_eff = np.asarray(dK, dtype=float) / _walker_denominator(R, gamma)
    rate = np.asarray(C, dtype=float) * np.asarray(F_env, dtype=float) * dK_eff ** np.asarray(m, dtype=float)
    return _unwrap(np.where(dK_eff > dK_th, rate, 0.0))


# --------------------------------------------------------------------------
# Loading description
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Loading:
    """A constant-amplitude loading condition.

    Parameters
    ----------
    dsigma:
        Stress range [MPa].
    R:
        Stress ratio (minimum / maximum stress), ``R < 1``.
    rise_time_s:
        Loading rise time [s]; only used by the environment model.
    temperature_C:
        Temperature [deg C]; only used by the environment model.
    """

    dsigma: float
    R: float = 0.0
    rise_time_s: float = 1.0
    temperature_C: float = 25.0

    def __post_init__(self) -> None:
        if self.dsigma < 0.0:
            raise ValueError("dsigma must be non-negative")
        if not self.R < 1.0:
            raise ValueError("R must be < 1")
        if self.rise_time_s < 0.0:
            raise ValueError("rise_time_s must be non-negative")


@dataclass(frozen=True)
class LoadBlock:
    """``n_cycles`` cycles of one :class:`Loading` condition."""

    loading: Loading
    n_cycles: float

    def __post_init__(self) -> None:
        if not self.n_cycles > 0.0:
            raise ValueError("n_cycles must be positive")


@dataclass(frozen=True)
class LoadSpectrum:
    """A sequence of constant-amplitude blocks applied in order from cycle 0.

    After the last block has been used up, the loading of the last block is
    assumed to continue indefinitely. This is what the prognosis functions
    rely on when they look beyond the end of the defined history.
    """

    blocks: tuple[LoadBlock, ...]

    def __post_init__(self) -> None:
        blocks = tuple(self.blocks)
        if not blocks:
            raise ValueError("a LoadSpectrum needs at least one block")
        object.__setattr__(self, "blocks", blocks)

    @classmethod
    def constant(cls, loading: Loading) -> "LoadSpectrum":
        """Spectrum consisting of one condition for all time."""
        return cls((LoadBlock(loading, math.inf),))

    def loading_at(self, cycle: float) -> Loading:
        """Loading condition in force at a given cycle count."""
        return self.segments(cycle, 1.0)[0][0]

    def segments(self, start_cycle: float = 0.0, n_cycles: float = math.inf) -> list[tuple[Loading, float]]:
        """Split ``[start_cycle, start_cycle + n_cycles)`` into constant pieces.

        Returns a list of ``(loading, length_in_cycles)``. The last piece has
        infinite length when ``n_cycles`` is infinite.
        """
        if start_cycle < 0.0 or n_cycles < 0.0:
            raise ValueError("start_cycle and n_cycles must be non-negative")
        out: list[tuple[Loading, float]] = []
        block_start = 0.0
        current = float(start_cycle)
        remaining = float(n_cycles)
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            block_end = math.inf if i == last else block_start + block.n_cycles
            if remaining > 0.0 and current < block_end:
                length = min(remaining, block_end - current)
                out.append((block.loading, length))
                if math.isinf(length):
                    remaining = 0.0
                else:
                    current += length
                    remaining -= length
            block_start = block_end
        return out


def _as_segments(loading, start_cycle: float, n_cycles: float) -> list[tuple[Loading, float]]:
    if isinstance(loading, Loading):
        return [(loading, float(n_cycles))] if n_cycles > 0.0 else []
    if isinstance(loading, LoadSpectrum):
        return loading.segments(start_cycle, n_cycles)
    raise TypeError("loading must be a Loading or a LoadSpectrum")


# --------------------------------------------------------------------------
# Numerical integration
# --------------------------------------------------------------------------
def _march(
    a0: np.ndarray,
    budget: np.ndarray,
    a_stop: float,
    CF: np.ndarray,
    m: np.ndarray,
    S: float,
    Y: GeometryFactor,
    dK_th: float,
    max_rel_growth: float,
):
    """Advance every particle until its cycle budget is spent or ``a_stop`` is reached.

    All array arguments are 1-D and of equal length. ``CF`` is the product
    ``C * F_env`` and ``S`` the Walker-effective stress range, so that
    ``da/dN = CF * (Y * S * sqrt(pi * a))**m``.

    The cycle block taken by each particle is chosen adaptively so that the
    crack grows by at most ``max_rel_growth`` (relative) per block; each block
    is integrated with a classical fourth-order Runge-Kutta step. The block
    that crosses ``a_stop`` is replaced by a Simpson quadrature of
    ``dN = da / (da/dN)`` so the crossing cycle count is accurate.

    Returns ``(a, n_used, reached)``. ``n_used`` is infinite for a particle
    with an infinite budget whose growth rate is zero.
    """
    a = np.array(a0, dtype=float)
    n_left = np.array(budget, dtype=float)
    n_used = np.zeros_like(a)
    reached = a >= a_stop
    a[reached] = a_stop

    def rate(a_sub: np.ndarray, idx: np.ndarray) -> np.ndarray:
        dK_eff = _geometry(Y, a_sub) * S * np.sqrt(np.pi * a_sub)
        r = CF[idx] * dK_eff ** m[idx]
        if dK_th > 0.0:
            r = np.where(dK_eff > dK_th, r, 0.0)
        return r

    active = np.flatnonzero(~reached & (n_left > 0.0))
    steps = 0
    while active.size:
        steps += 1
        if steps > _MAX_STEPS:
            raise RuntimeError(
                "crack-growth integration did not terminate; check the geometry "
                "factor and the requested target size"
            )
        aa = a[active]
        k1 = rate(aa, active)

        stalled = ~(k1 > 0.0)
        if stalled.any():
            idx = active[stalled]
            n_used[idx] += n_left[idx]
            n_left[idx] = 0.0
            keep = ~stalled
            active, aa, k1 = active[keep], aa[keep], k1[keep]
            if not active.size:
                break

        dn = np.minimum(n_left[active], max_rel_growth * aa / k1)
        k2 = rate(aa + 0.5 * dn * k1, active)
        k3 = rate(aa + 0.5 * dn * k2, active)
        k4 = rate(aa + dn * k3, active)
        a_new = aa + dn * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

        hit = a_new >= a_stop
        if hit.any():
            idx = active[hit]
            lo = aa[hit]
            mid = 0.5 * (lo + a_stop)
            hi = np.full_like(lo, a_stop)
            with np.errstate(divide="ignore", invalid="ignore"):
                n_rem = (a_stop - lo) / 6.0 * (
                    1.0 / k1[hit] + 4.0 / rate(mid, idx) + 1.0 / rate(hi, idx)
                )
            linear = dn[hit] * (a_stop - lo) / (a_new[hit] - lo)
            n_rem = np.where(np.isfinite(n_rem), n_rem, linear)
            n_used[idx] += np.minimum(n_rem, dn[hit])
            n_left[idx] = 0.0
            a[idx] = a_stop
            reached[idx] = True

        go = ~hit
        idx = active[go]
        a[idx] = a_new[go]
        n_used[idx] += dn[go]
        n_left[idx] -= dn[go]
        active = idx[n_left[idx] > 0.0]

    return a, n_used, reached


def _broadcast_1d(*args):
    arrays = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in args])
    shape = arrays[0].shape
    return [np.array(x, dtype=float).reshape(-1) for x in arrays], shape


def _check_step(max_rel_growth: float) -> None:
    if not 0.0 < max_rel_growth <= 0.5:
        raise ValueError("max_rel_growth must be in (0, 0.5]")


def integrate_crack_growth(
    a0,
    n_cycles,
    dsigma: float,
    C,
    m,
    *,
    Y: GeometryFactor = 1.0,
    R: float = 0.0,
    gamma: float = 1.0,
    F_env=1.0,
    dK_th: float = 0.0,
    a_max: float = 1.0,
    max_rel_growth: float = 0.05,
):
    """Crack size after ``n_cycles`` constant-amplitude cycles.

    Vectorised over ``a0``, ``n_cycles``, ``C``, ``m`` and ``F_env`` (NumPy
    broadcasting), which is how a particle ensemble is propagated.

    Parameters
    ----------
    a0:
        Initial crack size [m].
    n_cycles:
        Number of cycles to apply.
    dsigma, R:
        Stress range [MPa] and stress ratio.
    C, m:
        Paris coefficient and exponent.
    Y, gamma, F_env, dK_th:
        Geometry factor, Walker exponent, environment factor, threshold.
    a_max:
        Cap on crack size [m]. With ``m > 2`` the Paris law reaches infinite
        size in a finite number of cycles, so the integration is stopped at
        ``a_max`` and the crack is held there. LEFM has usually lost its
        validity long before this cap.
    max_rel_growth:
        Largest relative crack extension allowed in one integration block.
    """
    _check_step(max_rel_growth)
    if np.any(np.asarray(n_cycles) < 0.0):
        raise ValueError("n_cycles must be non-negative")
    (a0_, n_, C_, m_, F_), shape = _broadcast_1d(a0, n_cycles, C, m, F_env)
    if np.any(a0_ < 0.0):
        raise ValueError("crack size must be non-negative")
    S = dsigma / _walker_denominator(R, gamma)
    a, _, _ = _march(a0_, n_, a_max, C_ * F_, m_, S, Y, dK_th, max_rel_growth)
    return _unwrap(a.reshape(shape))


def cycles_to_size(
    a0,
    a_target: float,
    dsigma: float,
    C,
    m,
    *,
    Y: GeometryFactor = 1.0,
    R: float = 0.0,
    gamma: float = 1.0,
    F_env=1.0,
    dK_th: float = 0.0,
    max_rel_growth: float = 0.05,
):
    """Number of constant-amplitude cycles to grow from ``a0`` to ``a_target``.

    Numerical counterpart of :func:`cycles_to_size_closed_form` that also
    supports a callable geometry factor and a threshold. Returns ``0`` where
    ``a0 >= a_target`` and ``inf`` where the crack does not grow.
    """
    _check_step(max_rel_growth)
    (a0_, C_, m_, F_), shape = _broadcast_1d(a0, C, m, F_env)
    S = dsigma / _walker_denominator(R, gamma)
    budget = np.full_like(a0_, np.inf)
    _, n_used, _ = _march(a0_, budget, float(a_target), C_ * F_, m_, S, Y, dK_th, max_rel_growth)
    return _unwrap(n_used.reshape(shape))


# --------------------------------------------------------------------------
# Closed forms (constant Y, no threshold) - used for verification
# --------------------------------------------------------------------------
def _closed_form_constant(dsigma, C, m, Y, R, gamma, F_env):
    if callable(Y):
        raise TypeError("the closed form requires a constant geometry factor Y")
    S = float(Y) * dsigma / _walker_denominator(R, gamma) * math.sqrt(math.pi)
    m = np.asarray(m, dtype=float)
    k = np.asarray(C, dtype=float) * np.asarray(F_env, dtype=float) * S**m
    return k, m


def cycles_to_size_closed_form(
    a0,
    a_f,
    dsigma: float,
    C,
    m,
    *,
    Y: float = 1.0,
    R: float = 0.0,
    gamma: float = 1.0,
    F_env=1.0,
):
    """Closed-form cycles from ``a0`` to ``a_f`` for constant ``Y`` and no threshold.

    With ``k = C * F_env * (Y * dsigma_eff * sqrt(pi))**m`` and
    ``dsigma_eff = dsigma / (1 - R)**(1 - gamma)``::

        N = (a_f**(1 - m/2) - a0**(1 - m/2)) / ((1 - m/2) * k)     m != 2
        N = ln(a_f / a0) / k                                       m == 2
    """
    k, m = _closed_form_constant(dsigma, C, m, Y, R, gamma, F_env)
    a0 = np.asarray(a0, dtype=float)
    a_f = np.asarray(a_f, dtype=float)
    e = 1.0 - 0.5 * m
    is_two = np.isclose(e, 0.0)
    e_safe = np.where(is_two, 1.0, e)
    general = (a_f**e_safe - a0**e_safe) / (e_safe * k)
    return _unwrap(np.where(is_two, np.log(a_f / a0) / k, general))


def size_after_cycles_closed_form(
    a0,
    n_cycles,
    dsigma: float,
    C,
    m,
    *,
    Y: float = 1.0,
    R: float = 0.0,
    gamma: float = 1.0,
    F_env=1.0,
):
    """Closed-form crack size after ``n_cycles`` (constant ``Y``, no threshold).

    Inverse of :func:`cycles_to_size_closed_form`. Returns ``inf`` once the
    cycle count exceeds the finite blow-up life of the Paris law (``m > 2``).
    """
    k, m = _closed_form_constant(dsigma, C, m, Y, R, gamma, F_env)
    a0 = np.asarray(a0, dtype=float)
    n = np.asarray(n_cycles, dtype=float)
    e = 1.0 - 0.5 * m
    is_two = np.isclose(e, 0.0)
    e_safe = np.where(is_two, 1.0, e)
    base = a0**e_safe + e_safe * k * n
    with np.errstate(invalid="ignore", divide="ignore"):
        general = np.where(base > 0.0, np.abs(base) ** (1.0 / e_safe), np.inf)
    return _unwrap(np.where(is_two, a0 * np.exp(np.where(is_two, k * n, 0.0)), general))


# --------------------------------------------------------------------------
# Model object used by the filter, the prognosis and the simulator
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CrackGrowthModel:
    """Paris-Walker crack-growth model with a pluggable environment term.

    The object bundles everything that is *not* uncertain in the twin
    (geometry factor, Walker exponent, threshold, environment model) so that
    the particle filter, the prognosis functions and the synthetic simulator
    all integrate exactly the same equations.

    Parameters
    ----------
    Y:
        Geometry factor, constant or vectorised callable of crack size [m].
    gamma:
        Walker exponent (1 = no mean-stress effect).
    dK_th:
        Threshold on the effective stress intensity range [MPa*sqrt(m)].
    environment:
        Object with a ``factor(rise_time_s, temperature_C)`` method.
    a_max:
        Cap on crack size [m] during propagation (see
        :func:`integrate_crack_growth`).
    max_rel_growth:
        Largest relative crack extension per integration block.
    """

    Y: GeometryFactor = 1.0
    gamma: float = 1.0
    dK_th: float = 0.0
    environment: EnvironmentFactor = field(default_factory=NoEnvironment)
    a_max: float = 1.0
    max_rel_growth: float = 0.05

    def __post_init__(self) -> None:
        _check_step(self.max_rel_growth)
        if self.a_max <= 0.0:
            raise ValueError("a_max must be positive")
        if self.dK_th < 0.0:
            raise ValueError("dK_th must be non-negative")

    @classmethod
    def for_material(cls, prior, **kwargs) -> "CrackGrowthModel":
        """Build a model taking ``gamma`` and ``dK_th`` from a material prior."""
        return cls(gamma=prior.gamma, dK_th=prior.dK_th, **kwargs)

    # -- point-wise ---------------------------------------------------------
    def environment_factor(self, loading: Loading, env_mult=1.0):
        """Effective environment factor ``1 + env_mult * (F_model - 1)``.

        ``env_mult`` is the (possibly uncertain) multiplier on the
        environmental *enhancement*: 0 recovers inert behaviour, 1 recovers
        the environment model as supplied.
        """
        f_model = float(self.environment.factor(loading.rise_time_s, loading.temperature_C))
        return np.maximum(1.0 + np.asarray(env_mult, dtype=float) * (f_model - 1.0), 0.0)

    def rate(self, a, loading: Loading, C, m, env_mult=1.0):
        """Growth rate [m/cycle] at crack size ``a`` under ``loading``."""
        dK = stress_intensity_range(a, loading.dsigma, self.Y)
        return growth_rate(
            dK, C, m, R=loading.R, gamma=self.gamma,
            F_env=self.environment_factor(loading, env_mult), dK_th=self.dK_th,
        )

    # -- integration --------------------------------------------------------
    def _prepare(self, a, C, m, env_mult):
        (a_, C_, m_, q_), shape = _broadcast_1d(a, C, m, env_mult)
        if np.any(a_ < 0.0):
            raise ValueError("crack size must be non-negative")
        return a_, C_, m_, q_, shape

    def advance(self, a, n_cycles: float, loading, C, m, env_mult=1.0, start_cycle: float = 0.0):
        """Crack size after ``n_cycles`` more cycles.

        ``loading`` is a :class:`Loading` (constant amplitude) or a
        :class:`LoadSpectrum`; for a spectrum, ``start_cycle`` says where in
        the history the propagation starts. Vectorised over ``a``, ``C``,
        ``m`` and ``env_mult``. Crack size is capped at ``a_max``.
        """
        if n_cycles < 0.0:
            raise ValueError("n_cycles must be non-negative")
        a_, C_, m_, q_, shape = self._prepare(a, C, m, env_mult)
        for seg, length in _as_segments(loading, start_cycle, n_cycles):
            S = seg.dsigma / _walker_denominator(seg.R, self.gamma)
            CF = C_ * self.environment_factor(seg, q_)
            a_, _, _ = _march(
                a_, np.full_like(a_, length), self.a_max, CF, m_, S,
                self.Y, self.dK_th, self.max_rel_growth,
            )
        return _unwrap(a_.reshape(shape))

    def cycles_to_size(self, a, a_target: float, loading, C, m, env_mult=1.0, start_cycle: float = 0.0):
        """Cycles needed to grow from ``a`` to ``a_target``.

        Returns 0 where ``a >= a_target`` and ``inf`` where the crack never
        gets there (zero growth rate). For a :class:`LoadSpectrum` the
        loading history is followed from ``start_cycle`` onwards, the last
        block being continued indefinitely.
        """
        a_, C_, m_, q_, shape = self._prepare(a, C, m, env_mult)
        total = np.zeros_like(a_)
        pending = np.flatnonzero(a_ < a_target)
        for seg, length in _as_segments(loading, start_cycle, math.inf):
            if not pending.size:
                break
            S = seg.dsigma / _walker_denominator(seg.R, self.gamma)
            CF = C_[pending] * self.environment_factor(seg, q_[pending])
            a_new, used, reached = _march(
                a_[pending], np.full(pending.size, length), float(a_target), CF,
                m_[pending], S, self.Y, self.dK_th, self.max_rel_growth,
            )
            a_[pending] = a_new
            total[pending] += used
            pending = pending[~reached]
        return _unwrap(total.reshape(shape))
