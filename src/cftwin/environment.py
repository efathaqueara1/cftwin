"""Environment acceleration of fatigue crack growth.

The crack-growth core in :mod:`cftwin.mechanics` multiplies the inert (air)
growth rate by a dimensionless factor ``F_env >= 1``::

    da/dN = C * F_env * dK_eff**m

This module defines the interface an environment model must satisfy and two
implementations:

* :class:`NoEnvironment` - ``F_env = 1`` (inert / air behaviour).
* :class:`IllustrativeRiseTimeEnvironment` - a smooth, saturating function of
  loading rise time and temperature.

.. warning::

   :class:`IllustrativeRiseTimeEnvironment` is a **placeholder functional
   form**. It is NOT an ASME code-case correlation, NOT a regulatory
   correlation, and NOT a fit to any experimental data set. It exists so that
   the rest of the package has a rise-time- and temperature-dependent term to
   exercise. For engineering work, write a class with the same ``factor``
   method that implements a correlation you are qualified and entitled to use
   (qualified environmental fatigue data for reactor coolant environments are
   discussed in, for example, NUREG/CR-6909) and pass it to
   :class:`cftwin.mechanics.CrackGrowthModel`.

Units: rise time in seconds, temperature in degrees Celsius.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = [
    "EnvironmentFactor",
    "NoEnvironment",
    "IllustrativeRiseTimeEnvironment",
]


@runtime_checkable
class EnvironmentFactor(Protocol):
    """Interface for an environment acceleration model.

    Any object with a ``factor(rise_time_s, temperature_C)`` method returning
    a non-negative float can be plugged into the crack-growth model.
    """

    def factor(self, rise_time_s: float, temperature_C: float) -> float:
        """Return the multiplier on the inert crack-growth rate."""
        ...


@dataclass(frozen=True)
class NoEnvironment:
    """Inert environment: the growth rate is not modified (``F_env = 1``)."""

    def factor(self, rise_time_s: float = 1.0, temperature_C: float = 25.0) -> float:
        return 1.0


@dataclass(frozen=True)
class IllustrativeRiseTimeEnvironment:
    """ILLUSTRATIVE rise-time / temperature dependent acceleration factor.

    **This is a placeholder functional form, not a code-case or regulatory
    correlation, and its parameters are not material data.**

    The factor is::

        F_env = 1 + (f_max - 1) * g(t_r) * h(T)

        g(t_r) = (t_r / t_half)**p / (1 + (t_r / t_half)**p)
        h(T)   = clip((T - T_onset) / (T_full - T_onset), 0, 1)

    so that

    * ``F_env`` increases monotonically with rise time ``t_r`` (slower loading
      gives the environment more time to act),
    * ``F_env`` saturates at ``f_max`` for very long rise times at or above
      ``T_full``,
    * ``F_env = 1`` at or below ``T_onset`` and for vanishing rise time.

    All parameters are supplied by the user; there are deliberately no default
    values for the physical ones.

    Parameters
    ----------
    f_max:
        Saturation value of the factor (``>= 1``).
    rise_time_half_s:
        Rise time [s] at which half of the enhancement ``f_max - 1`` is
        reached (at full temperature).
    temperature_onset_C, temperature_full_C:
        Temperatures [deg C] between which the enhancement ramps linearly
        from zero to its full value.
    exponent:
        Shape exponent ``p > 0`` of the rise-time dependence.
    """

    f_max: float
    rise_time_half_s: float
    temperature_onset_C: float
    temperature_full_C: float
    exponent: float = 1.0

    def __post_init__(self) -> None:
        if self.f_max < 1.0:
            raise ValueError("f_max must be >= 1")
        if self.rise_time_half_s <= 0.0:
            raise ValueError("rise_time_half_s must be positive")
        if self.exponent <= 0.0:
            raise ValueError("exponent must be positive")
        if self.temperature_full_C <= self.temperature_onset_C:
            raise ValueError("temperature_full_C must exceed temperature_onset_C")

    def factor(self, rise_time_s: float, temperature_C: float) -> float:
        if rise_time_s < 0.0:
            raise ValueError("rise_time_s must be non-negative")
        x = (rise_time_s / self.rise_time_half_s) ** self.exponent
        g = x / (1.0 + x)
        span = self.temperature_full_C - self.temperature_onset_C
        h = min(1.0, max(0.0, (temperature_C - self.temperature_onset_C) / span))
        return 1.0 + (self.f_max - 1.0) * g * h

    @classmethod
    def demo(cls) -> "IllustrativeRiseTimeEnvironment":
        """Parameter set used by the bundled demo and tests.

        The numbers are arbitrary round values chosen only to make the
        synthetic demonstration interesting. They carry no physical authority.
        """
        return cls(
            f_max=6.0,
            rise_time_half_s=30.0,
            temperature_onset_C=150.0,
            temperature_full_C=300.0,
            exponent=1.0,
        )
