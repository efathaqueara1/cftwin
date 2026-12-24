"""Prior distributions for Paris-Walker crack-growth parameters.

.. warning::

   The two presets in this module, :func:`illustrative_316L` and
   :func:`illustrative_alloy690`, contain **order-of-magnitude placeholder
   numbers for demonstration only**. They are not taken from any code,
   standard, report or test programme, and they MUST be replaced with
   qualified, traceable material data before any engineering use.

Units: ``C`` in (m/cycle) / (MPa*sqrt(m))**m, ``dK_th`` in MPa*sqrt(m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CrackGrowthPrior", "illustrative_316L", "illustrative_alloy690"]


@dataclass(frozen=True)
class CrackGrowthPrior:
    """Bivariate normal prior on ``(log10 C, m)`` plus fixed model constants.

    Parameters
    ----------
    name:
        Free-text label.
    log10C_mean, log10C_sd:
        Mean and standard deviation of ``log10(C)``.
    m_mean, m_sd:
        Mean and standard deviation of the Paris exponent.
    correlation:
        Correlation coefficient between ``log10 C`` and ``m`` (typically
        strongly negative for fits to crack-growth data).
    gamma:
        Walker exponent, treated as known.
    dK_th:
        Threshold on the effective stress intensity range, treated as known.
        Zero disables the threshold.
    """

    name: str
    log10C_mean: float
    log10C_sd: float
    m_mean: float
    m_sd: float
    correlation: float = 0.0
    gamma: float = 1.0
    dK_th: float = 0.0

    def __post_init__(self) -> None:
        if self.log10C_sd < 0.0 or self.m_sd < 0.0:
            raise ValueError("standard deviations must be non-negative")
        if not -1.0 < self.correlation < 1.0:
            raise ValueError("correlation must lie strictly between -1 and 1")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("Walker gamma must lie in (0, 1]")
        if self.dK_th < 0.0:
            raise ValueError("dK_th must be non-negative")

    @property
    def C_central(self) -> float:
        """Paris coefficient at the prior mean of ``log10 C``."""
        return 10.0**self.log10C_mean

    def covariance(self) -> np.ndarray:
        """2x2 covariance matrix of ``(log10 C, m)``."""
        cov = self.correlation * self.log10C_sd * self.m_sd
        return np.array([[self.log10C_sd**2, cov], [cov, self.m_sd**2]])

    def sample(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``n`` samples; returns ``(log10C, m)`` arrays of length ``n``."""
        z1 = rng.standard_normal(n)
        z2 = rng.standard_normal(n)
        rho = self.correlation
        log10C = self.log10C_mean + self.log10C_sd * z1
        m = self.m_mean + self.m_sd * (rho * z1 + np.sqrt(1.0 - rho**2) * z2)
        return log10C, m


def illustrative_316L() -> CrackGrowthPrior:
    """ILLUSTRATIVE prior labelled "316L" - placeholder numbers only.

    The values are order-of-magnitude placeholders for demonstration: a
    Paris coefficient of roughly 1e-11.5 (m/cycle)/(MPa*sqrt(m))**m with an
    exponent near 3, an assumed negative correlation, an assumed Walker
    exponent and the threshold disabled. They are NOT qualified material
    data and MUST be replaced with qualified data before any engineering use.
    """
    return CrackGrowthPrior(
        name="illustrative 316L (placeholder values)",
        log10C_mean=-11.5,
        log10C_sd=0.30,
        m_mean=3.0,
        m_sd=0.20,
        correlation=-0.7,
        gamma=0.7,
        dK_th=0.0,
    )


def illustrative_alloy690() -> CrackGrowthPrior:
    """ILLUSTRATIVE prior labelled "Alloy 690" - placeholder numbers only.

    The values are order-of-magnitude placeholders for demonstration, chosen
    merely to differ from :func:`illustrative_316L` so that two "materials"
    can be exercised. They are NOT qualified material data and MUST be
    replaced with qualified data before any engineering use.
    """
    return CrackGrowthPrior(
        name="illustrative Alloy 690 (placeholder values)",
        log10C_mean=-11.7,
        log10C_sd=0.35,
        m_mean=3.1,
        m_sd=0.20,
        correlation=-0.7,
        gamma=0.7,
        dK_th=0.0,
    )
