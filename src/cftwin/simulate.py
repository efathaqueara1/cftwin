"""Synthetic populations of cracked components.

Everything produced here is **synthetic**: "true" crack-growth parameters are
drawn from an illustrative prior, cracks are grown with the same Paris-Walker
model the twin uses, and inspection results are the true size plus normal
sizing noise. The purpose is to exercise and benchmark the software, not to
represent any real component, plant or test programme.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .environment import IllustrativeRiseTimeEnvironment
from .materials import CrackGrowthPrior, illustrative_316L, illustrative_alloy690
from .mechanics import CrackGrowthModel, LoadBlock, Loading, LoadSpectrum

__all__ = [
    "Scenario",
    "SyntheticComponent",
    "block_spectrum",
    "demo_scenario",
    "simulate_population",
]


@dataclass(frozen=True)
class Scenario:
    """Everything that defines a synthetic study.

    Attributes
    ----------
    prior:
        Distribution of the true ``(log10 C, m)`` across the population.
    model:
        Crack-growth model (geometry, Walker exponent, environment).
    spectrum:
        Load history applied to every component.
    inspection_cycles:
        Cycle counts at which every component is inspected (increasing).
    a0_median, a0_log_sd:
        Lognormal scatter of the initial crack size [m].
    env_mult_log_sd:
        Lognormal scatter (sd of the natural log, median 1) of the
        component-to-component multiplier on the environmental enhancement.
    sizing_sd:
        Standard deviation of the NDE sizing error [m].
    a_crit:
        Critical crack size [m]; reaching it defines end of life.
    detection_threshold:
        If given, sized values below it are not reported (non-detection).
    """

    name: str
    prior: CrackGrowthPrior
    model: CrackGrowthModel
    spectrum: LoadSpectrum
    inspection_cycles: tuple
    a0_median: float
    a0_log_sd: float
    env_mult_log_sd: float
    sizing_sd: float
    a_crit: float
    detection_threshold: Optional[float] = None

    def __post_init__(self) -> None:
        cycles = tuple(float(c) for c in self.inspection_cycles)
        if not cycles or any(b <= a for a, b in zip(cycles, cycles[1:])) or cycles[0] <= 0.0:
            raise ValueError("inspection_cycles must be positive and strictly increasing")
        object.__setattr__(self, "inspection_cycles", cycles)
        if self.a_crit <= self.a0_median:
            raise ValueError("a_crit must exceed the median initial crack size")


@dataclass(frozen=True)
class SyntheticComponent:
    """One synthetic component with its hidden truth and its inspection record.

    ``measured_sizes`` holds ``nan`` where the inspection reported no
    indication. ``life_cycles`` is the true number of cycles to ``a_crit``
    (``inf`` if it is never reached).
    """

    index: int
    log10C: float
    m: float
    a0: float
    env_mult: float
    inspection_cycles: np.ndarray
    true_sizes: np.ndarray
    measured_sizes: np.ndarray
    life_cycles: float


def block_spectrum(
    dsigma: float,
    R: float,
    temperature_C: float,
    rise_times_s: Sequence[float],
    block_cycles: Sequence[float],
) -> LoadSpectrum:
    """Constant-amplitude spectrum whose rise time changes from block to block.

    ``rise_times_s[i]`` applies for ``block_cycles[i]`` cycles; the last rise
    time continues indefinitely (its entry in ``block_cycles`` is only a
    nominal length).
    """
    if len(rise_times_s) != len(block_cycles) or not rise_times_s:
        raise ValueError("rise_times_s and block_cycles must be non-empty and of equal length")
    return LoadSpectrum(
        tuple(
            LoadBlock(Loading(dsigma, R, rise_time_s=t, temperature_C=temperature_C), n)
            for t, n in zip(rise_times_s, block_cycles)
        )
    )


def demo_scenario(material: str = "316L") -> Scenario:
    """Scenario used by ``python -m cftwin demo`` and by the benchmark.

    Every number in it is an illustrative placeholder: an edge-crack-like
    constant geometry factor, a 120 MPa stress range at R = 0.2 and 300 deg C,
    a rise time that changes from 10 s to 100 s after 60 000 cycles, a 2 mm
    initial flaw, a 12 mm critical size, inspections every 15 000 cycles and a
    0.3 mm sizing error. None of it describes a real component.
    """
    key = material.lower().replace(" ", "").replace("-", "")
    if key in ("316l", "ss316l"):
        prior = illustrative_316L()
    elif key in ("690", "alloy690", "a690"):
        prior = illustrative_alloy690()
    else:
        raise ValueError("material must be '316L' or 'alloy690'")
    model = CrackGrowthModel.for_material(
        prior,
        Y=1.12,
        environment=IllustrativeRiseTimeEnvironment.demo(),
        a_max=0.05,
    )
    spectrum = block_spectrum(
        dsigma=120.0, R=0.2, temperature_C=300.0,
        rise_times_s=(10.0, 100.0), block_cycles=(60_000.0, 60_000.0),
    )
    return Scenario(
        name=f"synthetic demo, {prior.name}",
        prior=prior,
        model=model,
        spectrum=spectrum,
        inspection_cycles=tuple(15_000.0 * k for k in range(1, 9)),
        a0_median=2.0e-3,
        a0_log_sd=0.10,
        env_mult_log_sd=0.30,
        sizing_sd=0.3e-3,
        a_crit=12.0e-3,
        detection_threshold=1.0e-3,
    )


def simulate_population(scenario: Scenario, n: int, seed: Optional[int] = None) -> list:
    """Simulate ``n`` synthetic components and their inspection records.

    Deterministic for a given ``seed``. Returns a list of
    :class:`SyntheticComponent`.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = np.random.default_rng(seed)
    sc = scenario
    log10C, m = sc.prior.sample(rng, n)
    a0 = sc.a0_median * np.exp(sc.a0_log_sd * rng.standard_normal(n))
    if sc.env_mult_log_sd > 0.0:
        env_mult = np.exp(sc.env_mult_log_sd * rng.standard_normal(n))
    else:
        env_mult = np.ones(n)
    C = 10.0**log10C

    cycles = np.asarray(sc.inspection_cycles, dtype=float)
    true_sizes = np.empty((n, cycles.size))
    a = a0.copy()
    previous = 0.0
    for k, cycle in enumerate(cycles):
        a = np.atleast_1d(
            sc.model.advance(a, cycle - previous, sc.spectrum, C, m, env_mult, start_cycle=previous)
        )
        true_sizes[:, k] = a
        previous = cycle

    life = np.atleast_1d(sc.model.cycles_to_size(a0, sc.a_crit, sc.spectrum, C, m, env_mult))

    measured = true_sizes + sc.sizing_sd * rng.standard_normal(true_sizes.shape)
    if sc.detection_threshold is not None:
        measured = np.where(measured >= sc.detection_threshold, measured, np.nan)
    else:
        measured = np.maximum(measured, 0.0)

    return [
        SyntheticComponent(
            index=i,
            log10C=float(log10C[i]),
            m=float(m[i]),
            a0=float(a0[i]),
            env_mult=float(env_mult[i]),
            inspection_cycles=cycles.copy(),
            true_sizes=true_sizes[i].copy(),
            measured_sizes=measured[i].copy(),
            life_cycles=float(life[i]),
        )
        for i in range(n)
    ]
