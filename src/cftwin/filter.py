"""Sequential Bayesian updating with a particle filter.

State carried by every particle::

    log10 C      Paris coefficient (log10)             static parameter
    m            Paris exponent                        static parameter
    a            crack size [m]                        dynamic state
    env_mult     multiplier on the environmental       static parameter
                 enhancement (F_env - 1); optional

Between inspections the particles are propagated with the crack-growth model
(:class:`cftwin.mechanics.CrackGrowthModel`). At an inspection they are
re-weighted by the likelihood of the reported crack size under a normal NDE
sizing-error model, and resampled (systematic resampling) when the effective
sample size drops below a threshold. After resampling, a small shrinkage
kernel jitter is applied so that the static parameters do not collapse onto a
handful of distinct values.

Reference
---------
Arulampalam, M. S., Maskell, S., Gordon, N. and Clapp, T. (2002). A tutorial
on particle filters for online nonlinear/non-Gaussian Bayesian tracking.
IEEE Transactions on Signal Processing, 50(2), 174-188.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from .materials import CrackGrowthPrior
from .mechanics import CrackGrowthModel, Loading, LoadSpectrum

__all__ = [
    "ParticleSet",
    "ParticleFilter",
    "effective_sample_size",
    "systematic_resample",
    "normalise_log_weights",
]

_SQRT2 = math.sqrt(2.0)


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size ``1 / sum(w**2)`` of normalised weights."""
    w = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(w * w))


def normalise_log_weights(log_w: np.ndarray) -> np.ndarray:
    """Turn unnormalised log-weights into weights that sum to one.

    Raises ``FloatingPointError`` if every log-weight is ``-inf`` or NaN.
    """
    log_w = np.asarray(log_w, dtype=float)
    peak = np.nanmax(log_w) if log_w.size else -np.inf
    if not np.isfinite(peak):
        raise FloatingPointError("all particle weights are zero")
    w = np.exp(log_w - peak)
    w[~np.isfinite(w)] = 0.0
    return w / w.sum()


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling.

    Returns an index array of the same length as ``weights``; particle ``i``
    is selected either ``floor(N * w_i)`` or ``ceil(N * w_i)`` times.
    """
    w = np.asarray(weights, dtype=float)
    n = w.size
    positions = (rng.random() + np.arange(n)) / n
    cumulative = np.cumsum(w)
    cumulative /= cumulative[-1]
    cumulative[-1] = 1.0
    return np.minimum(np.searchsorted(cumulative, positions, side="right"), n - 1)


def _log_normal_cdf(x: np.ndarray) -> np.ndarray:
    """log of the standard normal CDF, usable far into the lower tail."""
    x = np.asarray(x, dtype=float)
    cdf = 0.5 * np.fromiter((math.erfc(-v / _SQRT2) for v in x.ravel()), dtype=float, count=x.size)
    cdf = cdf.reshape(x.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        tail = -0.5 * x * x - np.log(np.abs(x)) - 0.5 * math.log(2.0 * math.pi)
        return np.where(cdf > 1e-300, np.log(np.maximum(cdf, 1e-300)), tail)


# --------------------------------------------------------------------------
# Particle container
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ParticleSet:
    """Immutable snapshot of a weighted particle ensemble.

    Attributes
    ----------
    log10C, m, a, env_mult:
        Arrays of equal length: parameters and crack size [m] per particle.
    weights:
        Normalised weights (sum to one).
    cycles:
        Cycle count at which the snapshot was taken.
    """

    log10C: np.ndarray
    m: np.ndarray
    a: np.ndarray
    env_mult: np.ndarray
    weights: np.ndarray
    cycles: float = 0.0

    @property
    def n(self) -> int:
        return int(self.a.size)

    @property
    def C(self) -> np.ndarray:
        return 10.0**self.log10C

    @property
    def ess(self) -> float:
        return effective_sample_size(self.weights)

    def mean(self, name: str) -> float:
        """Weighted mean of one of ``log10C``, ``m``, ``a``, ``env_mult``."""
        return float(np.sum(self.weights * getattr(self, name)))


# --------------------------------------------------------------------------
# Filter
# --------------------------------------------------------------------------
class ParticleFilter:
    """Particle filter over ``(log10 C, m, a[, env_mult])``.

    Parameters
    ----------
    model:
        Crack-growth model used to propagate the particles.
    prior:
        Prior on ``(log10 C, m)``.
    a0_median, a0_log_sd:
        Lognormal prior on the initial crack size: median [m] and standard
        deviation of ``ln a0``.
    n_particles:
        Ensemble size.
    env_mult_log_sd:
        Standard deviation of ``ln env_mult`` (lognormal prior with median
        1). Zero (the default) fixes ``env_mult = 1``, i.e. the environment
        model is trusted as supplied and is not updated.
    resample_threshold:
        Resample when ``ESS < resample_threshold * n_particles``.
    jitter:
        Kernel bandwidth ``h`` (in units of the ensemble standard deviation)
        of the post-resampling jitter. Particles are shrunk towards the
        ensemble mean by ``sqrt(1 - h**2)`` before noise with covariance
        ``h**2 * Cov`` is added, which leaves the ensemble mean and
        covariance unchanged in expectation. Zero disables the jitter.
    process_noise_log_sd:
        Optional multiplicative lognormal noise on crack size applied once
        per :meth:`predict` call, as a crude allowance for model error.
    seed:
        Seed or ``numpy.random.Generator``; the filter is deterministic for a
        given seed.
    """

    def __init__(
        self,
        model: CrackGrowthModel,
        prior: CrackGrowthPrior,
        a0_median: float,
        a0_log_sd: float = 0.1,
        *,
        n_particles: int = 2000,
        env_mult_log_sd: float = 0.0,
        resample_threshold: float = 0.5,
        jitter: float = 0.1,
        process_noise_log_sd: float = 0.0,
        seed: Union[int, np.random.Generator, None] = None,
    ) -> None:
        if n_particles < 2:
            raise ValueError("n_particles must be at least 2")
        if a0_median <= 0.0:
            raise ValueError("a0_median must be positive")
        if a0_log_sd < 0.0 or env_mult_log_sd < 0.0 or process_noise_log_sd < 0.0:
            raise ValueError("standard deviations must be non-negative")
        if not 0.0 <= resample_threshold <= 1.0:
            raise ValueError("resample_threshold must be in [0, 1]")
        if not 0.0 <= jitter < 1.0:
            raise ValueError("jitter must be in [0, 1)")

        self.model = model
        self.prior = prior
        self.n_particles = int(n_particles)
        self.resample_threshold = float(resample_threshold)
        self.jitter = float(jitter)
        self.process_noise_log_sd = float(process_noise_log_sd)
        self.estimate_environment = env_mult_log_sd > 0.0
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

        n = self.n_particles
        self.log10C, self.m = prior.sample(self.rng, n)
        self.a = a0_median * np.exp(a0_log_sd * self.rng.standard_normal(n))
        if self.estimate_environment:
            self.env_mult = np.exp(env_mult_log_sd * self.rng.standard_normal(n))
        else:
            self.env_mult = np.ones(n)
        self.weights = np.full(n, 1.0 / n)
        self.cycles = 0.0
        self.n_resamples = 0

    # -- diagnostics --------------------------------------------------------
    @property
    def ess(self) -> float:
        """Current effective sample size."""
        return effective_sample_size(self.weights)

    def snapshot(self) -> ParticleSet:
        """Copy of the current ensemble for use by the prognosis functions."""
        return ParticleSet(
            log10C=self.log10C.copy(),
            m=self.m.copy(),
            a=self.a.copy(),
            env_mult=self.env_mult.copy(),
            weights=self.weights.copy(),
            cycles=self.cycles,
        )

    # -- time update --------------------------------------------------------
    def predict(self, n_cycles: float, loading: Union[Loading, LoadSpectrum]) -> None:
        """Propagate every particle through ``n_cycles`` further cycles.

        ``loading`` is the loading actually applied: a single
        :class:`~cftwin.mechanics.Loading`, or a
        :class:`~cftwin.mechanics.LoadSpectrum`, in which case the filter's
        own cycle counter locates the interval within the history.
        """
        if n_cycles < 0.0:
            raise ValueError("n_cycles must be non-negative")
        if n_cycles == 0.0:
            return
        self.a = np.asarray(
            self.model.advance(
                self.a, n_cycles, loading, 10.0**self.log10C, self.m,
                self.env_mult, start_cycle=self.cycles,
            ),
            dtype=float,
        )
        if self.process_noise_log_sd > 0.0:
            noise = self.process_noise_log_sd * self.rng.standard_normal(self.n_particles)
            self.a = np.minimum(self.a * np.exp(noise), self.model.a_max)
        self.cycles += float(n_cycles)

    # -- measurement update -------------------------------------------------
    def update(
        self,
        measured_a: Optional[float],
        sizing_sd: float,
        detection_threshold: Optional[float] = None,
    ) -> float:
        """Assimilate one inspection result.

        Measurement model: the NDE system would size the flaw as
        ``z = a + e`` with ``e ~ Normal(0, sizing_sd**2)``, and reports an
        indication only if ``z >= detection_threshold`` (when a threshold is
        given).

        * ``measured_a`` is a number: the likelihood of each particle is the
          normal density of ``measured_a - a``.
        * ``measured_a`` is ``None`` (nothing was reported): a
          ``detection_threshold`` is required and the likelihood is the
          probability that the sized value would have fallen below it,
          ``Phi((detection_threshold - a) / sizing_sd)``. A clean inspection
          therefore still carries information: it down-weights particles
          with large cracks.

        Returns the effective sample size after re-weighting and before any
        resampling. Resampling (plus jitter) is triggered automatically when
        that value is below ``resample_threshold * n_particles``.
        """
        if sizing_sd <= 0.0:
            raise ValueError("sizing_sd must be positive")
        if measured_a is None or math.isnan(float(measured_a)):
            if detection_threshold is None:
                raise ValueError("a non-detection needs a detection_threshold")
            log_like = _log_normal_cdf((detection_threshold - self.a) / sizing_sd)
        else:
            with np.errstate(over="ignore"):
                resid = (float(measured_a) - self.a) / sizing_sd
                log_like = -0.5 * resid * resid

        with np.errstate(divide="ignore"):
            log_w = np.log(self.weights) + log_like
        try:
            self.weights = normalise_log_weights(log_w)
        except FloatingPointError:
            warnings.warn(
                "the measurement is incompatible with every particle; weights "
                "were left unchanged. The prior or the sizing error model "
                "probably needs revisiting.",
                RuntimeWarning,
                stacklevel=2,
            )
        ess = self.ess
        if ess < self.resample_threshold * self.n_particles:
            self.resample()
        return ess

    def resample(self) -> None:
        """Systematic resampling followed by the kernel jitter."""
        idx = systematic_resample(self.weights, self.rng)
        self.log10C = self.log10C[idx]
        self.m = self.m[idx]
        self.a = self.a[idx]
        self.env_mult = self.env_mult[idx]
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles)
        self.n_resamples += 1
        if self.jitter > 0.0:
            self._jitter()

    def _jitter(self) -> None:
        """Shrinkage kernel jitter on ``(log10 C, m, ln a[, ln env_mult])``."""
        h = self.jitter
        cols = [self.log10C, self.m, np.log(np.maximum(self.a, 1e-300))]
        if self.estimate_environment:
            cols.append(np.log(self.env_mult))
        x = np.column_stack(cols)
        mean = x.mean(axis=0)
        cov = np.atleast_2d(np.cov(x, rowvar=False))
        # Factor the covariance robustly (it can be rank deficient).
        evals, evecs = np.linalg.eigh(cov)
        root = evecs * np.sqrt(np.clip(evals, 0.0, None))
        noise = self.rng.standard_normal(x.shape) @ root.T
        x = mean + math.sqrt(1.0 - h * h) * (x - mean) + h * noise
        self.log10C = x[:, 0]
        self.m = x[:, 1]
        self.a = np.minimum(np.exp(x[:, 2]), self.model.a_max)
        if self.estimate_environment:
            self.env_mult = np.exp(x[:, 3])
