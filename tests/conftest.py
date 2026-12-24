"""Shared fixtures: a small synthetic problem used across the test modules."""

import numpy as np
import pytest

from cftwin.environment import IllustrativeRiseTimeEnvironment
from cftwin.filter import ParticleFilter
from cftwin.materials import illustrative_316L
from cftwin.mechanics import CrackGrowthModel, Loading

A0 = 2.0e-3
A_CRIT = 12.0e-3
SIZING_SD = 0.3e-3
INTERVAL = 15_000.0


@pytest.fixture(scope="session")
def prior():
    return illustrative_316L()


@pytest.fixture(scope="session")
def model(prior):
    return CrackGrowthModel.for_material(
        prior, Y=1.12, environment=IllustrativeRiseTimeEnvironment.demo(), a_max=0.05
    )


@pytest.fixture(scope="session")
def loading():
    return Loading(dsigma=120.0, R=0.2, rise_time_s=60.0, temperature_C=300.0)


@pytest.fixture
def make_filter(model, prior):
    def _make(seed=0, n_particles=1500, **kwargs):
        kwargs.setdefault("env_mult_log_sd", 0.3)
        return ParticleFilter(model, prior, A0, 0.1, n_particles=n_particles, seed=seed, **kwargs)

    return _make


@pytest.fixture
def updated_filter(make_filter, loading):
    """A filter that has assimilated three plausible inspections."""
    flt = make_filter(seed=3)
    for z in (2.4e-3, 2.9e-3, 3.6e-3):
        flt.predict(INTERVAL, loading)
        flt.update(z, SIZING_SD)
    return flt


def draw_truth(rng, prior, model, loading, n_inspections):
    """One synthetic component: hidden truth plus noisy inspection readings."""
    log10C, m = prior.sample(rng, 1)
    a0 = A0 * np.exp(0.1 * rng.standard_normal())
    q = float(np.exp(0.3 * rng.standard_normal()))
    sizes, a = [], a0
    for _ in range(n_inspections):
        a = model.advance(a, INTERVAL, loading, 10.0 ** log10C[0], m[0], q)
        sizes.append(a)
    sizes = np.array(sizes)
    readings = sizes + SIZING_SD * rng.standard_normal(n_inspections)
    return sizes, readings
