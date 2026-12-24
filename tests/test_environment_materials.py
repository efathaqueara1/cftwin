"""Environment factors and material priors."""

import numpy as np
import pytest

from cftwin.environment import EnvironmentFactor, IllustrativeRiseTimeEnvironment, NoEnvironment
from cftwin.materials import CrackGrowthPrior, illustrative_316L, illustrative_alloy690


def test_no_environment_is_unity():
    env = NoEnvironment()
    assert env.factor(1.0, 25.0) == 1.0
    assert env.factor(1e4, 320.0) == 1.0
    assert isinstance(env, EnvironmentFactor)


def test_illustrative_environment_is_monotone_and_saturating():
    env = IllustrativeRiseTimeEnvironment(
        f_max=8.0, rise_time_half_s=50.0, temperature_onset_C=100.0, temperature_full_C=300.0
    )
    assert isinstance(env, EnvironmentFactor)
    rise = np.logspace(-2, 6, 60)
    f = np.array([env.factor(t, 300.0) for t in rise])
    assert np.all(np.diff(f) > 0.0)
    assert np.all((f >= 1.0) & (f <= 8.0))
    assert env.factor(0.0, 300.0) == 1.0
    assert env.factor(50.0, 300.0) == pytest.approx(1.0 + 0.5 * 7.0)
    assert env.factor(1e12, 300.0) == pytest.approx(8.0, rel=1e-6)
    # temperature ramp: none below onset, full above the upper temperature
    assert env.factor(1e3, 50.0) == 1.0
    assert env.factor(1e3, 200.0) == pytest.approx(1.0 + 0.5 * (env.factor(1e3, 300.0) - 1.0))
    assert env.factor(1e3, 350.0) == env.factor(1e3, 300.0)
    temps = np.linspace(100.0, 300.0, 20)
    assert np.all(np.diff([env.factor(100.0, t) for t in temps]) > 0.0)


def test_illustrative_environment_validates_parameters():
    ok = dict(f_max=4.0, rise_time_half_s=10.0, temperature_onset_C=100.0, temperature_full_C=300.0)
    IllustrativeRiseTimeEnvironment(**ok)
    for bad in (
        {"f_max": 0.5},
        {"rise_time_half_s": 0.0},
        {"temperature_full_C": 100.0},
        {"exponent": 0.0},
    ):
        with pytest.raises(ValueError):
            IllustrativeRiseTimeEnvironment(**{**ok, **bad})
    with pytest.raises(TypeError):
        IllustrativeRiseTimeEnvironment()  # physical parameters have no defaults


@pytest.mark.parametrize("preset", [illustrative_316L, illustrative_alloy690])
def test_presets_are_labelled_as_placeholders(preset):
    prior = preset()
    assert "placeholder" in prior.name
    doc = preset.__doc__
    assert "ILLUSTRATIVE" in doc and "MUST be" in doc and "replaced" in doc
    assert prior.log10C_sd > 0.0 and prior.m_sd > 0.0
    assert 0.0 < prior.gamma <= 1.0
    assert prior.C_central == pytest.approx(10.0**prior.log10C_mean)


def test_prior_sampling_reproduces_moments():
    prior = CrackGrowthPrior("t", -11.0, 0.3, 3.0, 0.2, correlation=-0.7)
    log10C, m = prior.sample(np.random.default_rng(1), 200_000)
    assert log10C.mean() == pytest.approx(-11.0, abs=5e-3)
    assert m.mean() == pytest.approx(3.0, abs=5e-3)
    assert log10C.std() == pytest.approx(0.3, rel=0.02)
    assert m.std() == pytest.approx(0.2, rel=0.02)
    assert np.corrcoef(log10C, m)[0, 1] == pytest.approx(-0.7, abs=0.01)
    np.testing.assert_allclose(prior.covariance(), [[0.09, -0.042], [-0.042, 0.04]])
    with pytest.raises(ValueError):
        CrackGrowthPrior("t", -11.0, 0.3, 3.0, 0.2, correlation=1.0)
    with pytest.raises(ValueError):
        CrackGrowthPrior("t", -11.0, -0.3, 3.0, 0.2)
