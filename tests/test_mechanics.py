"""Fracture-mechanics core: point-wise relations, integration, closed forms."""

import math

import numpy as np
import pytest

from cftwin.environment import IllustrativeRiseTimeEnvironment
from cftwin.mechanics import (
    CrackGrowthModel,
    LoadBlock,
    Loading,
    LoadSpectrum,
    cycles_to_size,
    cycles_to_size_closed_form,
    growth_rate,
    integrate_crack_growth,
    size_after_cycles_closed_form,
    stress_intensity_range,
    walker_effective_range,
)

KW = dict(Y=1.12, R=0.2, gamma=0.7, F_env=3.0)


def test_stress_intensity_range_formula():
    a, dsigma, Y = 0.004, 150.0, 1.12
    assert stress_intensity_range(a, dsigma, Y) == pytest.approx(Y * dsigma * math.sqrt(math.pi * a))
    # callable geometry factor, vectorised
    a_arr = np.array([0.001, 0.004])
    out = stress_intensity_range(a_arr, dsigma, lambda x: 1.0 + 10.0 * x)
    np.testing.assert_allclose(out, (1.0 + 10.0 * a_arr) * dsigma * np.sqrt(np.pi * a_arr))
    with pytest.raises(ValueError):
        stress_intensity_range(-1e-3, dsigma)


def test_walker_reduces_to_paris_at_R_zero():
    dK = np.array([5.0, 12.0, 30.0])
    C, m = 2e-12, 3.1
    for gamma in (0.3, 0.7, 1.0):
        np.testing.assert_allclose(walker_effective_range(dK, 0.0, gamma), dK)
        np.testing.assert_allclose(growth_rate(dK, C, m, R=0.0, gamma=gamma), C * dK**m)
    # gamma = 1 removes the mean-stress effect altogether
    np.testing.assert_allclose(growth_rate(dK, C, m, R=0.5, gamma=1.0), C * dK**m)
    # positive R with gamma < 1 increases the effective range and the rate
    assert walker_effective_range(10.0, 0.5, 0.5) == pytest.approx(10.0 / 0.5**0.5)
    assert growth_rate(10.0, C, m, R=0.5, gamma=0.5) > growth_rate(10.0, C, m, R=0.0, gamma=0.5)
    with pytest.raises(ValueError):
        walker_effective_range(10.0, 1.0, 0.5)


def test_growth_rate_threshold_and_monotonicity():
    C, m, dK_th = 1e-11, 3.0, 6.0
    assert growth_rate(5.0, C, m, dK_th=dK_th) == 0.0
    assert growth_rate(dK_th, C, m, dK_th=dK_th) == 0.0
    assert growth_rate(6.5, C, m, dK_th=dK_th) > 0.0
    # threshold acts on the Walker-effective range
    assert growth_rate(5.0, C, m, R=0.5, gamma=0.5, dK_th=dK_th) > 0.0

    dK = np.linspace(7.0, 40.0, 50)
    rates = growth_rate(dK, C, m, dK_th=dK_th)
    assert np.all(np.diff(rates) > 0.0)

    f = np.array([1.0, 1.5, 3.0, 6.0])
    rates_f = growth_rate(15.0, C, m, F_env=f)
    assert np.all(np.diff(rates_f) > 0.0)
    np.testing.assert_allclose(rates_f, f * growth_rate(15.0, C, m))
    with pytest.raises(ValueError):
        growth_rate(15.0, C, m, F_env=-1.0)


@pytest.mark.parametrize("m", [2.0, 2.4, 3.0, 3.7, 4.5])
def test_cycles_to_size_matches_closed_form(m):
    a0, af, dsigma, C = 0.002, 0.012, 120.0, 1e-11
    numeric = cycles_to_size(a0, af, dsigma, C, m, **KW)
    exact = cycles_to_size_closed_form(a0, af, dsigma, C, m, **KW)
    assert numeric == pytest.approx(exact, rel=2e-6)


@pytest.mark.parametrize("m", [2.0, 2.4, 3.0, 3.7, 4.5])
def test_integration_matches_closed_form(m):
    a0, af, dsigma, C = 0.002, 0.012, 120.0, 1e-11
    life = cycles_to_size_closed_form(a0, af, dsigma, C, m, **KW)
    for frac in (0.1, 0.5, 0.9, 1.0):
        numeric = integrate_crack_growth(a0, frac * life, dsigma, C, m, **KW)
        exact = size_after_cycles_closed_form(a0, frac * life, dsigma, C, m, **KW)
        assert numeric == pytest.approx(exact, rel=5e-6)
    assert integrate_crack_growth(a0, life, dsigma, C, m, **KW) == pytest.approx(af, rel=5e-6)


def test_closed_forms_are_mutually_inverse():
    a0, dsigma, C, m = 0.003, 90.0, 3e-12, 3.3
    n = cycles_to_size_closed_form(a0, 0.02, dsigma, C, m, Y=1.0)
    assert size_after_cycles_closed_form(a0, n, dsigma, C, m, Y=1.0) == pytest.approx(0.02, rel=1e-10)
    with pytest.raises(TypeError):
        cycles_to_size_closed_form(a0, 0.02, dsigma, C, m, Y=lambda a: a)


def test_integration_is_vectorised_over_particles():
    rng = np.random.default_rng(0)
    n = 64
    a0 = 0.002 * np.exp(0.1 * rng.standard_normal(n))
    C = 10.0 ** (-11.5 + 0.3 * rng.standard_normal(n))
    m = 3.0 + 0.2 * rng.standard_normal(n)
    out = integrate_crack_growth(a0, 20_000.0, 120.0, C, m, **KW)
    assert out.shape == (n,)
    for i in (0, 7, 63):
        single = integrate_crack_growth(a0[i], 20_000.0, 120.0, C[i], m[i], **KW)
        assert out[i] == pytest.approx(single, rel=1e-12)
    exact = np.minimum(size_after_cycles_closed_form(a0, 20_000.0, 120.0, C, m, **KW), 1.0)
    np.testing.assert_allclose(out, exact, rtol=1e-5)


def test_callable_geometry_matches_constant():
    args = (0.002, 30_000.0, 120.0, 1e-11, 3.0)
    const = integrate_crack_growth(*args, Y=1.12)
    call = integrate_crack_growth(*args, Y=lambda a: np.full_like(a, 1.12))
    assert call == pytest.approx(const, rel=1e-12)
    # a geometry factor that rises with crack size grows the crack faster
    rising = integrate_crack_growth(*args, Y=lambda a: 1.12 * (1.0 + 20.0 * a))
    assert rising > const


def test_crack_is_capped_at_a_max_and_stalls_below_threshold():
    capped = integrate_crack_growth(0.002, 1e9, 120.0, 1e-11, 3.0, a_max=0.05)
    assert capped == pytest.approx(0.05)
    stalled = integrate_crack_growth(0.002, 1e6, 120.0, 1e-11, 3.0, dK_th=50.0)
    assert stalled == pytest.approx(0.002)
    assert math.isinf(cycles_to_size(0.002, 0.01, 120.0, 1e-11, 3.0, dK_th=50.0))
    assert cycles_to_size(0.02, 0.01, 120.0, 1e-11, 3.0) == 0.0
    assert integrate_crack_growth(0.002, 0.0, 120.0, 1e-11, 3.0) == pytest.approx(0.002)


def test_coarser_step_still_accurate_and_finer_is_better():
    a0, af, dsigma, C, m = 0.002, 0.012, 120.0, 1e-11, 3.0
    exact = cycles_to_size_closed_form(a0, af, dsigma, C, m)
    err = [abs(cycles_to_size(a0, af, dsigma, C, m, max_rel_growth=h) / exact - 1.0) for h in (0.2, 0.05)]
    assert err[0] < 1e-3
    assert err[1] < err[0]


def test_load_spectrum_segments():
    lo = Loading(100.0, rise_time_s=10.0)
    hi = Loading(100.0, rise_time_s=100.0)
    spec = LoadSpectrum((LoadBlock(lo, 1000.0), LoadBlock(hi, 500.0)))
    assert spec.segments(0.0, 400.0) == [(lo, 400.0)]
    assert spec.segments(800.0, 400.0) == [(lo, 200.0), (hi, 200.0)]
    # the last block continues indefinitely
    assert spec.segments(1400.0, 1000.0) == [(hi, 1000.0)]
    segs = spec.segments(0.0)
    assert segs[0] == (lo, 1000.0) and segs[1][0] == hi and math.isinf(segs[1][1])
    assert spec.loading_at(999.0) == lo and spec.loading_at(1000.0) == hi
    with pytest.raises(ValueError):
        LoadSpectrum(())


def test_model_follows_spectrum_and_environment():
    env = IllustrativeRiseTimeEnvironment.demo()
    model = CrackGrowthModel(Y=1.12, gamma=0.7, environment=env)
    lo = Loading(120.0, R=0.2, rise_time_s=10.0, temperature_C=300.0)
    hi = Loading(120.0, R=0.2, rise_time_s=100.0, temperature_C=300.0)
    spec = LoadSpectrum((LoadBlock(lo, 30_000.0), LoadBlock(hi, 30_000.0)))
    C, m, a0 = 10.0**-11.5, 3.0, 0.002

    # two-block propagation equals two explicit closed-form steps
    kw = dict(Y=1.12, R=0.2, gamma=0.7)
    a1 = size_after_cycles_closed_form(a0, 30_000.0, 120.0, C, m, F_env=env.factor(10.0, 300.0), **kw)
    a2 = size_after_cycles_closed_form(a1, 20_000.0, 120.0, C, m, F_env=env.factor(100.0, 300.0), **kw)
    assert model.advance(a0, 50_000.0, spec, C, m) == pytest.approx(a2, rel=1e-5)
    # splitting the interval does not change the answer
    mid = model.advance(a0, 12_345.0, spec, C, m)
    end = model.advance(mid, 50_000.0 - 12_345.0, spec, C, m, start_cycle=12_345.0)
    assert end == pytest.approx(a2, rel=1e-5)

    # cycles_to_size is the inverse of advance, across the block boundary
    n = model.cycles_to_size(a0, a2, spec, C, m)
    assert n == pytest.approx(50_000.0, rel=1e-5)

    # env_mult = 0 switches the environment off, larger env_mult grows faster
    inert = CrackGrowthModel(Y=1.12, gamma=0.7)
    assert model.advance(a0, 50_000.0, spec, C, m, env_mult=0.0) == pytest.approx(
        inert.advance(a0, 50_000.0, spec, C, m), rel=1e-12
    )
    grown = model.advance(a0, 50_000.0, spec, C, m, env_mult=np.array([0.0, 0.5, 1.0, 2.0]))
    assert np.all(np.diff(grown) > 0.0)
    assert model.rate(a0, hi, C, m) > model.rate(a0, lo, C, m) > inert.rate(a0, lo, C, m)
