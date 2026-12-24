"""Particle filter: weights, resampling, learning, determinism."""

import warnings

import numpy as np
import pytest

from conftest import INTERVAL, SIZING_SD, draw_truth
from cftwin.filter import (
    effective_sample_size,
    normalise_log_weights,
    systematic_resample,
)


def test_weights_sum_to_one_through_predict_and_update(make_filter, loading):
    flt = make_filter(resample_threshold=0.0)  # never resample: keep non-uniform weights
    assert flt.weights.sum() == pytest.approx(1.0)
    assert flt.ess == pytest.approx(flt.n_particles)
    for z in (2.3e-3, 2.8e-3, 3.3e-3):
        flt.predict(INTERVAL, loading)
        ess = flt.update(z, SIZING_SD)
        assert flt.weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(flt.weights >= 0.0)
        assert 1.0 <= ess <= flt.n_particles
        assert ess == pytest.approx(flt.ess)
    assert flt.n_resamples == 0
    assert flt.ess < flt.n_particles
    assert flt.cycles == pytest.approx(3 * INTERVAL)


def test_effective_sample_size_limits():
    n = 100
    assert effective_sample_size(np.full(n, 1.0 / n)) == pytest.approx(n)
    w = np.zeros(n)
    w[3] = 1.0
    assert effective_sample_size(w) == pytest.approx(1.0)


def test_normalise_log_weights_is_stable():
    w = normalise_log_weights(np.array([-1e5, -1e5 + np.log(3.0), -np.inf]))
    np.testing.assert_allclose(w, [0.25, 0.75, 0.0])
    with pytest.raises(FloatingPointError):
        normalise_log_weights(np.array([-np.inf, -np.inf]))


def test_systematic_resampling_preserves_count_and_mean():
    rng = np.random.default_rng(42)
    n = 5000
    x = rng.standard_normal(n)
    w = np.exp(-0.5 * (x - 0.8) ** 2 / 0.5**2)
    w /= w.sum()
    idx = systematic_resample(w, np.random.default_rng(7))
    assert idx.shape == (n,)
    assert idx.min() >= 0 and idx.max() < n
    assert np.all(np.diff(idx) >= 0)
    # each particle is copied floor(N w) or ceil(N w) times
    counts = np.bincount(idx, minlength=n)
    assert counts.sum() == n
    assert np.all(np.abs(counts - n * w) < 1.0 + 1e-9)
    # weighted mean is approximately preserved by the equally weighted resample
    weighted_mean = np.sum(w * x)
    spread = np.sqrt(np.sum(w * (x - weighted_mean) ** 2))
    assert x[idx].mean() == pytest.approx(weighted_mean, abs=0.05 * spread)


def test_resampling_in_filter_keeps_particle_count_and_moments(make_filter, loading):
    flt = make_filter(seed=5, n_particles=4000, resample_threshold=0.0)
    flt.predict(INTERVAL, loading)
    flt.update(2.6e-3, SIZING_SD)
    before = flt.snapshot()
    mean_a = before.mean("a")
    sd_a = np.sqrt(np.sum(before.weights * (before.a - mean_a) ** 2))
    flt.resample()
    after = flt.snapshot()
    assert after.n == before.n == 4000
    np.testing.assert_allclose(after.weights, 1.0 / 4000)
    for name in ("a", "log10C", "m", "env_mult"):
        ref = before.mean(name)
        sd = np.sqrt(np.sum(before.weights * (getattr(before, name) - ref) ** 2))
        assert after.mean(name) == pytest.approx(ref, abs=0.1 * sd)
    # the jitter keeps the spread (shrinkage kernel) and removes exact duplicates
    assert after.a.std() == pytest.approx(sd_a, rel=0.1)
    assert np.unique(after.log10C).size == 4000


def test_update_moves_posterior_towards_measurement(make_filter, loading):
    flt = make_filter(seed=1)
    flt.predict(INTERVAL, loading)
    prior_mean = flt.snapshot().mean("a")
    z = prior_mean + 0.8e-3
    flt.update(z, SIZING_SD)
    post_mean = flt.snapshot().mean("a")
    assert prior_mean < post_mean < z + 0.1e-3
    # a larger-than-expected crack implies faster growth parameters
    rate_index = flt.log10C + flt.m  # log10 of the rate at dK = 10 MPa sqrt(m)
    fresh = make_filter(seed=1)
    assert np.sum(flt.weights * rate_index) > np.mean(fresh.log10C + fresh.m)


def test_non_detection_downweights_large_cracks(make_filter, loading):
    flt = make_filter(seed=2, resample_threshold=0.0)
    flt.predict(4 * INTERVAL, loading)
    before = flt.snapshot().mean("a")
    flt.update(None, SIZING_SD, detection_threshold=2.5e-3)
    after = flt.snapshot()
    assert after.weights.sum() == pytest.approx(1.0)
    assert after.mean("a") < before
    # particles far above the threshold carry (almost) no weight
    assert np.sum(after.weights[after.a > 2.5e-3 + 4 * SIZING_SD]) < 1e-3
    with pytest.raises(ValueError):
        flt.update(None, SIZING_SD)
    # NaN is treated as "nothing reported" as well
    flt.update(float("nan"), SIZING_SD, detection_threshold=2.5e-3)
    assert flt.weights.sum() == pytest.approx(1.0)


def test_incompatible_measurement_warns_and_keeps_weights(make_filter):
    flt = make_filter(seed=4, n_particles=200)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flt.update(1e200, 1e-9)  # absurd reading: zero likelihood for every particle
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    np.testing.assert_allclose(flt.weights, 1.0 / 200)


def test_filter_is_deterministic_under_a_seed(make_filter, loading):
    def run(seed):
        flt = make_filter(seed=seed, n_particles=500)
        for z in (2.4e-3, 3.0e-3, 3.9e-3, 5.2e-3):
            flt.predict(INTERVAL, loading)
            flt.update(z, SIZING_SD)
        return flt.snapshot()

    a, b, c = run(11), run(11), run(12)
    for name in ("log10C", "m", "a", "env_mult", "weights"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.a, c.a)


def test_posterior_beats_prior_only_prediction_on_average(make_filter, prior, model, loading):
    """After several inspections the updated estimate is closer to the truth."""
    n_inspections = 5
    post_err, prior_err = [], []
    for seed in range(12):
        rng = np.random.default_rng(1000 + seed)
        sizes, readings = draw_truth(rng, prior, model, loading, n_inspections)
        updated = make_filter(seed=seed, n_particles=1000)
        prior_only = make_filter(seed=seed, n_particles=1000)
        for z in readings:
            updated.predict(INTERVAL, loading)
            updated.update(float(z), SIZING_SD)
            prior_only.predict(INTERVAL, loading)
        post_err.append(abs(updated.snapshot().mean("a") - sizes[-1]))
        prior_err.append(abs(prior_only.snapshot().mean("a") - sizes[-1]))
    assert np.mean(post_err) < 0.5 * np.mean(prior_err)
    # and the updated estimate is at least as good as the sizing noise suggests
    assert np.mean(post_err) < 2.0 * SIZING_SD


def test_constructor_validation(model, prior):
    from cftwin.filter import ParticleFilter

    with pytest.raises(ValueError):
        ParticleFilter(model, prior, 2e-3, n_particles=1)
    with pytest.raises(ValueError):
        ParticleFilter(model, prior, -1.0)
    with pytest.raises(ValueError):
        ParticleFilter(model, prior, 2e-3, jitter=1.0)
    flt = ParticleFilter(model, prior, 2e-3, n_particles=50, seed=0)
    assert not flt.estimate_environment and np.all(flt.env_mult == 1.0)
    with pytest.raises(ValueError):
        flt.update(2e-3, 0.0)


def test_filter_agrees_with_brute_force_importance_sampling(make_filter, prior, model, loading):
    """The sequential filter reproduces the batch posterior computed the slow way.

    Reference: draw many samples from the prior, propagate each through the
    whole history and weight it once by the full likelihood. This involves no
    resampling and no jitter, so it checks that those steps do not bias the
    filter.
    """
    readings = [2.5e-3, 3.0e-3, 3.9e-3, 5.1e-3, 6.9e-3]
    rng = np.random.default_rng(99)
    n = 120_000
    log10C, m = prior.sample(rng, n)
    a = 2.0e-3 * np.exp(0.1 * rng.standard_normal(n))
    q = np.exp(0.3 * rng.standard_normal(n))
    log_like = np.zeros(n)
    for z in readings:
        a = model.advance(a, INTERVAL, loading, 10.0**log10C, m, q)
        log_like += -0.5 * ((z - a) / SIZING_SD) ** 2
    w = normalise_log_weights(log_like)
    assert effective_sample_size(w) > 2000
    ref_mean = np.sum(w * a)
    ref_sd = np.sqrt(np.sum(w * (a - ref_mean) ** 2))
    ref_rate = np.sum(w * (log10C + m))

    means, sds, rates = [], [], []
    for seed in range(4):
        flt = make_filter(seed=seed, n_particles=3000)
        for z in readings:
            flt.predict(INTERVAL, loading)
            flt.update(z, SIZING_SD)
        assert flt.n_resamples >= 1
        ps = flt.snapshot()
        mean = ps.mean("a")
        means.append(mean)
        sds.append(np.sqrt(np.sum(ps.weights * (ps.a - mean) ** 2)))
        rates.append(np.sum(ps.weights * (ps.log10C + ps.m)))
    assert np.mean(means) == pytest.approx(ref_mean, abs=0.15 * ref_sd)
    assert np.mean(sds) == pytest.approx(ref_sd, rel=0.15)
    assert np.mean(rates) == pytest.approx(ref_rate, abs=0.05)
