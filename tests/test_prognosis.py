"""Prognosis: credible intervals, exceedance probability, RUL, inspection planning."""

import math

import numpy as np
import pytest

from conftest import A_CRIT, INTERVAL, SIZING_SD
from cftwin.prognosis import (
    crack_size_summary,
    exceedance_from_rul,
    exceedance_probability,
    recommend_inspection,
    rul_samples,
    rul_summary,
    weighted_quantile,
)
from cftwin.mechanics import CrackGrowthModel


def test_weighted_quantile_basics():
    v = np.array([3.0, 1.0, 2.0, 4.0])
    w = np.full(4, 0.25)
    assert weighted_quantile(v, w, 0.5) == 2.0
    assert weighted_quantile(v, w, 0.0) == 1.0
    assert weighted_quantile(v, w, 1.0) == 4.0
    np.testing.assert_array_equal(weighted_quantile(v, w, [0.25, 0.75]), [1.0, 3.0])
    # weights matter, infinite values sort last
    assert weighted_quantile(np.array([1.0, np.inf]), np.array([0.2, 0.8]), 0.5) == np.inf
    assert weighted_quantile(np.array([1.0, np.inf]), np.array([0.6, 0.4]), 0.5) == 1.0
    with pytest.raises(ValueError):
        weighted_quantile(v, w, 1.5)


def test_crack_size_summary(updated_filter):
    ps = updated_filter.snapshot()
    s90 = crack_size_summary(ps, 0.90)
    s50 = crack_size_summary(ps, 0.50)
    assert s90.lower < s50.lower <= s90.median <= s50.upper < s90.upper
    assert s90.lower < s90.mean < s90.upper
    assert s90.mean == pytest.approx(np.sum(ps.weights * ps.a))
    assert s90.contains(s90.median) and not s90.contains(1.0)
    # the posterior is consistent with the last reading (3.6 mm, sd 0.3 mm)
    assert abs(s90.mean - 3.6e-3) < 2 * SIZING_SD


def test_exceedance_probability_is_monotone_and_bounded(updated_filter, model, loading):
    ps = updated_filter.snapshot()
    horizons = np.concatenate([[0.0], np.logspace(2, 7, 200)])
    p = exceedance_probability(ps, model, loading, A_CRIT, horizons)
    assert p.shape == horizons.shape
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert np.all(np.diff(p) >= 0.0)
    assert p[0] == 0.0  # nobody is at a_crit yet
    assert p[-1] == pytest.approx(1.0)  # no threshold: everybody gets there eventually
    assert 0.0 < exceedance_probability(ps, model, loading, A_CRIT, 30_000.0) < 1.0
    # scalar in, scalar out; a larger critical size is exceeded less often
    one = exceedance_probability(ps, model, loading, A_CRIT, 30_000.0)
    assert isinstance(one, float)
    assert exceedance_probability(ps, model, loading, 2 * A_CRIT, 30_000.0) <= one
    with pytest.raises(ValueError):
        exceedance_probability(ps, model, loading, A_CRIT, -1.0)


def test_rul_distribution(updated_filter, model, loading):
    ps = updated_filter.snapshot()
    rul = rul_samples(ps, model, loading, A_CRIT)
    assert rul.shape == (ps.n,) and np.all(rul > 0.0) and np.all(np.isfinite(rul))
    s = rul_summary(ps, model, loading, A_CRIT, level=0.90)
    q = s.quantiles
    levels = sorted(q)
    assert all(q[a] <= q[b] for a, b in zip(levels, levels[1:]))
    assert s.lower == q[0.05] and s.median == q[0.5] and s.upper == q[0.95]
    assert s.lower < s.median < s.upper
    assert s.p_exceeded_now == 0.0 and s.p_never == 0.0
    # exceedance probability at a RUL quantile equals the quantile level
    assert exceedance_from_rul(rul, ps.weights, s.median) == pytest.approx(0.5, abs=2e-3)
    # each particle's RUL really is the number of cycles it needs to reach a_crit
    i = int(np.argmax(ps.weights))
    grown = model.advance(ps.a[i], rul[i], loading, ps.C[i], ps.m[i], ps.env_mult[i])
    assert grown == pytest.approx(A_CRIT, rel=1e-5)


def test_recommendation_is_earlier_for_smaller_p_max_and_larger_safety_factor(updated_filter, model, loading):
    ps = updated_filter.snapshot()
    by_p = [recommend_inspection(ps, model, loading, A_CRIT, p_max=p, safety_factor=2.0).interval_cycles
            for p in (0.01, 0.05, 0.20, 0.50)]
    assert all(a < b for a, b in zip(by_p, by_p[1:]))
    by_sf = [recommend_inspection(ps, model, loading, A_CRIT, p_max=0.05, safety_factor=sf).interval_cycles
             for sf in (1.0, 2.0, 3.0, 5.0)]
    assert all(a > b for a, b in zip(by_sf, by_sf[1:]))

    rec = recommend_inspection(ps, model, loading, A_CRIT, p_max=0.05, safety_factor=2.0)
    assert rec.interval_cycles == pytest.approx(rec.cycles_at_p_max / 2.0)
    assert rec.next_inspection_cycle == pytest.approx(ps.cycles + rec.interval_cycles)
    # definition: exceedance probability first reaches p_max at cycles_at_p_max
    rul = rul_samples(ps, model, loading, A_CRIT)
    assert exceedance_from_rul(rul, ps.weights, rec.cycles_at_p_max) >= 0.05 - 1e-9
    assert exceedance_from_rul(rul, ps.weights, 0.999 * rec.cycles_at_p_max) < 0.05
    # at the recommended inspection the exceedance probability is well below p_max
    assert exceedance_from_rul(rul, ps.weights, rec.interval_cycles) < 0.05
    assert "safety factor" in rec.rationale and "engineering judgment" in rec.rationale
    with pytest.raises(ValueError):
        recommend_inspection(ps, model, loading, A_CRIT, p_max=0.0)
    with pytest.raises(ValueError):
        recommend_inspection(ps, model, loading, A_CRIT, safety_factor=0.5)


def test_recommendation_special_cases(updated_filter, model, prior, loading):
    ps = updated_filter.snapshot()
    # critical size already (probably) exceeded -> inspect now
    now = recommend_inspection(ps, model, loading, 3.0e-3, p_max=0.05)
    assert now.interval_cycles == 0.0 and now.p_exceeded_now >= 0.05
    assert "now" in now.rationale.lower()
    # a high threshold stops growth -> no finite model-based interval
    frozen = CrackGrowthModel(Y=1.12, gamma=prior.gamma, dK_th=500.0, a_max=0.05)
    never = recommend_inspection(ps, frozen, loading, A_CRIT, p_max=0.05)
    assert math.isinf(never.interval_cycles)
    assert rul_summary(ps, frozen, loading, A_CRIT).p_never == pytest.approx(1.0)
    assert exceedance_probability(ps, frozen, loading, A_CRIT, 1e9) == 0.0
    # tiny p_max is flagged as poorly resolved
    tiny = recommend_inspection(ps, model, loading, A_CRIT, p_max=1e-4)
    assert "poorly" in tiny.rationale
