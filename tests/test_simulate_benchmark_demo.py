"""Synthetic population, benchmark, facade and command-line demo."""

import io
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cftwin import CorrosionFatigueTwin, __version__
from cftwin.__main__ import main, run_demo
from cftwin.benchmark import format_table, run_benchmark, static_prediction, track_component
from cftwin.simulate import block_spectrum, demo_scenario, simulate_population

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def scenario():
    return demo_scenario()


def test_population_is_deterministic_and_consistent(scenario):
    pop = simulate_population(scenario, 30, seed=3)
    again = simulate_population(scenario, 30, seed=3)
    other = simulate_population(scenario, 30, seed=4)
    assert len(pop) == 30
    for a, b in zip(pop, again):
        np.testing.assert_array_equal(a.true_sizes, b.true_sizes)
        np.testing.assert_array_equal(a.measured_sizes, b.measured_sizes)
        assert a.life_cycles == b.life_cycles
    assert pop[0].log10C != other[0].log10C

    cycles = np.asarray(scenario.inspection_cycles)
    for c in pop:
        assert np.all(np.diff(c.true_sizes) >= 0.0)
        assert c.true_sizes[0] > c.a0
        # the true life is consistent with the true size history
        below = c.true_sizes < scenario.a_crit
        np.testing.assert_array_equal(below, cycles < c.life_cycles)
        # reported sizes respect the reporting threshold
        seen = ~np.isnan(c.measured_sizes)
        assert np.all(c.measured_sizes[seen] >= scenario.detection_threshold)
    # sizing noise has roughly the requested spread
    resid = np.concatenate([(c.measured_sizes - c.true_sizes)[~np.isnan(c.measured_sizes)] for c in pop])
    assert resid.std() == pytest.approx(scenario.sizing_sd, rel=0.25)


def test_block_spectrum_changes_rise_time():
    spec = block_spectrum(100.0, 0.1, 300.0, rise_times_s=(5.0, 50.0), block_cycles=(1000.0, 1000.0))
    assert spec.loading_at(0.0).rise_time_s == 5.0
    assert spec.loading_at(5000.0).rise_time_s == 50.0
    with pytest.raises(ValueError):
        block_spectrum(100.0, 0.1, 300.0, rise_times_s=(5.0,), block_cycles=())


def test_static_environment_model_predicts_faster_growth(scenario):
    sizes_air, life_air = static_prediction(scenario, with_environment=False)
    sizes_env, life_env = static_prediction(scenario, with_environment=True)
    assert np.all(sizes_env > sizes_air)
    assert life_env < life_air


def test_track_component_records(scenario):
    comp = max(simulate_population(scenario, 10, seed=0), key=lambda c: c.life_cycles)
    records = track_component(scenario, comp, n_particles=400, seed=1)
    assert len(records) == int(np.sum(comp.inspection_cycles < comp.life_cycles)) > 0
    for r in records:
        assert r.post_lower <= r.post_mean <= r.post_upper
        assert r.rul_lower <= r.rul_median <= r.rul_upper
        assert 0.0 <= r.p_exceed_before_next <= 1.0
        assert 1.0 <= r.ess <= 400
        assert r.true_rul == pytest.approx(comp.life_cycles - r.cycle)


def test_benchmark_runs_and_twin_improves_on_static(scenario):
    result = run_benchmark(scenario, n_components=30, n_particles=400, seed=2)
    by_name = {s.name[:3]: s for s in result.scores}
    static_air, static_env, twin = by_name["(a)"], by_name["(b)"], by_name["(c)"]
    assert result.n_scored_inspections > 100
    assert twin.size_rmse_mm < static_env.size_rmse_mm < static_air.size_rmse_mm
    assert twin.forecast_rmse_mm < static_env.forecast_rmse_mm
    assert twin.rul_mae_pct < static_env.rul_mae_pct < static_air.rul_mae_pct
    assert 0.75 <= twin.size_coverage <= 1.0
    assert 0.75 <= twin.rul_coverage <= 1.0
    assert static_air.size_coverage is None
    table = format_table(result)
    assert "n/a" in table and "(c) twin" in table and "RUL MAE" in table
    # deterministic under the seed
    assert format_table(run_benchmark(scenario, n_components=30, n_particles=400, seed=2)) == table


def test_twin_facade_end_to_end(scenario):
    last = scenario.inspection_cycles[-1]
    survivors = [c for c in simulate_population(scenario, 40, seed=0) if c.life_cycles > last]
    comp = min(survivors, key=lambda c: c.life_cycles)  # ends its record close to a_crit
    twin = CorrosionFatigueTwin(
        scenario.model, scenario.prior, scenario.spectrum,
        a0_median=scenario.a0_median, a0_log_sd=scenario.a0_log_sd, a_crit=scenario.a_crit,
        sizing_sd=scenario.sizing_sd, detection_threshold=scenario.detection_threshold,
        n_particles=800, env_mult_log_sd=scenario.env_mult_log_sd, seed=0,
    )
    prior_life = twin.remaining_life()
    assert twin.exceedance_probability(0.0) == 0.0
    for cycle, z in zip(comp.inspection_cycles, comp.measured_sizes):
        twin.assimilate(cycle, None if math.isnan(z) else float(z))
    assert twin.cycles == last
    size = twin.crack_size()
    assert abs(size.mean - comp.true_sizes[-1]) < 3 * scenario.sizing_sd
    life = twin.remaining_life()
    # eight inspections narrow the remaining-life interval and locate the truth
    assert (life.upper - life.lower) < 0.5 * (prior_life.upper - prior_life.lower)
    assert abs(life.median - (comp.life_cycles - last)) < 0.25 * comp.life_cycles
    p = twin.exceedance_probability([0.0, 1e3, 1e4, 1e5, 1e6, 1e8])
    assert np.all(np.diff(p) >= 0.0) and np.all((p >= 0.0) & (p <= 1.0)) and p[-1] == pytest.approx(1.0)
    strict = twin.recommend_inspection(p_max=0.05, safety_factor=3.0)
    loose = twin.recommend_inspection(p_max=0.20, safety_factor=1.5)
    assert strict.interval_cycles <= loose.interval_cycles <= life.upper
    with pytest.raises(ValueError):
        twin.advance_to(0.0)


def test_demo_runs_end_to_end_and_is_deterministic():
    def capture(seed):
        buf = io.StringIO()
        run_demo(seed=seed, n=12, particles=300, out=buf)
        return buf.getvalue()

    text = capture(1)
    assert "SYNTHETIC DATA ONLY" in text
    assert "(c) twin, particle filter (updated)" in text
    assert "inspection-by-inspection posterior" in text
    assert "favourable to the twin by construction" in text
    assert "does not replace" in text
    assert capture(1) == text
    assert capture(2) != text


def test_command_line_entry_point(capsys):
    assert main(["demo", "--seed", "0", "--n", "6", "--particles", "200"]) == 0
    out = capsys.readouterr().out
    assert f"cftwin {__version__}" in out and "seed = 0, components = 6, particles = 200" in out
    with pytest.raises(SystemExit):
        main(["demo", "--n", "0"])


def test_python_dash_m_and_quickstart_scripts_run():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    demo = subprocess.run(
        [sys.executable, "-m", "cftwin", "demo", "--n", "5", "--particles", "200"],
        capture_output=True, text=True, env=env, cwd=ROOT, timeout=120,
    )
    assert demo.returncode == 0, demo.stderr
    assert "Synthetic benchmark" in demo.stdout
    quick = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "quickstart.py")],
        capture_output=True, text=True, env=env, cwd=ROOT, timeout=120,
    )
    assert quick.returncode == 0, quick.stderr
    assert "Recommended" in quick.stdout
