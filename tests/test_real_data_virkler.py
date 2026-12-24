"""Checks on REAL crack-growth data (Virkler et al., 1979).

The data file is not redistributed. These tests are skipped unless
``python scripts/fetch_virkler.py`` has been run.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cftwin.datasets import centre_crack_geometry, load_virkler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "virkler" / "virkler.csv"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="run scripts/fetch_virkler.py to enable")

_SPEC = importlib.util.spec_from_file_location("virkler_validation", ROOT / "examples" / "virkler_validation.py")
vv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vv)


@pytest.fixture(scope="module")
def data():
    return load_virkler(DATA)


@pytest.fixture(scope="module")
def result(data):
    return vv.run(data, n_particles=1000)


def test_data_layout(data):
    assert data.a.shape == (164,)
    assert data.n_specimens == 68
    assert data.a[0] == pytest.approx(9.0e-3)
    assert data.a[-1] == pytest.approx(49.8e-3)
    assert np.all(data.cycles[0] == 0.0)
    assert 200_000 < data.cycles[-1].min() < data.cycles[-1].max() < 350_000


def test_interpolated_reading_lies_on_the_measured_curve(data):
    j = 10
    k = 80
    assert data.crack_size_at(j, data.cycles[k, j]) == pytest.approx(data.a[k])


def test_geometry_factor():
    geometry = centre_crack_geometry(0.1524)
    assert geometry(1e-9) == pytest.approx(1.0, abs=1e-6)
    assert geometry(0.0381) == pytest.approx(2.0 ** 0.25, rel=1e-9)  # pi a / W = pi / 4
    assert np.all(np.diff(geometry(np.linspace(0.009, 0.0498, 20))) > 0)


def test_paris_fits_are_physically_plausible(result):
    fits = result["fits"]
    assert 2.5 < fits["m_mean"] < 3.3  # typical Paris exponent for aluminium alloys
    assert fits["correlation"] < -0.9


def test_twin_beats_static_prediction_from_initial_crack(result):
    late = result["summary"][6]
    assert late["n"] == 68
    assert late["mae_twin"] < late["mae_static_a0"]


def test_twin_error_and_coverage_stay_within_recorded_bounds(result):
    """Regression guard on the published result, including its shortfall in coverage."""
    for k in (2, 4, 6):
        s = result["summary"][k]
        assert s["mae_twin"] < 12.0
        assert 0.60 <= s["coverage"] <= 1.0


def test_validation_is_reproducible(data):
    a = vv.run(data, n_particles=300, n_folds=17)
    b = vv.run(data, n_particles=300, n_folds=17)
    assert a["summary"] == b["summary"]
