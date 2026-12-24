"""Test the twin on REAL fatigue crack-growth data (Virkler et al., 1979).

68 replicate tests on centre-cracked 2024-T3 aluminium panels in laboratory
air. This is NOT a nuclear alloy and NOT a corrosion-fatigue environment: the
data test the sequential-updating machinery on real measurements, nothing
more. No environment factor is used.

Protocol (fixed before looking at the results)
1. Four-fold cross-validation over the 68 specimens (seeded permutation).
2. In each fold a Paris law is fitted to every "historical" specimen and the
   prior on (log10 C, m) is the sample mean, spread and correlation of those
   fits. The held-out specimens are treated as components in service.
3. Each in-service specimen is "inspected" every 25 000 cycles; the reading
   is its real measured crack length at that cycle count. The assumed sizing
   standard deviation is 0.2 mm, the spacing of the measurement grid.
4. After 2, 4 and 6 inspections the remaining life to the final crack length
   (49.8 mm) is predicted and compared with the real remaining life.

Predictors compared
(a) static Paris law, prior-mean parameters, started from the initial crack;
(b) static Paris law, prior-mean parameters, restarted from the latest reading;
(c) the twin (particle filter updating the parameters and the crack size).

Run from the repository root, after ``python scripts/fetch_virkler.py``:

    python examples/virkler_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cftwin import CorrosionFatigueTwin, CrackGrowthModel, Loading  # noqa: E402
from cftwin.datasets import (  # noqa: E402
    VIRKLER_STRESS_RANGE_MPA,
    VIRKLER_STRESS_RATIO,
    VirklerData,
    centre_crack_geometry,
    load_virkler,
)
from cftwin.materials import CrackGrowthPrior  # noqa: E402

DATA = ROOT / "data" / "virkler" / "virkler.csv"
INSPECTION_CYCLES = tuple(25_000.0 * k for k in range(1, 7))
REPORT_AFTER = (2, 4, 6)
SIZING_SD_M = 0.2e-3
N_FOLDS = 4
SPLIT_SEED = 1979
LEVEL = 0.90


def fit_paris(data: VirklerData, specimen: int, geometry) -> tuple[float, float]:
    """Least-squares Paris fit (log10 C, m) from secant growth rates of one specimen."""
    da = np.diff(data.a)
    dn = np.diff(data.cycles[:, specimen])
    keep = dn > 0
    a_mid = 0.5 * (data.a[1:] + data.a[:-1])
    dk = geometry(a_mid) * VIRKLER_STRESS_RANGE_MPA * np.sqrt(np.pi * a_mid)
    m, log10c = np.polyfit(np.log10(dk[keep]), np.log10(da[keep] / dn[keep]), 1)
    return float(log10c), float(m)


def prior_from(fits: np.ndarray, name: str) -> CrackGrowthPrior:
    return CrackGrowthPrior(
        name,
        log10C_mean=float(fits[:, 0].mean()),
        log10C_sd=float(fits[:, 0].std(ddof=1)),
        m_mean=float(fits[:, 1].mean()),
        m_sd=float(fits[:, 1].std(ddof=1)),
        correlation=float(np.corrcoef(fits.T)[0, 1]),
        gamma=1.0,  # one stress ratio only: C is defined at R = 0.2
    )


def run(data: VirklerData, n_particles: int = 2000, n_folds: int = N_FOLDS, seed: int = SPLIT_SEED) -> dict:
    geometry = centre_crack_geometry()
    loading = Loading(dsigma=VIRKLER_STRESS_RANGE_MPA, R=VIRKLER_STRESS_RATIO)
    fits = np.array([fit_paris(data, j, geometry) for j in range(data.n_specimens)])
    order = np.random.default_rng(seed).permutation(data.n_specimens)
    a0, a_final = float(data.a[0]), float(data.a[-1])
    rows = {k: [] for k in REPORT_AFTER}
    for fold in range(n_folds):
        test = order[fold::n_folds]
        train = np.setdiff1d(order, test)
        prior = prior_from(fits[train], f"Virkler fold {fold + 1}")
        model = CrackGrowthModel.for_material(prior, Y=geometry, a_max=1.2 * a_final)
        c_mean = np.array([10.0 ** prior.log10C_mean])
        m_mean = np.array([prior.m_mean])

        def static_life(a_start: float) -> float:
            return float(np.ravel(model.cycles_to_size(np.array([a_start]), a_final, loading, c_mean, m_mean))[0])

        life_from_a0 = static_life(a0)
        for j in test:
            true_life = float(data.cycles[-1, j])
            twin = CorrosionFatigueTwin(
                model, prior, loading,
                a0_median=a0, a0_log_sd=0.005, a_crit=a_final,
                sizing_sd=SIZING_SD_M, n_particles=n_particles, seed=1000 + int(j),
            )
            for k, cycle in enumerate(INSPECTION_CYCLES, start=1):
                reading = data.crack_size_at(int(j), cycle)
                twin.assimilate(cycle, reading)
                if k in rows:
                    life = twin.remaining_life(LEVEL)
                    rows[k].append((true_life - cycle, life_from_a0 - cycle, static_life(reading),
                                    life.median, life.lower, life.upper))
    summary = {}
    for k, values in rows.items():
        v = np.array(values)
        true = v[:, 0]

        def mae(pred):
            return float(100.0 * np.mean(np.abs(pred - true) / true))

        summary[k] = {
            "cycles": INSPECTION_CYCLES[k - 1],
            "n": int(true.size),
            "mae_static_a0": mae(v[:, 1]),
            "mae_static_reading": mae(v[:, 2]),
            "mae_twin": mae(v[:, 3]),
            "coverage": float(np.mean((v[:, 4] <= true) & (true <= v[:, 5]))),
            "width": float(100.0 * np.mean((v[:, 5] - v[:, 4]) / true)),
        }
    return {
        "summary": summary,
        "fits": {"log10C_mean": float(fits[:, 0].mean()), "log10C_sd": float(fits[:, 0].std(ddof=1)),
                 "m_mean": float(fits[:, 1].mean()), "m_sd": float(fits[:, 1].std(ddof=1)),
                 "correlation": float(np.corrcoef(fits.T)[0, 1])},
        "life_min": float(data.cycles[-1].min()),
        "life_max": float(data.cycles[-1].max()),
    }


def main() -> None:
    if not DATA.exists():
        raise SystemExit("data/virkler/virkler.csv not found; run: python scripts/fetch_virkler.py")
    data = load_virkler(DATA)
    out = run(data)
    f = out["fits"]
    print("REAL DATA: Virkler et al. (1979), 68 specimens, 2024-T3 aluminium in air")
    print("Not a nuclear alloy and not corrosion fatigue: this tests the updating method only.")
    print()
    print(f"lives to 49.8 mm: {out['life_min']:,.0f} to {out['life_max']:,.0f} cycles")
    print(f"per-specimen Paris fits: log10 C = {f['log10C_mean']:.3f} +/- {f['log10C_sd']:.3f}, "
          f"m = {f['m_mean']:.3f} +/- {f['m_sd']:.3f}, correlation {f['correlation']:.3f}  (MPa*sqrt(m), m/cycle)")
    print()
    print(f"{N_FOLDS}-fold cross-validation (split seed {SPLIT_SEED}), remaining-life error as % of true remaining life")
    print(f"{'inspections':>11} {'at cycle':>9} {'(a) static':>11} {'(b) static':>11} {'(c) twin':>9} {'90% interval':>13} {'mean width':>11}")
    print(f"{'':>11} {'':>9} {'from start':>11} {'from reading':>11} {'':>9} {'coverage':>13} {'% of life':>11}")
    for k, s in out["summary"].items():
        print(f"{k:>11d} {s['cycles']:>9,.0f} {s['mae_static_a0']:>10.1f}% {s['mae_static_reading']:>10.1f}% "
              f"{s['mae_twin']:>8.1f}% {s['coverage']:>13.2f} {s['width']:>10.0f}%")
    print()
    print("Outputs are decision support. They do not replace code flaw evaluation or engineering judgement.")


if __name__ == "__main__":
    main()
