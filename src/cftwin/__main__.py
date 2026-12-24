"""Command-line entry point: ``python -m cftwin demo [--seed N] [--n 200]``."""

from __future__ import annotations

import argparse
import math
import sys
from typing import Optional, Sequence

import numpy as np

from . import __version__
from .benchmark import format_table, run_benchmark, track_component
from .simulate import demo_scenario, simulate_population

_BANNER = """\
cftwin {version} - corrosion-fatigue crack growth digital twin (demo)
======================================================================
SYNTHETIC DATA ONLY. Every material, environment, loading and inspection
number below is an illustrative placeholder. Nothing here is validated
against experimental, plant or regulatory data, and nothing here is fit
for engineering use as shipped.
"""

_FOOTNOTE = """\
Notes: synthetic-benchmark results for the seed shown. The comparison is
favourable to the twin by construction: the data come from the same model
family the twin assumes and the twin's prior equals the population
distribution. Inspections are scored only while the true crack is below
a_crit. 'size RMSE' for the twin uses the posterior mean after the reading
at that inspection is assimilated; '1-step fcst' is the prediction made
before that reading is used.
"""


def _mm(x: float) -> str:
    return "  none" if math.isnan(x) else f"{x * 1e3:6.2f}"


def _cycles(x: float) -> str:
    return "     inf" if math.isinf(x) else f"{x:8.0f}"


def run_demo(seed: int = 0, n: int = 200, particles: int = 1000, material: str = "316L", out=None) -> None:
    """Run the synthetic benchmark and print one component's inspection history."""
    out = out or sys.stdout
    w = lambda s="": print(s, file=out)  # noqa: E731

    sc = demo_scenario(material)
    first = sc.spectrum.blocks[0].loading
    last = sc.spectrum.blocks[-1].loading
    env = sc.model.environment

    w(_BANNER.format(version=__version__))
    w(f"Scenario: {sc.name}")
    w(f"  prior: log10 C ~ N({sc.prior.log10C_mean}, {sc.prior.log10C_sd}^2), "
      f"m ~ N({sc.prior.m_mean}, {sc.prior.m_sd}^2), corr {sc.prior.correlation}, "
      f"Walker gamma {sc.prior.gamma}, dK_th {sc.prior.dK_th} MPa*sqrt(m)")
    w(f"  geometry factor Y = {sc.model.Y}, stress range {first.dsigma:g} MPa, R = {first.R:g}, "
      f"T = {first.temperature_C:g} C")
    w(f"  rise time {first.rise_time_s:g} s for the first {sc.spectrum.blocks[0].n_cycles:,.0f} cycles "
      f"(illustrative F_env = {env.factor(first.rise_time_s, first.temperature_C):.2f}), "
      f"then {last.rise_time_s:g} s (F_env = {env.factor(last.rise_time_s, last.temperature_C):.2f})")
    w(f"  initial crack {sc.a0_median * 1e3:g} mm (lognormal, sd of ln = {sc.a0_log_sd:g}), "
      f"critical size {sc.a_crit * 1e3:g} mm")
    w(f"  inspections every {sc.inspection_cycles[0]:,.0f} cycles up to {sc.inspection_cycles[-1]:,.0f}, "
      f"sizing error sd {sc.sizing_sd * 1e3:g} mm, reporting threshold "
      f"{(sc.detection_threshold or 0.0) * 1e3:g} mm")
    w()

    result = run_benchmark(sc, n_components=n, n_particles=particles, seed=seed)
    w(f"Synthetic benchmark  (seed = {seed}, components = {n}, particles = {particles})")
    w(f"  scored: {result.n_scored_inspections} inspections on {result.n_scored_components} components")
    w()
    w(format_table(result))
    w()
    w(_FOOTNOTE)

    # One component, inspection by inspection ------------------------------
    population = simulate_population(sc, n, seed)
    # Show the component with the shortest true life among those that outlast
    # every scheduled inspection (so the whole record is visible and the crack
    # gets reasonably close to a_crit); fall back to the longest record.
    survivors = [c for c in population if c.life_cycles > sc.inspection_cycles[-1]]
    if survivors:
        comp = min(survivors, key=lambda c: c.life_cycles)
    else:
        comp = max(population, key=lambda c: int(np.sum(c.inspection_cycles < c.life_cycles)))
    filter_seed = np.random.default_rng([seed, 7919, comp.index])
    records, flt = track_component(sc, comp, particles, seed=filter_seed, return_filter=True)

    w(f"Component #{comp.index}: inspection-by-inspection posterior (sizes in mm, RUL in cycles)")
    w("  (shown because it has the shortest true life among components that outlast all inspections)")
    w(f"  hidden truth: log10 C = {comp.log10C:.3f}, m = {comp.m:.3f}, env multiplier = {comp.env_mult:.3f}, "
      f"a0 = {comp.a0 * 1e3:.3f} mm, life = {comp.life_cycles:,.0f} cycles")
    w()
    w(f"{'cycle':>8} {'meas.':>6} {'true':>6} {'post.':>6} {'90% CI':>15} {'ESS':>6} "
      f"{'RUL med':>8} {'RUL 90% CI':>19} {'true RUL':>9} {'P(exc<next)':>11} {'next insp.':>10}")
    for r in records:
        w(f"{r.cycle:8.0f} {_mm(r.measured)} {_mm(r.true_size)} {_mm(r.post_mean)} "
          f"[{_mm(r.post_lower)},{_mm(r.post_upper)}] {r.ess:6.0f} "
          f"{_cycles(r.rul_median)} [{_cycles(r.rul_lower)},{_cycles(r.rul_upper)}] "
          f"{r.true_rul:9.0f} {r.p_exceed_before_next:11.3f} {_cycles(r.recommended_interval):>10}")
    w()
    w("  post. = posterior mean; ESS = effective sample size before resampling;")
    w("  P(exc<next) = probability of reaching a_crit before the next scheduled inspection;")
    w("  next insp. = recommended interval in cycles for p_max = 0.05 and safety factor 2.")

    # Parameter learning for the same component ----------------------------
    ps = flt.snapshot()
    w()
    w(f"  posterior means after {len(records)} inspections: log10 C = {ps.mean('log10C'):.3f}, "
      f"m = {ps.mean('m'):.3f}, env multiplier = {ps.mean('env_mult'):.3f}")
    w("  (C and m are strongly correlated; inspections of one crack mainly constrain the")
    w("  growth rate they jointly imply, not each parameter separately.)")
    w()
    w("Reminder: synthetic demonstration only. cftwin informs, and does not replace, code")
    w("flaw evaluation (e.g. ASME Section XI) and the engineer's judgment.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cftwin",
        description="Corrosion-fatigue crack growth digital twin (synthetic demonstration).",
    )
    parser.add_argument("--version", action="version", version=f"cftwin {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run the synthetic benchmark and print one component's history")
    demo.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    demo.add_argument("--n", type=int, default=200, help="number of synthetic components (default 200)")
    demo.add_argument("--particles", type=int, default=1000, help="particles per twin (default 1000)")
    demo.add_argument("--material", default="316L", choices=["316L", "alloy690"],
                      help="which illustrative prior to use (default 316L)")
    args = parser.parse_args(argv)
    if args.command == "demo":
        if args.n < 1 or args.particles < 2:
            parser.error("--n must be >= 1 and --particles >= 2")
        run_demo(seed=args.seed, n=args.n, particles=args.particles, material=args.material)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
