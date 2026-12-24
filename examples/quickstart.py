"""cftwin quick start: one flaw, four inspections, a prognosis.

SYNTHETIC EXAMPLE. The material prior, the environment factor, the loading
and the "inspection readings" below are illustrative placeholders, not data
from any component, plant, test programme or code. Replace all of them with
qualified inputs before drawing any engineering conclusion.

Run from the repository root after ``pip install -e .``::

    python examples/quickstart.py

Units: metres, MPa, MPa*sqrt(m), cycles.
"""

from cftwin import (
    CorrosionFatigueTwin,
    CrackGrowthModel,
    IllustrativeRiseTimeEnvironment,
    Loading,
    illustrative_316L,
)

# 1. Model: placeholder material prior + placeholder environment factor ------
prior = illustrative_316L()  # order-of-magnitude placeholder, NOT qualified data
environment = IllustrativeRiseTimeEnvironment(  # placeholder functional form
    f_max=6.0,
    rise_time_half_s=30.0,
    temperature_onset_C=150.0,
    temperature_full_C=300.0,
)
model = CrackGrowthModel.for_material(prior, Y=1.12, environment=environment, a_max=0.05)

# 2. Loading assumed for the past and the future -----------------------------
loading = Loading(dsigma=120.0, R=0.2, rise_time_s=60.0, temperature_C=300.0)

# 3. The twin ----------------------------------------------------------------
twin = CorrosionFatigueTwin(
    model,
    prior,
    loading,
    a0_median=2.0e-3,      # initial flaw size [m]
    a0_log_sd=0.10,        # its uncertainty (sd of ln a0)
    a_crit=12.0e-3,        # allowable size [m] - an input from flaw evaluation
    sizing_sd=0.3e-3,      # NDE sizing error [m]
    n_particles=4000,
    env_mult_log_sd=0.30,  # let the data correct the environment factor
    seed=0,
)

print("SYNTHETIC EXAMPLE - illustrative placeholder parameters, not for engineering use.\n")
life = twin.remaining_life()
print(f"Before any inspection: median remaining life {life.median:,.0f} cycles "
      f"(90% interval {life.lower:,.0f} to {life.upper:,.0f})\n")

# 4. Assimilate inspection readings (cycle count, reported size in metres) ----
inspections = [(15_000, 2.5e-3), (30_000, 3.0e-3), (45_000, 3.9e-3), (60_000, 5.1e-3)]
print(f"{'cycle':>8} {'reading':>9} {'posterior mean':>15} {'90% interval [mm]':>20} {'ESS':>6}")
for cycle, reading in inspections:
    ess = twin.assimilate(cycle, reading)
    size = twin.crack_size(level=0.90)
    print(f"{cycle:8,d} {reading * 1e3:7.2f}mm {size.mean * 1e3:13.2f}mm "
          f"{f'[{size.lower * 1e3:.2f}, {size.upper * 1e3:.2f}]':>20} {ess:6.0f}")

# 5. Prognosis ---------------------------------------------------------------
life = twin.remaining_life()
print(f"\nAfter {len(inspections)} inspections: median remaining life {life.median:,.0f} cycles "
      f"(90% interval {life.lower:,.0f} to {life.upper:,.0f})")
for horizon in (20_000, 30_000, 40_000, 50_000):
    p = twin.exceedance_probability(horizon)
    print(f"  P(crack reaches {twin.a_crit * 1e3:.0f} mm within {horizon:,d} cycles) = {p:.3f}")

recommendation = twin.recommend_inspection(p_max=0.05, safety_factor=2.0)
print(f"\nRecommended interval to next inspection: {recommendation.interval_cycles:,.0f} cycles")
print(recommendation.rationale)
