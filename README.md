# cftwin

A small, physics-informed "digital twin" for **corrosion-fatigue crack growth
prognosis**, written in Python with NumPy as its only dependency.

> **Status: research / teaching code.** All bundled data are synthetic and all
> bundled material and environment parameters are illustrative placeholders.
> The updating method has been tested on one real public data set (aluminium
> in air), with mixed results reported below. It has not been tested on
> nuclear alloys or on corrosion-fatigue data.
> See [Not for engineering use as shipped](#not-for-engineering-use-as-shipped).

## What it does

`cftwin` follows one crack-like flaw through its service life:

1. **Physics core** - linear-elastic fracture mechanics with a Paris-Walker
   crack-growth law and a pluggable environment acceleration factor.
2. **Sequential Bayesian updating** - a particle filter updates the uncertain
   crack-growth parameters and the crack size each time an inspection reports
   a flaw size (or reports nothing).
3. **Prognosis** - the posterior is converted into
   - a crack-size estimate with a credible interval,
   - the probability of exceeding a critical crack size within a given number
     of cycles,
   - a remaining-useful-life distribution, and
   - a risk-informed recommendation for the next inspection, with a
     plain-English rationale.

It also ships a synthetic-population simulator and a benchmark that compares
static crack-growth predictions with the sequentially updated twin.

`cftwin` **informs, and does not replace,** code flaw evaluation (for example
under the ASME Boiler and Pressure Vessel Code, Section XI) and the judgment
of the responsible engineer.

## The problem

A deterministic crack-growth calculation uses one set of material constants
for every component. Real components scatter: crack-growth constants differ
from heat to heat, the initial flaw size is uncertain, and environmental
acceleration depends on loading rate and temperature in ways that laboratory
correlations capture only approximately. A fixed calculation therefore cannot
say how confident it is, and it does not improve when inspection data arrive.

In-service inspections do produce data - a sized flaw every few years - but
the sizing is noisy. The question this package addresses is how to combine a
physics model with a short, noisy inspection record so that the prediction
for *this* component becomes sharper over time, and how to express what is
still unknown as a probability that can support an inspection decision.

## Install

Requires Python 3.10 or later and NumPy.

```bash
git clone https://github.com/efathaqueara1/cftwin.git
cd cftwin
pip install -e .
```

To run the tests, also install `pytest` (`pip install -e ".[test]"`), then:

```bash
python -m pytest -q
```

The package can also be used straight from a checkout without installing, by
putting `src` on `PYTHONPATH`.

## Quick start

Run the bundled synthetic demonstration:

```bash
python -m cftwin demo            # default: --seed 0 --n 200
python -m cftwin demo --seed 3 --n 100 --particles 2000 --material alloy690
```

Or use the library ([`examples/quickstart.py`](examples/quickstart.py) is the
full version of this snippet). Every number below is a placeholder:

```python
from cftwin import (
    CorrosionFatigueTwin, CrackGrowthModel, IllustrativeRiseTimeEnvironment,
    Loading, illustrative_316L,
)

prior = illustrative_316L()                      # placeholder prior, NOT qualified data
environment = IllustrativeRiseTimeEnvironment(   # placeholder functional form
    f_max=6.0, rise_time_half_s=30.0,
    temperature_onset_C=150.0, temperature_full_C=300.0,
)
model = CrackGrowthModel.for_material(prior, Y=1.12, environment=environment, a_max=0.05)
loading = Loading(dsigma=120.0, R=0.2, rise_time_s=60.0, temperature_C=300.0)

twin = CorrosionFatigueTwin(
    model, prior, loading,
    a0_median=2.0e-3, a0_log_sd=0.10,   # initial flaw size [m] and its uncertainty
    a_crit=12.0e-3,                     # allowable size [m]: an input from flaw evaluation
    sizing_sd=0.3e-3,                   # NDE sizing error [m]
    n_particles=4000, env_mult_log_sd=0.30, seed=0,
)

for cycle, reading in [(15_000, 2.5e-3), (30_000, 3.0e-3), (45_000, 3.9e-3), (60_000, 5.1e-3)]:
    twin.assimilate(cycle, reading)     # use None when nothing was reported

size = twin.crack_size(level=0.90)              # mean, median, lower, upper [m]
life = twin.remaining_life()                    # RUL quantiles [cycles]
p = twin.exceedance_probability(30_000)         # P(a >= a_crit within 30 000 cycles)
rec = twin.recommend_inspection(p_max=0.05, safety_factor=2.0)
print(rec.interval_cycles)
print(rec.rationale)
```

### Units

| Quantity | Unit |
| --- | --- |
| crack size `a` | m |
| stress range `dsigma` | MPa |
| stress intensity range `dK` | MPa·√m |
| growth rate `da/dN` | m/cycle |
| Paris coefficient `C` | (m/cycle) / (MPa·√m)^m |
| rise time, temperature | s, °C |

## Method summary

### Crack growth (`cftwin.mechanics`)

```text
dK      = Y · dsigma · sqrt(pi · a)            stress intensity range
dK_eff  = dK / (1 − R)^(1 − gamma)             Walker mean-stress correction
da/dN   = C · F_env · dK_eff^m                 if dK_eff > dK_th, otherwise 0
```

`Y` is a geometry factor (a constant or a function of `a`), `R` the stress
ratio, `gamma` the Walker exponent (`gamma = 1` or `R = 0` recovers the plain
Paris law), `dK_th` an optional threshold and `F_env ≥ 1` an environment
acceleration factor.

Crack size is integrated over cycle blocks. Each particle takes its own
adaptive block, sized so that the crack grows by at most 5 % per block
(configurable), and each block is a fourth-order Runge-Kutta step. For
constant `Y` and no threshold the integral has a closed form, which the test
suite uses to verify the integrator:

```text
k = C · F_env · (Y · dsigma_eff · sqrt(pi))^m,    dsigma_eff = dsigma / (1 − R)^(1 − gamma)

N = [ a_f^(1 − m/2) − a_0^(1 − m/2) ] / [ (1 − m/2) · k ]        (m ≠ 2)
N = ln(a_f / a_0) / k                                            (m = 2)
```

Loading is described as a sequence of constant-amplitude blocks
(`LoadSpectrum`); stress range, stress ratio, rise time and temperature may
change from block to block.

### Environment factor (`cftwin.environment`)

Any object with a `factor(rise_time_s, temperature_C)` method can be plugged
in. Two are provided: `NoEnvironment` (`F_env = 1`) and
`IllustrativeRiseTimeEnvironment`,

```text
F_env = 1 + (f_max − 1) · g(t_r) · h(T)
g(t_r) = (t_r / t_half)^p / (1 + (t_r / t_half)^p)
h(T)   = clip( (T − T_onset) / (T_full − T_onset), 0, 1 )
```

which increases monotonically with rise time `t_r` and saturates at `f_max`.
**This is a placeholder functional form with user-supplied parameters. It is
not a code-case or regulatory correlation and is not fitted to any data.**

In the filter the environmental *enhancement* can be made uncertain through a
multiplier `q` (lognormal prior, median 1):
`F_eff = 1 + q · (F_env − 1)`.

### Bayesian updating (`cftwin.filter`)

Each particle carries `(log10 C, m, a, q)`. The prior on `(log10 C, m)` is a
correlated bivariate normal (`cftwin.materials.CrackGrowthPrior`); the initial
crack size is lognormal.

- **Predict**: every particle is propagated to the inspection cycle with the
  crack-growth model.
- **Update**: with a reported size `z` and sizing-error standard deviation
  `s`, weights are multiplied by the normal likelihood
  `exp(−(z − a)² / (2 s²))`. If the inspection reports nothing and the NDE
  system has a reporting threshold `a_det`, the likelihood is instead
  `Phi((a_det − a) / s)`, the probability that the sized value would have
  fallen below the threshold, so a clean inspection still carries
  information.
- **Resample**: when the effective sample size `ESS = 1 / Σ w_i²` falls below
  half the particle count, systematic resampling is applied, followed by a
  small shrinkage-kernel jitter on `(log10 C, m, ln a, ln q)` that preserves
  the ensemble mean and covariance in expectation and prevents the static
  parameters from collapsing onto a few values.

The filter uses a seeded `numpy.random.Generator` and is deterministic for a
given seed. The test suite checks it against brute-force importance sampling
of the same posterior.

### Prognosis (`cftwin.prognosis`)

For each particle the remaining life `N_i` is the number of cycles needed to
reach `a_crit` under the assumed future loading. Then

```text
P(a ≥ a_crit within N cycles) = Σ_i w_i · 1[N_i ≤ N]
RUL quantiles                 = weighted quantiles of {N_i}
recommended interval          = N*(p_max) / safety_factor,
     where N*(p_max) = smallest N with P(a ≥ a_crit within N) ≥ p_max
```

A probability estimated this way cannot be resolved much below `1 / ESS`; the
recommendation's rationale warns when `p_max` is too small for the ensemble.

### Synthetic benchmark (`cftwin.simulate`, `cftwin.benchmark`)

`simulate_population` draws components with scattered true parameters, grows
their cracks under a load spectrum and produces noisy inspection readings.
`run_benchmark` compares (a) a static Paris-law prediction with prior-mean
parameters and no environment factor, (b) the same with the environment model
and (c) the sequentially updated twin.

Output of `python -m cftwin demo` (**synthetic-benchmark results, seed 0,
200 components, 1000 particles, illustrative "316L" placeholder prior;
1442 inspections scored**):

```text
predictor                                 size RMSE  1-step fcst    RUL MAE     90% CI coverage
                                               [mm]    RMSE [mm]   [% life]       size      RUL
-----------------------------------------------------------------------------------------------
(a) static Paris, prior mean, F_env=1         2.127        2.127      257.2        n/a      n/a
(b) static Paris + environment model          1.613        1.613       30.0        n/a      n/a
(c) twin, particle filter (updated)           0.230        0.500       16.6      0.893    0.898
(ref) raw NDE reading                         0.302          n/a        n/a        n/a      n/a
```

How to read it:

- *size RMSE* - error of the crack-size estimate at each inspection (twin:
  posterior mean after that inspection's reading is assimilated).
- *1-step fcst RMSE* - error of the prediction of the same size made before
  that reading is used.
- *RUL MAE* - mean absolute error of the predicted remaining cycles to
  `a_crit`, as a percentage of each component's true total life.
- *coverage* - fraction of scored inspections at which the truth lies inside
  the twin's nominal 90 % credible interval.
- Inspections are scored only while the true crack is below `a_crit`.

**These numbers are favourable to the twin by construction.** The synthetic
data are generated by the same model family the twin assumes, and the twin's
prior is exactly the distribution the population was drawn from. Row (a) is
poor mainly because it ignores an environment factor that the synthetic truth
contains. The table demonstrates that the software is self-consistent on
synthetic data. It is not a validation against experimental, plant or
regulatory data, and it says nothing about model-form error.

## Test on real crack-growth data

`examples/virkler_validation.py` runs the twin on the data of Virkler,
Hillberry and Goel (1979): 68 replicate constant-amplitude tests on
centre-cracked 2024-T3 aluminium panels, with the cycle count recorded at 164
crack lengths from 9.0 to 49.8 mm. **This is aluminium in laboratory air, not
a nuclear alloy and not corrosion fatigue.** It tests the sequential-updating
machinery on real measurements and nothing else; no environment factor is
used. The data are not shipped; `python scripts/fetch_virkler.py` downloads
them (see `data/virkler/README.md`).

Protocol, fixed before the results were inspected: four-fold cross-validation
over the 68 specimens; in each fold the prior on (log10 C, m) is the mean,
spread and correlation of Paris fits to the other specimens; each held-out
specimen is "inspected" every 25 000 cycles using its real measured crack
length, with an assumed sizing standard deviation of 0.2 mm; remaining life
to 49.8 mm is predicted after 2, 4 and 6 inspections.

Output of `python examples/virkler_validation.py`:

```text
REAL DATA: Virkler et al. (1979), 68 specimens, 2024-T3 aluminium in air
Not a nuclear alloy and not corrosion fatigue: this tests the updating method only.

lives to 49.8 mm: 222,792 to 320,996 cycles
per-specimen Paris fits: log10 C = -10.048 +/- 0.174, m = 2.874 +/- 0.165, correlation -0.988  (MPa*sqrt(m), m/cycle)

4-fold cross-validation (split seed 1979), remaining-life error as % of true remaining life
inspections  at cycle  (a) static  (b) static  (c) twin  90% interval  mean width
                       from start from reading                coverage   % of life
          2    50,000        6.7%        5.3%      6.0%          0.91         23%
          4   100,000        8.7%        6.2%      8.5%          0.75         24%
          6   150,000       12.6%        6.2%      7.7%          0.82         22%
```

How to read this:

- **The twin beats a fixed prediction made from the initial crack size**
  (column a), and the gap widens with time: 7.7 % against 12.6 % after six
  inspections.
- **The twin does not beat the simplest sensible alternative** (column b):
  the prior-mean Paris law restarted from the latest measured crack size.
  Updating C and m brought no benefit on these data.
- **The 90 % intervals under-cover** after four and six inspections (0.75 and
  0.82). The twin is overconfident here.
- **Likely reason.** The model gives each specimen one constant pair (C, m).
  In these tests the growth rate also fluctuates along the crack path within
  a specimen, which is the subject of the original paper, and the model has
  no term for that. `process_noise_log_sd` exists in the filter but was left
  at zero and was not tuned on these data.
- **Sensitivity seen during development.** An order-based split (first 34
  specimens as history, last 34 as test) gave lower coverage, 0.56 to 0.71,
  with the same ranking of predictors. Cross-validation was adopted because
  it does not depend on specimen order.
- **Test conditions.** Width 152.4 mm, stress range 48.28 MPa and R = 0.2 are
  the values commonly reported for this data set and should be checked
  against the original paper. Because the prior is fitted to the same data
  with the same assumed stress range, an error in that value rescales C and
  leaves the predictions unchanged.

## Not for engineering use as shipped

- **Material parameters are placeholders.** `illustrative_316L()` and
  `illustrative_alloy690()` contain order-of-magnitude numbers chosen for
  demonstration. They are not taken from any code, standard, report or test
  programme and must be replaced with qualified, traceable data.
- **The environment factor is a placeholder.**
  `IllustrativeRiseTimeEnvironment` is an invented functional form. Replace
  it with a correlation you are qualified and entitled to use; qualified
  environmental fatigue data for reactor coolant environments are discussed
  in, for example, NUREG/CR-6909.
- **Bundled data are synthetic, and real-data testing is narrow.** The only
  real data the package has been run on are the Virkler tests on 2024-T3
  aluminium in laboratory air (see "Test on real crack-growth data"). There
  the twin did not beat a simple restart from the latest reading, and its 90 %
  intervals under-covered. Nothing has been tested against 316L, Alloy 690,
  reactor-water or plant data.
- **The physics is deliberately simple.** One crack-size variable (no
  aspect-ratio evolution), user-supplied geometry factor, plain LEFM with no
  plasticity correction, no crack-closure model beyond the Walker term, no
  load-sequence effects, no small-crack behaviour, no residual-stress
  treatment and no time-dependent (stress-corrosion) growth term. Loading is
  constant-amplitude blocks; there is no cycle counting.
- **The inspection model is simple.** Normal sizing error with a known
  standard deviation and an optional hard reporting threshold; no
  probability-of-detection curve, no sizing bias.
- **The filter is an approximation.** Results carry Monte Carlo error, depend
  on the prior, and small probabilities are poorly resolved (about `1 / ESS`).
- **`a_crit` is an input.** The package does not perform a flaw evaluation
  and does not compute allowable flaw sizes.
- **No quality-assurance pedigree.** The code has not been developed or
  verified under a nuclear quality-assurance programme.

Use it to learn, to prototype and to test ideas. Any engineering use requires
qualified inputs, independent verification and validation, and the governing
code's flaw-evaluation rules.

## Package layout

```text
src/cftwin/
  mechanics.py     stress intensity, Walker correction, growth rate, integration, closed forms
  environment.py   EnvironmentFactor protocol, NoEnvironment, IllustrativeRiseTimeEnvironment
  materials.py     CrackGrowthPrior and the two illustrative presets
  filter.py        particle filter, effective sample size, systematic resampling
  prognosis.py     credible intervals, exceedance probability, RUL, inspection recommendation
  twin.py          CorrosionFatigueTwin convenience wrapper
  simulate.py      synthetic populations, load spectra, noisy inspections
  datasets.py      loader for the real Virkler crack-growth data
  benchmark.py     static baselines versus the updated twin
  __main__.py      python -m cftwin demo
examples/quickstart.py
tests/
```

## References

- Paris, P., & Erdogan, F. (1963). A critical analysis of crack propagation
  laws. *Journal of Basic Engineering*, 85(4), 528-533.
- Walker, K. (1970). The effect of stress ratio during crack propagation and
  fatigue for 2024-T3 and 7075-T6 aluminum. In *Effects of Environment and
  Complex Load History on Fatigue Life*, ASTM STP 462.
- Arulampalam, M. S., Maskell, S., Gordon, N., & Clapp, T. (2002). A tutorial
  on particle filters for online nonlinear/non-Gaussian Bayesian tracking.
  *IEEE Transactions on Signal Processing*, 50(2), 174-188.
- ASME Boiler and Pressure Vessel Code, Section XI (the governing rules for
  in-service inspection and flaw evaluation that this package does not
  replace).
- NUREG/CR-6909 (pointer to where qualified environmental fatigue data for
  reactor coolant environments are discussed).

## Related publication

The following article by the author addresses the same topic. It is listed as
related work only: this repository is an independent, simplified
implementation and makes no claim to reproduce that article's results.

Haque, E. A. (2026). Digital Twin-Based Corrosion-Fatigue Crack Growth
Prediction in 316L Stainless Steel and Alloy 690 for Nuclear Primary-Circuit
Integrity Assessment. *American Journal of Scholarly Research and
Innovation*, 16(5), 1–26. https://doi.org/10.63125/6jpjqp76

## License

MIT - see [LICENSE](LICENSE). Copyright (c) 2026 Efat Ara Haque.
