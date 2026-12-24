# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-23

### Added

- `mechanics`: stress intensity range, Walker mean-stress correction,
  Paris-law growth rate with environment factor and optional threshold,
  adaptive cycle-block integration vectorised over particles, numerical and
  closed-form cycles-to-size, block load spectra.
- `environment`: `EnvironmentFactor` protocol, `NoEnvironment`, and an
  explicitly illustrative rise-time / temperature dependent factor.
- `materials`: `CrackGrowthPrior` and two illustrative placeholder presets.
- `filter`: particle filter over `(log10 C, m, a, environment multiplier)`
  with a normal sizing-error likelihood, non-detection handling, effective
  sample size, systematic resampling and shrinkage-kernel jitter.
- `prognosis`: crack-size credible intervals, exceedance probability,
  remaining-useful-life distribution, and a risk-informed inspection
  recommendation with a plain-English rationale.
- `twin`: `CorrosionFatigueTwin` convenience wrapper.
- `simulate` and `benchmark`: synthetic component populations and a
  comparison of static predictions with the sequentially updated twin.
- Command-line demo (`python -m cftwin demo`), `examples/quickstart.py`, and
  a pytest suite.

### Notes

- All bundled data are synthetic and all bundled material and environment
  parameters are illustrative placeholders.
- `datasets`, `scripts/fetch_virkler.py` and `examples/virkler_validation.py`:
  a cross-validated test on the real Virkler crack-growth data (2024-T3
  aluminium in air). The twin beat a fixed prediction from the initial crack
  size but not a restart from the latest reading, and its 90 % intervals
  under-covered. The package is not validated against nuclear-alloy, plant or
  regulatory data.
