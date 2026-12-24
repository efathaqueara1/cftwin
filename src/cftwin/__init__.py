"""cftwin - a physics-informed digital twin for corrosion-fatigue crack growth prognosis.

Paris-Walker linear-elastic fracture mechanics, a pluggable environment
acceleration term, particle-filter updating from inspection sizing data, and
conversion of the posterior into exceedance probability, remaining useful
life and a risk-informed inspection interval.

All material and environment parameters shipped with the package are
illustrative placeholders and all bundled data are synthetic. The package
informs, and does not replace, code flaw evaluation (for example ASME Boiler
and Pressure Vessel Code Section XI) and engineering judgment.

Units: metres, MPa, MPa*sqrt(m), cycles.
"""

from .environment import EnvironmentFactor, IllustrativeRiseTimeEnvironment, NoEnvironment
from .filter import ParticleFilter, ParticleSet, effective_sample_size, systematic_resample
from .materials import CrackGrowthPrior, illustrative_316L, illustrative_alloy690
from .mechanics import (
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
from .prognosis import (
    CrackSizeSummary,
    InspectionRecommendation,
    RULSummary,
    crack_size_summary,
    exceedance_probability,
    recommend_inspection,
    rul_samples,
    rul_summary,
    weighted_quantile,
)
from .twin import CorrosionFatigueTwin

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EnvironmentFactor",
    "NoEnvironment",
    "IllustrativeRiseTimeEnvironment",
    "CrackGrowthPrior",
    "illustrative_316L",
    "illustrative_alloy690",
    "Loading",
    "LoadBlock",
    "LoadSpectrum",
    "CrackGrowthModel",
    "stress_intensity_range",
    "walker_effective_range",
    "growth_rate",
    "integrate_crack_growth",
    "cycles_to_size",
    "cycles_to_size_closed_form",
    "size_after_cycles_closed_form",
    "ParticleFilter",
    "ParticleSet",
    "effective_sample_size",
    "systematic_resample",
    "CrackSizeSummary",
    "RULSummary",
    "InspectionRecommendation",
    "weighted_quantile",
    "crack_size_summary",
    "rul_samples",
    "rul_summary",
    "exceedance_probability",
    "recommend_inspection",
    "CorrosionFatigueTwin",
]
