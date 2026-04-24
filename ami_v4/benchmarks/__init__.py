from .base import Benchmark, BenchmarkResult, query_ground_truth
from .virtual_patients import synthesize_subjects
from .plankton import PlanktonBenchmark
from .lung_cancer import LungCancerBenchmark
from .chemo_radio import ChemoRadioBenchmark
from .warfarin import WarfarinBenchmark
from .novel_dynamics import NovelDynamicsBenchmark

__all__ = [
    "Benchmark",
    "BenchmarkResult",
    "query_ground_truth",
    "synthesize_subjects",
    "PlanktonBenchmark",
    "LungCancerBenchmark",
    "ChemoRadioBenchmark",
    "WarfarinBenchmark",
    "NovelDynamicsBenchmark",
]


def get_benchmark(name: str):
    name = name.lower()
    if name in ("plankton", "plankton_equilibrium"):
        return PlanktonBenchmark()
    if name in ("lung_cancer", "lung", "lung_cancer_chemo"):
        return LungCancerBenchmark()
    if name in ("chemo_radio", "chemoradio", "chemo_radio_combined"):
        return ChemoRadioBenchmark()
    if name in ("warfarin", "warfarin_pk"):
        return WarfarinBenchmark()
    if name in ("novel_dynamics", "novel", "ood"):
        return NovelDynamicsBenchmark()
    raise KeyError(f"Unknown benchmark {name!r}. Known: plankton, "
                   f"lung_cancer, chemo_radio, warfarin, novel_dynamics")
