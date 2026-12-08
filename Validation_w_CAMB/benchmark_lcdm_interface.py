"""Benchmark the complete LambdaCDM public interface."""

from pathlib import Path
from time import perf_counter

import json
import platform

import numpy as np
import py21cmsig as sig


frequencies = np.linspace(
    1.5,
    50.,
    971,
)

model = sig.LambdaCDM()

output_dir = Path(__file__).resolve().parent


def clear_caches():

    sig.clear_thermal_cache()
    sig.clear_ionization_cache()


def benchmark(
    function,
    calls=300,
    repeats=7,
):

    timings = []

    for _ in range(repeats):

        start = perf_counter()

        for _ in range(calls):

            function()

        elapsed = perf_counter() - start

        timings.append(
            elapsed * 1e3 / calls
        )

    return {
        "median_ms": float(np.median(timings)),
        "minimum_ms": float(np.min(timings)),
        "maximum_ms": float(np.max(timings)),
    }


# ---------------------------------------------------------
# First evaluation in this process
# ---------------------------------------------------------

clear_caches()

start = perf_counter()

result = model.evaluate(frequencies)

first_evaluation_ms = (
    perf_counter() - start
) * 1e3


# ---------------------------------------------------------
# Cached evaluations
# ---------------------------------------------------------

brightness = model(frequencies)

np.testing.assert_array_equal(
    brightness,
    result.dTb,
)

full = benchmark(
    lambda: model.evaluate(frequencies)
)

optimized = benchmark(
    lambda: model(frequencies)
)


# ---------------------------------------------------------
# Rebuild histories between evaluations
# ---------------------------------------------------------

uncached_timings = []

for _ in range(5):

    clear_caches()

    start = perf_counter()

    model.evaluate(frequencies)

    uncached_timings.append(
        (perf_counter() - start) * 1e3
    )

uncached_ms = float(
    np.median(uncached_timings)
)


# ---------------------------------------------------------
# Performance summary
# ---------------------------------------------------------

speedup = (
    full["median_ms"]
    / optimized["median_ms"]
)

overhead = (
    full["median_ms"]
    - optimized["median_ms"]
)

print("\nCOMPLETE LAMBDACDM MODEL BENCHMARK")
print("=" * 75)

print(f"Frequency channels: {len(frequencies)}")

print(
    f"First evaluation: "
    f"{first_evaluation_ms:.6f} ms"
)

print(
    f"Rebuilt-history evaluation: "
    f"{uncached_ms:.6f} ms"
)

print(
    f"Cached full evaluation: "
    f"{full['median_ms']:.6f} ms"
)

print(
    f"Cached brightness-only evaluation: "
    f"{optimized['median_ms']:.6f} ms"
)

print(
    f"Result construction overhead: "
    f"{overhead:.6f} ms"
)

print(
    f"Brightness-only speedup: "
    f"{speedup:.4f}x"
)

print("\nESTIMATED SERIAL CACHED RUNTIMES")
print("=" * 75)

for count in [1000, 10000, 100000, 1000000]:

    full_seconds = (
        full["median_ms"] * count / 1e3
    )

    optimized_seconds = (
        optimized["median_ms"] * count / 1e3
    )

    print(
        f"{count:>10,} evaluations | "
        f"Full={full_seconds:12.4f} s | "
        f"Brightness={optimized_seconds:12.4f} s"
    )

metadata = {
    "package_version": sig.__version__,
    "python_version": platform.python_version(),
    "platform": platform.platform(),
    "numpy_version": np.__version__,
    "number_of_channels": len(frequencies),
    "model_configuration": model.metadata(),
    "first_evaluation_ms": first_evaluation_ms,
    "rebuilt_history_evaluation_ms": uncached_ms,
    "cached_full_evaluation": full,
    "cached_brightness_evaluation": optimized,
    "result_construction_overhead_ms": overhead,
    "brightness_only_speedup": speedup,
}

path = (
    output_dir / "lcdm_interface_benchmark.json"
)

path.write_text(
    json.dumps(
        metadata,
        indent=4,
    )
)

print(f"\nBenchmark saved to: {path}")
