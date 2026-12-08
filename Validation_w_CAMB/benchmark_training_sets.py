"""Benchmark realistic LambdaCDM training-set generation.

Experiments
-----------
A: Identical cosmology and frequency grid.
B: Fixed cosmology, varying frequency grids.
C: Vary H0 independently.
D: Vary multiple cosmological parameters.
E: Compare numerical precision profiles.
F: Profile the individual scientific components.

All timings are serial wall-clock measurements.

No physical equations, atomic constants, or production
numerical defaults are modified by this benchmark.
"""

import argparse
import json
import platform

from pathlib import Path
from time import perf_counter
from dataclasses import asdict

import numpy as np
import scipy
import camb

import py21cmsig as sig


# =========================================================
# Benchmark configuration
# =========================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--samples",
    type=int,
    default=100,
)

parser.add_argument(
    "--channels",
    type=int,
    default=971,
)

parser.add_argument(
    "--profile-samples",
    type=int,
    default=20,
)

args = parser.parse_args()

N_SAMPLES = args.samples
N_CHANNELS = args.channels
N_PROFILE = min(args.profile_samples, N_SAMPLES)

if min(N_SAMPLES, N_CHANNELS, N_PROFILE) < 1:
    parser.error("Sample and channel counts must be positive.")

SEED = 20261208

LEGACY_SECONDS_PER_CURVE = 1200 / 10000

NUMERICAL_TOLERANCE_UK = 1.0

OUTPUT_DIR = Path(__file__).resolve().parent

rng = np.random.default_rng(SEED)

fiducial = sig.Cosmology()

frequencies = np.linspace(
    1.5,
    50.0,
    N_CHANNELS,
)


# =========================================================
# Cosmological parameter distributions
# =========================================================
#
# These are deliberately broad benchmark ranges, not
# observational priors or a proposed scientific training
# distribution.
#
# Parameters are sampled independently.
# =========================================================

PARAMETER_RANGES = {
    "H0": (62.0, 75.0),
    "omega_b_h2": (0.020, 0.025),
    "omega_m_h2": (0.125, 0.160),
    "N_eff": (2.5, 3.5),
    "Y_He": (0.235, 0.255),
}

h0_values = rng.uniform(
    *PARAMETER_RANGES["H0"],
    size=N_SAMPLES,
)

h0_cosmologies = [
    sig.Cosmology(H0=float(value))
    for value in h0_values
]

parameter_samples = {
    name: rng.uniform(
        lower,
        upper,
        size=N_SAMPLES,
    )
    for name, (lower, upper)
    in PARAMETER_RANGES.items()
}

varied_cosmologies = [
    sig.Cosmology(
        **{
            name: float(values[i])
            for name, values
            in parameter_samples.items()
        }
    )
    for i in range(N_SAMPLES)
]

# Different frequency grids, with the same number of
# frequency channels.

varied_frequencies = [
    np.linspace(
        rng.uniform(1.5, 10.0),
        rng.uniform(40.0, 50.0),
        N_CHANNELS,
    )
    for _ in range(N_SAMPLES)
]


# =========================================================
# Cache and timing utilities
# =========================================================

def clear_caches():

    sig.clear_thermal_cache()
    sig.clear_ionization_cache()


def summarize_timings(timings):

    timings = np.asarray(timings)

    mean_seconds = float(np.mean(timings))

    return {
        "samples": int(timings.size),

        "mean_ms": mean_seconds * 1e3,

        "median_ms": float(
            np.median(timings) * 1e3
        ),

        "std_ms": float(
            np.std(timings) * 1e3
        ),

        "min_ms": float(
            np.min(timings) * 1e3
        ),

        "max_ms": float(
            np.max(timings) * 1e3
        ),

        "p95_ms": float(
            np.percentile(timings, 95) * 1e3
        ),

        "spectra_per_second": (
            1 / mean_seconds
        ),

        "projected_10000_minutes": (
            mean_seconds * 10000 / 60
        ),

        "runtime_relative_to_legacy": (
            mean_seconds
            / LEGACY_SECONDS_PER_CURVE
        ),
    }


def print_summary(name, summary):

    print(f"\n{name}")

    print(
        f"  Mean:                 "
        f"{summary['mean_ms']:.4f} ms"
    )

    print(
        f"  Median:               "
        f"{summary['median_ms']:.4f} ms"
    )

    print(
        f"  Standard deviation:   "
        f"{summary['std_ms']:.4f} ms"
    )

    print(
        f"  95th percentile:      "
        f"{summary['p95_ms']:.4f} ms"
    )

    print(
        f"  Spectra per second:   "
        f"{summary['spectra_per_second']:.4f}"
    )

    print(
        f"  Projected 10,000:     "
        f"{summary['projected_10000_minutes']:.4f} min"
    )

    print(
        f"  Runtime vs legacy:    "
        f"{summary['runtime_relative_to_legacy']:.4f}x"
    )


# =========================================================
# Warm up library initialization
# =========================================================

print("\nTRAINING SET PERFORMANCE BENCHMARK")
print("=" * 75)

print(f"Samples per experiment: {N_SAMPLES}")
print(f"Frequency channels:     {N_CHANNELS}")
print(f"Random seed:            {SEED}")

print("\nLegacy performance target:")
print("120 ms per spectrum")
print("20 minutes per 10,000 spectra")

print("\nWarming up numerical libraries...", flush=True)

warmup_model = sig.LambdaCDM()

warmup_model(frequencies)

clear_caches()

results = {}

raw_timings = {}


# =========================================================
# Experiment A: Fixed cosmology and frequencies
# =========================================================

print("\nEXPERIMENT A: CACHED CONTROL", flush=True)

model = sig.LambdaCDM()

model(frequencies)

timings = []

for _ in range(N_SAMPLES):

    start = perf_counter()

    spectrum = model(frequencies)

    timings.append(
        perf_counter() - start
    )

    assert np.all(np.isfinite(spectrum))

raw_timings["cached_control"] = timings

results["cached_control"] = summarize_timings(
    timings
)

print_summary(
    "Fixed cosmology and frequency grid",
    results["cached_control"],
)


# =========================================================
# Experiment B: Varied frequency grids
# =========================================================

print(
    "\nEXPERIMENT B: VARIED FREQUENCIES",
    flush=True,
)

timings = []

for grid in varied_frequencies:

    start = perf_counter()

    spectrum = model(grid)

    timings.append(
        perf_counter() - start
    )

    assert np.all(np.isfinite(spectrum))

raw_timings["varied_frequencies"] = timings

results["varied_frequencies"] = summarize_timings(
    timings
)

print_summary(
    "Fixed cosmology, varying frequencies",
    results["varied_frequencies"],
)


# =========================================================
# General parameter exploration benchmark
# =========================================================

def benchmark_cosmologies(
    cosmologies,
    precision,
):

    # Begin each experiment with empty history caches.
    # Do not clear them between individual spectra:
    # this preserves realistic production cache behavior.

    clear_caches()

    timings = []

    spectra = np.empty(
        (len(cosmologies), N_CHANNELS),
        dtype=np.float64,
    )

    experiment_start = perf_counter()

    for i, cosmology in enumerate(cosmologies):

        start = perf_counter()

        model = sig.LambdaCDM(
            cosmology=cosmology,
            precision=precision,
        )

        spectra[i] = model(frequencies)

        timings.append(
            perf_counter() - start
        )

        if (
            (i + 1) % 25 == 0
            or i + 1 == len(cosmologies)
        ):

            print(
                f"  Completed "
                f"{i + 1}/{len(cosmologies)}",
                flush=True,
            )

    experiment_seconds = (
        perf_counter() - experiment_start
    )

    assert np.all(np.isfinite(spectra))

    summary = summarize_timings(timings)

    summary["experiment_wall_seconds"] = (
        experiment_seconds
    )

    return spectra, timings, summary


# =========================================================
# Experiment C: Vary H0
# =========================================================

print(
    "\nEXPERIMENT C: VARY H0",
    flush=True,
)

h0_spectra, timings, summary = (
    benchmark_cosmologies(
        h0_cosmologies,
        precision="standard",
    )
)

raw_timings["varied_H0"] = timings

results["varied_H0"] = summary

print_summary(
    "Vary H0 with standard precision",
    summary,
)


# =========================================================
# Experiment D: Vary multiple cosmological parameters
# =========================================================

print(
    "\nEXPERIMENT D: VARIED COSMOLOGIES",
    flush=True,
)

standard_spectra, timings, summary = (
    benchmark_cosmologies(
        varied_cosmologies,
        precision="standard",
    )
)

raw_timings["varied_cosmology_standard"] = timings

results["varied_cosmology_standard"] = summary

print_summary(
    "Multiple cosmological parameters, standard precision",
    summary,
)

# Verify that the generated curves are actually different.

curve_spread_mK = float(
    np.max(
        np.ptp(
            standard_spectra,
            axis=0,
        )
    ) * 1e3
)

print(
    f"\nMaximum training-set spectral spread: "
    f"{curve_spread_mK:.6f} mK"
)

if N_SAMPLES > 1:
    assert curve_spread_mK > 0


# =========================================================
# Experiment E: Fast precision
# =========================================================

print(
    "\nEXPERIMENT E: FAST PRECISION",
    flush=True,
)

fast_spectra, timings, summary = (
    benchmark_cosmologies(
        varied_cosmologies,
        precision="fast",
    )
)

raw_timings["varied_cosmology_fast"] = timings

results["varied_cosmology_fast"] = summary

print_summary(
    "Multiple cosmological parameters, fast precision",
    summary,
)

# Compare spectra for exactly the same cosmologies.

difference_uK = (
    fast_spectra - standard_spectra
) * 1e6

fast_standard_comparison = {
    "maximum_difference_uK": float(
        np.max(np.abs(difference_uK))
    ),

    "RMS_difference_uK": float(
        np.sqrt(np.mean(difference_uK**2))
    ),
}

print("\nFAST VERSUS STANDARD PRECISION")
print("=" * 75)

print(
    f"Maximum difference: "
    f"{fast_standard_comparison['maximum_difference_uK']:.8f} uK"
)

print(
    f"RMS difference: "
    f"{fast_standard_comparison['RMS_difference_uK']:.8f} uK"
)


# =========================================================
# Reference precision on a representative subset
# =========================================================

print(
    "\nREFERENCE PRECISION VALIDATION",
    flush=True,
)

reference_spectra, timings, summary = (
    benchmark_cosmologies(
        varied_cosmologies[:N_PROFILE],
        precision="reference",
    )
)

raw_timings["varied_cosmology_reference"] = timings

results["varied_cosmology_reference"] = summary

print_summary(
    "Reference precision subset",
    summary,
)

accuracy = {}

for name, spectra in [
    ("fast", fast_spectra),
    ("standard", standard_spectra),
]:

    errors_uK = (
        spectra[:N_PROFILE]
        - reference_spectra
    ) * 1e6

    per_curve_errors = np.max(
        np.abs(errors_uK),
        axis=1,
    )

    maximum = float(
        np.max(per_curve_errors)
    )

    accuracy[name] = {
        "maximum_error_uK": maximum,

        "RMS_error_uK": float(
            np.sqrt(np.mean(errors_uK**2))
        ),

        "worst_sample_index": int(
            np.argmax(per_curve_errors)
        ),

        "curves_exceeding_tolerance": int(
            np.count_nonzero(
                per_curve_errors
                > NUMERICAL_TOLERANCE_UK
            )
        ),

        "passed": bool(
            maximum <= NUMERICAL_TOLERANCE_UK
        ),
    }

    print(f"\n{name.upper()} PRECISION")

    print(
        f"  Maximum reference error: "
        f"{maximum:.8f} uK"
    )

    print(
        f"  RMS reference error:     "
        f"{accuracy[name]['RMS_error_uK']:.8f} uK"
    )

    print(
        f"  Curves above tolerance:  "
        f"{accuracy[name]['curves_exceeding_tolerance']}"
        f"/{N_PROFILE}"
    )

    print(
        f"  Accuracy requirement:    "
        f"{'PASS' if accuracy[name]['passed'] else 'FAIL'}"
    )


# =========================================================
# Experiment F: Scientific component profiling
# =========================================================
#
# Perform separate instrumented evaluations so that
# explicitly requesting histories does not contaminate
# the actual training-set timings above.
# =========================================================

print(
    "\nEXPERIMENT F: COMPONENT PROFILING",
    flush=True,
)


def profile_components(cosmologies, precision):

    clear_caches()

    timings = {
        "model_construction": [],
        "ionization_history": [],
        "thermal_history": [],
        "remaining_signal_evaluation": [],
        "total": [],
    }

    for i, cosmology in enumerate(cosmologies):

        t0 = perf_counter()

        model = sig.LambdaCDM(
            cosmology=cosmology,
            precision=precision,
        )

        t1 = perf_counter()

        ionization = sig.get_ionization_history(
            cosmology,
            model.solver_config,
        )

        t2 = perf_counter()

        thermal = sig.get_thermal_history(
            cosmology,
            model.solver_config,
        )

        t3 = perf_counter()

        spectrum = model(frequencies)

        t4 = perf_counter()

        timings["model_construction"].append(
            t1 - t0
        )

        timings["ionization_history"].append(
            t2 - t1
        )

        timings["thermal_history"].append(
            t3 - t2
        )

        timings["remaining_signal_evaluation"].append(
            t4 - t3
        )

        timings["total"].append(
            t4 - t0
        )

        assert np.all(np.isfinite(spectrum))

    total_mean = np.mean(
        timings["total"]
    )

    profile = {}

    for name, values in timings.items():

        mean_seconds = float(
            np.mean(values)
        )

        profile[name] = {
            "mean_ms": mean_seconds * 1e3,

            "median_ms": float(
                np.median(values) * 1e3
            ),

            "fraction_percent": float(
                100 * mean_seconds / total_mean
            ),
        }

    return profile


component_profiles = {}

for precision in ["standard", "fast"]:

    profile = profile_components(
        varied_cosmologies[:N_PROFILE],
        precision,
    )

    component_profiles[precision] = profile

    print(f"\n{precision.upper()} COMPONENT PROFILE")

    print("=" * 75)

    for name, stats in profile.items():

        print(
            f"{name:30s} | "
            f"{stats['mean_ms']:12.5f} ms | "
            f"{stats['fraction_percent']:7.3f}%"
        )


# =========================================================
# Final performance comparison
# =========================================================

print("\nFINAL TRAINING SET PERFORMANCE")
print("=" * 85)

print(
    f"{'Experiment':32s} "
    f"{'ms/curve':>12s} "
    f"{'10k [min]':>12s} "
    f"{'vs legacy':>12s}"
)

print("-" * 85)

print(
    f"{'Legacy target':32s} "
    f"{120.:12.4f} "
    f"{20.:12.4f} "
    f"{1.:12.4f}"
)

for name, summary in results.items():

    print(
        f"{name:32s} "
        f"{summary['mean_ms']:12.4f} "
        f"{summary['projected_10000_minutes']:12.4f} "
        f"{summary['runtime_relative_to_legacy']:12.4f}"
    )


# =========================================================
# Save reproducible benchmark data
# =========================================================

metadata = {
    "package_version": sig.__version__,
    "python_version": platform.python_version(),
    "platform": platform.platform(),
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "camb_version": camb.__version__,
    "random_seed": SEED,
    "number_of_samples": N_SAMPLES,
    "number_of_channels": N_CHANNELS,
    "reference_sample_count": N_PROFILE,
    "fiducial_cosmology": asdict(fiducial),
    "parameter_ranges": PARAMETER_RANGES,
    "numerical_tolerance_uK": NUMERICAL_TOLERANCE_UK,
    "legacy_target_seconds_per_curve": (
        LEGACY_SECONDS_PER_CURVE
    ),
    "timing_results": results,
    "component_profiles": component_profiles,
    "fast_standard_comparison": fast_standard_comparison,
    "reference_accuracy": accuracy,
    "maximum_training_set_spread_mK": curve_spread_mK,
}

json_path = (
    OUTPUT_DIR
    / "training_set_performance.json"
)

json_path.write_text(
    json.dumps(
        metadata,
        indent=4,
    )
)

npz_path = (
    OUTPUT_DIR
    / "training_set_performance.npz"
)

np.savez_compressed(
    npz_path,
    frequency_MHz=frequencies,
    varied_frequency_grids_MHz=np.asarray(
        varied_frequencies
    ),
    varied_H0=h0_values,
    h0_spectra_K=h0_spectra,
    standard_spectra_K=standard_spectra,
    fast_spectra_K=fast_spectra,
    reference_spectra_K=reference_spectra,
    **{
        f"parameter__{name}": values
        for name, values
        in parameter_samples.items()
    },
    **{
        f"timing_seconds__{name}": np.asarray(values)
        for name, values
        in raw_timings.items()
    },
)

print("\nBENCHMARK RESULTS SAVED")
print(json_path)
print(npz_path)

print("\nBENCHMARK COMPLETE")
