"""Benchmark self-consistent 21-cm spin equilibrium solvers.

Physics references
------------------
Fialkov & Barkana (2019),
Signature of excess radio background in the 21-cm
global signal and power spectrum, Equations (3)-(4).

The self-consistent escape probability formulation
is retained in all iterative solvers.

All quantities use Kelvin and CGS units.

This script does not modify py21cmsig.
"""

from pathlib import Path
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import brentq

import py21cmsig as sig

from py21cmsig.constants import (
    A_10,
    T_STAR,
    H_PLANCK,
    C_LIGHT,
    K_B,
    NU_21_HZ,
)

# =========================================================
# Numerical configuration
# =========================================================

OUTPUT_DIR = Path(__file__).resolve().parent

RTOL = 1e-12

ATOL = 1e-10  # Kelvin

MAX_ITERATIONS = 100

TARGET_ERROR_K = 1e-9  # 1 nanokelvin

# =========================================================
# Physical functions
# =========================================================

def escape_probability(tau):

    tau = np.asarray(tau, dtype=float)

    return np.divide(
        -np.expm1(-tau),
        tau,
        out=np.ones_like(tau),
        where=tau != 0
    )


def equilibrium(T_k, T_radio, xc, beta):

    return (
        (beta + xc)
        / (
            beta/T_radio
            + xc/T_k
        )
    )


def prepare_inputs(T_k, T_radio, xc, D):

    arrays = np.broadcast_arrays(
        np.asarray(T_k, dtype=float),
        np.asarray(T_radio, dtype=float),
        np.asarray(xc, dtype=float),
        np.asarray(D, dtype=float)
    )

    T_k, T_radio, xc, D = arrays

    if not all(
        np.all(np.isfinite(a))
        for a in arrays
    ):
        raise ValueError("Nonfinite solver input.")

    if np.any(T_k <= 0) or np.any(T_radio <= 0):
        raise ValueError("Temperatures must be positive.")

    if np.any(xc < 0) or np.any(D < 0):
        raise ValueError("Negative coupling or optical depth.")

    return arrays


def residual(T_s, T_k, T_radio, xc, D):

    beta = escape_probability(D/T_s)

    return (
        T_s
        - equilibrium(T_k, T_radio, xc, beta)
    )


def brightness(z, T_s, T_radio, D):

    tau = D/T_s

    return (
        (T_s-T_radio)/(1+z)
        * (-np.expm1(-tau))
    )


# =========================================================
# Solver 1: No radiative feedback
# =========================================================

def solve_no_feedback(T_k, T_radio, xc, D):

    T_k, T_radio, xc, D = prepare_inputs(
        T_k, T_radio, xc, D
    )

    T_s = equilibrium(
        T_k, T_radio, xc, 1.0
    )

    return T_s, 0


# =========================================================
# Solver 2: First-order feedback
# =========================================================

def solve_first_order(T_k, T_radio, xc, D):

    T_k, T_radio, xc, D = prepare_inputs(
        T_k, T_radio, xc, D
    )

    T_s0 = equilibrium(
        T_k, T_radio, xc, 1.0
    )

    tau0 = D/T_s0

    derivative = (
        T_s0**2
        * xc/(1+xc)**2
        * (1/T_k - 1/T_radio)
    )

    T_s = T_s0 - 0.5*tau0*derivative

    return T_s, 1


# =========================================================
# Solver 3: Scalar Brent reference
# =========================================================

def solve_brent(T_k, T_radio, xc, D):

    T_k, T_radio, xc, D = prepare_inputs(
        T_k, T_radio, xc, D
    )

    shape = T_k.shape

    T_s = np.empty(T_k.size)

    for i, (tk, tr, x, d) in enumerate(
        zip(
            T_k.ravel(),
            T_radio.ravel(),
            xc.ravel(),
            D.ravel()
        )
    ):

        if x == 0:
            T_s[i] = tr
            continue

        if d == 0:
            T_s[i] = equilibrium(tk, tr, x, 1.0)
            continue

        if tk == tr:
            T_s[i] = tk
            continue

        low = min(tk, tr)
        high = max(tk, tr)

        def f(t):

            # Algebraically equivalent equilibrium
            # residual with explicit physical signs.

            tau = d/t

            beta = -np.expm1(-tau)/tau if tau else 1.0

            return (
                beta*(t/tr - 1)
                + x*(t/tk - 1)
            )

        T_s[i] = brentq(
            f,
            low,
            high,
            xtol=1e-12,
            rtol=1e-14
        )

    return T_s.reshape(shape), None


# =========================================================
# Solver 4: Vectorized fixed-point iteration
# =========================================================

def solve_fixed_point(T_k, T_radio, xc, D):

    T_k, T_radio, xc, D = prepare_inputs(
        T_k, T_radio, xc, D
    )

    T_s = equilibrium(
        T_k, T_radio, xc, 1.0
    )

    for iteration in range(1, MAX_ITERATIONS+1):

        beta = escape_probability(D/T_s)

        updated = equilibrium(
            T_k, T_radio, xc, beta
        )

        tolerance = (
            ATOL + RTOL*np.abs(updated)
        )

        converged = np.all(
            np.abs(updated-T_s) <= tolerance
        )

        T_s = updated

        if converged:

            # Verify the actual equilibrium residual,
            # not just the size of the last update.

            error = residual(
                T_s, T_k, T_radio, xc, D
            )

            if np.all(
                np.abs(error)
                <= ATOL + RTOL*np.abs(T_s)
            ):
                return T_s, iteration

    raise RuntimeError(
        "Fixed-point solver failed to converge."
    )


# =========================================================
# Solver 5: Safeguarded vectorized Newton iteration
# =========================================================

def solve_newton(T_k, T_radio, xc, D):

    T_k, T_radio, xc, D = prepare_inputs(
        T_k, T_radio, xc, D
    )

    T_s = equilibrium(
        T_k, T_radio, xc, 1.0
    )

    # These are physical root brackets, not
    # artificial temperature cutoffs.

    low = np.minimum(T_k, T_radio).copy()

    high = np.maximum(T_k, T_radio).copy()

    for iteration in range(1, MAX_ITERATIONS+1):

        tau = D/T_s

        beta = escape_probability(tau)

        denominator = (
            beta/T_radio
            + xc/T_k
        )

        T_equilibrium = (
            (beta+xc)/denominator
        )

        F = T_s-T_equilibrium

        tolerance = (
            ATOL+RTOL*np.abs(T_s)
        )

        converged = np.abs(F) <= tolerance

        if np.all(converged):
            return T_s, iteration-1

        # Update root brackets.

        low = np.where(
            (~converged) & (F < 0),
            T_s,
            low
        )

        high = np.where(
            (~converged) & (F > 0),
            T_s,
            high
        )

        # Analytical derivative of escape probability.

        dbeta_dTs = (
            beta-np.exp(-tau)
        )/T_s

        # For very small tau, use a Taylor series
        # to avoid subtractive cancellation.
        #
        # beta - exp(-tau)
        # = tau/2 - tau^2/3 + tau^3/8 + ...

        small = tau < 1e-4

        dbeta_dTs = np.where(
            small,
            (
                tau/2
                - tau**2/3
                + tau**3/8
            )/T_s,
            dbeta_dTs
        )

        derivative = (
            1
            - xc
            * (1/T_k-1/T_radio)
            * dbeta_dTs
            / denominator**2
        )

        with np.errstate(
            divide="ignore",
            invalid="ignore"
        ):

            updated = T_s-F/derivative

        # If a Newton step leaves the physical
        # bracket, use a bisection step instead.

        invalid = (
            ~np.isfinite(updated)
            | (updated <= low)
            | (updated >= high)
        )

        updated = np.where(
            invalid,
            0.5*(low+high),
            updated
        )

        # Do not disturb already converged channels.

        T_s = np.where(
            converged,
            T_s,
            updated
        )

    raise RuntimeError(
        "Newton solver failed to converge."
    )


# =========================================================
# Fiducial physical histories
# =========================================================

cosmology = sig.Cosmology()

config = sig.SolverConfig.from_precision(
    "reference"
)

frequencies = np.linspace(
    1.5, 50.0, 971
)

z = sig.frequency_to_redshift(
    frequencies
)

thermal = sig.get_thermal_history(
    cosmology, config
)

ionization = sig.get_ionization_history(
    cosmology, config
)

T_k = thermal.T_k(z)

T_radio = cosmology.T_CMB(z)

x_HI = ionization.x_HI(z)

coupling = sig.CollisionalCoupling(
    cosmology=cosmology
)

spin = coupling.evaluate(
    redshift=z,
    T_k=T_k,
    T_radio=T_radio,
    x_e=ionization.x_e(z),
    x_HII=ionization.x_HII(z)
)

xc = (
    T_STAR*spin.C10_total
    / (A_10*T_radio)
)

D = (
    3*H_PLANCK*C_LIGHT**3*A_10
    * cosmology.n_HI(z, x_HI)
    / (
        32*np.pi*K_B*NU_21_HZ**2
        * cosmology.H(z)
    )
)

inputs = (
    T_k, T_radio, xc, D
)

# =========================================================
# Reference solution
# =========================================================

reference_Ts, _ = solve_brent(*inputs)

reference_signal = brightness(
    z, reference_Ts, T_radio, D
)

# Cross-check the previous validation experiment.

previous_path = (
    OUTPUT_DIR
    / "radiative_physics_validation.npz"
)

if previous_path.exists():

    with np.load(previous_path) as previous:

        key = "self_consistent_feedback_dTb"

        if key in previous:

            np.testing.assert_allclose(
                reference_signal*1e3,
                previous[key],
                rtol=0,
                atol=1e-6
            )

            print(
                "Previous self-consistent result reproduced."
            )

# =========================================================
# Runtime benchmark utility
# =========================================================

def benchmark(function, args, calls, repeats=7):

    # Warm up the function.

    function(*args)

    timings = []

    for _ in range(repeats):

        start = time.perf_counter()

        for _ in range(calls):

            function(*args)

        elapsed = time.perf_counter()-start

        timings.append(
            1e3*elapsed/calls
        )

    return {
        "median_ms": float(np.median(timings)),
        "minimum_ms": float(np.min(timings)),
        "maximum_ms": float(np.max(timings))
    }


solvers = {
    "No feedback": solve_no_feedback,
    "First order": solve_first_order,
    "Brent reference": solve_brent,
    "Fixed point": solve_fixed_point,
    "Newton": solve_newton
}

results = {}

print("\nFIDUCIAL SPIN SOLVER BENCHMARK")
print("="*80)

for name, solver in solvers.items():

    Ts, iterations = solver(*inputs)

    signal = brightness(
        z, Ts, T_radio, D
    )

    error = signal-reference_signal

    timing = benchmark(
        solver,
        inputs,
        calls=10 if name=="Brent reference" else 500
    )

    maximum_error = np.max(
        np.abs(error)
    )

    results[name] = {
        "T_s": Ts,
        "signal": signal,
        "iterations": iterations,
        "timing": timing,
        "max_error_K": float(maximum_error),
        "max_Ts_error_K": float(
            np.max(np.abs(Ts-reference_Ts))
        )
    }

    print(f"\n{name}")

    print(
        f"Median runtime: "
        f"{timing['median_ms']:.8f} ms"
    )

    print(
        f"Maximum brightness error: "
        f"{maximum_error*1e9:.8f} nK"
    )

    print(
        f"Maximum spin temperature error: "
        f"{results[name]['max_Ts_error_K']:.10e} K"
    )

    print(f"Iterations: {iterations}")

    print(
        "Accuracy target:",
        "PASS" if maximum_error <= TARGET_ERROR_K
        else "FAIL"
    )

print("\nRELATIVE PERFORMANCE")
print("="*80)

brent_runtime = results[
    "Brent reference"
]["timing"]["median_ms"]

first_runtime = results[
    "First order"
]["timing"]["median_ms"]

for name in ["Fixed point", "Newton"]:

    runtime = results[name]["timing"]["median_ms"]

    print(
        f"{name:15s} | "
        f"{brent_runtime/runtime:.2f}x faster than Brent | "
        f"{runtime/first_runtime:.2f}x first-order runtime"
    )

# =========================================================
# Synthetic physical stress tests
# =========================================================
#
# These test the mathematical equilibrium solver.
#
# They are not complete exotic cosmological models.
#
# Explore both absorption and emission, as well as
# optical depths far beyond our fiducial cosmology.
# =========================================================

temperature_ratios = np.geomspace(
    0.01, 100, 17
)

coupling_values = np.concatenate([
    [0.0],
    np.geomspace(1e-8, 1e8, 17)
])

optical_depth_values = np.array([
    0.0,
    1e-8,
    1e-5,
    1e-3,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0
])

ratio, xc_grid, tau0_grid = np.meshgrid(
    temperature_ratios,
    coupling_values,
    optical_depth_values,
    indexing="ij"
)

Tr_grid = np.full_like(
    ratio, 100.0
)

Tk_grid = ratio*Tr_grid

Ts0_grid = equilibrium(
    Tk_grid,
    Tr_grid,
    xc_grid,
    1.0
)

D_grid = tau0_grid*Ts0_grid

stress_inputs = (
    Tk_grid,
    Tr_grid,
    xc_grid,
    D_grid
)

print("\nSYNTHETIC PHYSICAL STRESS TEST")
print("="*80)

print(
    f"Total physical configurations: "
    f"{Tk_grid.size}"
)

print(
    f"Gas temperature range: "
    f"{Tk_grid.min():g}-{Tk_grid.max():g} K"
)

stress_reference, _ = solve_brent(
    *stress_inputs
)

stress_summary = {}

for name in ["Fixed point", "Newton"]:

    solver = solvers[name]

    print(f"\n{name}")

    try:

        Ts, iterations = solver(*stress_inputs)

        relative_error = np.max(
            np.abs(
                Ts/stress_reference-1
            )
        )

        absolute_error = np.max(
            np.abs(Ts-stress_reference)
        )

        equilibrium_error = np.max(
            np.abs(
                residual(Ts, *stress_inputs)
            )
        )

        physical_bounds = (
            np.all(
                Ts >= np.minimum(Tk_grid, Tr_grid)-1e-8
            )
            and np.all(
                Ts <= np.maximum(Tk_grid, Tr_grid)+1e-8
            )
        )

        passed = (
            physical_bounds
            and relative_error <= 1e-8
        )

        stress_summary[name] = {
            "converged": True,
            "iterations": iterations,
            "max_relative_error": float(relative_error),
            "max_absolute_error_K": float(absolute_error),
            "max_equilibrium_residual_K": float(
                equilibrium_error
            ),
            "physical_bounds": bool(physical_bounds),
            "passed": bool(passed)
        }

        print(f"Iterations: {iterations}")

        print(
            f"Maximum relative Ts error: "
            f"{relative_error:.10e}"
        )

        print(
            f"Maximum absolute Ts error: "
            f"{absolute_error:.10e} K"
        )

        print(
            f"Maximum equilibrium residual: "
            f"{equilibrium_error:.10e} K"
        )

        print(
            "Physical temperature bounds:",
            "PASS" if physical_bounds else "FAIL"
        )

        print(
            "Stress test:",
            "PASS" if passed else "FAIL"
        )

    except RuntimeError as error:

        stress_summary[name] = {
            "converged": False,
            "error": str(error)
        }

        print("FAILED:", error)

# =========================================================
# Plot utility
# =========================================================

def finish(fig, ax, title, ylabel, filename):

    ax.set_xlabel("Frequency [MHz]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR/filename,
        dpi=300,
        bbox_inches="tight"
    )

# =========================================================
# Plot 1: Solver comparison in brightness space
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name in [
    "First order",
    "Fixed point",
    "Newton"
]:

    ax.plot(
        frequencies,
        (
            results[name]["signal"]
            - reference_signal
        )*1e6,
        label=name
    )

ax.axhline(
    0, color="black", linestyle=":"
)

finish(
    fig, ax,
    "Spin Solver Brightness Temperature Errors",
    r"Difference from Brent [$\mu$K]",
    "Spin_Solver_01_Brightness_Accuracy.png"
)

# =========================================================
# Plot 2: Iterative solver accuracy in nanokelvin
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name in ["Fixed point", "Newton"]:

    ax.plot(
        frequencies,
        (
            results[name]["signal"]
            - reference_signal
        )*1e9,
        label=name
    )

ax.axhline(
    0, color="black", linestyle=":"
)

ax.axhline(
    TARGET_ERROR_K*1e9,
    color="red",
    linestyle="--",
    label="1 nK tolerance"
)

ax.axhline(
    -TARGET_ERROR_K*1e9,
    color="red",
    linestyle="--"
)

finish(
    fig, ax,
    "Vectorized Self-Consistent Solver Accuracy",
    "Difference from Brent [nK]",
    "Spin_Solver_02_Iterative_Accuracy.png"
)

# =========================================================
# Plot 3: Computational performance
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

names = list(results)

runtimes = [
    results[name]["timing"]["median_ms"]
    for name in names
]

ax.barh(names, runtimes)

ax.set_xscale("log")

ax.set_xlabel(
    "Median runtime per 971 frequency channels [ms]"
)

ax.set_title(
    "Spin Equilibrium Solver Performance"
)

ax.axvline(
    1.0,
    color="red",
    linestyle="--",
    label="1 ms performance target"
)

ax.legend()
ax.grid(alpha=0.3, axis="x")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR/"Spin_Solver_03_Performance.png",
    dpi=300,
    bbox_inches="tight"
)

# =========================================================
# Plot 4: Accuracy versus runtime
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name in names:

    if name=="Brent reference":
        continue

    error = results[name]["max_error_K"]*1e9

    # Skip exact zero errors on logarithmic axes.

    if error == 0:
        continue

    runtime = results[name]["timing"]["median_ms"]

    ax.scatter(runtime, error, s=80)

    ax.annotate(
        name,
        (runtime, error),
        xytext=(7, 7),
        textcoords="offset points"
    )

ax.set_xscale("log")
ax.set_yscale("log")

ax.axhline(
    1,
    color="red",
    linestyle="--",
    label="1 nK accuracy target"
)

ax.axvline(
    1,
    color="gray",
    linestyle=":",
    label="1 ms runtime target"
)

ax.set_xlabel("Median runtime [ms]")
ax.set_ylabel("Maximum brightness error [nK]")

ax.set_title(
    "Spin Solver Accuracy versus Performance"
)

ax.legend()
ax.grid(alpha=0.3, which="both")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR/"Spin_Solver_04_Accuracy_vs_Speed.png",
    dpi=300,
    bbox_inches="tight"
)

# =========================================================
# Preserve numerical results
# =========================================================

summary = {
    "frequency_samples": len(frequencies),
    "rtol": RTOL,
    "atol_K": ATOL,
    "target_error_K": TARGET_ERROR_K,
    "fiducial_results": {
        name: {
            key: value
            for key, value in result.items()
            if key not in ["T_s", "signal"]
        }
        for name, result in results.items()
    },
    "stress_test_results": stress_summary
}

(
    OUTPUT_DIR/"spin_solver_benchmark.json"
).write_text(
    json.dumps(summary, indent=4)
)

arrays = {
    "frequency_MHz": frequencies,
    "redshift": z,
    "reference_Ts_K": reference_Ts,
    "reference_signal_K": reference_signal
}

for name, result in results.items():

    key = name.lower().replace(" ", "_")

    arrays[key+"_Ts_K"] = result["T_s"]

    arrays[key+"_signal_K"] = result["signal"]

np.savez_compressed(
    OUTPUT_DIR/"spin_solver_benchmark.npz",
    **arrays
)

print("\n"+"="*80)
print("SPIN SOLVER BENCHMARK COMPLETE")
print("="*80)

for name in ["Fixed point", "Newton"]:

    result = results[name]

    accuracy_passed = (
        result["max_error_K"]
        <= TARGET_ERROR_K
    )

    performance_passed = (
        result["timing"]["median_ms"]
        < 1.0
    )

    print(
        f"{name:15s} | "
        f"Accuracy: {'PASS' if accuracy_passed else 'FAIL'} | "
        f"Performance: {'PASS' if performance_passed else 'FAIL'}"
    )

print(f"\nResults saved to {OUTPUT_DIR}")

plt.show()
