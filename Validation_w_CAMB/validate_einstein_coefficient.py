"""Validate the updated hydrogen Einstein coefficient.

Adopted atomic physics reference
-------------------------------
Wiese, W. L. & Fuhr, J. R. (2009),
"Accurate Atomic Transition Probabilities for Hydrogen,
Helium, and Lithium",
Journal of Physical and Chemical Reference Data, 38, 565.

Table 11, page 593.
DOI: 10.1063/1.3077727

A10 = 2.8843e-15 s^-1.

The recommended value includes corrections associated
with the electron and proton magnetic moments.

Radiative spin equilibrium references
-------------------------------------
Fialkov & Barkana (2019), Equations (3)-(4).
DOI: 10.1093/mnras/stz873

Reis, Fialkov & Barkana (2021).
arXiv:2101.01777

This experiment validates the production implementation
without modifying the underlying scientific modules.
"""

from pathlib import Path
from dataclasses import asdict

import json
import time

import numpy as np
import matplotlib.pyplot as plt

import py21cmsig as sig

from py21cmsig.constants import A_10


# =========================================================
# Configuration
# =========================================================

output_dir = Path(__file__).resolve().parent

cosmology = sig.Cosmology()

assert A_10 == 2.8843e-15

reference_path = (
    output_dir / "global_21cm_camb_comparison.npz"
)

spin_reference_path = (
    output_dir / "spin_solver_benchmark.npz"
)

for path in [reference_path, spin_reference_path]:

    if not path.exists():
        raise FileNotFoundError(
            f"Missing previous validation reference: {path}"
        )

with np.load(reference_path) as reference:

    frequencies = reference["frequency_MHz"]

    old_signal = reference["py21cmsig_dTb_mK"]

    camb_signal = reference["camb_dTb_mK"]

with np.load(spin_reference_path) as previous:

    np.testing.assert_allclose(
        frequencies,
        previous["frequency_MHz"],
        rtol=0,
        atol=1e-12,
    )

    old_feedback_signal = (
        previous["reference_signal_K"] * 1e3
    )

z = sig.frequency_to_redshift(frequencies)

T_radio = cosmology.T_CMB(z)


# =========================================================
# Production signal evaluator
# =========================================================

def evaluate_signal(
    precision="reference",
    feedback="self_consistent",
    solver="auto",
):

    config = sig.SolverConfig.from_precision(
        precision
    )

    thermal = sig.get_thermal_history(
        cosmology,
        config,
    )

    ionization = sig.get_ionization_history(
        cosmology,
        config,
    )

    T_k = thermal.T_k(z)

    x_e = ionization.x_e(z)

    x_HII = ionization.x_HII(z)

    x_HI = ionization.x_HI(z)

    coupling = sig.CollisionalCoupling(
        cosmology=cosmology,
        spin_config=sig.SpinSolverConfig(
            radiative_feedback=feedback,
            spin_solver=solver,
        ),
    )

    spin = coupling.evaluate(
        redshift=z,
        T_k=T_k,
        T_radio=T_radio,
        x_e=x_e,
        x_HII=x_HII,
    )

    radiation = sig.RadiativeTransfer(
        cosmology=cosmology,
    ).evaluate(
        redshift=z,
        T_s=spin.T_s,
        T_radio=T_radio,
        x_HI=x_HI,
    )

    # The optical depth used in the spin equilibrium
    # must agree with the physical radiative transfer.

    np.testing.assert_allclose(
        spin.spin_equilibrium.tau_21,
        radiation.tau_21,
        rtol=1e-12,
        atol=0,
    )

    assert np.all(
        np.isfinite(radiation.dTb_direct)
    )

    return {
        "signal_mK": radiation.dTb_direct * 1e3,
        "T_k": T_k,
        "T_s": spin.T_s,
        "T_radio": T_radio,
        "x_e": x_e,
        "x_HII": x_HII,
        "x_HI": x_HI,
        "x_c": spin.x_c,
        "x_rad": spin.x_rad,
        "tau_21": radiation.tau_21,
        "iterations": spin.spin_equilibrium.iterations,
        "fallback_count": (
            spin.spin_equilibrium.fallback_count
        ),
    }


# =========================================================
# Updated fiducial signal
# =========================================================

fiducial = evaluate_signal()

new_signal = fiducial["signal_mK"]

minimum = np.argmin(new_signal)

print("\nUPDATED FIDUCIAL COSMOLOGY")
print("=" * 75)

print(f"A10: {A_10:.12e} s^-1")

print(
    f"Trough depth: "
    f"{new_signal[minimum]:.10f} mK"
)

print(
    f"Trough frequency: "
    f"{frequencies[minimum]:.6f} MHz"
)

print(
    f"Trough redshift: "
    f"{z[minimum]:.8f}"
)

print(
    f"Kinetic temperature at trough: "
    f"{fiducial['T_k'][minimum]:.8f} K"
)

print(
    f"Spin temperature at trough: "
    f"{fiducial['T_s'][minimum]:.8f} K"
)

print(
    f"Optical depth at trough: "
    f"{fiducial['tau_21'][minimum]:.10f}"
)

print(
    f"Radiative coupling at trough: "
    f"{fiducial['x_rad'][minimum]:.10f}"
)

print(
    f"Maximum optical depth: "
    f"{np.max(fiducial['tau_21']):.10f}"
)

print(
    f"Newton iterations: "
    f"{fiducial['iterations']}"
)

print(
    f"Brent fallback channels: "
    f"{fiducial['fallback_count']}"
)


# =========================================================
# Compare historical and updated signals
# =========================================================

signals = {
    "Original py21cmsig": old_signal,
    "Historical A10 + feedback": old_feedback_signal,
    "NIST A10 + feedback": new_signal,
    "Native CAMB": camb_signal,
}

summary = {}

print("\nABSORPTION TROUGH COMPARISON")
print("=" * 75)

for name, signal in signals.items():

    i = np.argmin(signal)

    residual = signal - camb_signal

    summary[name] = {
        "trough_MHz": float(frequencies[i]),
        "trough_redshift": float(z[i]),
        "trough_mK": float(signal[i]),
        "max_CAMB_difference_mK": float(
            np.max(np.abs(residual))
        ),
        "RMS_CAMB_difference_mK": float(
            np.sqrt(np.mean(residual**2))
        ),
    }

    print(f"\n{name}")

    for key, value in summary[name].items():

        print(f"  {key}: {value:.10e}")


# =========================================================
# Isolate physical corrections
# =========================================================

feedback_effect = (
    old_feedback_signal - old_signal
)

A10_effect = (
    new_signal - old_feedback_signal
)

combined_effect = (
    new_signal - old_signal
)

print("\nISOLATED PHYSICAL CORRECTIONS")
print("=" * 75)

for name, effect in [
    ("Radiative feedback", feedback_effect),
    ("Updated Einstein coefficient", A10_effect),
    ("Combined correction", combined_effect),
]:

    i = np.argmax(np.abs(effect))

    print(
        f"{name:30s} | "
        f"Maximum={np.abs(effect[i]):.9f} mK | "
        f"Frequency={frequencies[i]:.4f} MHz"
    )


# =========================================================
# Complete signal numerical convergence
# =========================================================

precision_errors = {}

precision_signals = {}

print("\nNUMERICAL PRECISION CONVERGENCE")
print("=" * 75)

for precision in ["fast", "standard", "high"]:

    result = evaluate_signal(
        precision=precision
    )

    signal = result["signal_mK"]

    residual_uK = (
        signal - new_signal
    ) * 1e3

    maximum_error = float(
        np.max(np.abs(residual_uK))
    )

    rms_error = float(
        np.sqrt(np.mean(residual_uK**2))
    )

    precision_errors[precision] = {
        "maximum_error_uK": maximum_error,
        "RMS_error_uK": rms_error,
    }

    precision_signals[precision] = signal

    print(
        f"{precision:10s} | "
        f"Maximum={maximum_error:.10e} uK | "
        f"RMS={rms_error:.10e} uK | "
        f"{'PASS' if maximum_error <= 1 else 'FAIL'}"
    )


# =========================================================
# Production Newton versus Brent
# =========================================================

brent = evaluate_signal(
    solver="brent"
)

solver_error_nK = float(
    np.max(
        np.abs(
            new_signal - brent["signal_mK"]
        )
    ) * 1e6
)

print("\nPRODUCTION SPIN SOLVER ACCURACY")
print("=" * 75)

print(
    f"Maximum Newton-Brent difference: "
    f"{solver_error_nK:.10e} nK"
)

assert solver_error_nK <= 1.0


# =========================================================
# Integrated production coupling performance
# =========================================================
#
# Benchmark the complete CollisionalCoupling.evaluate
# interface, including:
#
# - Collision coefficient interpolation
# - Collider number densities
# - Individual coupling coefficients
# - Physical optical-depth normalization
# - Spin equilibrium solution
# - Scientific result object construction
#
# Thermal and ionization histories are precomputed.
# =========================================================

coupling_inputs = {
    "redshift": z,
    "T_k": fiducial["T_k"],
    "T_radio": T_radio,
    "x_e": fiducial["x_e"],
    "x_HII": fiducial["x_HII"],
}

runtime_results = {}

print("\nINTEGRATED COUPLING PERFORMANCE")
print("=" * 75)

for feedback in [
    "none",
    "first_order",
    "self_consistent",
]:

    coupling = sig.CollisionalCoupling(
        cosmology=cosmology,
        spin_config=sig.SpinSolverConfig(
            radiative_feedback=feedback,
            spin_solver="auto",
        ),
    )

    # Warm-up evaluation.

    coupling.evaluate(**coupling_inputs)

    timings = []

    calls = 300

    repeats = 7

    for _ in range(repeats):

        start = time.perf_counter()

        for _ in range(calls):

            coupling.evaluate(
                **coupling_inputs
            )

        elapsed = (
            time.perf_counter() - start
        )

        timings.append(
            elapsed * 1e3 / calls
        )

    median = float(np.median(timings))

    runtime_results[feedback] = median

    print(
        f"{feedback:18s} | "
        f"Median runtime={median:.8f} ms"
    )

print(
    "\nSelf-consistent overhead relative to no feedback: "
    f"{runtime_results['self_consistent'] - runtime_results['none']:.8f} ms"
)


# =========================================================
# Plot utility
# =========================================================

def finish_plot(
    fig,
    ax,
    title,
    ylabel,
    filename,
):

    ax.set_xlabel("Frequency [MHz]")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )


# =========================================================
# Plot 1: Evolution of the fiducial signal
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name, signal in signals.items():

    ax.plot(
        frequencies,
        signal,
        label=name,
        linewidth=2,
    )

finish_plot(
    fig,
    ax,
    "Evolution of the Fiducial Global 21-cm Signal",
    r"$\delta T_b$ [mK]",
    "Einstein_01_Fiducial_Signal_Comparison.png",
)


# =========================================================
# Plot 2: Isolated physical corrections
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    frequencies,
    feedback_effect,
    label="Self-consistent radiative feedback",
)

ax.plot(
    frequencies,
    A10_effect,
    label="Updated Einstein coefficient",
)

ax.plot(
    frequencies,
    combined_effect,
    linestyle="--",
    linewidth=2,
    label="Combined correction",
)

ax.axhline(
    0,
    color="black",
    linestyle=":",
)

finish_plot(
    fig,
    ax,
    "Physical Corrections to the Fiducial Signal",
    "Brightness difference [mK]",
    "Einstein_02_Physical_Corrections.png",
)


# =========================================================
# Plot 3: Native CAMB residuals
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name, signal in signals.items():

    if name == "Native CAMB":
        continue

    ax.plot(
        frequencies,
        signal - camb_signal,
        label=name,
    )

ax.axhline(
    0,
    color="black",
    linestyle=":",
)

finish_plot(
    fig,
    ax,
    "Comparison with Native CAMB",
    "Brightness difference from CAMB [mK]",
    "Einstein_03_CAMB_Residuals.png",
)


# =========================================================
# Plot 4: Updated numerical convergence
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name, signal in precision_signals.items():

    ax.plot(
        frequencies,
        (signal - new_signal) * 1e3,
        label=name,
    )

ax.axhline(
    1,
    color="red",
    linestyle="--",
    label="1 microkelvin tolerance",
)

ax.axhline(
    -1,
    color="red",
    linestyle="--",
)

ax.axhline(
    0,
    color="black",
    linestyle=":",
)

ax.set_yscale(
    "symlog",
    linthresh=1e-4,
)

finish_plot(
    fig,
    ax,
    "Updated Fiducial Numerical Precision",
    r"Brightness difference [$\mu$K]",
    "Einstein_04_Numerical_Convergence.png",
)


# =========================================================
# Plot 5: Integrated coupling performance
# =========================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.barh(
    list(runtime_results),
    list(runtime_results.values()),
)

ax.set_xlabel(
    "Median runtime per evaluation [ms]"
)

ax.set_title(
    f"Production Coupling Performance "
    f"({len(frequencies)} channels)"
)

ax.grid(alpha=0.3, axis="x")

fig.tight_layout()

fig.savefig(
    output_dir / "Einstein_05_Production_Performance.png",
    dpi=300,
    bbox_inches="tight",
)


# =========================================================
# Preserve the updated fiducial regression reference
# =========================================================

np.savez_compressed(
    output_dir / "lcdm_nist_A10_reference.npz",
    frequency_MHz=frequencies,
    redshift=z,
    dTb_mK=new_signal,
    A10=A_10,
    T_k=fiducial["T_k"],
    T_s=fiducial["T_s"],
    T_radio=T_radio,
    x_e=fiducial["x_e"],
    x_HI=fiducial["x_HI"],
    x_HII=fiducial["x_HII"],
    x_c=fiducial["x_c"],
    x_rad=fiducial["x_rad"],
    tau_21=fiducial["tau_21"],
    camb_dTb_mK=camb_signal,
    old_dTb_mK=old_signal,
    old_feedback_dTb_mK=old_feedback_signal,
)


metadata = {
    "py21cmsig_version": sig.__version__,
    "A10_s_inverse": A_10,
    "A10_reference": (
        "Wiese & Fuhr (2009), Table 11, page 593"
    ),
    "A10_reference_DOI": "10.1063/1.3077727",
    "cosmology": asdict(cosmology),
    "solver_configuration": asdict(
        sig.SolverConfig.from_precision("reference")
    ),
    "spin_configuration": asdict(
        sig.SpinSolverConfig()
    ),
    "radiative_transfer": "direct",
    "frequency_units": "MHz",
    "brightness_units": "mK",
    "temperature_units": "K",
    "signal_comparison": summary,
    "precision_errors": precision_errors,
    "Newton_Brent_error_nK": solver_error_nK,
    "production_coupling_runtime_ms": runtime_results,
}

(
    output_dir / "lcdm_nist_A10_validation.json"
).write_text(
    json.dumps(metadata, indent=4)
)


# =========================================================
# Final validation
# =========================================================

print("\n" + "=" * 75)

assert all(
    result["maximum_error_uK"] <= 1
    for result in precision_errors.values()
), "One or more numerical precision profiles failed."

print("ALL NUMERICAL PRECISION PROFILES PASSED")

print("PRODUCTION NEWTON-BRENT COMPARISON PASSED")

print("UPDATED EINSTEIN COEFFICIENT VALIDATION COMPLETE")

print("=" * 75)

print(
    f"Validation results saved to: "
    f"{output_dir}"
)

plt.show()
