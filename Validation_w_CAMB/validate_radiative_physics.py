"""Validate radiative spin feedback and the Einstein A10 coefficient.

References
----------
Field (1958), Excitation of the Hydrogen 21-CM Line,
Equation (3).

Fialkov & Barkana (2019),
Signature of excess radio background in the 21-cm
global signal and power spectrum, Equations (3)-(4).

Reis, Fialkov & Barkana (2021),
The subtlety of Ly-alpha photons:
changing the expected range of the 21-cm signal.

CAMB constants.f90:
A10 = 2.869e-15 s^-1.

All collision coefficients and thermal histories remain
unchanged throughout this experiment.
"""

from pathlib import Path
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from scipy import constants as sc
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
# Configuration
# =========================================================

output_dir = Path(__file__).resolve().parent

reference = np.load(
    output_dir / "global_21cm_camb_comparison.npz"
)

frequencies = reference["frequency_MHz"]

z = sig.frequency_to_redshift(frequencies)

camb_signal = reference["camb_dTb_mK"]

cosmology = sig.Cosmology()

config = sig.SolverConfig.from_precision(
    "reference"
)

thermal = sig.get_thermal_history(
    cosmology,
    config
)

ionization = sig.get_ionization_history(
    cosmology,
    config
)

T_k = thermal.T_k(z)

T_radio = cosmology.T_CMB(z)

x_e = ionization.x_e(z)

x_HII = ionization.x_HII(z)

x_HI = ionization.x_HI(z)

# =========================================================
# Preserve our existing atomic collision physics
# =========================================================

coupling = sig.CollisionalCoupling(
    cosmology=cosmology
)

spin = coupling.evaluate(
    redshift=z,
    T_k=T_k,
    T_radio=T_radio,
    x_e=x_e,
    x_HII=x_HII
)

C10 = spin.C10_total

n_HI = cosmology.n_HI(z, x_HI)

H = cosmology.H(z)

# =========================================================
# Einstein coefficient calculations
# =========================================================
#
# Field (1958), Equation (3):
#
# A10 = 64*pi^4*mu^2*nu^3 / (3*h*c^3)
#
# Magnetic moments converted from J/T to erg/G.
#
# 1 J = 10^7 erg
# 1 T = 10^4 G
# =========================================================

mu_B = (
    sc.physical_constants["Bohr magneton"][0]
    * 1e3
)

mu_e = abs(
    sc.physical_constants["electron mag. mom."][0]
) * 1e3

mu_p = (
    sc.physical_constants["proton mag. mom."][0]
    * 1e3
)

def magnetic_dipole_A10(mu):

    return (
        64*np.pi**4
        * mu**2
        * NU_21_HZ**3
        / (3*H_PLANCK*C_LIGHT**3)
    )

A10_camb = 2.869e-15

A10_bohr = magnetic_dipole_A10(mu_B)

# Leading nonrelativistic correction using
# free-particle electron and proton moments.
#
# Not a complete bound-state QED calculation.

A10_corrected = magnetic_dipole_A10(
    mu_e + mu_p
)

A10_values = {
    "Historical": float(A_10),
    "CAMB": float(A10_camb),
    "Modern Bohr magneton": float(A10_bohr),
    "Electron + proton moments": float(A10_corrected)
}

print("\nEINSTEIN COEFFICIENT COMPARISON")
print("=" * 80)

for name, value in A10_values.items():

    print(
        f"{name:30s} | "
        f"{value:.12e} s^-1 | "
        f"{100*(value/A_10-1):+.8f}%"
    )

# =========================================================
# Radiative escape probability
# =========================================================
#
# Fialkov & Barkana (2019), Equation (4).
#
# beta = (1 - exp(-tau)) / tau
#
# The zero optical-depth limit is exactly unity.
# =========================================================

def escape_probability(tau):

    tau = np.asarray(tau, dtype=float)

    return np.divide(
        -np.expm1(-tau),
        tau,
        out=np.ones_like(tau),
        where=tau != 0
    )

# =========================================================
# Spin equilibrium
# =========================================================
#
# Fialkov & Barkana (2019), Equations (3)-(4).
#
# Ts = (beta + xc) /
#      (beta/Trad + xc/Tk)
# =========================================================

def equilibrium(xc, beta):

    return (
        (beta + xc)
        / (
            beta/T_radio
            + xc/T_k
        )
    )

# =========================================================
# Self-consistent spin equilibrium
# =========================================================
#
# D = tau * Ts
#
# Solve:
#
# Ts - equilibrium(xc, beta(D/Ts)) = 0
#
# The root lies between Tk and Trad for positive
# collisional coupling and no Ly-alpha coupling.
# =========================================================

def solve_self_consistent(xc, D):

    T_s = np.empty_like(T_k)

    for i in range(len(T_k)):

        low = min(T_k[i], T_radio[i])

        high = max(T_k[i], T_radio[i])

        if low == high:

            T_s[i] = low

            continue

        def residual(T):

            beta = float(
                escape_probability(D[i]/T)
            )

            equilibrium_T = (
                (beta + xc[i])
                / (
                    beta/T_radio[i]
                    + xc[i]/T_k[i]
                )
            )

            return T - equilibrium_T

        T_s[i] = brentq(
            residual,
            low,
            high,
            xtol=1e-11,
            rtol=1e-13
        )

    return T_s

# =========================================================
# Controlled evaluator
# =========================================================

def evaluate(A10=A_10, feedback="none"):

    # A10 enters BOTH the collisional coupling
    # and the physical optical depth.

    xc = T_STAR*C10/(A10*T_radio)

    D = (
        3*H_PLANCK
        * C_LIGHT**3
        * A10
        * n_HI
        / (
            32*np.pi
            * K_B
            * NU_21_HZ**2
            * H
        )
    )

    Ts0 = equilibrium(
        xc,
        np.ones_like(xc)
    )

    tau0 = D/Ts0

    if feedback == "none":

        Ts = Ts0

    elif feedback == "first_order":

        # First-order Taylor expansion:
        #
        # beta = 1 - tau0/2 + O(tau0^2)
        #
        # dTs/dbeta at beta=1:
        #
        # Ts0^2 * xc/(1+xc)^2
        # * (1/Tk - 1/Trad)

        derivative = (
            Ts0**2
            * xc/(1 + xc)**2
            * (1/T_k - 1/T_radio)
        )

        Ts = (
            Ts0
            - 0.5*tau0*derivative
        )

    elif feedback == "self_consistent":

        Ts = solve_self_consistent(xc, D)

    else:

        raise ValueError(feedback)

    tau = D/Ts

    beta = escape_probability(tau)

    dTb = (
        (Ts - T_radio)/(1 + z)
        * (-np.expm1(-tau))
        * 1e3
    )

    # =====================================================
    # Physical validation
    # =====================================================

    assert np.all(np.isfinite(dTb))

    assert np.all(Ts > 0)

    assert np.all(tau >= 0)

    assert np.all(beta > 0)

    assert np.all(beta <= 1 + 1e-12)

    assert np.all(
        Ts >= np.minimum(T_k, T_radio) - 1e-10
    )

    assert np.all(
        Ts <= np.maximum(T_k, T_radio) + 1e-10
    )

    if feedback == "self_consistent":

        np.testing.assert_allclose(
            Ts,
            equilibrium(xc, beta),
            rtol=1e-11,
            atol=1e-10
        )

    return {
        "T_s": Ts,
        "tau": tau,
        "beta": beta,
        "x_c": xc,
        "dTb": dTb
    }

# =========================================================
# Baseline reproduction
# =========================================================

baseline = evaluate()

baseline_signal = baseline["dTb"]

np.testing.assert_allclose(
    baseline_signal,
    reference["py21cmsig_dTb_mK"],
    rtol=0,
    atol=1e-6
)

print("\nORIGINAL FIDUCIAL SIGNAL REPRODUCED")

# =========================================================
# Controlled experiments
# =========================================================

experiments = {

    "Baseline": (
        A_10, "none"
    ),

    "First-order feedback": (
        A_10, "first_order"
    ),

    "Self-consistent feedback": (
        A_10, "self_consistent"
    ),

    "CAMB A10": (
        A10_camb, "none"
    ),

    "Modern Bohr magneton A10": (
        A10_bohr, "none"
    ),

    "Corrected magnetic moment A10": (
        A10_corrected, "none"
    ),

    "CAMB A10 + feedback": (
        A10_camb, "self_consistent"
    ),

    "Modern Bohr A10 + feedback": (
        A10_bohr, "self_consistent"
    ),

    "Corrected A10 + feedback": (
        A10_corrected, "self_consistent"
    )
}

results = {}

summary = {}

print("\nCONTROLLED RADIATIVE PHYSICS EXPERIMENTS")
print("=" * 80)

for name, (A10, feedback) in experiments.items():

    start = time.perf_counter()

    result = evaluate(
        A10=A10,
        feedback=feedback
    )

    elapsed = time.perf_counter() - start

    results[name] = result

    signal = result["dTb"]

    baseline_residual = (
        signal - baseline_signal
    )

    camb_residual = (
        signal - camb_signal
    )

    i = np.argmin(signal)

    summary[name] = {
        "A10": float(A10),
        "feedback": feedback,
        "trough_mK": float(signal[i]),
        "trough_MHz": float(frequencies[i]),
        "max_baseline_difference_mK": float(
            np.max(np.abs(baseline_residual))
        ),
        "max_CAMB_difference_mK": float(
            np.max(np.abs(camb_residual))
        ),
        "RMS_CAMB_difference_mK": float(
            np.sqrt(np.mean(camb_residual**2))
        ),
        "runtime_ms": elapsed*1000
    }

    print(f"\n{name}")

    for key, value in summary[name].items():

        if isinstance(value, str):

            print(f"  {key}: {value}")

        else:

            print(f"  {key}: {value:.10e}")

# =========================================================
# Radiative feedback comparison
# =========================================================

first = results["First-order feedback"]

exact = results["Self-consistent feedback"]

print("\nRADIATIVE FEEDBACK VALIDATION")
print("=" * 80)

print(
    f"Maximum first-order approximation error: "
    f"{np.max(np.abs(first['dTb']-exact['dTb']))*1e3:.8f} uK"
)

print(
    f"Maximum spin temperature correction: "
    f"{np.max(np.abs(exact['T_s']-baseline['T_s'])):.8f} K"
)

print(
    f"Maximum radiative coupling reduction: "
    f"{100*np.max(1-exact['beta']):.8f}%"
)

i = np.argmin(baseline_signal)

print("\nAT ORIGINAL ABSORPTION TROUGH")
print("=" * 80)

print(f"Frequency: {frequencies[i]:.6f} MHz")

print(f"Original Ts: {baseline['T_s'][i]:.8f} K")

print(f"Corrected Ts: {exact['T_s'][i]:.8f} K")

print(f"Escape probability: {exact['beta'][i]:.10f}")

print(
    f"Brightness correction: "
    f"{exact['dTb'][i]-baseline_signal[i]:.8f} mK"
)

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
        output_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

# =========================================================
# Plot 1: Spin temperature feedback
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name in [
    "First-order feedback",
    "Self-consistent feedback"
]:

    ax.plot(
        frequencies,
        results[name]["T_s"] - baseline["T_s"],
        label=name
    )

ax.axhline(0, color="black", linestyle=":")

finish(
    fig, ax,
    "Finite Optical Depth Feedback on Spin Temperature",
    r"$\Delta T_s$ [K]",
    "Radiative_01_Spin_Temperature_Feedback.png"
)

# =========================================================
# Plot 2: Feedback effect on observable
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name in [
    "First-order feedback",
    "Self-consistent feedback"
]:

    ax.plot(
        frequencies,
        results[name]["dTb"] - baseline_signal,
        label=name
    )

ax.axhline(0, color="black", linestyle=":")

finish(
    fig, ax,
    "Radiative Feedback Effect on Global 21-cm Signal",
    "Brightness difference [mK]",
    "Radiative_02_Brightness_Feedback.png"
)

# =========================================================
# Plot 3: First-order approximation error
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    frequencies,
    (first["dTb"] - exact["dTb"])*1e3,
    label="First order minus self-consistent"
)

ax.axhline(0, color="black", linestyle=":")

finish(
    fig, ax,
    "Accuracy of First-Order Radiative Feedback",
    r"Brightness difference [$\mu$K]",
    "Radiative_03_First_Order_Error.png"
)

# =========================================================
# Plot 4: Einstein coefficient sensitivity
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name in [
    "CAMB A10",
    "Modern Bohr magneton A10",
    "Corrected magnetic moment A10"
]:

    ax.plot(
        frequencies,
        results[name]["dTb"] - baseline_signal,
        label=name
    )

ax.axhline(0, color="black", linestyle=":")

finish(
    fig, ax,
    "Sensitivity to Einstein Spontaneous Emission Rate",
    "Brightness difference [mK]",
    "Radiative_04_Einstein_Coefficient.png"
)

# =========================================================
# Plot 5: Combined global signal
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    frequencies,
    camb_signal,
    color="black",
    linewidth=2.5,
    label="CAMB native"
)

for name in [
    "Baseline",
    "Self-consistent feedback",
    "CAMB A10 + feedback",
    "Corrected A10 + feedback"
]:

    ax.plot(
        frequencies,
        results[name]["dTb"],
        linestyle="--",
        label=name
    )

finish(
    fig, ax,
    "Global 21-cm Signal with Radiative Physics Corrections",
    r"$\delta T_b$ [mK]",
    "Radiative_05_Global_Signal_Comparison.png"
)

# =========================================================
# Plot 6: Remaining CAMB discrepancy
# =========================================================

fig, ax = plt.subplots(figsize=(12, 7))

for name in [
    "Baseline",
    "Self-consistent feedback",
    "CAMB A10",
    "CAMB A10 + feedback",
    "Corrected A10 + feedback"
]:

    ax.plot(
        frequencies,
        results[name]["dTb"] - camb_signal,
        label=name
    )

ax.axhline(0, color="black", linestyle=":")

finish(
    fig, ax,
    "Remaining CAMB Discrepancy",
    "Brightness difference from CAMB [mK]",
    "Radiative_06_CAMB_Residuals.png"
)

# =========================================================
# Save numerical results
# =========================================================

metadata = {
    "A10_values": A10_values,
    "experiments": summary,
    "frequency_units": "MHz",
    "brightness_units": "mK",
    "temperature_units": "K",
    "CAMB_reference": (
        "Previously extracted native CAMB diagnostic"
    )
}

(
    output_dir / "radiative_physics_validation.json"
).write_text(
    json.dumps(metadata, indent=4)
)

arrays = {
    "frequency_MHz": frequencies,
    "redshift": z,
    "camb_dTb_mK": camb_signal,
    "T_k": T_k,
    "T_radio": T_radio
}

for name, result in results.items():

    key = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("+", "plus")
    )

    for quantity, values in result.items():

        arrays[f"{key}_{quantity}"] = values

np.savez_compressed(
    output_dir / "radiative_physics_validation.npz",
    **arrays
)

print("\n" + "=" * 80)
print("RADIATIVE PHYSICS VALIDATION COMPLETE")
print("=" * 80)

print(f"Saved results to {output_dir}")

plt.show()
