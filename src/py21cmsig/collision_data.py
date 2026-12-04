"""Published hydrogen spin de-excitation rate coefficients.

Temperatures are in Kelvin.
Rate coefficients are in cm^3/s.

The arrays contain the published numerical values,
without smoothing, fitting, or empirical rescaling.
"""

from types import MappingProxyType

import numpy as np


# =========================================================
# Hydrogen-hydrogen collisions
# =========================================================
#
# Reference:
# Furlanetto, Oh & Briggs (2006)
# Physics Reports, 433, 181-301
# Table 3.
#
# DOI: 10.1016/j.physrep.2006.08.002
#
# T <= 300 K: Zygelman (2005).
# Higher temperatures: calculations by K. Sigurdson.
#
# The authors caution that the coefficients above
# approximately 5000 K are approximate.
#
# Temperature range: 1-10000 K.
# Rate coefficient units: cm^3/s.
# =========================================================

HH_T = np.array([
    1, 2, 4, 6, 8, 10,
    15, 20, 25, 30, 40, 50,
    60, 70, 80, 90, 100,
    200, 300, 500, 700, 1000,
    2000, 3000, 5000, 7000, 10000
], dtype=float)

HH_KAPPA = np.array([
    1.38e-13,
    1.43e-13,
    2.71e-13,
    6.60e-13,
    1.47e-12,
    2.88e-12,
    9.10e-12,
    1.78e-11,
    2.73e-11,
    3.67e-11,
    5.38e-11,
    6.86e-11,
    8.14e-11,
    9.25e-11,
    1.02e-10,
    1.11e-10,
    1.19e-10,
    1.75e-10,
    2.09e-10,
    2.56e-10,
    2.91e-10,
    3.31e-10,
    4.27e-10,
    4.97e-10,
    6.03e-10,
    6.87e-10,
    7.87e-10
], dtype=float)


# =========================================================
# Electron-hydrogen collisions
# =========================================================
#
# Reference:
# Furlanetto & Furlanetto (2007)
# "Spin-exchange rates in electron-hydrogen collisions"
# MNRAS, 374, 547-555
# Table 1.
#
# arXiv: astro-ph/0608067
# DOI: 10.1111/j.1365-2966.2006.11169.x
#
# Published coefficients are in units of 10^-9 cm^3/s.
#
# Electronic excitation above the n=2 threshold
# becomes important at approximately 15000 K.
#
# Collisionally generated Ly-alpha photons may become
# important near 6200 K, or at lower temperatures
# for nonthermal electron populations.
#
# These considerations are physical limitations,
# not artificial temperature cutoffs.
# =========================================================

EH_T = np.array([
    1, 2, 5, 10, 20, 50, 100,
    200, 500, 1000, 2000, 3000,
    5000, 7000, 10000, 15000, 20000
], dtype=float)

EH_KAPPA = 1e-9 * np.array([
    0.239,
    0.337,
    0.530,
    0.746,
    1.05,
    1.63,
    2.26,
    3.11,
    4.59,
    5.92,
    7.15,
    7.71,
    8.17,
    8.32,
    8.37,
    8.29,
    8.11
], dtype=float)


# =========================================================
# Proton-hydrogen collisions
# =========================================================
#
# Reference:
# Furlanetto & Furlanetto (2007)
# "Spin exchange rates in proton-hydrogen collisions"
# MNRAS, 379, 130-134
# Table 1.
#
# arXiv: astro-ph/0702487
# DOI: 10.1111/j.1365-2966.2007.11921.x
#
# Published coefficients are in units of 10^-9 cm^3/s.
#
# Based primarily on quantum-mechanical cross sections
# from Krstic et al. (2004), with low-energy calculations
# from Glassgold et al. (2005).
#
# Low-temperature coefficients have physical uncertainties
# at approximately the percent level.
#
# The published rates already include the statistical
# factor discussed in Equation (8). Do not apply it again.
# =========================================================

PH_T = np.array([
    1, 2, 5, 10, 20, 50, 100,
    200, 500, 1000, 2000, 3000,
    5000, 7000, 10000, 15000, 20000
], dtype=float)

PH_KAPPA = 1e-9 * np.array([
    0.4028,
    0.4517,
    0.4301,
    0.3699,
    0.3172,
    0.3047,
    0.3379,
    0.4043,
    0.5471,
    0.7051,
    0.9167,
    1.070,
    1.301,
    1.480,
    1.695,
    1.975,
    2.201
], dtype=float)


# Protect the reference data against accidental changes.

for array in (
    HH_T, HH_KAPPA,
    EH_T, EH_KAPPA,
    PH_T, PH_KAPPA
):
    array.setflags(write=False)


COLLISION_TABLES = MappingProxyType({
    "HH": (HH_T, HH_KAPPA),
    "eH": (EH_T, EH_KAPPA),
    "pH": (PH_T, PH_KAPPA),
})
