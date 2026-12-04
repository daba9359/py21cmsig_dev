"""Fundamental physical constants in CGS units."""

from scipy import constants as sc

# Unit conversions
MPC_CM = sc.parsec * 1e8
KM_CM = 1e5
EV_ERG = sc.electron_volt * 1e7
JOULE_ERG = 1e7
YEAR_S = 365.25 * 24 * 3600

# Fundamental constants
K_B = sc.k * JOULE_ERG
H_PLANCK = sc.h * JOULE_ERG
C_LIGHT = sc.c * 100
G_NEWTON = sc.G * 1e3

M_PROTON = sc.m_p * 1e3
M_ELECTRON = sc.m_e * 1e3

# Approximate helium-4 nuclear mass
M_HELIUM = 6.6446573357e-24

SIGMA_THOMSON = 6.6524587051e-25

# Hydrogen 21-cm transition
NU_21_HZ = 1.42040575177e9
NU_21_MHZ = NU_21_HZ / 1e6
# =========================================================
# Hydrogen hyperfine spontaneous emission coefficient
# =========================================================
#
# Einstein A coefficient for the magnetic dipole (M1)
# transition from the F=1 triplet ground state to the
# F=0 singlet ground state of neutral hydrogen.
#
# Units: s^-1
#
# Adopted reference:
#
# Wiese, W. L. & Fuhr, J. R. (2009),
# "Accurate Atomic Transition Probabilities for Hydrogen,
# Helium, and Lithium",
# Journal of Physical and Chemical Reference Data,
# 38, 565.
#
# Table 11, page 593.
# DOI: 10.1063/1.3077727
# https://doi.org/10.1063/1.3077727
#
# The recommended transition probability accounts for
# corrections associated with the electron anomalous
# magnetic moment and the proton magnetic moment.
#
# Leading-order magnetic dipole expression in Gaussian CGS:
#
# A10 = 64*pi^4*nu_21^3*(abs(mu_e)+mu_p)^2 /
#       (3*h*c^3)
#
# An independent calculation using modern free-particle
# magnetic moments gives 2.8842823e-15 s^-1, agreeing
# with the published value to approximately 6 ppm.
#
# Historical values for comparison:
#
# Field (1958): 2.850e-15 s^-1
# CAMB:         2.869e-15 s^-1
#
# The adopted coefficient is based on the recommended
# atomic transition probability, not on fitting or
# calibrating the cosmological 21-cm signal.
# =========================================================

A_10 = 2.8843e-15

T_STAR = H_PLANCK * NU_21_HZ / K_B
LAMBDA_21_CM = C_LIGHT / NU_21_HZ

# Hydrogen ground-state ionization energy
E_H_IONIZATION_EV = 13.6
E_H_IONIZATION_ERG = (
    E_H_IONIZATION_EV * EV_ERG
)


# Blackbody radiation energy density:
# u_gamma = RADIATION_CONSTANT * T**4
# Units: erg cm^-3 K^-4
RADIATION_CONSTANT = (
    8 * sc.pi**5 * K_B**4
    / (15 * H_PLANCK**3 * C_LIGHT**3)
)

# Relativistic neutrino-to-photon energy density
# ratio per effective neutrino species.
NEUTRINO_RADIATION_FACTOR = (
    (7 / 8) * (4 / 11)**(4 / 3)
)
