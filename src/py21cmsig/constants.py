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
A_10 = 2.85e-15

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
