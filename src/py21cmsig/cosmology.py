"""Cosmological parameters and derived physical quantities."""

from dataclasses import dataclass

import numpy as np

from .constants import (
    G_NEWTON,
    KM_CM,
    MPC_CM,
    M_PROTON,
    M_HELIUM,
    C_LIGHT,
    NU_21_MHZ,
    RADIATION_CONSTANT,
    NEUTRINO_RADIATION_FACTOR,
)


@dataclass(frozen=True, slots=True)
class Cosmology:
    """
    Background cosmological configuration.

    Parameters
    ----------
    H0 : float
        Hubble constant in km/s/Mpc.

    omega_m_h2 : float
        Physical matter density Omega_m * h**2.

    omega_b_h2 : float
        Physical baryon density Omega_b * h**2.

    N_eff : float
        Effective number of relativistic neutrino species.
        All neutrinos are treated as massless in this
        background model.

    Omega_k : float
        Present-day curvature density parameter.

    Y_He : float
        Helium mass fraction.

    T_CMB0 : float
        Present-day CMB temperature in Kelvin.

    A_s : float
        Primordial scalar perturbation amplitude.

    n_s : float
        Scalar spectral index.
    """

    H0: float = 67.49

    omega_m_h2: float = 0.1430
    omega_b_h2: float = 0.02237

    N_eff: float = 3.044
    Omega_k: float = 0.0

    Y_He: float = 0.2454
    T_CMB0: float = 2.725

    A_s: float = 2.099e-9
    n_s: float = 0.9649

    def __post_init__(self):

        values = (
            self.H0,
            self.omega_m_h2,
            self.omega_b_h2,
            self.N_eff,
            self.Omega_k,
            self.Y_He,
            self.T_CMB0,
            self.A_s,
            self.n_s,
        )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Cosmological parameters must be finite."
            )

        if self.H0 <= 0:
            raise ValueError("H0 must be positive.")

        if not (
            0 < self.omega_b_h2 <= self.omega_m_h2
        ):
            raise ValueError(
                "Require 0 < omega_b_h2 <= omega_m_h2."
            )

        if not 0 <= self.Y_He < 1:
            raise ValueError(
                "Y_He must be in [0, 1)."
            )

        if self.N_eff < 0:
            raise ValueError(
                "N_eff cannot be negative."
            )

        if self.T_CMB0 <= 0:
            raise ValueError(
                "T_CMB0 must be positive."
            )

        if self.A_s <= 0:
            raise ValueError(
                "A_s must be positive."
            )

        if self.Omega_lambda < 0:
            raise ValueError(
                "Negative dark-energy density "
                "is not supported."
            )

    # =====================================================
    # Derived cosmological parameters
    # =====================================================

    @property
    def h(self):
        """Dimensionless Hubble parameter."""
        return self.H0 / 100

    @property
    def H0_s(self):
        """Present Hubble parameter in inverse seconds."""
        return self.H0 * KM_CM / MPC_CM

    @property
    def Omega_m(self):
        return self.omega_m_h2 / self.h**2

    @property
    def Omega_b(self):
        return self.omega_b_h2 / self.h**2

    @property
    def Omega_cdm(self):
        return self.Omega_m - self.Omega_b

    @property
    def omega_cdm_h2(self):
        return self.omega_m_h2 - self.omega_b_h2

    @property
    def rho_photon0(self):
        """Present photon energy density [erg/cm^3]."""

        return (
            RADIATION_CONSTANT * self.T_CMB0**4
        )

    @property
    def rho_neutrino0(self):
        """Present massless-neutrino energy density [erg/cm^3]."""

        return (
            NEUTRINO_RADIATION_FACTOR
            * self.N_eff
            * self.rho_photon0
        )

    @property
    def Omega_gamma(self):
        """Present photon density parameter."""

        return (
            self.rho_photon0
            / self.rho_critical_energy
        )

    @property
    def Omega_neutrino(self):
        """Present massless-neutrino density parameter."""

        return (
            self.rho_neutrino0
            / self.rho_critical_energy
        )

    @property
    def Omega_r(self):
        """Total present radiation density parameter."""

        return (
            self.Omega_gamma
            + self.Omega_neutrino
        )

    @property
    def Omega_lambda(self):

        return (
            1.0
            - self.Omega_m
            - self.Omega_r
            - self.Omega_k
        )

    # =====================================================
    # Mass and energy densities
    # =====================================================

    @property
    def rho_critical(self):
        """Present critical mass density [g/cm^3]."""

        return (
            3 * self.H0_s**2
            / (8 * np.pi * G_NEWTON)
        )

    @property
    def rho_critical_energy(self):
        """Present critical energy density [erg/cm^3]."""

        return self.rho_critical * C_LIGHT**2

    @property
    def rho_baryon0(self):
        """Present baryonic mass density [g/cm^3]."""

        return self.Omega_b * self.rho_critical

    @property
    def rho_cdm0(self):
        """Present CDM mass density [g/cm^3]."""

        return self.Omega_cdm * self.rho_critical

    # =====================================================
    # Number densities
    # =====================================================

    @property
    def n_H0(self):
        """Present hydrogen nucleus density [cm^-3]."""

        return (
            (1 - self.Y_He)
            * self.rho_baryon0
            / M_PROTON
        )

    @property
    def n_He0(self):
        """Present helium nucleus density [cm^-3]."""

        return (
            self.Y_He
            * self.rho_baryon0
            / M_HELIUM
        )

    @property
    def f_He(self):
        """Helium-to-hydrogen number-density ratio."""

        return self.n_He0 / self.n_H0

    # =====================================================
    # Redshift-dependent quantities
    # =====================================================

    @staticmethod
    def _validate_redshift(z):

        z = np.asarray(z, dtype=float)

        if not np.all(np.isfinite(z)):
            raise ValueError(
                "Redshift must be finite."
            )

        if np.any(z < 0):
            raise ValueError(
                "Negative redshift is not supported."
            )

        return z

    def H(self, z):
        """Hubble parameter in inverse seconds."""

        z = self._validate_redshift(z)

        a_inv = 1 + z

        expansion_squared = (
            self.Omega_r * a_inv**4
            + self.Omega_m * a_inv**3
            + self.Omega_k * a_inv**2
            + self.Omega_lambda
        )

        if np.any(expansion_squared <= 0):
            raise ValueError(
                "Invalid expansion history."
            )

        return self.H0_s * np.sqrt(
            expansion_squared
        )

    def T_CMB(self, z):
        """CMB temperature [K]."""

        z = self._validate_redshift(z)

        return self.T_CMB0 * (1 + z)

    def n_H(self, z):
        """Total hydrogen nucleus density [cm^-3]."""

        z = self._validate_redshift(z)

        return self.n_H0 * (1 + z)**3

    def n_He(self, z):
        """Total helium nucleus density [cm^-3]."""

        z = self._validate_redshift(z)

        return self.n_He0 * (1 + z)**3

    def n_e(self, z, x_e):
        """
        Free electron density [cm^-3].

        x_e is the number of free electrons
        per hydrogen nucleus.
        """

        x_e = np.asarray(x_e, dtype=float)

        if (
            not np.all(np.isfinite(x_e))
            or np.any(x_e < 0)
        ):
            raise ValueError(
                "Invalid electron fraction."
            )

        return self.n_H(z) * x_e

    def n_particles(self, z, x_e):
        """
        Total gas particle number density [cm^-3].

        Includes hydrogen nuclei, helium nuclei,
        and free electrons.

        Assumes an atomic gas.
        """

        return (
            self.n_H(z)
            + self.n_He(z)
            + self.n_e(z, x_e)
        )

    def n_HI(self, z, x_HI):
        """Neutral hydrogen density [cm^-3]."""

        x_HI = np.asarray(x_HI, dtype=float)

        if (
            not np.all(np.isfinite(x_HI))
            or np.any(x_HI < 0)
            or np.any(x_HI > 1)
        ):
            raise ValueError(
                "Invalid neutral hydrogen fraction."
            )

        return self.n_H(z) * x_HI

    def dt_dz(self, z):
        """Cosmic time derivative dt/dz [s]."""

        z = self._validate_redshift(z)

        return -1 / (
            (1 + z) * self.H(z)
        )


# =========================================================
# Frequency-redshift conversions
# =========================================================

def frequency_to_redshift(frequency):
    """Convert observed frequency [MHz] to redshift."""

    frequency = np.asarray(
        frequency,
        dtype=float
    )

    if (
        not np.all(np.isfinite(frequency))
        or np.any(frequency <= 0)
        or np.any(frequency > NU_21_MHZ)
    ):
        raise ValueError(
            "Invalid observed frequency."
        )

    return NU_21_MHZ / frequency - 1


def redshift_to_frequency(z):
    """Convert redshift to observed frequency [MHz]."""

    z = Cosmology._validate_redshift(z)

    return NU_21_MHZ / (1 + z)
