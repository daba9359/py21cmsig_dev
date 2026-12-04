"""Standard thermal evolution of the cosmological gas.

Internal units are CGS, with temperatures in Kelvin.

References
----------
Furlanetto (2006), MNRAS, 371, 867.
Scott & Moss (2009), MNRAS, 397, 445.
"""

from dataclasses import dataclass

import numpy as np

from .constants import (
    SIGMA_THOMSON,
    RADIATION_CONSTANT,
    M_ELECTRON,
    C_LIGHT,
    K_B,
)

from .cosmology import Cosmology
from .ionization import IonizationHistory


# =========================================================
# Physical thermal processes
# =========================================================

def adiabatic_rate(T_k, H):
    """
    Adiabatic temperature evolution.

    Returns
    -------
    Temperature derivative dT_k/dt [K/s].
    """

    return -2.0 * H * T_k


def compton_rate_coefficient(T_gamma, x_e, f_He):
    """
    Compton thermal coupling coefficient.

    Parameters
    ----------
    T_gamma : float or array
        CMB temperature [K].

    x_e : float or array
        Free electrons per hydrogen nucleus.

    f_He : float
        Helium-to-hydrogen number density ratio.

    Returns
    -------
    Gamma_C : float or array
        Compton coupling coefficient [s^-1].
    """

    return (
        8.0
        * SIGMA_THOMSON
        * RADIATION_CONSTANT
        * T_gamma**4
        / (3.0 * M_ELECTRON * C_LIGHT)
        * x_e
        / (1.0 + f_He + x_e)
    )


def compton_rate(T_k, T_gamma, Gamma_C):
    """
    Compton temperature evolution.

    Returns
    -------
    Temperature derivative dT_k/dt [K/s].
    """

    return Gamma_C * (T_gamma - T_k)


def volumetric_heating_to_temperature_rate(
    heating_rate,
    n_particles
):
    """
    Convert volumetric energy deposition into dT/dt.

    Parameters
    ----------
    heating_rate : float or array
        Deposited thermal energy [erg cm^-3 s^-1].

    n_particles : float or array
        Total gas particle number density [cm^-3].

    Returns
    -------
    Temperature derivative [K/s].

    Notes
    -----
    Assumes a nonrelativistic monatomic ideal gas.
    This represents the heating contribution alone.
    """

    return (
        2.0 * heating_rate
        / (3.0 * K_B * n_particles)
    )


# =========================================================
# Standard thermal evolution equations
# =========================================================

@dataclass(frozen=True, slots=True)
class StandardThermalPhysics:
    """
    Standard cosmological gas thermal evolution.

    Includes adiabatic cooling and Compton coupling.
    """

    cosmology: Cosmology

    ionization: IonizationHistory

    def compton_coefficient(self, z):
        """Compton thermal coupling [s^-1]."""

        return compton_rate_coefficient(
            T_gamma=self.cosmology.T_CMB(z),
            x_e=self.ionization.x_e(z),
            f_He=self.cosmology.f_He
        )

    def coupling_strength(self, z):
        """Dimensionless ratio Gamma_C / H."""

        return (
            self.compton_coefficient(z)
            / self.cosmology.H(z)
        )

    def adiabatic_dT_dt(self, z, T_k):
        """Adiabatic contribution [K/s]."""

        return adiabatic_rate(
            T_k,
            self.cosmology.H(z)
        )

    def compton_dT_dt(self, z, T_k):
        """Compton contribution [K/s]."""

        return compton_rate(
            T_k,
            self.cosmology.T_CMB(z),
            self.compton_coefficient(z)
        )

    def dT_dt(self, z, T_k):
        """Total standard temperature evolution [K/s]."""

        return (
            self.adiabatic_dT_dt(z, T_k)
            + self.compton_dT_dt(z, T_k)
        )

    def dT_dz(self, z, T_k):
        """Total standard temperature evolution [K]."""

        H = self.cosmology.H(z)

        T_gamma = self.cosmology.T_CMB(z)

        Gamma_C = self.compton_coefficient(z)

        return (
            2.0 * T_k / (1.0 + z)
            + Gamma_C
            * (T_k - T_gamma)
            / (H * (1.0 + z))
        )

    def jacobian(self, z):
        """
        Analytic derivative of dT_k/dz with respect to T_k.

        Assumes the ionization history is externally
        prescribed and independent of T_k.
        """

        return (
            2.0
            + self.coupling_strength(z)
        ) / (1.0 + z)

    def rhs(self, z, state):
        """ODE interface for standard thermal evolution."""

        T_k = state[0]

        return np.array([
            self.dT_dz(z, T_k)
        ])

    def ode_jacobian(self, z, state):
        """Jacobian matrix for the one-state ODE."""

        return np.array([
            [self.jacobian(z)]
        ])
