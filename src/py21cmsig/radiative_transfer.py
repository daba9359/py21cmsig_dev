"""Global 21-cm radiative transfer.

All internal brightness temperatures are in Kelvin.
Optical depths are dimensionless.

References
----------
Furlanetto, Oh & Briggs (2006),
"Cosmology at Low Frequencies: The 21 cm Transition
and the High-Redshift Universe",
Physics Reports, 433, 181-301.

arXiv: astro-ph/0608032
DOI: 10.1016/j.physrep.2006.08.002

Relevant equations: (15)-(18).
"""

from dataclasses import dataclass

import numpy as np

from .constants import (
    H_PLANCK,
    C_LIGHT,
    A_10,
    K_B,
    NU_21_HZ,
)

from .cosmology import Cosmology


# =========================================================
# Physical optical-depth normalization
# =========================================================
#
# Furlanetto, Oh & Briggs (2006), Eq. (15).
#
# For uniform Hubble expansion:
#
# (1 + z) * dv_parallel/dr_parallel = H(z)
#
# tau_21 = prefactor * n_HI / (T_s * H)
#
# The full cosmological expansion history is retained.
# No matter-dominated approximation is imposed.
# =========================================================

OPTICAL_DEPTH_PREFACTOR = (
    3.0
    * H_PLANCK
    * C_LIGHT**3
    * A_10
    / (
        32.0
        * np.pi
        * K_B
        * NU_21_HZ**2
    )
)


# Conventional approximate brightness normalization.
# This is a literature approximation, not a fitted
# correction to the physical optical depth.

THIN_NORMALIZATION_K = 27e-3


# =========================================================
# Input validation
# =========================================================

def _validate_inputs(
    redshift,
    T_s,
    x_HI
):
    """Validate and broadcast radiative-transfer inputs."""

    z, T_s, x_HI = np.broadcast_arrays(
        np.asarray(redshift, dtype=float),
        np.asarray(T_s, dtype=float),
        np.asarray(x_HI, dtype=float)
    )

    for name, value in (
        ("redshift", z),
        ("T_s", T_s),
        ("x_HI", x_HI)
    ):

        if not np.all(np.isfinite(value)):

            raise ValueError(
                f"{name} must be finite."
            )

    if np.any(z < 0):

        raise ValueError(
            "Redshift cannot be negative."
        )

    if np.any(T_s <= 0):

        raise ValueError(
            "Spin temperature must be positive."
        )

    if np.any(
        (x_HI < 0) | (x_HI > 1)
    ):

        raise ValueError(
            "Neutral hydrogen fraction must "
            "lie in [0, 1]."
        )

    return z, T_s, x_HI


# =========================================================
# Direct physical optical depth
# =========================================================

def optical_depth(
    redshift,
    T_s,
    x_HI,
    cosmology=None
):
    """
    Physical 21-cm optical depth.

    Reference
    ---------
    Furlanetto, Oh & Briggs (2006), Eq. (15).

    Assumptions
    -----------
    Homogeneous IGM undergoing uniform Hubble expansion.
    Peculiar velocity gradients are neglected.

    The conventional high-spin-temperature approximation
    relative to the hyperfine transition is retained.

    Returns
    -------
    float or ndarray
        Dimensionless optical depth.
    """

    if cosmology is None:
        cosmology = Cosmology()

    z, T_s, x_HI = _validate_inputs(
        redshift,
        T_s,
        x_HI
    )

    # Physical neutral hydrogen number density [cm^-3].

    n_HI = cosmology.n_HI(
        z,
        x_HI
    )

    # Full cosmological expansion rate [s^-1].

    H = cosmology.H(z)

    tau = (
        OPTICAL_DEPTH_PREFACTOR
        * n_HI
        / (T_s * H)
    )

    return tau


# =========================================================
# Conventional approximate normalization
# =========================================================

def thin_normalization(
    redshift,
    x_HI,
    cosmology=None
):
    """
    Conventional matter-dominated 27 mK normalization.

    Returns the temperature-independent amplitude
    multiplying (1 - T_radio / T_s), in Kelvin.

    This is the widely used parameterized form of the
    optically thin approximation.

    See Furlanetto, Oh & Briggs (2006), Eq. (18),
    and the conventional cosmological-density
    parameterization used in subsequent literature.

    The rounded normalization and implicit helium
    convention are retained for literature comparisons.
    """

    if cosmology is None:
        cosmology = Cosmology()

    z, _, x_HI = _validate_inputs(
        redshift,
        1.0,
        x_HI
    )

    return (
        THIN_NORMALIZATION_K
        * x_HI
        * (cosmology.omega_b_h2 / 0.023)
        * np.sqrt(
            0.15 / cosmology.omega_m_h2
        )
        * np.sqrt(
            (1 + z) / 10
        )
    )


# =========================================================
# Effective optical depth
# =========================================================

def effective_optical_depth(
    redshift,
    T_s,
    x_HI,
    cosmology=None
):
    """
    Optical depth inferred from the conventional
    27 mK brightness temperature normalization.

    This is an approximate optical depth derived from
    the standard optically thin expression, rather
    than an independent atomic physics calculation.
    """

    if cosmology is None:
        cosmology = Cosmology()

    z, T_s, x_HI = _validate_inputs(
        redshift,
        T_s,
        x_HI
    )

    normalization = thin_normalization(
        z,
        x_HI,
        cosmology
    )

    return (
        normalization
        * (1 + z)
        / T_s
    )


# =========================================================
# General radiative transfer equation
# =========================================================

def brightness_from_tau(
    redshift,
    T_s,
    T_radio,
    tau,
    optically_thin=False
):
    """
    Differential brightness temperature [K].

    Reference
    ---------
    Furlanetto, Oh & Briggs (2006), Eq. (17).

    The radio temperature generalizes the CMB temperature
    to permit excess radio backgrounds.

    Uses the Rayleigh-Jeans approximation.
    """

    z, T_s, T_radio, tau = np.broadcast_arrays(
        np.asarray(redshift, dtype=float),
        np.asarray(T_s, dtype=float),
        np.asarray(T_radio, dtype=float),
        np.asarray(tau, dtype=float)
    )

    for name, value in (
        ("redshift", z),
        ("T_s", T_s),
        ("T_radio", T_radio),
        ("tau", tau)
    ):

        if not np.all(np.isfinite(value)):

            raise ValueError(
                f"{name} must be finite."
            )

    if np.any(z < 0):

        raise ValueError(
            "Redshift cannot be negative."
        )

    if np.any(T_s <= 0):

        raise ValueError(
            "Spin temperature must be positive."
        )

    if np.any(T_radio <= 0):

        raise ValueError(
            "Radio temperature must be positive."
        )

    if np.any(tau < 0):

        raise ValueError(
            "Optical depth cannot be negative."
        )

    contrast = (
        (T_s - T_radio)
        / (1 + z)
    )

    if optically_thin:

        return contrast * tau

    # Numerically stable evaluation of 1 - exp(-tau).
    #
    # expm1 avoids cancellation errors for very small tau.

    saturation = -np.expm1(-tau)

    return contrast * saturation


# =========================================================
# Scientific result object
# =========================================================

@dataclass(frozen=True, slots=True)
class RadiativeTransferResult:
    """21-cm brightness temperature formulations."""

    tau_21: np.ndarray
    tau_effective: np.ndarray

    dTb_direct: np.ndarray
    dTb_direct_thin: np.ndarray
    dTb_thin: np.ndarray
    dTb_effective: np.ndarray

    def brightness_temperature(
        self,
        formulation="direct"
    ):
        """Select a brightness temperature in Kelvin."""

        formulations = {
            "direct": self.dTb_direct,
            "direct_thin": self.dTb_direct_thin,
            "thin": self.dTb_thin,
            "effective": self.dTb_effective,
        }

        if formulation not in formulations:

            raise ValueError(
                f"Unknown radiative-transfer formulation: "
                f"{formulation}. "
                f"Choose from {list(formulations)}."
            )

        return formulations[formulation]


# =========================================================
# Complete radiative transfer calculation
# =========================================================

@dataclass(frozen=True, slots=True)
class RadiativeTransfer:
    """Evaluate global 21-cm differential brightness."""

    cosmology: Cosmology = Cosmology()

    def evaluate(
        self,
        redshift,
        T_s,
        T_radio,
        x_HI
    ):

        z, T_s, T_radio, x_HI = np.broadcast_arrays(
            np.asarray(redshift, dtype=float),
            np.asarray(T_s, dtype=float),
            np.asarray(T_radio, dtype=float),
            np.asarray(x_HI, dtype=float)
        )

        tau = optical_depth(
            z,
            T_s,
            x_HI,
            self.cosmology
        )

        tau_eff = effective_optical_depth(
            z,
            T_s,
            x_HI,
            self.cosmology
        )

        dTb_direct = brightness_from_tau(
            z,
            T_s,
            T_radio,
            tau
        )

        dTb_direct_thin = brightness_from_tau(
            z,
            T_s,
            T_radio,
            tau,
            optically_thin=True
        )

        dTb_thin = brightness_from_tau(
            z,
            T_s,
            T_radio,
            tau_eff,
            optically_thin=True
        )

        dTb_effective = brightness_from_tau(
            z,
            T_s,
            T_radio,
            tau_eff
        )

        return RadiativeTransferResult(
            tau_21=tau,
            tau_effective=tau_eff,
            dTb_direct=dTb_direct,
            dTb_direct_thin=dTb_direct_thin,
            dTb_thin=dTb_thin,
            dTb_effective=dTb_effective
        )
