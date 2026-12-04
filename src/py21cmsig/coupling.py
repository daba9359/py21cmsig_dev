"""Collisional spin coupling and hydrogen spin temperature."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from scipy.interpolate import (
    PchipInterpolator,
    CubicSpline,
)

from .constants import (
    T_STAR,
    A_10,
)

from .cosmology import Cosmology

from .collision_data import COLLISION_TABLES


# =========================================================
# Scientific domain exceptions
# =========================================================


from dataclasses import replace

from .radiative_transfer import optical_depth

from .spin_solver import (
    SpinSolverConfig,
    SpinEquilibriumResult,
    solve_spin_equilibrium,
)


class CollisionTemperatureError(ValueError):
    """Temperature outside a published collision table."""


# =========================================================
# Reusable interpolation machinery
# =========================================================

@lru_cache(maxsize=6)
def _get_interpolator(species, method):
    """
    Construct and cache a collision-rate interpolator.

    Log-log PCHIP is an engineering choice intended to
    preserve positivity and local monotonicity.

    Cubic spline in linear space is retained for
    comparison with the legacy implementation.

    Neither method permits extrapolation.
    """

    temperatures, coefficients = COLLISION_TABLES[species]

    if method == "log_pchip":

        return PchipInterpolator(
            np.log(temperatures),
            np.log(coefficients),
            extrapolate=False
        )

    if method == "cubic":

        return CubicSpline(
            temperatures,
            coefficients,
            extrapolate=False
        )

    raise ValueError(
        f"Unknown collision interpolation method: {method}"
    )


# =========================================================
# Collision-rate interface
# =========================================================

@dataclass(frozen=True, slots=True)
class CollisionRates:
    """
    Published hydrogen spin de-excitation rates.

    Parameters
    ----------
    method : str
        "log_pchip" (default) or "cubic".

    Notes
    -----
    Temperatures must lie within the published table
    for the requested collision species.

    Extrapolation and temperature clipping are prohibited.
    """

    method: str = "log_pchip"

    def __post_init__(self):

        if self.method not in {
            "log_pchip",
            "cubic"
        }:
            raise ValueError(
                f"Unsupported interpolation: {self.method}"
            )

    @staticmethod
    def bounds(species):
        """Return the inclusive table bounds in Kelvin."""

        temperatures, _ = COLLISION_TABLES[species]

        return (
            float(temperatures[0]),
            float(temperatures[-1])
        )

    @staticmethod
    def table(species):
        """Return copies of the published atomic data."""

        temperatures, coefficients = COLLISION_TABLES[species]

        return (
            temperatures.copy(),
            coefficients.copy()
        )

    def evaluate(self, species, T_k):
        """
        Evaluate a spin de-excitation coefficient.

        Returns
        -------
        float or ndarray
            Rate coefficient in cm^3/s.
        """

        if species not in COLLISION_TABLES:

            raise ValueError(
                f"Unknown collision species: {species}"
            )

        T_k = np.asarray(
            T_k,
            dtype=float
        )

        if not np.all(np.isfinite(T_k)):

            raise CollisionTemperatureError(
                f"{species}: temperatures must be finite."
            )

        T_min, T_max = self.bounds(species)

        invalid = (
            (T_k < T_min)
            | (T_k > T_max)
        )

        if np.any(invalid):

            offending = T_k[invalid]

            raise CollisionTemperatureError(
                f"{species} collision-rate evaluation "
                f"requested outside the published "
                f"temperature range [{T_min:g}, "
                f"{T_max:g}] K. "
                f"Invalid temperatures range from "
                f"{offending.min():.8g} to "
                f"{offending.max():.8g} K. "
                f"Extrapolation is prohibited."
            )

        interpolator = _get_interpolator(
            species,
            self.method
        )

        if self.method == "log_pchip":

            coefficients = np.exp(
                interpolator(np.log(T_k))
            )

        else:

            coefficients = interpolator(T_k)

        if not np.all(np.isfinite(coefficients)):

            raise RuntimeError(
                f"{species}: non-finite collision coefficient."
            )

        if np.any(coefficients <= 0):

            raise RuntimeError(
                f"{species}: interpolation produced "
                "a nonpositive collision coefficient."
            )

        if T_k.ndim == 0:

            return float(coefficients)

        return coefficients

    def HH(self, T_k):
        """Hydrogen-hydrogen coefficient [cm^3/s]."""

        return self.evaluate("HH", T_k)

    def eH(self, T_k):
        """Electron-hydrogen coefficient [cm^3/s]."""

        return self.evaluate("eH", T_k)

    def pH(self, T_k):
        """Proton-hydrogen coefficient [cm^3/s]."""

        return self.evaluate("pH", T_k)


# =========================================================
# Spin temperature
# =========================================================

def spin_temperature(
    T_k,
    T_radio,
    x_c,
    x_alpha=0.0,
    T_color=None
):
    """
    Equilibrium hydrogen spin temperature [K].

    Reference
    ---------
    Furlanetto, Oh & Briggs (2006), Equation (20).

    The radiation temperature is generalized to include
    possible excess radio backgrounds.

    Ly-alpha coupling is supported, but the production
    and evolution of Ly-alpha photons must be calculated
    separately.

    If T_color is omitted, T_color = T_k is assumed.
    """

    if T_color is None:

        T_color = T_k

    T_k, T_radio, x_c, x_alpha, T_color = (
        np.broadcast_arrays(
            *[
                np.asarray(value, dtype=float)
                for value in (
                    T_k,
                    T_radio,
                    x_c,
                    x_alpha,
                    T_color
                )
            ]
        )
    )

    for name, value in (
        ("T_k", T_k),
        ("T_radio", T_radio),
        ("T_color", T_color)
    ):

        if (
            not np.all(np.isfinite(value))
            or np.any(value <= 0)
        ):

            raise ValueError(
                f"{name} must be positive and finite."
            )

    for name, value in (
        ("x_c", x_c),
        ("x_alpha", x_alpha)
    ):

        if (
            not np.all(np.isfinite(value))
            or np.any(value < 0)
        ):

            raise ValueError(
                f"{name} must be nonnegative and finite."
            )

    # Furlanetto, Oh & Briggs (2006), Eq. (20).
    # Assumes equilibrium hyperfine level populations
    # and temperatures large compared with T_STAR.

    T_s = (
        (1 + x_c + x_alpha)
        / (
            1 / T_radio
            + x_c / T_k
            + x_alpha / T_color
        )
    )

    return T_s


# =========================================================
# Collisional coupling results
# =========================================================

@dataclass(frozen=True, slots=True)
class CouplingResult:
    """Individual collision rates and coupling contributions."""

    kappa_HH: np.ndarray
    kappa_eH: np.ndarray
    kappa_pH: np.ndarray

    C10_HH: np.ndarray
    C10_eH: np.ndarray
    C10_pH: np.ndarray

    x_c_HH: np.ndarray
    x_c_eH: np.ndarray
    x_c_pH: np.ndarray

    x_alpha: np.ndarray

    T_s: np.ndarray


    # Numerical spin equilibrium and radiative diagnostics.
    # None is retained for the internal uncorrected result.

    spin_equilibrium: SpinEquilibriumResult | None = None

    @property
    def x_rad(self):
        """Effective radiative coupling coefficient."""

        if self.spin_equilibrium is None:
            return np.ones_like(self.T_s)

        return self.spin_equilibrium.x_rad

    @property
    def C10_total(self):

        return (
            self.C10_HH
            + self.C10_eH
            + self.C10_pH
        )

    @property
    def x_c(self):

        return (
            self.x_c_HH
            + self.x_c_eH
            + self.x_c_pH
        )


# =========================================================
# Complete collisional coupling calculation
# =========================================================

@dataclass(frozen=True, slots=True)
class CollisionalCoupling:
    """
    Collisional coupling of the hydrogen spin temperature.

    All three collision processes are included by default.

    A common kinetic temperature is assumed for hydrogen,
    electrons, and protons.
    """

    cosmology: Cosmology = Cosmology()

    rates: CollisionRates = CollisionRates()

    include_protons: bool = True


    # Physical feedback and numerical spin-solver settings.
    #
    # The default is self-consistent feedback with vectorized
    # Newton iteration and automatic Brent fallback.
    #
    # See SpinSolverConfig for full option descriptions.

    spin_config: SpinSolverConfig = SpinSolverConfig()

    def _evaluate_uncorrected(
        self,
        redshift,
        T_k,
        T_radio,
        x_e,
        x_HII,
        x_alpha=0.0,
        T_color=None
    ):

        z, T_k, T_radio, x_e, x_HII, x_alpha = (
            np.broadcast_arrays(
                *[
                    np.asarray(value, dtype=float)
                    for value in (
                        redshift,
                        T_k,
                        T_radio,
                        x_e,
                        x_HII,
                        x_alpha
                    )
                ]
            )
        )

        if (
            not np.all(np.isfinite(x_e))
            or np.any(x_e < 0)
        ):

            raise ValueError(
                "Electron fraction must be "
                "nonnegative and finite."
            )

        if (
            not np.all(np.isfinite(x_HII))
            or np.any(x_HII < 0)
            or np.any(x_HII > 1)
        ):

            raise ValueError(
                "Hydrogen ionization fraction "
                "must lie in [0, 1]."
            )

        if np.any(x_HII > x_e + 1e-6):

            raise ValueError(
                "Hydrogen ionization exceeds "
                "the free-electron abundance."
            )

        if (
            not np.all(np.isfinite(T_radio))
            or np.any(T_radio <= 0)
        ):

            raise ValueError(
                "Radiation temperature must be "
                "positive and finite."
            )

        # Collision partner densities [cm^-3].
        #
        # x_e includes electrons from helium.
        # Proton abundance is determined by x_HII,
        # not by the total free-electron abundance.

        n_H = self.cosmology.n_H(z)

        n_HI = n_H * (1 - x_HII)

        n_e = n_H * x_e

        n_p = n_H * x_HII

        # Published collision coefficients [cm^3/s].

        kappa_HH = self.rates.HH(T_k)

        kappa_eH = self.rates.eH(T_k)

        if self.include_protons:

            kappa_pH = self.rates.pH(T_k)

        else:

            kappa_pH = np.zeros_like(T_k)

        # Furlanetto, Oh & Briggs (2006), Eq. (24).
        # Furlanetto & Furlanetto (2007),
        # proton-hydrogen paper, Eq. (3).
        #
        # De-excitation rates per neutral hydrogen
        # atom, with units of s^-1.

        C10_HH = n_HI * kappa_HH

        C10_eH = n_e * kappa_eH

        C10_pH = n_p * kappa_pH

        # Dimensionless collisional coupling.

        factor = T_STAR / (A_10 * T_radio)

        x_c_HH = factor * C10_HH

        x_c_eH = factor * C10_eH

        x_c_pH = factor * C10_pH

        x_c = (
            x_c_HH
            + x_c_eH
            + x_c_pH
        )

        T_s = spin_temperature(
            T_k=T_k,
            T_radio=T_radio,
            x_c=x_c,
            x_alpha=x_alpha,
            T_color=T_color
        )

        return CouplingResult(
            kappa_HH=kappa_HH,
            kappa_eH=kappa_eH,
            kappa_pH=kappa_pH,
            C10_HH=C10_HH,
            C10_eH=C10_eH,
            C10_pH=C10_pH,
            x_c_HH=x_c_HH,
            x_c_eH=x_c_eH,
            x_c_pH=x_c_pH,
            x_alpha=x_alpha,
            T_s=T_s
        )


    def evaluate(
        self,
        redshift,
        T_k,
        T_radio,
        x_e,
        x_HII,
        x_alpha=0.0,
        T_color=None,
    ):
        """Evaluate collision rates and spin equilibrium.

        The individual collision coefficients and coupling
        contributions are calculated using the original
        validated atomic physics implementation.

        Spin equilibrium is subsequently evaluated according
        to the selected SpinSolverConfig.

        Default physical treatment:
            Self-consistent finite optical-depth feedback.

        Default numerical method:
            Safeguarded vectorized Newton iteration with
            automatic Brent fallback.

        References
        ----------
        Fialkov & Barkana (2019), MNRAS, 486, 1763-1773,
        Equations (3)-(4).

        DOI: 10.1093/mnras/stz873
        arXiv:1902.02438

        Reis, Fialkov & Barkana (2021),
        MNRAS, 506, 5479-5493.
        arXiv:2101.01777

        See SpinSolverConfig for all physical and numerical
        options, including their assumptions and limitations.

        The feedback modifies spin equilibrium only.
        Radiative energy transfer into the gas is not
        included in this calculation.
        """

        if T_color is None:
            T_color = T_k

        # Include color temperature in the initial broadcasting
        # operation so all result arrays have compatible shapes.

        (
            redshift,
            T_k,
            T_radio,
            x_e,
            x_HII,
            x_alpha,
            T_color,
        ) = np.broadcast_arrays(
            np.asarray(redshift, dtype=float),
            np.asarray(T_k, dtype=float),
            np.asarray(T_radio, dtype=float),
            np.asarray(x_e, dtype=float),
            np.asarray(x_HII, dtype=float),
            np.asarray(x_alpha, dtype=float),
            np.asarray(T_color, dtype=float),
        )

        # Reuse the validated atomic collision calculations.

        original = self._evaluate_uncorrected(
            redshift=redshift,
            T_k=T_k,
            T_radio=T_radio,
            x_e=x_e,
            x_HII=x_HII,
            x_alpha=x_alpha,
            T_color=T_color,
        )

        # Optical-depth normalization:
        #
        # D = tau_21 * Ts
        #
        # Use the direct physical optical-depth calculation
        # evaluated at Ts = 1 K to obtain its numerical
        # normalization in Kelvin.
        #
        # This guarantees consistency between the spin
        # equilibrium and radiative transfer modules.
        #
        # The physical neutral hydrogen fraction is retained.

        D = optical_depth(
            redshift=redshift,
            T_s=np.ones_like(redshift),
            x_HI=1.0 - x_HII,
            cosmology=self.cosmology,
        )

        equilibrium = solve_spin_equilibrium(
            T_k=T_k,
            T_radio=T_radio,
            x_c=original.x_c,
            D=D,
            x_alpha=x_alpha,
            T_color=T_color,
            config=self.spin_config,
        )

        return replace(
            original,
            T_s=equilibrium.T_s,
            spin_equilibrium=equilibrium,
        )
