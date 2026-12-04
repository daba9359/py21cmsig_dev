"""Recombination and ionization histories."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator

from .cosmology import Cosmology
from .configuration import SolverConfig


# =========================================================
# Ionization history container
# =========================================================

@dataclass(frozen=True, slots=True, eq=False)
class IonizationHistory:
    """
    Interpolated cosmological ionization history.

    Parameters
    ----------
    z : array_like
        Redshift samples.

    x_e_samples : array_like
        Free electrons per hydrogen nucleus.

    x_HII_samples : array_like or None
        Hydrogen ionization fraction.

        If not supplied, the approximation

            x_HII = clip(x_e, 0, 1)

        is used. This approximation does not explicitly
        account for ionized helium.

    source : str
        Description of the ionization history source.
    """

    z: np.ndarray
    x_e_samples: np.ndarray
    x_HII_samples: np.ndarray | None = None

    source: str = "user supplied"

    hydrogen_approximation: bool = field(
        init=False
    )

    _xe: PchipInterpolator = field(
        init=False,
        repr=False
    )

    _xHII: PchipInterpolator = field(
        init=False,
        repr=False
    )

    def __post_init__(self):

        z = np.array(
            self.z,
            dtype=float,
            copy=True
        )

        xe = np.array(
            self.x_e_samples,
            dtype=float,
            copy=True
        )

        if z.ndim != 1 or xe.ndim != 1:
            raise ValueError(
                "Ionization arrays must be one-dimensional."
            )

        if len(z) < 2:
            raise ValueError(
                "At least two redshift samples are required."
            )

        if z.shape != xe.shape:
            raise ValueError(
                "Redshift and electron arrays must match."
            )

        if not np.all(np.isfinite(z)):
            raise ValueError(
                "Non-finite redshift values."
            )

        if np.any(z < 0):
            raise ValueError(
                "Negative redshift values."
            )

        if not np.all(np.isfinite(xe)):
            raise ValueError(
                "Non-finite electron fractions."
            )

        if np.any(xe < 0):
            raise ValueError(
                "Negative electron fractions."
            )

        approximate = self.x_HII_samples is None

        if approximate:

            xHII = np.clip(
                xe,
                0.0,
                1.0
            )

        else:

            xHII = np.array(
                self.x_HII_samples,
                dtype=float,
                copy=True
            )

        if xHII.shape != z.shape:
            raise ValueError(
                "Hydrogen ionization array must match redshift."
            )

        if not np.all(np.isfinite(xHII)):
            raise ValueError(
                "Non-finite hydrogen ionization fractions."
            )

        if np.any(
            (xHII < -1e-6)
            | (xHII > 1 + 1e-6)
        ):
            raise ValueError(
                "Hydrogen ionization fraction outside [0, 1]."
            )

        xHII = np.clip(
            xHII,
            0.0,
            1.0
        )

        # Arrange samples in ascending redshift order.

        order = np.argsort(z)

        z = z[order]
        xe = xe[order]
        xHII = xHII[order]

        if np.any(np.diff(z) <= 0):
            raise ValueError(
                "Duplicate redshift samples."
            )

        if np.any(xHII > xe + 1e-6):
            raise ValueError(
                "Hydrogen ionization exceeds electron abundance."
            )

        # Protect cached samples from accidental modification.

        z.setflags(write=False)
        xe.setflags(write=False)
        xHII.setflags(write=False)

        object.__setattr__(
            self, "z", z
        )

        object.__setattr__(
            self, "x_e_samples", xe
        )

        object.__setattr__(
            self, "x_HII_samples", xHII
        )

        object.__setattr__(
            self,
            "hydrogen_approximation",
            approximate
        )

        object.__setattr__(
            self,
            "_xe",
            PchipInterpolator(
                z,
                xe,
                extrapolate=False
            )
        )

        object.__setattr__(
            self,
            "_xHII",
            PchipInterpolator(
                z,
                xHII,
                extrapolate=False
            )
        )

    @property
    def z_min(self):
        """Minimum valid redshift."""

        return float(self.z[0])

    @property
    def z_max(self):
        """Maximum valid redshift."""

        return float(self.z[-1])

    @property
    def n_samples(self):
        """Number of interpolation samples."""

        return len(self.z)

    def _check_z(self, z):

        z = np.asarray(
            z,
            dtype=float
        )

        if not np.all(np.isfinite(z)):
            raise ValueError(
                "Non-finite redshift requested."
            )

        if np.any(
            (z < self.z_min)
            | (z > self.z_max)
        ):
            raise ValueError(
                "Requested redshift is outside the "
                f"ionization domain [{self.z_min}, "
                f"{self.z_max}]."
            )

        return z

    def x_e(self, z):
        """Free electrons per hydrogen nucleus."""

        return self._xe(
            self._check_z(z)
        )

    def x_HII(self, z):
        """Hydrogen ionization fraction."""

        return self._xHII(
            self._check_z(z)
        )

    def x_HI(self, z):
        """Neutral hydrogen fraction."""

        return 1.0 - self.x_HII(z)

    def dx_e_dz(self, z):
        """Electron abundance derivative with redshift."""

        return self._xe(
            self._check_z(z),
            nu=1
        )

    def dx_HII_dz(self, z):
        """Hydrogen ionization derivative with redshift."""

        return self._xHII(
            self._check_z(z),
            nu=1
        )

    def __call__(self, z):
        """Evaluate electron abundance."""

        return self.x_e(z)


# =========================================================
# CAMB background configuration
# =========================================================

def make_camb_parameters(cosmology):
    """
    Translate the cosmology into CAMB parameters.

    Massive neutrinos are disabled to match the current
    simplified matter-density convention.

    Astrophysical reionization is disabled because this
    package currently targets the cosmic Dark Ages.

    The analytical cosmology and CAMB both derive their
    radiation density from T_CMB0 and N_eff.

    Expansion-history consistency is verified by the
    cosmological regression tests.
    """

    import camb

    parameters = camb.set_params(
        H0=cosmology.H0,
        ombh2=cosmology.omega_b_h2,
        omch2=cosmology.omega_cdm_h2,
        omk=cosmology.Omega_k,
        YHe=cosmology.Y_He,
        TCMB=cosmology.T_CMB0,
        As=cosmology.A_s,
        ns=cosmology.n_s,
        mnu=0.0,
        num_massive_neutrinos=0,
        nnu=cosmology.N_eff
    )

    parameters.Reion.Reionization = False

    return parameters


# =========================================================
# Cached CAMB background
# =========================================================

@lru_cache(maxsize=8)
def _get_camb_background(cosmology):
    """Calculate and cache the CAMB background."""

    import camb

    parameters = make_camb_parameters(
        cosmology
    )

    return camb.get_background(
        parameters
    )


# =========================================================
# Cached ionization history
# =========================================================

@lru_cache(maxsize=16)
def _build_camb_history(
    cosmology,
    z_min,
    z_max,
    dz
):
    """Construct a reusable ionization interpolator."""

    n_intervals = max(
        1,
        int(
            np.ceil(
                (z_max - z_min) / dz
            )
        )
    )

    redshifts = np.linspace(
        z_min,
        z_max,
        n_intervals + 1
    )

    background = _get_camb_background(
        cosmology
    )

    electron_fraction = (
        background.get_background_redshift_evolution(
            redshifts,
            vars=["x_e"],
            format="array"
        )[:, 0]
    )

    return IonizationHistory(
        z=redshifts,
        x_e_samples=electron_fraction,
        source="CAMB"
    )


# =========================================================
# Public ionization interface
# =========================================================

def get_ionization_history(
    cosmology=None,
    config=None,
    z_min=0.0,
    z_max=None
):
    """
    Return a cached CAMB ionization history.

    By default, the history spans redshift zero through
    the physical initialization redshift.

    The interpolation domain is independent of the
    requested observational frequencies.
    """

    if cosmology is None:
        cosmology = Cosmology()

    if config is None:
        config = SolverConfig()

    if z_max is None:
        z_max = config.z_initial

    z_min = float(z_min)
    z_max = float(z_max)
    dz = float(config.ionization_dz)

    if not np.all(
        np.isfinite([z_min, z_max, dz])
    ):
        raise ValueError(
            "Non-finite ionization configuration."
        )

    if not 0 <= z_min < z_max:
        raise ValueError(
            "Require 0 <= z_min < z_max."
        )

    return _build_camb_history(
        cosmology,
        z_min,
        z_max,
        dz
    )


def clear_ionization_cache():
    """Clear cached ionization histories and backgrounds."""

    _build_camb_history.cache_clear()
    _get_camb_background.cache_clear()


def ionization_cache_info():
    """Return cache statistics."""

    return {
        "background": _get_camb_background.cache_info(),
        "history": _build_camb_history.cache_info()
    }
