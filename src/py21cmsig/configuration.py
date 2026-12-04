"""Numerical settings for cosmological calculations."""

from dataclasses import dataclass, replace

import math

from .constants import NU_21_MHZ


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """
    Numerical configuration for thermal evolution.

    initial_frequency is independent of the requested
    observational frequencies.
    """

    initial_frequency: float = 1.0

    method: str = "Radau"

    rtol: float = 1e-6
    atol: float = 1e-7

    ionization_dz: float = 5.0

    def __post_init__(self):

        values = (
            self.initial_frequency,
            self.rtol,
            self.atol,
            self.ionization_dz,
        )

        if not all(
            math.isfinite(v) for v in values
        ):
            raise ValueError(
                "Solver parameters must be finite."
            )

        if not (
            0 < self.initial_frequency < NU_21_MHZ
        ):
            raise ValueError(
                "Invalid initialization frequency."
            )

        if self.rtol <= 0 or self.atol <= 0:
            raise ValueError(
                "Solver tolerances must be positive."
            )

        if self.ionization_dz <= 0:
            raise ValueError(
                "Ionization spacing must be positive."
            )

        supported_methods = {
            "RK23",
            "RK45",
            "DOP853",
            "Radau",
            "BDF",
            "LSODA",
        }

        if self.method not in supported_methods:
            raise ValueError(
                f"Unsupported solver: {self.method}"
            )

    @property
    def z_initial(self):
        """Physical initialization redshift."""

        return (
            NU_21_MHZ / self.initial_frequency
            - 1
        )

    @classmethod
    def from_precision(cls, precision="standard", **overrides):
        """
        Construct a configuration from a precision profile.

        Profiles were tested on the fiducial legacy
        calculation over 1.5--50 MHz.
        """

        profiles = {
            "fast": {
                "rtol": 1e-5,
                "atol": 1e-6,
                "ionization_dz": 10.0,
            },
            "standard": {
                "rtol": 1e-6,
                "atol": 1e-7,
                "ionization_dz": 5.0,
            },
            "high": {
                "rtol": 1e-8,
                "atol": 1e-9,
                "ionization_dz": 1.0,
            },
            "reference": {
                "rtol": 1e-10,
                "atol": 1e-11,
                "ionization_dz": 0.05,
            },
        }

        precision = precision.lower()

        if precision not in profiles:

            raise ValueError(
                f"Unknown precision profile: {precision}. "
                f"Choose from {list(profiles)}."
            )

        settings = {
            **profiles[precision],
            **overrides,
        }

        return cls(**settings)

    def with_settings(self, **changes):
        """Return a modified immutable configuration."""

        return replace(self, **changes)
