"""Adaptive numerical evolution and thermal histories."""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np

from scipy.integrate import solve_ivp

from .cosmology import Cosmology
from .configuration import SolverConfig

from .ionization import (
    IonizationHistory,
    get_ionization_history,
)

from .thermal import StandardThermalPhysics


# =========================================================
# Thermal history result
# =========================================================

@dataclass(frozen=True, slots=True, eq=False)
class ThermalHistory:
    """
    Continuous kinetic temperature history.

    Evaluations outside the integrated redshift domain
    are explicitly prohibited.
    """

    z_initial: float

    z_final: float

    T_initial: float

    method: str

    nfev: int

    njev: int

    nlu: int

    n_steps: int

    _solution: Callable = field(
        repr=False
    )

    @property
    def z_min(self):
        return self.z_final

    @property
    def z_max(self):
        return self.z_initial

    def T_k(self, z):
        """Evaluate kinetic temperature [K]."""

        z = np.asarray(
            z,
            dtype=float
        )

        if not np.all(np.isfinite(z)):
            raise ValueError(
                "Requested redshift must be finite."
            )

        if np.any(
            (z < self.z_min)
            | (z > self.z_max)
        ):
            raise ValueError(
                "Redshift outside integrated thermal domain "
                f"[{self.z_min}, {self.z_max}]."
            )

        # Flatten before passing into SciPy and restore
        # the original input shape afterwards.

        values = self._solution(
            z.reshape(-1)
        )[0].reshape(z.shape)

        if (
            not np.all(np.isfinite(values))
            or np.any(values <= 0)
        ):
            raise RuntimeError(
                "Invalid kinetic temperature returned."
            )

        if z.ndim == 0:
            return float(values)

        return values

    def __call__(self, z):
        return self.T_k(z)


# =========================================================
# Standard thermal integration
# =========================================================

def solve_thermal_history(
    cosmology=None,
    config=None,
    ionization=None,
    z_final=0.0,
    T_initial=None,
    use_jacobian=True
):
    """
    Integrate the standard thermal evolution equations.

    Integration begins at the physical initialization
    redshift specified by SolverConfig, independently
    of requested observational frequencies.

    Parameters
    ----------
    cosmology : Cosmology
        Background cosmological configuration.

    config : SolverConfig
        Numerical integration configuration.

    ionization : IonizationHistory or None
        Optional externally supplied ionization history.

    z_final : float
        Final integration redshift.

    T_initial : float or None
        Initial gas temperature [K].

        Defaults to thermal equilibrium with the CMB.

    use_jacobian : bool
        Supply the analytic Jacobian when supported.
    """

    if cosmology is None:
        cosmology = Cosmology()

    if config is None:
        config = SolverConfig()

    z_initial = config.z_initial

    z_final = float(z_final)

    if not np.isfinite(z_final):
        raise ValueError(
            "Final redshift must be finite."
        )

    if not 0 <= z_final < z_initial:
        raise ValueError(
            "Require 0 <= z_final < z_initial."
        )

    if ionization is None:

        ionization = get_ionization_history(
            cosmology=cosmology,
            config=config
        )

    if (
        ionization.z_min > z_final
        or ionization.z_max < z_initial
    ):
        raise ValueError(
            "Ionization history does not cover "
            "the complete integration domain."
        )

    if T_initial is None:

        T_initial = float(
            cosmology.T_CMB(z_initial)
        )

    T_initial = float(T_initial)

    if (
        not np.isfinite(T_initial)
        or T_initial <= 0
    ):
        raise ValueError(
            "Initial temperature must be positive and finite."
        )

    physics = StandardThermalPhysics(
        cosmology=cosmology,
        ionization=ionization
    )

    options = {
        "method": config.method,
        "rtol": config.rtol,
        "atol": config.atol,
        "dense_output": True
    }

    if (
        use_jacobian
        and config.method in {
            "Radau",
            "BDF",
            "LSODA"
        }
    ):
        options["jac"] = physics.ode_jacobian

    solution = solve_ivp(
        physics.rhs,
        t_span=(z_initial, z_final),
        y0=[T_initial],
        **options
    )

    if not solution.success:

        raise RuntimeError(
            "Thermal integration failed: "
            + solution.message
        )

    if solution.sol is None:

        raise RuntimeError(
            "Thermal integration returned no dense solution."
        )

    if (
        not np.all(np.isfinite(solution.y))
        or np.any(solution.y <= 0)
    ):
        raise RuntimeError(
            "Invalid integrated kinetic temperature."
        )

    return ThermalHistory(
        z_initial=z_initial,
        z_final=z_final,
        T_initial=T_initial,
        method=config.method,
        nfev=solution.nfev,
        njev=solution.njev,
        nlu=solution.nlu,
        n_steps=len(solution.t) - 1,
        _solution=solution.sol
    )


# =========================================================
# Cached standard thermal histories
# =========================================================

@lru_cache(maxsize=16)
def _get_cached_thermal_history(
    cosmology,
    config,
    z_final
):
    """Cache deterministic standard thermal solutions."""

    return solve_thermal_history(
        cosmology=cosmology,
        config=config,
        z_final=z_final
    )


def get_thermal_history(
    cosmology=None,
    config=None,
    z_final=0.0
):
    """Return a cached standard thermal history."""

    if cosmology is None:
        cosmology = Cosmology()

    if config is None:
        config = SolverConfig()

    return _get_cached_thermal_history(
        cosmology,
        config,
        float(z_final)
    )


def clear_thermal_cache():
    """Clear cached standard thermal histories."""

    _get_cached_thermal_history.cache_clear()


def thermal_cache_info():
    """Return thermal history cache statistics."""

    return _get_cached_thermal_history.cache_info()
