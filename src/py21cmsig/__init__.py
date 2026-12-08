"""Global 21-cm cosmological signal modeling."""

from .cosmology import (
    Cosmology,
    frequency_to_redshift,
    redshift_to_frequency,
)

from .configuration import SolverConfig

from .ionization import (
    IonizationHistory,
    get_ionization_history,
    clear_ionization_cache,
    ionization_cache_info,
)

from .thermal import StandardThermalPhysics

from .solver import (
    ThermalHistory,
    solve_thermal_history,
    get_thermal_history,
    clear_thermal_cache,
    thermal_cache_info,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "Cosmology",
    "SolverConfig",
    "frequency_to_redshift",
    "redshift_to_frequency",
    "IonizationHistory",
    "get_ionization_history",
    "clear_ionization_cache",
    "ionization_cache_info",
    "StandardThermalPhysics",
    "ThermalHistory",
    "solve_thermal_history",
    "get_thermal_history",
    "clear_thermal_cache",
    "thermal_cache_info",
]


from .coupling import (
    CollisionRates,
    CollisionTemperatureError,
    CollisionalCoupling,
    CouplingResult,
    spin_temperature,
)

__all__ += [
    "CollisionRates",
    "CollisionTemperatureError",
    "CollisionalCoupling",
    "CouplingResult",
    "spin_temperature",
]


from .radiative_transfer import (
    optical_depth,
    effective_optical_depth,
    brightness_from_tau,
    RadiativeTransfer,
    RadiativeTransferResult,
)

__all__ += [
    "optical_depth",
    "effective_optical_depth",
    "brightness_from_tau",
    "RadiativeTransfer",
    "RadiativeTransferResult",
]


from .spin_solver import (
    SpinSolverConfig,
    SpinEquilibriumResult,
    SpinConvergenceError,
    escape_probability,
    solve_spin_equilibrium,
)

__all__ += [
    "SpinSolverConfig",
    "SpinEquilibriumResult",
    "SpinConvergenceError",
    "escape_probability",
    "solve_spin_equilibrium",
]


from .results import SignalResult

__all__ += [
    "SignalResult",
]


from .models.base import BaseSignalModel

__all__ += [
    "BaseSignalModel",
]


from .models.lcdm import LambdaCDM

__all__ += [
    "LambdaCDM",
]
