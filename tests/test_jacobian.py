"""Numerical convergence tests for the thermal Jacobian."""

import numpy as np

from py21cmsig import (
    Cosmology,
    SolverConfig,
    get_ionization_history,
    solve_thermal_history,
    frequency_to_redshift,
)


def test_jacobian_convergence():

    cosmology = Cosmology()

    config = SolverConfig.from_precision(
        "reference"
    )

    ionization = get_ionization_history(
        cosmology,
        config
    )

    frequencies = np.linspace(
        1.5,
        50,
        971
    )

    redshifts = frequency_to_redshift(
        frequencies
    )

    analytical = solve_thermal_history(
        cosmology=cosmology,
        config=config,
        ionization=ionization,
        use_jacobian=True
    )

    numerical = solve_thermal_history(
        cosmology=cosmology,
        config=config,
        ionization=ionization,
        use_jacobian=False
    )

    difference = (
        analytical.T_k(redshifts)
        - numerical.T_k(redshifts)
    )

    maximum_error = np.max(
        np.abs(difference)
    )

    # Require agreement within 1 microkelvin
    # in the gas kinetic temperature.

    assert maximum_error <= 1e-6, (
        f"Jacobian implementations disagree by "
        f"{maximum_error:.10e} K"
    )
