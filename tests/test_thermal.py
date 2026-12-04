"""Scientific and numerical tests for thermal evolution."""

from dataclasses import replace

import numpy as np
import pytest

from py21cmsig import (
    Cosmology,
    SolverConfig,
    IonizationHistory,
    StandardThermalPhysics,
    get_ionization_history,
    solve_thermal_history,
    get_thermal_history,
    clear_thermal_cache,
    frequency_to_redshift,
)

from py21cmsig.constants import K_B

from py21cmsig.thermal import (
    adiabatic_rate,
    compton_rate,
    compton_rate_coefficient,
    volumetric_heating_to_temperature_rate,
)

from py21cmsig.ionization import (
    _get_camb_background,
)


# =========================================================
# Shared scientific fixtures
# =========================================================

@pytest.fixture(scope="module")
def cosmology():

    return Cosmology()


@pytest.fixture(scope="module")
def config():

    return SolverConfig.from_precision("standard")


@pytest.fixture(scope="module")
def ionization(cosmology, config):

    return get_ionization_history(
        cosmology,
        config
    )


@pytest.fixture(scope="module")
def physics(cosmology, ionization):

    return StandardThermalPhysics(
        cosmology,
        ionization
    )


@pytest.fixture(scope="module")
def history(cosmology, config):

    return get_thermal_history(
        cosmology,
        config
    )


# =========================================================
# Individual physical processes
# =========================================================

def test_adiabatic_cooling():

    T_k = 100.0
    H = 1e-15

    np.testing.assert_allclose(
        adiabatic_rate(T_k, H),
        -2e-13,
        rtol=1e-12,
        atol=0
    )


def test_compton_equilibrium():

    assert compton_rate(
        T_k=100,
        T_gamma=100,
        Gamma_C=1e-10
    ) == 0


def test_compton_heating():

    assert compton_rate(
        T_k=50,
        T_gamma=100,
        Gamma_C=1e-10
    ) > 0


def test_compton_cooling():

    assert compton_rate(
        T_k=150,
        T_gamma=100,
        Gamma_C=1e-10
    ) < 0


def test_zero_electron_compton_coupling():

    assert compton_rate_coefficient(
        T_gamma=100,
        x_e=0,
        f_He=0.08
    ) == 0


def test_compton_temperature_scaling():

    gamma1 = compton_rate_coefficient(
        T_gamma=100,
        x_e=0.01,
        f_He=0.08
    )

    gamma2 = compton_rate_coefficient(
        T_gamma=200,
        x_e=0.01,
        f_He=0.08
    )

    np.testing.assert_allclose(
        gamma2 / gamma1,
        16.0,
        rtol=1e-12
    )


def test_volumetric_heating_conversion():

    n = 2.0

    # Energy deposition sufficient to raise
    # the gas temperature by 1 K per second.
    heating = 1.5 * n * K_B

    np.testing.assert_allclose(
        volumetric_heating_to_temperature_rate(
            heating,
            n
        ),
        1.0,
        rtol=1e-12
    )


# =========================================================
# Redshift transformation and Jacobian
# =========================================================

def test_redshift_time_conversion(
    cosmology,
    physics
):

    z = np.array([20, 50, 100, 500])

    T_k = cosmology.T_CMB(z) * 0.8

    expected = (
        physics.dT_dt(z, T_k)
        * cosmology.dt_dz(z)
    )

    np.testing.assert_allclose(
        physics.dT_dz(z, T_k),
        expected,
        rtol=1e-12,
        atol=1e-12
    )


def test_analytic_jacobian(physics):

    T_k = 100.0
    step = 1e-3

    for z in [20, 50, 100, 500, 1000]:

        numerical = (
            physics.dT_dz(z, T_k + step)
            - physics.dT_dz(z, T_k - step)
        ) / (2 * step)

        analytical = physics.jacobian(z)

        np.testing.assert_allclose(
            analytical,
            numerical,
            rtol=1e-7,
            atol=1e-10
        )


# =========================================================
# Exact analytic limiting case
# =========================================================

def test_exact_adiabatic_solution(cosmology):

    config = SolverConfig.from_precision(
        "reference"
    )

    z_initial = config.z_initial

    ionization = IonizationHistory(
        z=[0, z_initial],
        x_e_samples=[0, 0],
        x_HII_samples=[0, 0],
        source="Analytic adiabatic test"
    )

    T_initial = 3000.0

    history = solve_thermal_history(
        cosmology=cosmology,
        config=config,
        ionization=ionization,
        T_initial=T_initial
    )

    z = np.linspace(
        0,
        z_initial,
        1000
    )

    exact = T_initial * (
        (1 + z) / (1 + z_initial)
    )**2

    np.testing.assert_allclose(
        history.T_k(z),
        exact,
        rtol=1e-8,
        atol=1e-10
    )


# =========================================================
# Physical thermal history
# =========================================================

def test_initial_condition(
    cosmology,
    config,
    history
):

    np.testing.assert_allclose(
        history.T_k(config.z_initial),
        cosmology.T_CMB(config.z_initial),
        rtol=1e-12
    )


def test_positive_finite_temperature(history):

    z = np.linspace(
        history.z_min,
        history.z_max,
        2000
    )

    temperature = history.T_k(z)

    assert np.all(np.isfinite(temperature))
    assert np.all(temperature > 0)


def test_late_time_thermal_decoupling(
    cosmology,
    history
):

    assert (
        history.T_k(20)
        < cosmology.T_CMB(20)
    )


def test_compton_coupling_evolution(physics):

    assert physics.coupling_strength(20) < 1

    assert physics.coupling_strength(1000) > 1


# =========================================================
# Numerical domain and evaluation
# =========================================================

def test_no_extrapolation(history):

    with pytest.raises(ValueError):

        history.T_k(history.z_max + 1)

    with pytest.raises(ValueError):

        history.T_k(history.z_min - 1)


def test_observational_band_independence(history):

    band1 = np.linspace(2, 50, 97)
    band2 = np.linspace(10, 30, 41)

    T1 = history.T_k(
        frequency_to_redshift(band1)
    )

    T2 = history.T_k(
        frequency_to_redshift(band2)
    )

    np.testing.assert_allclose(
        T1[16:57],
        T2,
        rtol=1e-12,
        atol=1e-12
    )


def test_multidimensional_evaluation(history):

    z = np.array([
        [20, 50],
        [100, 200]
    ])

    temperature = history.T_k(z)

    assert temperature.shape == z.shape

    np.testing.assert_allclose(
        temperature.ravel(),
        history.T_k(z.ravel())
    )


# =========================================================
# Independent CAMB comparison
# =========================================================

def test_camb_temperature_consistency(
    cosmology,
    history
):

    frequencies = np.linspace(
        1.5,
        50,
        971
    )

    z = frequency_to_redshift(
        frequencies
    )

    background = _get_camb_background(
        cosmology
    )

    T_camb = (
        background.get_background_redshift_evolution(
            z,
            vars=["T_b"],
            format="array"
        )[:, 0]
    )

    T_model = history.T_k(z)

    # Fractional gas-temperature tolerance.
    # Allows small differences in physical
    # constants and recombination assumptions.
    np.testing.assert_allclose(
        T_model,
        T_camb,
        rtol=2e-5,
        atol=0
    )


# =========================================================
# Numerical convergence
# =========================================================

@pytest.mark.parametrize(
    "precision, tolerance_K",
    [
        ("fast", 3e-3),
        ("standard", 3e-4),
        ("high", 1e-5),
    ]
)
def test_precision_convergence(
    cosmology,
    precision,
    tolerance_K
):

    z = frequency_to_redshift(
        np.linspace(1.5, 50, 971)
    )

    reference = get_thermal_history(
        cosmology,
        SolverConfig.from_precision("reference")
    )

    candidate = get_thermal_history(
        cosmology,
        SolverConfig.from_precision(precision)
    )

    maximum_error = np.max(
        np.abs(
            candidate.T_k(z)
            - reference.T_k(z)
        )
    )

    assert maximum_error <= tolerance_K


# =========================================================
# Cache consistency
# =========================================================

def test_thermal_cache(cosmology, config):

    clear_thermal_cache()

    first = get_thermal_history(
        cosmology,
        config
    )

    second = get_thermal_history(
        cosmology,
        config
    )

    assert first is second


def test_thermal_cache_cosmology_change(
    cosmology,
    config
):

    first = get_thermal_history(
        cosmology,
        config
    )

    alternative = replace(
        cosmology,
        omega_b_h2=0.024
    )

    second = get_thermal_history(
        alternative,
        config
    )

    assert first is not second


def test_thermal_cache_precision_change(
    cosmology,
    config
):

    first = get_thermal_history(
        cosmology,
        config
    )

    second = get_thermal_history(
        cosmology,
        SolverConfig.from_precision("high")
    )

    assert first is not second
