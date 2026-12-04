"""Scientific tests for atomic collision rates and spin coupling."""

import numpy as np
import pytest

from py21cmsig import (
    Cosmology,
    CollisionRates,
    CollisionTemperatureError,
    CollisionalCoupling,
    spin_temperature,
)

from py21cmsig.constants import (
    T_STAR,
    A_10,
)


SPECIES = ["HH", "eH", "pH"]

METHODS = ["log_pchip", "cubic"]


# =========================================================
# Published atomic data
# =========================================================

@pytest.mark.parametrize(
    "species, temperature, expected",
    [
        ("HH", 1, 1.38e-13),
        ("HH", 100, 1.19e-10),
        ("HH", 10000, 7.87e-10),
        ("eH", 1, 2.39e-10),
        ("eH", 100, 2.26e-9),
        ("eH", 20000, 8.11e-9),
        ("pH", 1, 4.028e-10),
        ("pH", 100, 3.379e-10),
        ("pH", 20000, 2.201e-9),
    ]
)
def test_published_reference_values(
    species,
    temperature,
    expected
):

    rates = CollisionRates()

    np.testing.assert_allclose(
        rates.evaluate(species, temperature),
        expected,
        rtol=1e-12,
        atol=0
    )


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("method", METHODS)
def test_all_table_entries(species, method):

    rates = CollisionRates(method=method)

    temperature, coefficient = rates.table(
        species
    )

    np.testing.assert_allclose(
        rates.evaluate(species, temperature),
        coefficient,
        rtol=1e-12,
        atol=0
    )


# =========================================================
# Interpolation behavior
# =========================================================

@pytest.mark.parametrize("species", SPECIES)
def test_pchip_positive(species):

    rates = CollisionRates()

    T_min, T_max = rates.bounds(species)

    T = np.geomspace(
        T_min,
        T_max,
        10000
    )

    result = rates.evaluate(species, T)

    assert np.all(np.isfinite(result))

    assert np.all(result > 0)


@pytest.mark.parametrize("species", SPECIES)
def test_pchip_no_local_overshoot(species):

    rates = CollisionRates()

    T, kappa = rates.table(species)

    for i in range(len(T) - 1):

        samples = np.geomspace(
            T[i],
            T[i+1],
            100
        )

        result = rates.evaluate(
            species,
            samples
        )

        lower = min(
            kappa[i],
            kappa[i+1]
        )

        upper = max(
            kappa[i],
            kappa[i+1]
        )

        assert np.all(
            result >= lower * (1 - 1e-12)
        )

        assert np.all(
            result <= upper * (1 + 1e-12)
        )


# =========================================================
# Strict temperature bounds
# =========================================================

@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("method", METHODS)
def test_temperature_bounds(species, method):

    rates = CollisionRates(method=method)

    T_min, T_max = rates.bounds(species)

    for invalid in [
        T_min - 0.001,
        T_max + 0.001,
        0,
        -1,
        np.nan,
        np.inf,
        -np.inf
    ]:

        with pytest.raises(
            CollisionTemperatureError
        ):

            rates.evaluate(
                species,
                invalid
            )

    assert rates.evaluate(
        species,
        T_min
    ) > 0

    assert rates.evaluate(
        species,
        T_max
    ) > 0


def test_array_with_invalid_temperature():

    rates = CollisionRates()

    with pytest.raises(CollisionTemperatureError):

        rates.HH(
            [10, 100, 1000, 10001]
        )


def test_no_artificial_6200_K_cutoff():

    rates = CollisionRates()

    for species in SPECIES:

        assert rates.evaluate(
            species,
            6500
        ) > 0


def test_independent_species_domains():

    rates = CollisionRates()

    assert rates.eH(15000) > 0

    assert rates.pH(15000) > 0

    with pytest.raises(CollisionTemperatureError):

        rates.HH(15000)


def test_invalid_interpolation_method():

    with pytest.raises(ValueError):

        CollisionRates(
            method="unsupported"
        )


# =========================================================
# Spin temperature analytic limits
# =========================================================

def test_radiative_equilibrium():

    result = spin_temperature(
        T_k=10,
        T_radio=100,
        x_c=0
    )

    np.testing.assert_allclose(
        result,
        100,
        rtol=1e-12,
        atol=0
    )


def test_strong_collisional_coupling():

    result = spin_temperature(
        T_k=10,
        T_radio=100,
        x_c=1e12
    )

    np.testing.assert_allclose(
        result,
        10,
        rtol=1e-10,
        atol=0
    )


def test_equal_temperatures():

    result = spin_temperature(
        T_k=100,
        T_radio=100,
        x_c=np.geomspace(
            1e-10,
            1e10,
            100
        )
    )

    np.testing.assert_allclose(
        result,
        100,
        rtol=1e-12,
        atol=0
    )


def test_strong_lyman_alpha_coupling():

    result = spin_temperature(
        T_k=10,
        T_radio=100,
        x_c=1,
        x_alpha=1e12,
        T_color=20
    )

    np.testing.assert_allclose(
        result,
        20,
        rtol=1e-10,
        atol=0
    )


def test_spin_temperature_bounds():

    T_k = np.array([
        10, 100, 200
    ])

    T_radio = 100

    T_s = spin_temperature(
        T_k=T_k,
        T_radio=T_radio,
        x_c=2
    )

    assert np.all(
        T_s >= np.minimum(T_k, T_radio)
    )

    assert np.all(
        T_s <= np.maximum(T_k, T_radio)
    )


# =========================================================
# Individual physical collision contributions
# =========================================================

def test_neutral_gas():

    coupling = CollisionalCoupling()

    result = coupling.evaluate(
        redshift=50,
        T_k=100,
        T_radio=140,
        x_e=0,
        x_HII=0
    )

    assert result.C10_eH == 0

    assert result.C10_pH == 0

    assert result.C10_HH > 0


def test_proton_electron_distinction():

    cosmology = Cosmology()

    coupling = CollisionalCoupling(
        cosmology=cosmology
    )

    result = coupling.evaluate(
        redshift=100,
        T_k=100,
        T_radio=275,
        x_e=0.15,
        x_HII=0.10
    )

    n_H = cosmology.n_H(100)

    np.testing.assert_allclose(
        result.C10_eH,
        0.15 * n_H * 2.26e-9,
        rtol=1e-12,
        atol=0
    )

    np.testing.assert_allclose(
        result.C10_pH,
        0.10 * n_H * 3.379e-10,
        rtol=1e-12,
        atol=0
    )


def test_collisional_coupling_normalization():

    cosmology = Cosmology()

    coupling = CollisionalCoupling(
        cosmology=cosmology
    )

    result = coupling.evaluate(
        redshift=50,
        T_k=100,
        T_radio=140,
        x_e=0,
        x_HII=0
    )

    expected = (
        cosmology.n_H(50)
        * 1.19e-10
        * T_STAR
        / (A_10 * 140)
    )

    np.testing.assert_allclose(
        result.x_c,
        expected,
        rtol=1e-12,
        atol=0
    )


def test_disable_proton_collisions():

    coupling = CollisionalCoupling(
        include_protons=False
    )

    result = coupling.evaluate(
        redshift=50,
        T_k=100,
        T_radio=140,
        x_e=0.01,
        x_HII=0.01
    )

    assert result.C10_pH == 0

    assert result.x_c_pH == 0


def test_radio_background_scaling():

    coupling = CollisionalCoupling()

    inputs = {
        "redshift": 50,
        "T_k": 100,
        "x_e": 0.01,
        "x_HII": 0.01
    }

    first = coupling.evaluate(
        T_radio=100,
        **inputs
    )

    second = coupling.evaluate(
        T_radio=200,
        **inputs
    )

    np.testing.assert_allclose(
        first.x_c / second.x_c,
        2.0,
        rtol=1e-12,
        atol=0
    )


def test_vectorized_evaluation():

    coupling = CollisionalCoupling()

    result = coupling.evaluate(
        redshift=[20, 50, 100],
        T_k=[10, 50, 150],
        T_radio=[57, 139, 275],
        x_e=0.001,
        x_HII=0.001
    )

    assert result.T_s.shape == (3,)

    assert result.x_c.shape == (3,)


def test_complete_coupling_rejects_extrapolation():

    coupling = CollisionalCoupling()

    with pytest.raises(CollisionTemperatureError):

        coupling.evaluate(
            redshift=50,
            T_k=15000,
            T_radio=140,
            x_e=0.01,
            x_HII=0.01
        )
