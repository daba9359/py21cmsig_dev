"""Tests for cosmological ionization histories."""

import numpy as np
import pytest

from py21cmsig import (
    Cosmology,
    SolverConfig,
    IonizationHistory,
    get_ionization_history,
    clear_ionization_cache,
)


def test_interpolation():

    z = [0, 100, 200]
    xe = [0.001, 0.01, 0.1]

    history = IonizationHistory(
        z,
        xe
    )

    np.testing.assert_allclose(
        history.x_e(z),
        xe
    )


def test_hydrogen_and_electron_distinction():

    history = IonizationHistory(
        z=[1000, 2000],
        x_e_samples=[0.8, 1.15],
        x_HII_samples=[0.8, 1.0]
    )

    assert history.x_e(2000) > 1

    assert history.x_HII(2000) == 1

    assert history.x_HI(2000) == 0

    assert not history.hydrogen_approximation


def test_approximate_hydrogen_fraction():

    history = IonizationHistory(
        z=[1000, 2000],
        x_e_samples=[0.8, 1.15]
    )

    assert history.hydrogen_approximation

    np.testing.assert_allclose(
        history.x_HI([1000, 2000]),
        [0.2, 0.0]
    )


def test_invalid_redshift():

    history = IonizationHistory(
        [0, 100],
        [0.001, 0.01]
    )

    with pytest.raises(ValueError):

        history.x_e(101)

    with pytest.raises(ValueError):

        history.x_e(-1)


def test_duplicate_redshift():

    with pytest.raises(ValueError):

        IonizationHistory(
            [0, 100, 100],
            [0.001, 0.01, 0.02]
        )


def test_negative_electron_fraction():

    with pytest.raises(ValueError):

        IonizationHistory(
            [0, 100],
            [-0.1, 0.1]
        )


def test_derivative():

    history = IonizationHistory(
        [0, 1, 2],
        [0.0, 0.1, 0.2]
    )

    np.testing.assert_allclose(
        history.dx_e_dz(
            [0.5, 1.0, 1.5]
        ),
        0.1
    )


def test_cached_history():

    clear_ionization_cache()

    cosmology = Cosmology()
    config = SolverConfig()

    first = get_ionization_history(
        cosmology,
        config
    )

    second = get_ionization_history(
        cosmology,
        config
    )

    assert first is second


def test_different_interpolation_resolution():

    cosmology = Cosmology()

    standard = get_ionization_history(
        cosmology,
        SolverConfig.from_precision("standard")
    )

    high = get_ionization_history(
        cosmology,
        SolverConfig.from_precision("high")
    )

    assert high is not standard

    assert high.n_samples > standard.n_samples


def test_camb_physical_bounds():

    history = get_ionization_history()

    z = np.linspace(
        history.z_min,
        history.z_max,
        1000
    )

    assert np.all(
        np.isfinite(history.x_e(z))
    )

    assert np.all(
        history.x_e(z) >= 0
    )

    assert np.all(
        history.x_HI(z) >= 0
    )

    assert np.all(
        history.x_HI(z) <= 1
    )
