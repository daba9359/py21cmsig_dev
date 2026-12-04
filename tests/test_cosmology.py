"""Physical and numerical tests for the cosmological background."""

from dataclasses import replace

import numpy as np
import pytest

from py21cmsig import Cosmology

from py21cmsig.constants import (
    RADIATION_CONSTANT,
    NEUTRINO_RADIATION_FACTOR,
    MPC_CM,
    KM_CM,
)

from py21cmsig.ionization import (
    _get_camb_background,
)


def test_radiation_constant():

    np.testing.assert_allclose(
        RADIATION_CONSTANT,
        7.56573325e-15,
        rtol=1e-6,
        atol=0
    )


def test_density_closure():

    c = Cosmology()

    total = (
        c.Omega_m
        + c.Omega_r
        + c.Omega_lambda
        + c.Omega_k
    )

    np.testing.assert_allclose(
        total,
        1.0,
        rtol=0,
        atol=1e-14
    )


def test_hubble_normalization():

    c = Cosmology()

    np.testing.assert_allclose(
        c.H(0),
        c.H0_s,
        rtol=1e-12,
        atol=0
    )


def test_neutrino_density():

    c = Cosmology()

    expected = (
        NEUTRINO_RADIATION_FACTOR
        * c.N_eff
        * c.Omega_gamma
    )

    np.testing.assert_allclose(
        c.Omega_neutrino,
        expected,
        rtol=1e-12,
        atol=0
    )


def test_zero_neutrino_density():

    c = Cosmology(N_eff=0)

    assert c.Omega_neutrino == 0

    np.testing.assert_allclose(
        c.Omega_r,
        c.Omega_gamma,
        rtol=1e-12,
        atol=0
    )


def test_invalid_neutrino_density():

    with pytest.raises(ValueError):

        Cosmology(N_eff=-1)


def test_radiation_temperature_scaling():

    c1 = Cosmology()

    c2 = replace(
        c1,
        T_CMB0=c1.T_CMB0 * 2
    )

    np.testing.assert_allclose(
        c2.Omega_r / c1.Omega_r,
        16.0,
        rtol=1e-12,
        atol=0
    )


def test_radiation_hubble_scaling():

    c1 = Cosmology()

    c2 = replace(
        c1,
        H0=c1.H0 * 2
    )

    np.testing.assert_allclose(
        c2.Omega_r / c1.Omega_r,
        0.25,
        rtol=1e-12,
        atol=0
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"H0": 72.0},
        {"omega_m_h2": 0.150},
        {"omega_b_h2": 0.024},
        {"N_eff": 4.0},
        {"T_CMB0": 2.75},
        {"Omega_k": 0.01},
    ]
)
def test_camb_expansion_consistency(parameters):

    c = Cosmology(**parameters)

    background = _get_camb_background(c)

    z = np.linspace(
        0,
        2000,
        2001
    )

    H_camb = (
        background.hubble_parameter(z)
        * KM_CM
        / MPC_CM
    )

    np.testing.assert_allclose(
        c.H(z),
        H_camb,
        rtol=1e-6,
        atol=0
    )
