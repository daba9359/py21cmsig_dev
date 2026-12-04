"""Scientific tests for global 21-cm radiative transfer."""

import numpy as np
import pytest

from py21cmsig import (
    Cosmology,
    optical_depth,
    effective_optical_depth,
    brightness_from_tau,
    RadiativeTransfer,
)

from py21cmsig.constants import (
    H_PLANCK,
    C_LIGHT,
    K_B,
    NU_21_HZ,
    A_10,
)


# =========================================================
# Physical optical depth
# =========================================================

def test_physical_optical_depth():

    cosmology = Cosmology()

    z = 100.0
    T_s = 200.0
    x_HI = 0.9

    # Furlanetto, Oh & Briggs (2006), Eq. (15).

    expected = (
        3
        * H_PLANCK
        * C_LIGHT**3
        * A_10
        * cosmology.n_H(z)
        * x_HI
        / (
            32
            * np.pi
            * K_B
            * NU_21_HZ**2
            * T_s
            * cosmology.H(z)
        )
    )

    np.testing.assert_allclose(
        optical_depth(
            z,
            T_s,
            x_HI,
            cosmology
        ),
        expected,
        rtol=1e-12,
        atol=0
    )


def test_zero_neutral_hydrogen():

    assert optical_depth(
        50,
        100,
        0
    ) == 0


def test_neutral_fraction_scaling():

    tau1 = optical_depth(
        50,
        100,
        0.25
    )

    tau2 = optical_depth(
        50,
        100,
        0.50
    )

    np.testing.assert_allclose(
        tau2 / tau1,
        2.0,
        rtol=1e-12,
        atol=0
    )


def test_spin_temperature_scaling():

    tau1 = optical_depth(
        50,
        100,
        1
    )

    tau2 = optical_depth(
        50,
        200,
        1
    )

    np.testing.assert_allclose(
        tau1 / tau2,
        2.0,
        rtol=1e-12,
        atol=0
    )


# =========================================================
# Radiative transfer limiting cases
# =========================================================

def test_zero_optical_depth():

    assert brightness_from_tau(
        50,
        100,
        200,
        0
    ) == 0


def test_zero_temperature_contrast():

    assert brightness_from_tau(
        50,
        100,
        100,
        1
    ) == 0


def test_absorption():

    assert brightness_from_tau(
        50,
        100,
        200,
        0.1
    ) < 0


def test_emission():

    assert brightness_from_tau(
        50,
        200,
        100,
        0.1
    ) > 0


def test_optically_thin_limit():

    exact = brightness_from_tau(
        50,
        100,
        200,
        1e-10
    )

    thin = brightness_from_tau(
        50,
        100,
        200,
        1e-10,
        optically_thin=True
    )

    np.testing.assert_allclose(
        exact,
        thin,
        rtol=1e-9,
        atol=0
    )


def test_extremely_small_optical_depth():

    # Verify stable evaluation even when ordinary
    # 1-exp(-tau) would lose numerical precision.

    tau = 1e-20

    expected = -100 * tau / 51

    result = brightness_from_tau(
        50,
        100,
        200,
        tau
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=0
    )


def test_optically_thick_limit():

    expected = (
        (100 - 200) / 51
    )

    result = brightness_from_tau(
        50,
        100,
        200,
        1000
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=0
    )


@pytest.mark.parametrize(
    "T_s,T_radio",
    [
        (100, 200),
        (200, 100)
    ]
)
def test_finite_optical_depth_saturation(
    T_s,
    T_radio
):

    tau = np.geomspace(
        1e-10,
        100,
        1000
    )

    exact = brightness_from_tau(
        50,
        T_s,
        T_radio,
        tau
    )

    thin = brightness_from_tau(
        50,
        T_s,
        T_radio,
        tau,
        optically_thin=True
    )

    assert np.all(
        np.abs(exact)
        <= np.abs(thin) * (1 + 1e-12)
    )


# =========================================================
# Conventional literature normalization
# =========================================================

def test_conventional_27_mK_normalization():

    cosmology = Cosmology(
        omega_b_h2=0.023,
        omega_m_h2=0.15
    )

    transfer = RadiativeTransfer(
        cosmology
    )

    result = transfer.evaluate(
        redshift=9,
        T_s=200,
        T_radio=100,
        x_HI=1
    )

    np.testing.assert_allclose(
        result.dTb_thin,
        0.027 * 0.5,
        rtol=1e-12,
        atol=0
    )


def test_effective_optical_depth():

    cosmology = Cosmology(
        omega_b_h2=0.023,
        omega_m_h2=0.15
    )

    expected = 0.027 * 10 / 200

    result = effective_optical_depth(
        9,
        200,
        1,
        cosmology
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=0
    )


# =========================================================
# Input validation
# =========================================================

@pytest.mark.parametrize(
    "inputs",
    [
        (-1, 100, 1),
        (50, 0, 1),
        (50, -10, 1),
        (50, 100, -0.1),
        (50, 100, 1.1),
        (np.nan, 100, 1),
        (50, np.inf, 1)
    ]
)
def test_invalid_optical_depth_inputs(inputs):

    with pytest.raises(ValueError):

        optical_depth(*inputs)


@pytest.mark.parametrize(
    "inputs",
    [
        (50, 100, 0, 0.1),
        (50, 100, -1, 0.1),
        (50, 100, 200, -0.1),
        (50, 100, 200, np.nan)
    ]
)
def test_invalid_brightness_inputs(inputs):

    with pytest.raises(ValueError):

        brightness_from_tau(*inputs)


# =========================================================
# Complete interface
# =========================================================

def test_vectorized_transfer():

    transfer = RadiativeTransfer()

    result = transfer.evaluate(
        redshift=[20, 50, 100],
        T_s=[30, 100, 200],
        T_radio=[57, 139, 275],
        x_HI=1
    )

    assert result.tau_21.shape == (3,)

    assert result.dTb_direct.shape == (3,)

    assert result.dTb_direct_thin.shape == (3,)

    assert result.dTb_thin.shape == (3,)

    assert result.dTb_effective.shape == (3,)


def test_select_formulation():

    result = RadiativeTransfer().evaluate(
        50,
        100,
        140,
        1
    )

    assert (
        result.brightness_temperature()
        == result.dTb_direct
    )

    assert (
        result.brightness_temperature("thin")
        == result.dTb_thin
    )

    assert (
        result.brightness_temperature("direct_thin")
        == result.dTb_direct_thin
    )

    assert (
        result.brightness_temperature("effective")
        == result.dTb_effective
    )


def test_invalid_formulation():

    result = RadiativeTransfer().evaluate(
        50,
        100,
        140,
        1
    )

    with pytest.raises(ValueError):

        result.brightness_temperature(
            "unsupported"
        )


def test_arbitrary_radio_background():

    transfer = RadiativeTransfer()

    cmb = transfer.evaluate(
        50,
        100,
        140,
        1
    )

    excess = transfer.evaluate(
        50,
        100,
        280,
        1
    )

    # At fixed spin temperature, the optical depth
    # is independent of the incident radio temperature.

    assert cmb.tau_21 == excess.tau_21

    # The excess radio background increases absorption.

    assert excess.dTb_direct < cmb.dTb_direct
