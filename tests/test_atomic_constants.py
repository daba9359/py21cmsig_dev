"""Scientific validation of hydrogen hyperfine constants."""

import numpy as np

from scipy import constants as sc

from py21cmsig.constants import (
    A_10,
    H_PLANCK,
    C_LIGHT,
    K_B,
    NU_21_HZ,
    T_STAR,
)


def test_published_einstein_coefficient():
    """Verify the recommended atomic transition probability.

    Wiese & Fuhr (2009),
    Accurate Atomic Transition Probabilities for Hydrogen,
    Helium, and Lithium.

    Journal of Physical and Chemical Reference Data,
    38, 565.

    Table 11, page 593.
    DOI: 10.1063/1.3077727
    """

    assert A_10 == 2.8843e-15


def test_hyperfine_transition_temperature():
    """Verify the physical definition T_star = h*nu_21/k_B."""

    expected = H_PLANCK * NU_21_HZ / K_B

    np.testing.assert_allclose(
        T_STAR,
        expected,
        rtol=1e-14,
        atol=0,
    )


def test_magnetic_dipole_transition_probability():
    """Independent magnetic dipole consistency calculation.

    Include both the electron and proton magnetic moments.

    This is a leading nonrelativistic calculation,
    not a complete bound-state QED calculation.

    The 20 ppm tolerance is a consistency threshold,
    not the physical uncertainty of the published A10.
    """

    # Convert magnetic moments from SI to Gaussian CGS.
    #
    # 1 J/T = 1000 erg/G.

    mu_e = abs(
        sc.physical_constants[
            "electron mag. mom."
        ][0]
    ) * 1e3

    mu_p = (
        sc.physical_constants[
            "proton mag. mom."
        ][0]
    ) * 1e3

    calculated_A10 = (
        64 * np.pi**4
        * NU_21_HZ**3
        * (mu_e + mu_p)**2
        / (
            3
            * H_PLANCK
            * C_LIGHT**3
        )
    )

    np.testing.assert_allclose(
        calculated_A10,
        A_10,
        rtol=20e-6,
        atol=0,
    )


def test_spontaneous_emission_lifetime():
    """Verify the isolated excited-state lifetime.

    The spontaneous lifetime is approximately 11 Myr.

    This excludes stimulated transitions and
    collisional de-excitation.
    """

    lifetime_seconds = 1 / A_10

    seconds_per_year = 365.25 * 24 * 3600

    lifetime_Myr = (
        lifetime_seconds
        / seconds_per_year
        / 1e6
    )

    assert 10.9 < lifetime_Myr < 11.1
