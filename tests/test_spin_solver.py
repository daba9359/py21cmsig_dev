"""Scientific and numerical tests for spin equilibrium."""

import numpy as np
import pytest

import py21cmsig as sig


# =========================================================
# Radiative escape probability
# =========================================================

def test_zero_optical_depth_escape_probability():

    assert sig.escape_probability(0.0) == 1.0


def test_small_optical_depth():

    tau = 1e-12

    np.testing.assert_allclose(
        sig.escape_probability(tau),
        1 - tau/2,
        rtol=1e-14,
        atol=0,
    )


def test_large_optical_depth():

    tau = 1000.0

    np.testing.assert_allclose(
        sig.escape_probability(tau),
        1/tau,
        rtol=1e-14,
        atol=0,
    )


@pytest.mark.parametrize(
    "tau", [-1, np.nan, np.inf]
)
def test_invalid_optical_depth(tau):

    with pytest.raises(ValueError):

        sig.escape_probability(tau)


# =========================================================
# Configuration validation
# =========================================================

def test_default_configuration():

    config = sig.SpinSolverConfig()

    assert config.radiative_feedback == "self_consistent"

    assert config.spin_solver == "auto"


@pytest.mark.parametrize(
    "settings",
    [
        {"radiative_feedback": "invalid"},
        {"spin_solver": "invalid"},
        {"rtol": 0},
        {"atol": -1},
        {"max_iterations": 0},
        {"max_iterations": 2.5},
    ],
)
def test_invalid_configuration(settings):

    with pytest.raises(ValueError):

        sig.SpinSolverConfig(**settings)


# =========================================================
# Physical limiting cases
# =========================================================

@pytest.mark.parametrize(
    "method", ["auto", "newton", "fixed_point", "brent"]
)
def test_radiative_equilibrium(method):

    result = sig.solve_spin_equilibrium(
        T_k=10,
        T_radio=100,
        x_c=0,
        D=100,
        config=sig.SpinSolverConfig(
            spin_solver=method
        ),
    )

    np.testing.assert_allclose(
        result.T_s,
        100,
        rtol=1e-12,
        atol=0,
    )


def test_zero_optical_depth():

    result = sig.solve_spin_equilibrium(
        T_k=50,
        T_radio=100,
        x_c=2,
        D=0,
    )

    expected = 3/(1/100 + 2/50)

    np.testing.assert_allclose(
        result.T_s,
        expected,
        rtol=1e-12,
        atol=0,
    )

    assert result.x_rad == 1.0


def test_equal_reservoir_temperatures():

    result = sig.solve_spin_equilibrium(
        T_k=100,
        T_radio=100,
        x_c=3,
        x_alpha=7,
        T_color=100,
        D=1000,
    )

    np.testing.assert_allclose(
        result.T_s,
        100,
        rtol=1e-12,
        atol=0,
    )


def test_strong_collisional_coupling():

    result = sig.solve_spin_equilibrium(
        T_k=10,
        T_radio=100,
        x_c=1e12,
        D=1,
    )

    np.testing.assert_allclose(
        result.T_s,
        10,
        rtol=1e-10,
        atol=0,
    )


def test_strong_lyman_alpha_coupling():

    result = sig.solve_spin_equilibrium(
        T_k=50,
        T_radio=100,
        x_c=1,
        x_alpha=1e12,
        T_color=20,
        D=10,
    )

    np.testing.assert_allclose(
        result.T_s,
        20,
        rtol=1e-10,
        atol=0,
    )


def test_lyman_alpha_color_temperature_default():

    args = dict(
        T_k=20,
        T_radio=100,
        x_c=1,
        D=5,
        x_alpha=2,
    )

    default = sig.solve_spin_equilibrium(**args)

    explicit = sig.solve_spin_equilibrium(
        **args,
        T_color=20,
    )

    assert default.T_s == explicit.T_s


def test_feedback_deepens_absorption():

    args = dict(
        T_k=50,
        T_radio=100,
        x_c=1,
        D=5,
    )

    standard = sig.solve_spin_equilibrium(**args)

    no_feedback = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            radiative_feedback="none"
        ),
    )

    assert standard.T_s < no_feedback.T_s


def test_feedback_enhances_emission():

    args = dict(
        T_k=200,
        T_radio=100,
        x_c=1,
        D=10,
    )

    standard = sig.solve_spin_equilibrium(**args)

    no_feedback = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            radiative_feedback="none"
        ),
    )

    assert standard.T_s > no_feedback.T_s


# =========================================================
# Feedback options
# =========================================================

def test_no_feedback_analytical_result():

    result = sig.solve_spin_equilibrium(
        T_k=30,
        T_radio=100,
        x_c=2,
        x_alpha=3,
        T_color=40,
        D=10,
        config=sig.SpinSolverConfig(
            radiative_feedback="none"
        ),
    )

    expected = (
        1 + 2 + 3
    ) / (
        1/100 + 2/30 + 3/40
    )

    np.testing.assert_allclose(
        result.T_s,
        expected,
        rtol=1e-12,
        atol=0,
    )

    assert result.x_rad == 1


def test_first_order_small_tau():

    args = dict(
        T_k=30,
        T_radio=100,
        x_c=1,
        D=1e-5,
    )

    first = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            radiative_feedback="first_order"
        ),
    )

    exact = sig.solve_spin_equilibrium(**args)

    np.testing.assert_allclose(
        first.T_s,
        exact.T_s,
        rtol=1e-12,
        atol=1e-10,
    )


def test_first_order_unphysical_result_rejected():

    with pytest.raises(ValueError):

        sig.solve_spin_equilibrium(
            T_k=10,
            T_radio=100,
            x_c=1,
            D=1e5,
            config=sig.SpinSolverConfig(
                radiative_feedback="first_order"
            ),
        )


# =========================================================
# Numerical solver comparison
# =========================================================

@pytest.mark.parametrize(
    "method", ["auto", "newton", "fixed_point"]
)
def test_iterative_solvers_against_brent(method):

    args = dict(
        T_k=np.geomspace(10, 1000, 100),
        T_radio=100,
        x_c=np.geomspace(1e-3, 1e3, 100),
        D=np.geomspace(0.01, 10, 100),
        x_alpha=0.1,
        T_color=75,
    )

    reference = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            spin_solver="brent"
        ),
    )

    result = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            spin_solver=method
        ),
    )

    np.testing.assert_allclose(
        result.T_s,
        reference.T_s,
        rtol=1e-10,
        atol=1e-9,
    )


def test_self_consistent_equilibrium_residual():

    T_k = 20.0

    T_radio = 100.0

    x_c = 1.5

    x_alpha = 2.0

    T_color = 30.0

    D = 100.0

    result = sig.solve_spin_equilibrium(
        T_k=T_k,
        T_radio=T_radio,
        x_c=x_c,
        D=D,
        x_alpha=x_alpha,
        T_color=T_color,
    )

    expected = (
        result.x_rad + x_c + x_alpha
    ) / (
        result.x_rad/T_radio
        + x_c/T_k
        + x_alpha/T_color
    )

    np.testing.assert_allclose(
        result.T_s,
        expected,
        rtol=1e-12,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        result.tau_21,
        D/result.T_s,
        rtol=1e-14,
        atol=0,
    )


# =========================================================
# Brent fallback
# =========================================================

def test_automatic_brent_fallback():

    args = dict(
        T_k=np.array([10.0, 100.0]),
        T_radio=100.0,
        x_c=np.array([1.0, 0.0]),
        D=100.0,
    )

    result = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            spin_solver="auto",
            max_iterations=1,
        ),
    )

    reference = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            spin_solver="brent"
        ),
    )

    # Only the difficult channel should need fallback.
    # The radiatively equilibrated channel is already solved.

    assert result.fallback_count == 1

    assert result.solver_used == "newton+brent"

    np.testing.assert_allclose(
        result.T_s,
        reference.T_s,
        rtol=1e-10,
        atol=1e-9,
    )


def test_explicit_newton_failure():

    with pytest.raises(sig.SpinConvergenceError):

        sig.solve_spin_equilibrium(
            T_k=10,
            T_radio=100,
            x_c=1,
            D=100,
            config=sig.SpinSolverConfig(
                spin_solver="newton",
                max_iterations=1,
            ),
        )


def test_explicit_fixed_point_failure():

    with pytest.raises(sig.SpinConvergenceError):

        sig.solve_spin_equilibrium(
            T_k=10,
            T_radio=100,
            x_c=1,
            D=100,
            config=sig.SpinSolverConfig(
                spin_solver="fixed_point",
                max_iterations=1,
            ),
        )


# =========================================================
# Array broadcasting
# =========================================================

def test_scalar_result():

    result = sig.solve_spin_equilibrium(
        T_k=20,
        T_radio=100,
        x_c=1,
        D=10,
    )

    assert isinstance(result.T_s, float)

    assert isinstance(result.tau_21, float)


def test_multidimensional_broadcasting():

    result = sig.solve_spin_equilibrium(
        T_k=np.array([[10], [50], [200]]),
        T_radio=100,
        x_c=np.array([0.1, 1, 10, 100]),
        D=10,
    )

    assert result.T_s.shape == (3, 4)

    assert result.x_rad.shape == (3, 4)

    assert result.tau_21.shape == (3, 4)


@pytest.mark.parametrize(
    "settings",
    [
        {"T_k": 0},
        {"T_radio": -1},
        {"T_color": 0},
        {"x_c": -1},
        {"x_alpha": -1},
        {"D": -1},
        {"D": np.nan},
        {"T_k": np.inf},
    ],
)
def test_invalid_physical_inputs(settings):

    args = dict(
        T_k=10,
        T_radio=100,
        x_c=1,
        D=10,
    )

    args.update(settings)

    with pytest.raises(ValueError):

        sig.solve_spin_equilibrium(**args)


# =========================================================
# Original 3060-configuration stress test
# =========================================================

def test_extreme_physical_configurations():

    ratios = np.geomspace(0.01, 100, 17)

    coupling = np.concatenate([
        [0.0],
        np.geomspace(1e-8, 1e8, 17),
    ])

    optical_depths = np.array([
        0,
        1e-8,
        1e-5,
        1e-3,
        0.01,
        0.1,
        1,
        10,
        100,
        1000,
    ])

    ratio, xc, tau0 = np.meshgrid(
        ratios,
        coupling,
        optical_depths,
        indexing="ij",
    )

    T_radio = 100.0

    T_k = ratio*T_radio

    Ts0 = (
        (1 + xc)
        / (1/T_radio + xc/T_k)
    )

    D = tau0*Ts0

    args = dict(
        T_k=T_k,
        T_radio=T_radio,
        x_c=xc,
        D=D,
    )

    result = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            spin_solver="newton"
        ),
    )

    reference = sig.solve_spin_equilibrium(
        **args,
        config=sig.SpinSolverConfig(
            spin_solver="brent"
        ),
    )

    np.testing.assert_allclose(
        result.T_s,
        reference.T_s,
        rtol=1e-8,
        atol=1e-9,
    )

    assert result.fallback_count == 0


# =========================================================
# Integration with atomic collision calculations
# =========================================================

def test_coupling_default_feedback():

    result = sig.CollisionalCoupling().evaluate(
        redshift=86,
        T_k=130,
        T_radio=237,
        x_e=2.6e-4,
        x_HII=2.6e-4,
    )

    assert result.spin_equilibrium is not None

    assert result.x_rad < 1

    assert result.spin_equilibrium.solver_used == "newton"


def test_coupling_legacy_option():

    result = sig.CollisionalCoupling(
        spin_config=sig.SpinSolverConfig(
            radiative_feedback="none"
        )
    ).evaluate(
        redshift=86,
        T_k=130,
        T_radio=237,
        x_e=2.6e-4,
        x_HII=2.6e-4,
    )

    expected = sig.spin_temperature(
        T_k=130,
        T_radio=237,
        x_c=result.x_c,
    )

    np.testing.assert_allclose(
        result.T_s,
        expected,
        rtol=1e-12,
        atol=0,
    )


def test_coupling_optical_depth_consistency():

    cosmology = sig.Cosmology()

    z = np.array([30.0, 50.0, 86.0, 100.0])

    x_HII = 2.6e-4

    spin = sig.CollisionalCoupling(
        cosmology=cosmology
    ).evaluate(
        redshift=z,
        T_k=[20, 50, 130, 168],
        T_radio=cosmology.T_CMB(z),
        x_e=x_HII,
        x_HII=x_HII,
    )

    radiation = sig.RadiativeTransfer(
        cosmology=cosmology
    ).evaluate(
        redshift=z,
        T_s=spin.T_s,
        T_radio=cosmology.T_CMB(z),
        x_HI=1-x_HII,
    )

    np.testing.assert_allclose(
        spin.spin_equilibrium.tau_21,
        radiation.tau_21,
        rtol=1e-12,
        atol=0,
    )
