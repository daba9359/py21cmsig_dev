"""Tests for the common cosmological model interface."""

import numpy as np
import pytest

import py21cmsig as sig


# =========================================================
# Synthetic model implementations
# =========================================================

class SyntheticModel(sig.BaseSignalModel):
    """Minimal model for testing the common interface."""

    model_name = "Synthetic"

    @property
    def model_parameters(self):

        return {
            "amplitude_K": -0.04,
        }

    def _evaluate(self, frequencies, redshift):

        ones = np.ones_like(frequencies)

        zeros = np.zeros_like(frequencies)

        return sig.SignalResult(
            frequencies=frequencies,
            redshift=redshift,
            dTb=-0.04 * ones,
            T_k=100. * ones,
            T_s=150. * ones,
            T_radio=200. * ones,
            x_e=2e-4 * ones,
            x_HI=0.9998 * ones,
            x_HII=2e-4 * ones,
            x_c=ones,
            x_alpha=zeros,
            x_rad=0.98 * ones,
            tau_21=0.04 * ones,
            model_name=self.model_name,
            metadata=self.metadata(),
        )


class OptimizedModel(SyntheticModel):
    """Demonstrate a dedicated brightness-only calculation."""

    def _evaluate(self, frequencies, redshift):

        raise RuntimeError(
            "Full result construction should not occur."
        )

    def _evaluate_brightness(
        self,
        frequencies,
        redshift,
    ):

        return np.full_like(
            frequencies,
            -0.04,
        )


@pytest.fixture
def model():

    return SyntheticModel()


# =========================================================
# Abstract interface
# =========================================================

def test_abstract_base_class():

    with pytest.raises(TypeError):
        sig.BaseSignalModel()


def test_model_instantiation(model):

    assert isinstance(
        model,
        sig.BaseSignalModel,
    )


# =========================================================
# Scientific configuration
# =========================================================

def test_default_cosmology(model):

    assert model.cosmology == sig.Cosmology()


def test_default_solver_configuration(model):

    assert (
        model.solver_config
        == sig.SolverConfig.from_precision("standard")
    )


def test_default_spin_configuration(model):

    assert (
        model.spin_config
        == sig.SpinSolverConfig()
    )


def test_default_physical_prescriptions(model):

    assert model.optical_depth == "direct"

    assert model.collision_interpolation == "log_pchip"

    assert model.include_protons is True


def test_custom_cosmology():

    cosmology = sig.Cosmology(
        H0=70.,
    )

    model = SyntheticModel(
        cosmology=cosmology,
    )

    assert model.cosmology.H0 == 70.


@pytest.mark.parametrize(
    "precision",
    ["fast", "standard", "high", "reference"],
)
def test_precision_profiles(precision):

    model = SyntheticModel(
        precision=precision,
    )

    assert (
        model.solver_config
        == sig.SolverConfig.from_precision(precision)
    )


def test_explicit_solver_configuration():

    config = sig.SolverConfig.from_precision(
        "high"
    )

    model = SyntheticModel(
        solver_config=config,
    )

    assert model.solver_config is config


def test_conflicting_solver_configuration():

    with pytest.raises(ValueError):

        SyntheticModel(
            precision="standard",
            solver_config=sig.SolverConfig(),
        )


def test_explicit_spin_configuration():

    config = sig.SpinSolverConfig(
        radiative_feedback="none",
    )

    model = SyntheticModel(
        spin_config=config,
    )

    assert model.spin_config is config


def test_conflicting_spin_configuration():

    with pytest.raises(ValueError):

        SyntheticModel(
            spin_config=sig.SpinSolverConfig(),
            spin_solver="brent",
        )


@pytest.mark.parametrize(
    "feedback",
    ["none", "first_order", "self_consistent"],
)
def test_feedback_prescriptions(feedback):

    model = SyntheticModel(
        radiative_feedback=feedback,
    )

    assert (
        model.spin_config.radiative_feedback
        == feedback
    )


def test_custom_spin_solver():

    model = SyntheticModel(
        spin_solver="brent",
    )

    assert model.spin_config.spin_solver == "brent"


@pytest.mark.parametrize(
    "formulation",
    ["direct", "direct_thin", "thin", "effective"],
)
def test_optical_depth_prescriptions(formulation):

    model = SyntheticModel(
        optical_depth=formulation,
    )

    assert model.optical_depth == formulation


def test_disable_protons():

    model = SyntheticModel(
        include_protons=False,
    )

    assert model.include_protons is False


def test_alternative_collision_interpolation():

    model = SyntheticModel(
        collision_interpolation="cubic",
    )

    assert model.collision_interpolation == "cubic"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cosmology": {}},
        {"solver_config": {}},
        {"spin_config": {}},
        {"include_protons": "yes"},
        {"optical_depth": "invalid"},
        {"collision_interpolation": "invalid"},
        {"radiative_feedback": "invalid"},
        {"spin_solver": "invalid"},
    ],
)
def test_invalid_configuration(kwargs):

    with pytest.raises((ValueError, TypeError)):

        SyntheticModel(**kwargs)


def test_independent_model_configurations():

    first = SyntheticModel()

    second = SyntheticModel(
        cosmology=sig.Cosmology(H0=70.),
        radiative_feedback="none",
        include_protons=False,
    )

    assert first.cosmology.H0 != second.cosmology.H0

    assert first.include_protons is True

    assert second.include_protons is False

    assert (
        first.spin_config.radiative_feedback
        == "self_consistent"
    )


# =========================================================
# Frequency validation
# =========================================================

@pytest.mark.parametrize(
    "frequencies",
    [
        [],
        [0.],
        [-10.],
        [np.nan],
        [np.inf],
        [-np.inf],
        [0.1],
        [1500.],
    ],
)
def test_invalid_frequencies(model, frequencies):

    with pytest.raises(ValueError):

        model.evaluate(frequencies)


def test_frequency_boundaries(model):

    minimum, maximum = model.frequency_bounds

    result = model.evaluate(
        [minimum, maximum]
    )

    assert result.size == 2

    assert np.isclose(
        result.redshift[-1],
        0.,
    )


def test_preserve_frequency_order(model):

    frequencies = np.array(
        [30., 10., 20., 10.]
    )

    result = model.evaluate(frequencies)

    np.testing.assert_array_equal(
        result.frequencies,
        frequencies,
    )


def test_preserve_input_shape(model):

    frequencies = np.array([
        [10., 20.],
        [30., 40.],
    ])

    result = model.evaluate(frequencies)

    assert result.shape == (2, 2)


def test_scalar_evaluation(model):

    result = model.evaluate(20.)

    assert result.shape == ()

    assert result.dTb == -0.04


def test_redshift_conversion(model):

    frequencies = np.array(
        [10., 20., 30.]
    )

    result = model.evaluate(frequencies)

    np.testing.assert_array_equal(
        result.redshift,
        sig.frequency_to_redshift(frequencies),
    )


# =========================================================
# Metadata
# =========================================================

def test_metadata(model):

    metadata = model.metadata()

    assert metadata["model_name"] == "Synthetic"

    assert (
        metadata["cosmology"]["H0"]
        == model.cosmology.H0
    )

    assert (
        metadata["atomic_constants"]["A10_s_inverse"]
        == 2.8843e-15
    )

    assert (
        metadata["atomic_constants"]["A10_reference_DOI"]
        == "10.1063/1.3077727"
    )


def test_model_specific_parameters(model):

    metadata = model.metadata()

    assert (
        metadata["model_parameters"]["amplitude_K"]
        == -0.04
    )


def test_result_metadata(model):

    result = model.evaluate([10., 20.])

    assert (
        result.metadata["model_name"]
        == "Synthetic"
    )


# =========================================================
# Brightness-only interface
# =========================================================

def test_brightness_kelvin(model):

    brightness = model.brightness_temperature(
        [10., 20., 30.]
    )

    np.testing.assert_allclose(
        brightness,
        [-0.04, -0.04, -0.04],
    )


def test_brightness_millikelvin(model):

    brightness = model.brightness_temperature(
        [10., 20., 30.],
        units="mK",
    )

    np.testing.assert_allclose(
        brightness,
        [-40., -40., -40.],
    )


def test_brightness_result_consistency(model):

    frequencies = np.linspace(5., 50., 100)

    np.testing.assert_array_equal(
        model.brightness_temperature(frequencies),
        model.evaluate(frequencies).dTb,
    )


def test_brightness_writable(model):

    brightness = model.brightness_temperature(
        [10., 20.]
    )

    brightness[:] = 0.

    assert np.all(brightness == 0.)


def test_invalid_brightness_units(model):

    with pytest.raises(ValueError):

        model.brightness_temperature(
            [10., 20.],
            units="invalid",
        )


def test_callable_model(model):

    frequencies = [10., 20., 30.]

    np.testing.assert_array_equal(
        model(frequencies),
        model.brightness_temperature(frequencies),
    )


def test_optimized_brightness_interface():

    model = OptimizedModel()

    np.testing.assert_array_equal(
        model([10., 20.]),
        [-0.04, -0.04],
    )


def test_invalid_brightness_frequencies(model):

    with pytest.raises(ValueError):

        model.brightness_temperature(
            [-10., 20.]
        )


# =========================================================
# Model contract enforcement
# =========================================================

def test_invalid_result_type():

    class InvalidModel(SyntheticModel):

        def _evaluate(self, frequencies, redshift):

            return np.zeros_like(frequencies)

    with pytest.raises(TypeError):

        InvalidModel().evaluate(
            [10., 20.]
        )


def test_invalid_brightness_shape():

    class InvalidModel(SyntheticModel):

        def _evaluate_brightness(
            self,
            frequencies,
            redshift,
        ):

            return np.zeros(10)

    with pytest.raises(ValueError):

        InvalidModel()([10., 20.])


def test_nonfinite_brightness():

    class InvalidModel(SyntheticModel):

        def _evaluate_brightness(
            self,
            frequencies,
            redshift,
        ):

            return np.full_like(
                frequencies,
                np.nan,
            )

    with pytest.raises(ValueError):

        InvalidModel()([10., 20.])
