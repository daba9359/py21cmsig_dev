"""End-to-end validation of the LambdaCDM model."""

from pathlib import Path

import numpy as np
import pytest

import py21cmsig as sig


REFERENCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "Validation_w_CAMB"
    / "lcdm_nist_A10_reference.npz"
)


@pytest.fixture(scope="module")
def reference_data():

    # Do not silently skip the scientific regression
    # if our independently validated reference is absent.

    assert REFERENCE_PATH.is_file(), (
        f"Missing fiducial reference: {REFERENCE_PATH}"
    )

    with np.load(
        REFERENCE_PATH,
        allow_pickle=False,
    ) as data:

        return {
            name: data[name].copy()
            for name in data.files
        }


@pytest.fixture(scope="module")
def reference_result(reference_data):

    model = sig.LambdaCDM(
        precision="reference",
    )

    return model.evaluate(
        reference_data["frequency_MHz"]
    )


@pytest.fixture(scope="module")
def standard_model():

    return sig.LambdaCDM()


@pytest.fixture(scope="module")
def standard_result(
    standard_model,
    reference_data,
):

    return standard_model.evaluate(
        reference_data["frequency_MHz"]
    )


# =========================================================
# Public interface
# =========================================================

def test_public_model():

    model = sig.LambdaCDM()

    assert isinstance(
        model,
        sig.BaseSignalModel,
    )


def test_complete_result(standard_result):

    assert isinstance(
        standard_result,
        sig.SignalResult,
    )

    assert standard_result.size == 971

    assert standard_result.model_name == "LambdaCDM"


# =========================================================
# Independent scientific regression
# =========================================================

def test_reference_spectrum(
    reference_result,
    reference_data,
):

    # 1e-6 mK corresponds to 1 nK.
    #
    # This is a regression tolerance for an unchanged
    # physical engine, not a claim of physical accuracy.

    np.testing.assert_allclose(
        reference_result.dTb_mK,
        reference_data["dTb_mK"],
        rtol=0,
        atol=1e-6,
    )


def test_reference_absorption_trough(
    reference_result,
):

    summary = reference_result.summary()

    np.testing.assert_allclose(
        summary["minimum_dTb_mK"],
        -40.1021812201,
        rtol=0,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        summary["frequency_at_minimum_MHz"],
        16.30,
        rtol=0,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "name",
    [
        "T_k",
        "T_s",
        "T_radio",
        "x_e",
        "x_HI",
        "x_HII",
        "x_c",
        "x_rad",
        "tau_21",
    ],
)
def test_reference_physical_histories(
    reference_result,
    reference_data,
    name,
):

    np.testing.assert_allclose(
        getattr(reference_result, name),
        reference_data[name],
        rtol=1e-8,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "precision",
    ["fast", "standard", "high"],
)
def test_complete_signal_precision(
    reference_data,
    precision,
):

    model = sig.LambdaCDM(
        precision=precision,
    )

    brightness_mK = (
        model.brightness_temperature(
            reference_data["frequency_MHz"],
            units="mK",
        )
    )

    # Maximum permitted numerical error: 1 microkelvin.

    np.testing.assert_allclose(
        brightness_mK,
        reference_data["dTb_mK"],
        rtol=0,
        atol=1e-3,
    )


# =========================================================
# Physical consistency
# =========================================================

def test_standard_radiation_background(
    standard_result,
):

    np.testing.assert_array_equal(
        standard_result.T_radio,
        standard_result.T_CMB,
    )


def test_no_astrophysical_lyman_alpha(
    standard_result,
):

    assert np.all(
        standard_result.x_alpha == 0.
    )

    assert standard_result.T_color is None


def test_hydrogen_fraction_normalization(
    standard_result,
):

    np.testing.assert_allclose(
        standard_result.x_HI
        + standard_result.x_HII,
        1.,
        rtol=0,
        atol=1e-14,
    )


def test_collisional_coupling_components(
    standard_result,
):

    np.testing.assert_allclose(
        standard_result.x_c,
        (
            standard_result.x_c_HH
            + standard_result.x_c_eH
            + standard_result.x_c_pH
        ),
        rtol=1e-13,
        atol=0,
    )


def test_physical_spin_temperature_bounds(
    standard_result,
):

    lower = np.minimum(
        standard_result.T_k,
        standard_result.T_radio,
    )

    upper = np.maximum(
        standard_result.T_k,
        standard_result.T_radio,
    )

    assert np.all(
        standard_result.T_s >= lower - 1e-10
    )

    assert np.all(
        standard_result.T_s <= upper + 1e-10
    )


def test_radiative_escape_probability(
    standard_result,
):

    np.testing.assert_allclose(
        standard_result.x_rad,
        sig.escape_probability(
            standard_result.tau_21
        ),
        rtol=1e-12,
        atol=0,
    )


def test_direct_radiative_transfer(
    standard_result,
):

    expected = (
        (
            standard_result.T_s
            - standard_result.T_radio
        )
        / (1 + standard_result.redshift)
        * (
            -np.expm1(
                -standard_result.tau_21
            )
        )
    )

    np.testing.assert_allclose(
        standard_result.dTb,
        expected,
        rtol=1e-13,
        atol=1e-15,
    )


# =========================================================
# Complete and optimized evaluation paths
# =========================================================

def test_brightness_only_identical(
    standard_model,
    standard_result,
):

    np.testing.assert_array_equal(
        standard_model(
            standard_result.frequencies
        ),
        standard_result.dTb,
    )


def test_brightness_millikelvin(
    standard_model,
    standard_result,
):

    np.testing.assert_array_equal(
        standard_model.brightness_temperature(
            standard_result.frequencies,
            units="mK",
        ),
        standard_result.dTb_mK,
    )


def test_brightness_avoids_result_construction(
    standard_model,
    monkeypatch,
):

    def forbidden(*args, **kwargs):

        raise AssertionError(
            "Brightness-only evaluation attempted "
            "to construct a SignalResult."
        )

    monkeypatch.setattr(
        "py21cmsig.models.lcdm.SignalResult",
        forbidden,
    )

    brightness = standard_model(
        [10., 20., 30.]
    )

    assert brightness.shape == (3,)

    assert np.all(np.isfinite(brightness))


# =========================================================
# Observational frequency independence
# =========================================================

def test_frequency_band_independence(
    standard_model,
):

    full_frequencies = np.linspace(
        1.5,
        50.,
        971,
    )

    narrow_frequencies = (
        full_frequencies[100:400]
    )

    full = standard_model(
        full_frequencies
    )

    narrow = standard_model(
        narrow_frequencies
    )

    np.testing.assert_allclose(
        full[100:400],
        narrow,
        rtol=0,
        atol=1e-12,
    )


def test_scalar_evaluation(
    standard_model,
):

    scalar = standard_model.evaluate(
        16.3
    )

    vector = standard_model.evaluate(
        [16.3]
    )

    assert scalar.shape == ()

    assert scalar.dTb.shape == ()

    np.testing.assert_allclose(
        scalar.dTb,
        vector.dTb[0],
        rtol=0,
        atol=1e-12,
    )

    assert standard_model(16.3).shape == ()


def test_multidimensional_evaluation(
    standard_model,
):

    frequencies = np.array([
        [10., 20.],
        [30., 40.],
    ])

    result = standard_model.evaluate(
        frequencies
    )

    flattened = standard_model(
        frequencies.ravel()
    )

    assert result.shape == (2, 2)

    np.testing.assert_array_equal(
        result.dTb.ravel(),
        flattened,
    )


def test_frequency_order_and_duplicates(
    standard_model,
):

    frequencies = np.array([
        30.,
        10.,
        20.,
        10.,
    ])

    result = standard_model.evaluate(
        frequencies
    )

    np.testing.assert_array_equal(
        result.frequencies,
        frequencies,
    )

    assert result.dTb[1] == result.dTb[3]


# =========================================================
# Cosmological configuration propagation
# =========================================================

def test_modified_cosmology():

    frequencies = np.linspace(
        5.,
        50.,
        100,
    )

    standard = sig.LambdaCDM()

    modified = sig.LambdaCDM(
        cosmology=sig.Cosmology(
            H0=70.,
            omega_b_h2=0.023,
        ),
    )

    standard_result = standard.evaluate(
        frequencies
    )

    modified_result = modified.evaluate(
        frequencies
    )

    assert (
        modified_result.metadata["cosmology"]["H0"]
        == 70.
    )

    assert (
        modified_result.metadata["cosmology"]["omega_b_h2"]
        == 0.023
    )

    assert not np.allclose(
        standard_result.dTb,
        modified_result.dTb,
    )


def test_cosmological_temperature_scaling():

    cosmology = sig.Cosmology(
        T_CMB0=2.73,
    )

    model = sig.LambdaCDM(
        cosmology=cosmology,
    )

    result = model.evaluate(
        [10., 20., 30.]
    )

    np.testing.assert_allclose(
        result.T_CMB,
        2.73 * (1 + result.redshift),
        rtol=1e-14,
        atol=0,
    )


# =========================================================
# Alternative physical prescriptions
# =========================================================

def test_disable_radiative_feedback():

    frequencies = np.linspace(
        5.,
        50.,
        100,
    )

    corrected = sig.LambdaCDM()

    uncorrected = sig.LambdaCDM(
        radiative_feedback="none",
    )

    corrected_result = corrected.evaluate(
        frequencies
    )

    uncorrected_result = uncorrected.evaluate(
        frequencies
    )

    assert np.all(
        uncorrected_result.x_rad == 1.
    )

    assert (
        np.min(corrected_result.dTb)
        < np.min(uncorrected_result.dTb)
    )


def test_disable_proton_collisions():

    model = sig.LambdaCDM(
        include_protons=False,
    )

    result = model.evaluate(
        [10., 20., 30.]
    )

    assert np.all(
        result.x_c_pH == 0.
    )


@pytest.mark.parametrize(
    "formulation",
    [
        "direct",
        "direct_thin",
        "thin",
        "effective",
    ],
)
def test_optical_depth_formulations(
    formulation,
):

    model = sig.LambdaCDM(
        optical_depth=formulation,
    )

    result = model.evaluate(
        [10., 20., 30.]
    )

    transfer = sig.RadiativeTransfer(
        cosmology=model.cosmology,
    ).evaluate(
        redshift=result.redshift,
        T_s=result.T_s,
        T_radio=result.T_radio,
        x_HI=result.x_HI,
    )

    expected = transfer.brightness_temperature(
        formulation=formulation,
    )

    np.testing.assert_array_equal(
        result.dTb,
        expected,
    )


def test_alternative_collision_interpolation():

    frequencies = np.linspace(
        5.,
        50.,
        100,
    )

    pchip = sig.LambdaCDM(
        collision_interpolation="log_pchip",
    )

    cubic = sig.LambdaCDM(
        collision_interpolation="cubic",
    )

    assert not np.array_equal(
        pchip(frequencies),
        cubic(frequencies),
    )


# =========================================================
# Reproducibility metadata
# =========================================================

def test_scientific_metadata(
    standard_result,
):

    metadata = standard_result.metadata

    assert (
        metadata["atomic_constants"]["A10_s_inverse"]
        == 2.8843e-15
    )

    assert (
        metadata["physical_prescriptions"]["optical_depth"]
        == "direct"
    )

    assert (
        metadata["spin_configuration"]["radiative_feedback"]
        == "self_consistent"
    )

    assert (
        metadata["physical_assumptions"]["radio_background"]
        == "CMB"
    )

    assert (
        metadata["physical_assumptions"]["astrophysical_heating"]
        is False
    )


def test_scientific_export(
    standard_result,
    tmp_path,
):

    path = standard_result.save(
        tmp_path / "lcdm.npz"
    )

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        np.testing.assert_array_equal(
            data["dTb"],
            standard_result.dTb,
        )

        np.testing.assert_array_equal(
            data["T_s"],
            standard_result.T_s,
        )

        assert (
            data["model_name"].item()
            == "LambdaCDM"
        )
