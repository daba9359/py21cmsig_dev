"""Tests for immutable scientific result containers."""

import json

import numpy as np
import pytest

from py21cmsig import SignalResult


# =========================================================
# Synthetic scientific result
# =========================================================

@pytest.fixture
def result_inputs():

    frequencies = np.array([10., 20., 30.])

    return {
        "frequencies": frequencies,
        "redshift": np.array([141., 70., 46.]),
        "dTb": np.array([-0.020, -0.040, -0.030]),
        "T_k": np.array([200., 100., 50.]),
        "T_s": np.array([250., 150., 100.]),
        "T_radio": np.array([387., 194., 129.]),
        "x_e": np.full(3, 2e-4),
        "x_HI": np.full(3, 0.9998),
        "x_HII": np.full(3, 2e-4),
        "x_c": np.array([3., 1., 0.5]),
        "x_alpha": np.zeros(3),
        "x_rad": np.full(3, 0.98),
        "tau_21": np.full(3, 0.04),
        "model_name": "Synthetic",
        "metadata": {
            "cosmology": {
                "H0": 67.49,
            },
            "precision": "standard",
        },
    }


@pytest.fixture
def result(result_inputs):

    return SignalResult(**result_inputs)


# =========================================================
# Basic behavior
# =========================================================

def test_result_construction(result):

    assert result.size == 3

    assert result.shape == (3,)

    assert result.model_name == "Synthetic"


def test_brightness_units(result):

    np.testing.assert_allclose(
        result.dTb_mK,
        [-20., -40., -30.],
    )

    assert result.units["dTb"] == "K"

    assert result.units["frequencies"] == "MHz"


def test_summary(result):

    summary = result.summary()

    assert summary["minimum_dTb_mK"] == -40.

    assert summary["frequency_at_minimum_MHz"] == 20.

    assert summary["redshift_at_minimum"] == 70.

    assert summary["T_k_at_minimum_K"] == 100.


def test_repr(result):

    text = repr(result)

    assert "Synthetic" in text

    assert "-40.000000" in text


def test_optional_histories(result):

    assert result.T_color is None

    assert result.T_CMB is None

    assert "T_color" not in result.units

    assert "T_color" not in result.to_dict()


# =========================================================
# Immutability
# =========================================================

def test_immutable_attributes(result):

    with pytest.raises(AttributeError):
        result.dTb = np.zeros(3)


def test_immutable_arrays(result):

    with pytest.raises(ValueError):
        result.dTb[0] = 0.


def test_write_flag_cannot_be_enabled(result):

    with pytest.raises(ValueError):
        result.dTb.setflags(write=True)


def test_input_array_independence(result_inputs):

    original = result_inputs["dTb"]

    result = SignalResult(**result_inputs)

    original[:] = 0.

    np.testing.assert_allclose(
        result.dTb,
        [-0.020, -0.040, -0.030],
    )


def test_immutable_metadata(result):

    with pytest.raises(TypeError):
        result.metadata["precision"] = "high"

    with pytest.raises(TypeError):
        result.metadata["cosmology"]["H0"] = 70.


def test_metadata_independence(result_inputs):

    result = SignalResult(**result_inputs)

    result_inputs["metadata"]["cosmology"]["H0"] = 70.

    assert result.metadata["cosmology"]["H0"] == 67.49


def test_writable_dictionary_copy(result):

    histories = result.to_dict(copy=True)

    histories["dTb"][:] = 0.

    assert np.all(histories["dTb"] == 0.)

    assert result.dTb[0] == -0.020


# =========================================================
# Input validation
# =========================================================

def test_inconsistent_shape(result_inputs):

    result_inputs["T_k"] = np.ones(4)

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_history(
    result_inputs,
    invalid_value,
):

    result_inputs["T_s"][0] = invalid_value

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


def test_invalid_frequency(result_inputs):

    result_inputs["frequencies"][0] = 0.

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


def test_empty_frequency(result_inputs):

    result_inputs["frequencies"] = np.array([])

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


def test_invalid_metadata(result_inputs):

    result_inputs["metadata"]["invalid"] = np.nan

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


def test_scalar_result(result_inputs):

    for name, value in result_inputs.items():

        if isinstance(value, np.ndarray):
            result_inputs[name] = value[0]

    result = SignalResult(**result_inputs)

    assert result.shape == ()

    assert result.size == 1

    assert result.summary()["minimum_dTb_mK"] == -20.


def test_multidimensional_result(result_inputs):

    for name, value in result_inputs.items():

        if isinstance(value, np.ndarray):
            result_inputs[name] = np.tile(
                value,
                (2, 1),
            )

    result = SignalResult(**result_inputs)

    assert result.shape == (2, 3)

    assert result.size == 6

    assert result.summary()["minimum_dTb_mK"] == -40.


# =========================================================
# Model-specific physical histories
# =========================================================

def test_extra_histories(result_inputs):

    result_inputs["extra_histories"] = {
        "T_DM": np.array([10., 5., 2.]),
    }

    result_inputs["extra_units"] = {
        "T_DM": "K",
    }

    result = SignalResult(**result_inputs)

    np.testing.assert_allclose(
        result.extra_histories["T_DM"],
        [10., 5., 2.],
    )

    assert result.units["T_DM"] == "K"

    with pytest.raises(ValueError):
        result.extra_histories["T_DM"][0] = 0.


def test_extra_history_missing_units(result_inputs):

    result_inputs["extra_histories"] = {
        "T_DM": np.ones(3),
    }

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


def test_extra_history_inconsistent_shape(result_inputs):

    result_inputs["extra_histories"] = {
        "T_DM": np.ones(4),
    }

    result_inputs["extra_units"] = {
        "T_DM": "K",
    }

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


@pytest.mark.parametrize(
    "name",
    ["dTb", "summary", "invalid-name"],
)
def test_extra_history_conflicting_name(
    result_inputs,
    name,
):

    result_inputs["extra_histories"] = {
        name: np.ones(3),
    }

    result_inputs["extra_units"] = {
        name: "K",
    }

    with pytest.raises(ValueError):
        SignalResult(**result_inputs)


# =========================================================
# Scientific export
# =========================================================

def test_npz_export(result, tmp_path):

    path = result.save(
        tmp_path / "signal.npz"
    )

    assert path.exists()

    with np.load(path, allow_pickle=False) as data:

        np.testing.assert_array_equal(
            data["dTb"],
            result.dTb,
        )

        metadata = json.loads(
            data["metadata_json"].item()
        )

        units = json.loads(
            data["units_json"].item()
        )

        assert metadata["cosmology"]["H0"] == 67.49

        assert units["dTb"] == "K"

        assert data["model_name"].item() == "Synthetic"


def test_extra_history_export(
    result_inputs,
    tmp_path,
):

    result_inputs["extra_histories"] = {
        "T_DM": np.ones(3),
    }

    result_inputs["extra_units"] = {
        "T_DM": "K",
    }

    result = SignalResult(**result_inputs)

    path = result.save(
        tmp_path / "extra.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        np.testing.assert_array_equal(
            data["extra__T_DM"],
            np.ones(3),
        )

        units = json.loads(
            data["units_json"].item()
        )

        assert units["extra__T_DM"] == "K"


def test_hdf5_export(result, tmp_path):

    h5py = pytest.importorskip("h5py")

    path = result.save(
        tmp_path / "signal.h5"
    )

    with h5py.File(path, "r") as data:

        np.testing.assert_array_equal(
            data["dTb"][:],
            result.dTb,
        )

        assert data["dTb"].attrs["units"] == "K"

        assert data.attrs["model_name"] == "Synthetic"


def test_protect_existing_export(result, tmp_path):

    path = result.save(
        tmp_path / "signal.npz"
    )

    with pytest.raises(FileExistsError):
        result.save(path)

    result.save(path, overwrite=True)


def test_invalid_export_format(result, tmp_path):

    with pytest.raises(ValueError):
        result.save(
            tmp_path / "signal.txt"
        )


# =========================================================
# Plotting
# =========================================================

@pytest.mark.parametrize(
    "method",
    [
        "plot",
        "plot_temperatures",
        "plot_couplings",
        "plot_ionization",
        "plot_optical_depth",
    ],
)
def test_plotting(result, method):

    matplotlib = pytest.importorskip("matplotlib")

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()

    try:

        returned_ax = getattr(result, method)(ax=ax)

        assert returned_ax is ax

        assert len(ax.lines) >= 1

    finally:

        plt.close(fig)


def test_plotting_brightness_units(result):

    matplotlib = pytest.importorskip("matplotlib")

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()

    try:

        result.plot(
            ax=ax,
            units="mK",
        )

        np.testing.assert_allclose(
            ax.lines[0].get_ydata(),
            result.dTb_mK,
        )

    finally:

        plt.close(fig)


# =========================================================
# Extended scientific plotting interface
# =========================================================

@pytest.fixture
def plotting_axes():

    matplotlib = pytest.importorskip("matplotlib")

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()

    yield ax

    plt.close(fig)


@pytest.mark.parametrize(
    "method, expected_scale",
    [
        ("plot", "linear"),
        ("plot_temperatures", "log"),
        ("plot_couplings", "log"),
        ("plot_ionization", "log"),
        ("plot_optical_depth", "linear"),
    ],
)
def test_default_plot_scales(
    result,
    plotting_axes,
    method,
    expected_scale,
):

    ax = getattr(result, method)(
        ax=plotting_axes,
    )

    assert ax.get_yscale() == expected_scale


def test_redshift_plot(result, plotting_axes):

    ax = result.plot(
        ax=plotting_axes,
        x_axis="redshift",
    )

    order = np.argsort(result.redshift)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        result.redshift[order],
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        result.dTb_mK[order],
    )

    assert ax.get_xlabel() == "Redshift"


def test_logarithmic_horizontal_axis(
    result,
    plotting_axes,
):

    ax = result.plot_temperatures(
        ax=plotting_axes,
        x_axis="redshift",
        x_scale="log",
    )

    assert ax.get_xscale() == "log"


def test_symmetric_logarithmic_brightness(
    result,
    plotting_axes,
):

    ax = result.plot(
        ax=plotting_axes,
        y_scale="symlog",
        linthresh=0.1,
    )

    assert ax.get_yscale() == "symlog"


def test_select_individual_history(
    result,
    plotting_axes,
):

    ax = result.plot_temperatures(
        ax=plotting_axes,
        quantities="T_k",
    )

    assert len(ax.lines) == 1

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        result.T_k,
    )


def test_select_multiple_histories(
    result,
    plotting_axes,
):

    ax = result.plot_temperatures(
        ax=plotting_axes,
        quantities=["T_k", "T_s"],
    )

    assert len(ax.lines) == 2


def test_zero_coupling_omitted_on_log_scale(
    result,
    plotting_axes,
):

    ax = result.plot_couplings(
        ax=plotting_axes,
    )

    labels = [
        line.get_label()
        for line in ax.lines
    ]

    assert r"$x_\alpha$" not in labels

    assert np.all(result.x_alpha == 0.)


def test_zero_coupling_retained_on_linear_scale(
    result,
    plotting_axes,
):

    ax = result.plot_couplings(
        ax=plotting_axes,
        y_scale="linear",
        quantities="x_alpha",
    )

    assert len(ax.lines) == 1

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        np.zeros(3),
    )


def test_partial_zero_masking(
    result_inputs,
    plotting_axes,
):

    result_inputs["x_alpha"] = np.array(
        [0., 0.5, 1.]
    )

    result = SignalResult(**result_inputs)

    ax = result.plot_couplings(
        ax=plotting_axes,
        quantities="x_alpha",
        y_scale="log",
    )

    plotted = ax.lines[0].get_ydata()

    np.testing.assert_array_equal(
        np.ma.getmaskarray(plotted),
        [True, False, False],
    )

    np.testing.assert_array_equal(
        result.x_alpha,
        [0., 0.5, 1.],
    )


def test_plot_does_not_modify_result(
    result,
    plotting_axes,
):

    before = result.to_dict(copy=True)

    result.plot_couplings(
        ax=plotting_axes,
        x_axis="redshift",
    )

    for name, original in before.items():

        np.testing.assert_array_equal(
            result.to_dict()[name],
            original,
        )


def test_custom_plot_style(result, plotting_axes):

    ax = result.plot_temperatures(
        ax=plotting_axes,
        quantities="T_k",
        styles={
            "T_k": {
                "color": "red",
                "linestyle": "--",
                "linewidth": 3.,
            },
        },
    )

    line = ax.lines[0]

    assert line.get_color() == "red"

    assert line.get_linestyle() == "--"

    assert line.get_linewidth() == 3.


def test_disable_plot_legend(
    result,
    plotting_axes,
):

    ax = result.plot(
        ax=plotting_axes,
        legend=False,
    )

    assert ax.get_legend() is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x_axis": "invalid"},
        {"x_scale": "invalid"},
        {"y_scale": "invalid"},
        {"quantities": "invalid"},
        {"quantities": "T_color"},
        {"quantities": []},
        {"quantities": ["T_k", "T_k"]},
        {"styles": {"invalid": {}}},
        {"y_scale": "symlog", "linthresh": 0.},
    ],
)
def test_invalid_plot_configuration(
    result,
    plotting_axes,
    kwargs,
):

    with pytest.raises(ValueError):

        result.plot_temperatures(
            ax=plotting_axes,
            **kwargs,
        )


def test_no_positive_logarithmic_data(
    result,
    plotting_axes,
):

    with pytest.raises(ValueError):

        result.plot(
            ax=plotting_axes,
            y_scale="log",
        )


def test_plot_extra_history(
    result_inputs,
    plotting_axes,
):

    result_inputs["extra_histories"] = {
        "T_DM": np.array([10., 5., 2.]),
    }

    result_inputs["extra_units"] = {
        "T_DM": "K",
    }

    result = SignalResult(**result_inputs)

    ax = result.plot_extra(
        "T_DM",
        ax=plotting_axes,
        y_scale="log",
    )

    assert ax.get_yscale() == "log"

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        [10., 5., 2.],
    )


# =========================================================
# Scientific result recovery
# =========================================================

def assert_results_identical(original, recovered):

    assert recovered.model_name == original.model_name

    assert recovered.shape == original.shape

    assert recovered.metadata == original.metadata

    assert recovered.units == original.units

    original_arrays = original.to_dict()

    recovered_arrays = recovered.to_dict()

    assert original_arrays.keys() == recovered_arrays.keys()

    for name, values in original_arrays.items():

        np.testing.assert_array_equal(
            recovered_arrays[name],
            values,
        )

        assert not recovered_arrays[name].flags.writeable


@pytest.mark.parametrize(
    "extension",
    [".npz", ".h5", ".hdf5"],
)
def test_result_roundtrip(
    result,
    tmp_path,
    extension,
):

    if extension != ".npz":
        pytest.importorskip("h5py")

    filename = tmp_path / (
        "result" + extension
    )

    result.save(filename)

    recovered = SignalResult.load(filename)

    assert_results_identical(
        result,
        recovered,
    )


@pytest.mark.parametrize(
    "extension",
    [".npz", ".h5"],
)
def test_extra_history_roundtrip(
    result_inputs,
    tmp_path,
    extension,
):

    if extension != ".npz":
        pytest.importorskip("h5py")

    result_inputs["extra_histories"] = {
        "T_DM": np.array([10., 5., 2.]),
        "heating_rate": np.array([0., 1e-20, 2e-20]),
    }

    result_inputs["extra_units"] = {
        "T_DM": "K",
        "heating_rate": "erg s^-1",
    }

    result = SignalResult(**result_inputs)

    filename = tmp_path / (
        "extras" + extension
    )

    result.save(filename)

    recovered = SignalResult.load(filename)

    assert_results_identical(
        result,
        recovered,
    )

    assert recovered.extra_units["T_DM"] == "K"

    assert recovered.extra_units["heating_rate"] == (
        "erg s^-1"
    )


@pytest.mark.parametrize(
    "extension",
    [".npz", ".h5"],
)
@pytest.mark.parametrize(
    "shape",
    [(), (1, 3), (3, 1)],
)
def test_shaped_result_roundtrip(
    result_inputs,
    tmp_path,
    extension,
    shape,
):

    if extension != ".npz":
        pytest.importorskip("h5py")

    for name, value in result_inputs.items():

        if isinstance(value, np.ndarray):

            if shape == ():

                result_inputs[name] = np.asarray(
                    value[0]
                )

            else:

                result_inputs[name] = value.reshape(
                    shape
                )

    result = SignalResult(**result_inputs)

    filename = tmp_path / (
        "shaped" + extension
    )

    result.save(filename)

    recovered = SignalResult.load(filename)

    assert_results_identical(
        result,
        recovered,
    )

    assert recovered.shape == shape


@pytest.mark.parametrize(
    "extension",
    [".npz", ".h5"],
)
def test_optional_history_roundtrip(
    result_inputs,
    tmp_path,
    extension,
):

    if extension != ".npz":
        pytest.importorskip("h5py")

    result_inputs["T_CMB"] = np.array(
        [387., 194., 129.]
    )

    result_inputs["T_color"] = np.array(
        [200., 100., 50.]
    )

    result_inputs["x_c_HH"] = np.array(
        [2., 0.6, 0.3]
    )

    result_inputs["x_c_eH"] = np.array(
        [0.8, 0.3, 0.15]
    )

    result_inputs["x_c_pH"] = np.array(
        [0.2, 0.1, 0.05]
    )

    result = SignalResult(**result_inputs)

    filename = tmp_path / (
        "optional" + extension
    )

    result.save(filename)

    recovered = SignalResult.load(filename)

    assert_results_identical(
        result,
        recovered,
    )


def test_nested_metadata_roundtrip(
    result_inputs,
    tmp_path,
):

    result_inputs["metadata"] = {
        "cosmology": {
            "H0": 67.49,
            "omega_b_h2": 0.02237,
        },
        "solver": {
            "method": "Radau",
            "tolerances": [1e-6, 1e-7],
        },
        "physical_assumptions": {
            "astrophysical_heating": False,
            "T_color": None,
        },
    }

    result = SignalResult(**result_inputs)

    filename = tmp_path / "metadata.npz"

    result.save(filename)

    recovered = SignalResult.load(filename)

    assert_results_identical(
        result,
        recovered,
    )

    with pytest.raises(TypeError):

        recovered.metadata["cosmology"]["H0"] = 70.


def test_loaded_array_is_read_only(
    result,
    tmp_path,
):

    filename = tmp_path / "immutable.npz"

    result.save(filename)

    recovered = SignalResult.load(filename)

    with pytest.raises(ValueError):
        recovered.T_k[0] = 1000.

    with pytest.raises(ValueError):
        recovered.T_k.setflags(write=True)


def test_missing_result_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        SignalResult.load(
            tmp_path / "missing.npz"
        )


def test_unsupported_load_format(tmp_path):

    with pytest.raises(ValueError):

        SignalResult.load(
            tmp_path / "result.txt"
        )


# ---------------------------------------------------------
# Malformed or incompatible result files
# ---------------------------------------------------------

@pytest.fixture
def saved_result_arrays(result, tmp_path):

    filename = tmp_path / "original.npz"

    result.save(filename)

    with np.load(
        filename,
        allow_pickle=False,
    ) as archive:

        return {
            name: archive[name].copy()
            for name in archive.files
        }


def test_unsupported_format_version(
    saved_result_arrays,
    tmp_path,
):

    saved_result_arrays["format_version"] = (
        np.array("999.0")
    )

    filename = tmp_path / "future_version.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(
        ValueError,
        match="format version",
    ):

        SignalResult.load(filename)


def test_missing_scientific_history(
    saved_result_arrays,
    tmp_path,
):

    del saved_result_arrays["T_k"]

    filename = tmp_path / "missing_history.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(
        ValueError,
        match="Missing scientific histories",
    ):

        SignalResult.load(filename)


def test_missing_result_metadata(
    saved_result_arrays,
    tmp_path,
):

    del saved_result_arrays["metadata_json"]

    filename = tmp_path / "missing_metadata.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(
        ValueError,
        match="Missing result metadata",
    ):

        SignalResult.load(filename)


def test_inconsistent_stored_units(
    saved_result_arrays,
    tmp_path,
):

    units = json.loads(
        saved_result_arrays["units_json"].item()
    )

    units["T_k"] = "mK"

    saved_result_arrays["units_json"] = np.array(
        json.dumps(units)
    )

    filename = tmp_path / "invalid_units.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(
        ValueError,
        match="units",
    ):

        SignalResult.load(filename)


def test_corrupted_history_shape(
    saved_result_arrays,
    tmp_path,
):

    saved_result_arrays["T_k"] = np.ones(20)

    filename = tmp_path / "invalid_shape.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(ValueError):

        SignalResult.load(filename)


def test_nonfinite_loaded_history(
    saved_result_arrays,
    tmp_path,
):

    saved_result_arrays["T_k"][0] = np.nan

    filename = tmp_path / "invalid_history.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(ValueError):

        SignalResult.load(filename)


def test_reject_pickled_arrays(
    saved_result_arrays,
    tmp_path,
):

    saved_result_arrays["T_k"] = np.array(
        [{"invalid": True}],
        dtype=object,
    )

    filename = tmp_path / "pickled_array.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(ValueError):

        SignalResult.load(filename)


def test_unrecognized_history(
    saved_result_arrays,
    tmp_path,
):

    saved_result_arrays["unrecognized"] = np.ones(3)

    filename = tmp_path / "unknown_history.npz"

    np.savez_compressed(
        filename,
        **saved_result_arrays,
    )

    with pytest.raises(
        ValueError,
        match="Unrecognized scientific history",
    ):

        SignalResult.load(filename)
