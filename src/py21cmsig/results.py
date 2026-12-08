"""Scientific result containers for global 21-cm models.

This module stores, presents, and exports scientific results.
It does not implement cosmological or atomic physics calculations.

Unit conventions
----------------
Frequency: MHz
Temperature: K
Redshift: dimensionless
Abundances: dimensionless
Coupling coefficients: dimensionless
Optical depth: dimensionless
"""

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping

import json

import numpy as np


# =========================================================
# Standard physical quantities and units
# =========================================================

_STANDARD_UNITS = MappingProxyType({
    "frequencies": "MHz",
    "redshift": "dimensionless",
    "dTb": "K",
    "T_k": "K",
    "T_s": "K",
    "T_radio": "K",
    "T_CMB": "K",
    "T_color": "K",
    "x_e": "dimensionless",
    "x_HI": "dimensionless",
    "x_HII": "dimensionless",
    "x_c": "dimensionless",
    "x_c_HH": "dimensionless",
    "x_c_eH": "dimensionless",
    "x_c_pH": "dimensionless",
    "x_alpha": "dimensionless",
    "x_rad": "dimensionless",
    "tau_21": "dimensionless",
})


# =========================================================
# Internal utilities
# =========================================================

def _immutable_array(value, name, shape=None):
    """Create an independent, immutable float64 array."""

    array = np.asarray(value, dtype=np.float64)

    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    if shape is not None and array.shape != shape:
        raise ValueError(
            f"{name} has shape {array.shape}; "
            f"expected {shape}."
        )

    # An immutable bytes object prevents users from
    # re-enabling the NumPy WRITEABLE flag.

    immutable = np.frombuffer(
        array.tobytes(),
        dtype=np.float64,
    ).reshape(array.shape)

    return immutable


def _plain_metadata(value):
    """Convert metadata into JSON-compatible Python objects."""

    if isinstance(value, Mapping):
        return {
            key: _plain_metadata(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _plain_metadata(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return _plain_metadata(value.tolist())

    if isinstance(value, np.generic):
        return _plain_metadata(value.item())

    return value


def _freeze_metadata(value):
    """Recursively make JSON-compatible metadata immutable."""

    if isinstance(value, dict):
        return MappingProxyType({
            key: _freeze_metadata(item)
            for key, item in value.items()
        })

    if isinstance(value, list):
        return tuple(
            _freeze_metadata(item)
            for item in value
        )

    return value


# =========================================================
# Scientific result container
# =========================================================

@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SignalResult:
    """Immutable output from a global 21-cm model evaluation.

    Every physical history must match the shape of the
    input frequency array.

    Scalar, one-dimensional, and multidimensional results
    are supported.

    Optional physical histories may be omitted when they
    are not relevant to a particular model.

    Additional model-specific histories can be supplied
    through extra_histories, with explicit units supplied
    through extra_units.
    """

    # Observational coordinates

    frequencies: np.ndarray
    redshift: np.ndarray

    # Global 21-cm signal

    dTb: np.ndarray

    # Thermal histories

    T_k: np.ndarray
    T_s: np.ndarray
    T_radio: np.ndarray

    # Ionization histories

    x_e: np.ndarray
    x_HI: np.ndarray
    x_HII: np.ndarray

    # Spin coupling

    x_c: np.ndarray
    x_alpha: np.ndarray
    x_rad: np.ndarray

    # Radiative transfer

    tau_21: np.ndarray

    # Optional detailed physical histories

    T_CMB: np.ndarray | None = None
    T_color: np.ndarray | None = None

    x_c_HH: np.ndarray | None = None
    x_c_eH: np.ndarray | None = None
    x_c_pH: np.ndarray | None = None

    # Model identification and reproducibility

    model_name: str = "Unknown"

    metadata: Mapping = field(default_factory=dict)

    # Model-specific extensions

    extra_histories: Mapping = field(
        default_factory=dict
    )

    extra_units: Mapping = field(
        default_factory=dict
    )

    def __post_init__(self):

        # Validate observational coordinates.

        frequencies = _immutable_array(
            self.frequencies,
            "frequencies",
        )

        if np.any(frequencies <= 0):
            raise ValueError(
                "Frequencies must be positive."
            )

        object.__setattr__(
            self,
            "frequencies",
            frequencies,
        )

        shape = frequencies.shape

        # Validate all standard physical histories.

        for name in _STANDARD_UNITS:

            if name == "frequencies":
                continue

            value = getattr(self, name)

            if value is None:

                if name not in {
                    "T_CMB",
                    "T_color",
                    "x_c_HH",
                    "x_c_eH",
                    "x_c_pH",
                }:
                    raise ValueError(
                        f"{name} is required."
                    )

                continue

            array = _immutable_array(
                value,
                name,
                shape=shape,
            )

            object.__setattr__(
                self,
                name,
                array,
            )

        # Validate model identification.

        if not isinstance(self.model_name, str):
            raise TypeError(
                "model_name must be a string."
            )

        if not self.model_name.strip():
            raise ValueError(
                "model_name cannot be empty."
            )

        # Validate and preserve reproducibility metadata.
        #
        # Metadata must be JSON serializable so that files
        # can be read without Python pickle.

        if not isinstance(self.metadata, Mapping):
            raise TypeError(
                "metadata must be a mapping."
            )

        metadata = json.loads(
            json.dumps(
                _plain_metadata(self.metadata),
                allow_nan=False,
            )
        )

        object.__setattr__(
            self,
            "metadata",
            _freeze_metadata(metadata),
        )

        # Validate model-specific physical histories.

        histories = {}

        units = dict(self.extra_units)

        if set(units) != set(self.extra_histories):
            raise ValueError(
                "Every extra history must have "
                "exactly one corresponding unit."
            )

        for name, value in self.extra_histories.items():

            if (
                not isinstance(name, str)
                or not name.isidentifier()
            ):
                raise ValueError(
                    "Extra history names must be "
                    "valid Python identifiers."
                )

            if name in _STANDARD_UNITS:
                raise ValueError(
                    f"{name} is a standard history."
                )

            if hasattr(self, name):
                raise ValueError(
                    f"{name} conflicts with a "
                    "SignalResult attribute."
                )

            if (
                not isinstance(units[name], str)
                or not units[name].strip()
            ):
                raise ValueError(
                    f"Invalid units for {name}."
                )

            histories[name] = _immutable_array(
                value,
                name,
                shape=shape,
            )

        object.__setattr__(
            self,
            "extra_histories",
            MappingProxyType(histories),
        )

        object.__setattr__(
            self,
            "extra_units",
            MappingProxyType(units),
        )


    # =====================================================
    # Convenience properties
    # =====================================================

    @property
    def dTb_mK(self):
        """Differential brightness temperature in mK."""

        return self.dTb * 1e3

    @property
    def shape(self):
        """Shape of the evaluated frequency array."""

        return self.frequencies.shape

    @property
    def size(self):
        """Total number of evaluated frequencies."""

        return self.frequencies.size

    @property
    def units(self):
        """Units of all available physical histories."""

        units = {
            name: unit
            for name, unit in _STANDARD_UNITS.items()
            if getattr(self, name) is not None
        }

        units.update(self.extra_units)

        return MappingProxyType(units)


    # =====================================================
    # Scientific summaries
    # =====================================================

    def summary(self):
        """Return a dictionary summarizing the signal."""

        index = np.argmin(self.dTb)

        flat = lambda array: np.asarray(array).ravel()

        return {
            "model_name": self.model_name,
            "number_of_frequencies": self.size,
            "minimum_frequency_MHz": float(
                np.min(self.frequencies)
            ),
            "maximum_frequency_MHz": float(
                np.max(self.frequencies)
            ),
            "minimum_dTb_mK": float(
                flat(self.dTb_mK)[index]
            ),
            "maximum_dTb_mK": float(
                np.max(self.dTb_mK)
            ),
            "frequency_at_minimum_MHz": float(
                flat(self.frequencies)[index]
            ),
            "redshift_at_minimum": float(
                flat(self.redshift)[index]
            ),
            "T_k_at_minimum_K": float(
                flat(self.T_k)[index]
            ),
            "T_s_at_minimum_K": float(
                flat(self.T_s)[index]
            ),
            "tau_21_at_minimum": float(
                flat(self.tau_21)[index]
            ),
        }

    def __repr__(self):

        summary = self.summary()

        return (
            f"SignalResult("
            f"model_name={self.model_name!r}, "
            f"shape={self.shape}, "
            f"minimum_dTb="
            f"{summary['minimum_dTb_mK']:.6f} mK, "
            f"frequency_at_minimum="
            f"{summary['frequency_at_minimum_MHz']:.6f} MHz)"
        )


    # =====================================================
    # Plotting utilities
    # =====================================================

    def _plot_histories(
        self,
        histories,
        ylabel,
        title,
        ax=None,
    ):
        """Plot selected histories without modifying data."""

        if self.frequencies.ndim > 1:
            raise ValueError(
                "Plotting requires scalar or "
                "one-dimensional frequency data."
            )

        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Plotting requires matplotlib. "
                "Install py21cmsig[plot]."
            ) from exc

        if ax is None:
            _, ax = plt.subplots(figsize=(9, 5))

        frequencies = np.atleast_1d(
            self.frequencies
        )

        order = np.argsort(frequencies)

        for label, values in histories.items():

            if values is None:
                continue

            values = np.atleast_1d(values)

            ax.plot(
                frequencies[order],
                values[order],
                label=label,
                marker="o" if self.size == 1 else None,
            )

        ax.set_xlabel("Frequency [MHz]")
        ax.set_ylabel(ylabel)

        ax.set_title(
            f"{self.model_name}: {title}"
        )

        ax.grid(alpha=0.25)
        ax.legend()

        return ax

    def plot(self, ax=None, units="mK"):
        """Plot the global differential brightness signal."""

        if units == "mK":
            values = self.dTb_mK
        elif units == "K":
            values = self.dTb
        else:
            raise ValueError(
                "Brightness units must be 'K' or 'mK'."
            )

        return self._plot_histories(
            {
                r"$\delta T_b$": values,
            },
            ylabel=f"Brightness temperature [{units}]",
            title="Global 21-cm signal",
            ax=ax,
        )

    def plot_temperatures(self, ax=None):
        """Plot available thermal histories."""

        return self._plot_histories(
            {
                r"$T_k$": self.T_k,
                r"$T_s$": self.T_s,
                r"$T_{\mathrm{radio}}$": self.T_radio,
                r"$T_{\mathrm{CMB}}$": self.T_CMB,
                r"$T_{\mathrm{color}}$": self.T_color,
            },
            ylabel="Temperature [K]",
            title="Thermal histories",
            ax=ax,
        )

    def plot_couplings(self, ax=None):
        """Plot available spin coupling coefficients."""

        return self._plot_histories(
            {
                r"$x_c$": self.x_c,
                r"$x_\alpha$": self.x_alpha,
                r"$x_{\mathrm{rad}}$": self.x_rad,
                r"$x_c^{\mathrm{HH}}$": self.x_c_HH,
                r"$x_c^{\mathrm{eH}}$": self.x_c_eH,
                r"$x_c^{\mathrm{pH}}$": self.x_c_pH,
            },
            ylabel="Coupling coefficient",
            title="Spin coupling",
            ax=ax,
        )

    def plot_ionization(self, ax=None):
        """Plot ionization histories."""

        return self._plot_histories(
            {
                r"$x_e$": self.x_e,
                r"$x_{\mathrm{HI}}$": self.x_HI,
                r"$x_{\mathrm{HII}}$": self.x_HII,
            },
            ylabel="Abundance",
            title="Ionization histories",
            ax=ax,
        )

    def plot_optical_depth(self, ax=None):
        """Plot the 21-cm optical depth."""

        return self._plot_histories(
            {
                r"$\tau_{21}$": self.tau_21,
            },
            ylabel="Optical depth",
            title="21-cm optical depth",
            ax=ax,
        )

    def plot_extra(self, name, ax=None):
        """Plot a model-specific physical history."""

        if name not in self.extra_histories:
            raise KeyError(
                f"No extra history named {name!r}."
            )

        return self._plot_histories(
            {
                name: self.extra_histories[name],
            },
            ylabel=self.extra_units[name],
            title=name,
            ax=ax,
        )


    # =====================================================
    # Scientific data export
    # =====================================================

    def to_dict(self, copy=False):
        """Return all available physical histories.

        By default, arrays reference the immutable result.
        With copy=True, independent writable arrays are
        returned for downstream analysis.
        """

        histories = {
            name: getattr(self, name)
            for name in _STANDARD_UNITS
            if getattr(self, name) is not None
        }

        histories.update(self.extra_histories)

        if copy:
            return {
                name: values.copy()
                for name, values in histories.items()
            }

        return histories

    def save(self, filename, overwrite=False):
        """Save numerical histories, units, and metadata.

        Supported formats
        -----------------
        .npz: Compressed NumPy archive.
        .h5 or .hdf5: HDF5 scientific data file.

        Additional physical histories use the prefix
        'extra__' in exported dataset names.

        Existing files are protected unless
        overwrite=True is explicitly supplied.
        """

        path = Path(filename)

        extension = path.suffix.lower()

        if extension not in {
            ".npz",
            ".h5",
            ".hdf5",
        }:
            raise ValueError(
                "Supported formats: .npz, .h5, .hdf5."
            )

        arrays = {
            name: getattr(self, name)
            for name in _STANDARD_UNITS
            if getattr(self, name) is not None
        }

        units = {
            name: _STANDARD_UNITS[name]
            for name in arrays
        }

        for name, values in self.extra_histories.items():

            export_name = f"extra__{name}"

            arrays[export_name] = values

            units[export_name] = self.extra_units[name]

        metadata_json = json.dumps(
            _plain_metadata(self.metadata),
            indent=2,
            allow_nan=False,
        )

        units_json = json.dumps(
            units,
            indent=2,
        )

        if extension == ".npz":

            mode = "wb" if overwrite else "xb"

            with path.open(mode) as handle:

                np.savez_compressed(
                    handle,
                    **arrays,
                    model_name=self.model_name,
                    metadata_json=metadata_json,
                    units_json=units_json,
                    format_version="1.0",
                )

        else:

            try:
                import h5py
            except ImportError as exc:
                raise ImportError(
                    "HDF5 export requires h5py. "
                    "Install py21cmsig[storage]."
                ) from exc

            mode = "w" if overwrite else "x"

            with h5py.File(path, mode) as handle:

                handle.attrs["model_name"] = (
                    self.model_name
                )

                handle.attrs["metadata_json"] = (
                    metadata_json
                )

                handle.attrs["units_json"] = (
                    units_json
                )

                handle.attrs["format_version"] = "1.0"

                for name, values in arrays.items():

                    dataset = handle.create_dataset(
                        name,
                        data=values,
                    )

                    dataset.attrs["units"] = units[name]

        return path
