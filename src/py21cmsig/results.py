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
        *,
        x_axis="frequency",
        x_scale="linear",
        y_scale="linear",
        figsize=(9, 5),
        quantities=None,
        legend=True,
        grid=True,
        styles=None,
        linthresh=1e-3,
    ):
        """Plot selected physical histories.

        Parameters
        ----------
        x_axis : {"frequency", "redshift"}
            Horizontal observational coordinate.
        x_scale : {"linear", "log"}
            Horizontal axis scaling.
        y_scale : {"linear", "log", "symlog"}
            Vertical axis scaling.
        quantities : str or sequence of str, optional
            Physical histories to display.
        styles : mapping, optional
            Matplotlib keyword arguments for individual
            histories, keyed by their scientific names.
        linthresh : float
            Linear-region threshold for symlog scaling,
            expressed in the plotted vertical units.

        Notes
        -----
        Nonpositive values are masked on logarithmic axes.
        The underlying scientific data are never modified.
        """

        if self.frequencies.ndim > 1:
            raise ValueError(
                "Plotting requires scalar or "
                "one-dimensional frequency data."
            )

        if x_axis not in {"frequency", "redshift"}:
            raise ValueError(
                "x_axis must be 'frequency' or 'redshift'."
            )

        if x_scale not in {"linear", "log"}:
            raise ValueError(
                "x_scale must be 'linear' or 'log'."
            )

        if y_scale not in {"linear", "log", "symlog"}:
            raise ValueError(
                "y_scale must be 'linear', 'log', or 'symlog'."
            )

        if y_scale == "symlog":
            if not np.isfinite(linthresh) or linthresh <= 0:
                raise ValueError(
                    "linthresh must be finite and positive."
                )

        # Select physical histories.

        if quantities is None:
            quantities = [
                name
                for name, (_, values) in histories.items()
                if values is not None
            ]

        elif isinstance(quantities, str):
            quantities = [quantities]

        else:
            quantities = list(quantities)

        if not quantities:
            raise ValueError(
                "At least one history must be selected."
            )

        if len(set(quantities)) != len(quantities):
            raise ValueError(
                "Duplicate history selections are not allowed."
            )

        for name in quantities:

            if name not in histories:
                raise ValueError(
                    f"Unknown history {name!r}. "
                    f"Available histories: {list(histories)}"
                )

            if histories[name][1] is None:
                raise ValueError(
                    f"History {name!r} is unavailable."
                )

        if styles is None:
            styles = {}

        unknown_styles = set(styles) - set(histories)

        if unknown_styles:
            raise ValueError(
                f"Unknown style keys: {unknown_styles}"
            )

        # Select and sort the observational coordinate.

        if x_axis == "frequency":

            x = np.atleast_1d(self.frequencies)

            xlabel = "Frequency [MHz]"

        else:

            x = np.atleast_1d(self.redshift)

            xlabel = "Redshift"

        order = np.argsort(x, kind="stable")

        x = x[order]

        # Prepare plotting data without altering the result.

        prepared = []

        for name in quantities:

            label, values = histories[name]

            y = np.atleast_1d(values)[order]

            valid = np.ones(x.shape, dtype=bool)

            if x_scale == "log":
                valid &= x > 0

            if y_scale == "log":
                valid &= y > 0

            if not np.any(valid):
                continue

            # Preserve gaps instead of connecting curves
            # across invalid logarithmic data.

            x_plot = np.ma.masked_where(
                ~valid,
                x,
            )

            y_plot = np.ma.masked_where(
                ~valid,
                y,
            )

            prepared.append(
                (name, label, x_plot, y_plot)
            )

        if not prepared:
            raise ValueError(
                "No valid data remain for the requested "
                "histories and axis scales."
            )

        # Matplotlib remains an optional dependency.

        try:
            import matplotlib.pyplot as plt

        except ImportError as exc:
            raise ImportError(
                "Plotting requires matplotlib. "
                "Install py21cmsig[plot]."
            ) from exc

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        for name, label, x_plot, y_plot in prepared:

            kwargs = {
                "label": label,
                "linewidth": 1.8,
            }

            if self.size == 1:
                kwargs["marker"] = "o"

            kwargs.update(styles.get(name, {}))

            ax.plot(
                x_plot,
                y_plot,
                **kwargs,
            )

        ax.set_xlabel(xlabel)

        ax.set_ylabel(ylabel)

        ax.set_title(
            f"{self.model_name}: {title}"
        )

        ax.set_xscale(x_scale)

        if y_scale == "symlog":

            ax.set_yscale(
                y_scale,
                linthresh=linthresh,
            )

        else:

            ax.set_yscale(y_scale)

        ax.grid(
            grid,
            which="major",
        )

        if legend:
            ax.legend()

        elif ax.get_legend() is not None:
            ax.get_legend().remove()

        return ax

    def plot(self, ax=None, units="mK", **kwargs):
        """Plot the global differential brightness signal."""

        if units == "mK":

            values = self.dTb_mK

        elif units == "K":

            values = self.dTb

        else:

            raise ValueError(
                "Brightness units must be 'K' or 'mK'."
            )

        kwargs.setdefault("y_scale", "linear")

        return self._plot_histories(
            {
                "dTb": (r"$\delta T_b$", values),
            },
            ylabel=f"Brightness temperature [{units}]",
            title="Global 21-cm signal",
            ax=ax,
            **kwargs,
        )

    def plot_temperatures(self, ax=None, **kwargs):
        """Plot available thermal histories."""

        kwargs.setdefault("y_scale", "log")

        return self._plot_histories(
            {
                "T_k": (r"$T_k$", self.T_k),
                "T_s": (r"$T_s$", self.T_s),
                "T_radio": (
                    r"$T_{\mathrm{radio}}$",
                    self.T_radio,
                ),
                "T_CMB": (
                    r"$T_{\mathrm{CMB}}$",
                    self.T_CMB,
                ),
                "T_color": (
                    r"$T_{\mathrm{color}}$",
                    self.T_color,
                ),
            },
            ylabel="Temperature [K]",
            title="Thermal histories",
            ax=ax,
            **kwargs,
        )

    def plot_couplings(self, ax=None, **kwargs):
        """Plot available spin coupling coefficients."""

        kwargs.setdefault("y_scale", "log")

        return self._plot_histories(
            {
                "x_c": (r"$x_c$", self.x_c),
                "x_alpha": (
                    r"$x_\alpha$",
                    self.x_alpha,
                ),
                "x_rad": (
                    r"$x_{\mathrm{rad}}$",
                    self.x_rad,
                ),
                "x_c_HH": (
                    r"$x_c^{\mathrm{HH}}$",
                    self.x_c_HH,
                ),
                "x_c_eH": (
                    r"$x_c^{\mathrm{eH}}$",
                    self.x_c_eH,
                ),
                "x_c_pH": (
                    r"$x_c^{\mathrm{pH}}$",
                    self.x_c_pH,
                ),
            },
            ylabel="Coupling coefficient",
            title="Spin coupling",
            ax=ax,
            **kwargs,
        )

    def plot_ionization(self, ax=None, **kwargs):
        """Plot ionization histories."""

        kwargs.setdefault("y_scale", "log")

        return self._plot_histories(
            {
                "x_e": (r"$x_e$", self.x_e),
                "x_HI": (
                    r"$x_{\mathrm{HI}}$",
                    self.x_HI,
                ),
                "x_HII": (
                    r"$x_{\mathrm{HII}}$",
                    self.x_HII,
                ),
            },
            ylabel="Abundance",
            title="Ionization histories",
            ax=ax,
            **kwargs,
        )

    def plot_optical_depth(self, ax=None, **kwargs):
        """Plot the 21-cm optical depth."""

        kwargs.setdefault("y_scale", "linear")

        return self._plot_histories(
            {
                "tau_21": (
                    r"$\tau_{21}$",
                    self.tau_21,
                ),
            },
            ylabel="Optical depth",
            title="21-cm optical depth",
            ax=ax,
            **kwargs,
        )

    def plot_extra(self, name, ax=None, **kwargs):
        """Plot a model-specific physical history."""

        if name not in self.extra_histories:
            raise KeyError(
                f"No extra history named {name!r}."
            )

        return self._plot_histories(
            {
                name: (
                    name,
                    self.extra_histories[name],
                ),
            },
            ylabel=self.extra_units[name],
            title=name,
            ax=ax,
            **kwargs,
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

    @classmethod
    def load(cls, filename):
        """Recover a previously exported scientific result.

        Parameters
        ----------
        filename : str or pathlib.Path
            Path to a py21cmsig NPZ or HDF5 result file.

        Returns
        -------
        SignalResult
            Reconstructed scientific result containing
            the original physical histories and metadata.

        Notes
        -----
        Loading does not perform any cosmological calculations.

        The existing SignalResult constructor validates the
        recovered arrays and restores their read-only status.

        Only explicitly supported file format versions are
        accepted. Pickled NumPy objects are not permitted.
        """

        import json
        from pathlib import Path

        path = Path(filename)
        suffix = path.suffix.lower()

        if suffix not in {".npz", ".h5", ".hdf5"}:
            raise ValueError(
                f"Unsupported result file format: {suffix!r}."
            )

        if not path.is_file():
            raise FileNotFoundError(path)

        header_names = {
            "format_version",
            "model_name",
            "metadata_json",
            "units_json",
        }

        def read_text(value):
            """Normalize stored scalar text."""

            if isinstance(value, np.ndarray):

                if value.ndim != 0:
                    raise ValueError(
                        "Expected scalar text metadata."
                    )

                value = value.item()

            if isinstance(value, bytes):
                value = value.decode("utf-8")

            if not isinstance(value, str):
                raise ValueError(
                    "Expected text metadata."
                )

            return value

        def read_header(container):

            missing = header_names - set(container.keys())

            if missing:
                raise ValueError(
                    f"Missing result metadata: {sorted(missing)}"
                )

            header = {
                name: read_text(container[name])
                for name in header_names
            }

            if header["format_version"] != "1.0":
                raise ValueError(
                    "Unsupported SignalResult format version: "
                    f"{header['format_version']!r}."
                )

            return header

        # -------------------------------------------------
        # NumPy compressed archive
        # -------------------------------------------------

        if suffix == ".npz":

            with np.load(
                path,
                allow_pickle=False,
            ) as archive:

                header = read_header(archive)

                arrays = {
                    name: archive[name].copy()
                    for name in archive.files
                    if name not in header_names
                }

            dataset_units = None

        # -------------------------------------------------
        # HDF5
        # -------------------------------------------------

        else:

            try:
                import h5py

            except ImportError as exc:
                raise ImportError(
                    "HDF5 loading requires h5py. "
                    "Install py21cmsig[storage]."
                ) from exc

            with h5py.File(path, "r") as archive:

                header = read_header(archive.attrs)

                arrays = {}
                dataset_units = {}

                for name, dataset in archive.items():

                    if not isinstance(dataset, h5py.Dataset):
                        raise ValueError(
                            f"Unexpected HDF5 object: {name!r}."
                        )

                    arrays[name] = np.asarray(dataset[()])

                    if "units" in dataset.attrs:
                        dataset_units[name] = read_text(
                            dataset.attrs["units"]
                        )

        # -------------------------------------------------
        # Recover scientific metadata
        # -------------------------------------------------

        metadata = json.loads(
            header["metadata_json"]
        )

        stored_units = json.loads(
            header["units_json"]
        )

        if not isinstance(metadata, dict):
            raise ValueError(
                "Stored metadata must be a dictionary."
            )

        if not isinstance(stored_units, dict):
            raise ValueError(
                "Stored units must be a dictionary."
            )

        # Exported extra histories use the extra__ prefix
        # in both array names and serialized unit names.
        # Normalize the unit keys to their public scientific
        # names before reconstructing the result.

        normalized_units = {}

        for name, unit in stored_units.items():

            scientific_name = (
                name[len("extra__"):]
                if name.startswith("extra__")
                else name
            )

            if scientific_name in normalized_units:
                raise ValueError(
                    f"Duplicate stored units for "
                    f"{scientific_name!r}."
                )

            normalized_units[scientific_name] = unit

        stored_units = normalized_units

        required = {
            "frequencies",
            "redshift",
            "dTb",
            "T_k",
            "T_s",
            "T_radio",
            "x_e",
            "x_HI",
            "x_HII",
            "x_c",
            "x_alpha",
            "x_rad",
            "tau_21",
        }

        optional = {
            "T_CMB",
            "T_color",
            "x_c_HH",
            "x_c_eH",
            "x_c_pH",
        }

        missing = required - set(arrays)

        if missing:
            raise ValueError(
                f"Missing scientific histories: {sorted(missing)}"
            )

        histories = {}
        extras = {}
        extra_units = {}

        for name, values in arrays.items():

            if name in required or name in optional:

                histories[name] = values

            elif name.startswith("extra__"):

                extra_name = name[len("extra__"):]

                extras[extra_name] = values

                if extra_name not in stored_units:
                    raise ValueError(
                        f"Missing units for {extra_name!r}."
                    )

                extra_units[extra_name] = (
                    stored_units[extra_name]
                )

            else:

                raise ValueError(
                    f"Unrecognized scientific history: {name!r}."
                )

        # -------------------------------------------------
        # Reconstruct and validate the scientific result
        # -------------------------------------------------

        result = cls(
            **histories,
            model_name=header["model_name"],
            metadata=metadata,
            extra_histories=extras,
            extra_units=extra_units,
        )

        if dict(result.units) != stored_units:
            raise ValueError(
                "Stored units do not match the expected "
                "scientific result units."
            )

        if dataset_units is not None:

            for name, unit in dataset_units.items():

                scientific_name = (
                    name[len("extra__"):]
                    if name.startswith("extra__")
                    else name
                )

                if result.units[scientific_name] != unit:
                    raise ValueError(
                        f"Inconsistent HDF5 units for {name!r}."
                    )

        return result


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
