"""Common interface for global 21-cm cosmological models.

The base class provides shared configuration, input validation,
evaluation conventions, and scientific provenance.

Specific cosmological models implement their physical calculations
through the protected _evaluate method.

Unit conventions
----------------
Frequency: MHz
Brightness temperature: K
Physical temperatures: K
Redshift: dimensionless
"""

from abc import ABC, abstractmethod
from dataclasses import asdict

import numpy as np

from ..constants import A_10, NU_21_HZ
from ..cosmology import Cosmology, frequency_to_redshift
from ..configuration import SolverConfig
from ..spin_solver import SpinSolverConfig
from ..coupling import CollisionRates
from ..results import SignalResult


class BaseSignalModel(ABC):
    """Abstract base class for global 21-cm signal models.

    Parameters
    ----------
    cosmology : Cosmology, optional
        Cosmological parameters.

    precision : str, optional
        Numerical precision profile. Defaults to "standard"
        when an explicit solver configuration is not supplied.

    solver_config : SolverConfig, optional
        Explicit thermal solver configuration.

    radiative_feedback : str, optional
        Radiative feedback prescription. Defaults to
        "self_consistent".

    spin_solver : str, optional
        Spin equilibrium solver. Defaults to "auto".

    spin_config : SpinSolverConfig, optional
        Explicit spin equilibrium configuration.

    collision_interpolation : str
        Atomic collision-rate interpolation method.

    include_protons : bool
        Include proton-hydrogen collisions.

    optical_depth : str
        Brightness temperature formulation.

    Notes
    -----
    Fundamental physical and atomic constants are fixed
    package-wide. Cosmological parameters, numerical settings,
    and model-specific physical parameters are configurable.
    """

    model_name = "BaseSignalModel"

    _SUPPORTED_OPTICAL_DEPTH = frozenset({
        "direct",
        "direct_thin",
        "thin",
        "effective",
    })

    def __init__(
        self,
        cosmology=None,
        *,
        precision=None,
        solver_config=None,
        radiative_feedback=None,
        spin_solver=None,
        spin_config=None,
        collision_interpolation="log_pchip",
        include_protons=True,
        optical_depth="direct",
    ):

        # Cosmological configuration.

        if cosmology is None:
            cosmology = Cosmology()

        if not isinstance(cosmology, Cosmology):
            raise TypeError(
                "cosmology must be a Cosmology instance."
            )

        # Thermal solver configuration.

        if solver_config is not None:

            if precision is not None:
                raise ValueError(
                    "Specify either precision or "
                    "solver_config, not both."
                )

            if not isinstance(
                solver_config,
                SolverConfig,
            ):
                raise TypeError(
                    "solver_config must be a "
                    "SolverConfig instance."
                )

        else:

            solver_config = SolverConfig.from_precision(
                "standard"
                if precision is None
                else precision
            )

        # Spin equilibrium configuration.

        if spin_config is not None:

            if (
                radiative_feedback is not None
                or spin_solver is not None
            ):
                raise ValueError(
                    "Specify either spin_config or "
                    "individual spin solver options."
                )

            if not isinstance(
                spin_config,
                SpinSolverConfig,
            ):
                raise TypeError(
                    "spin_config must be a "
                    "SpinSolverConfig instance."
                )

        else:

            spin_config = SpinSolverConfig(
                radiative_feedback=(
                    "self_consistent"
                    if radiative_feedback is None
                    else radiative_feedback
                ),
                spin_solver=(
                    "auto"
                    if spin_solver is None
                    else spin_solver
                ),
            )

        # Atomic collision configuration.
        #
        # Use the existing CollisionRates constructor
        # to validate the interpolation method.

        collision_rates = CollisionRates(
            method=collision_interpolation
        )

        if not isinstance(
            include_protons,
            (bool, np.bool_),
        ):
            raise TypeError(
                "include_protons must be a boolean."
            )

        if optical_depth not in self._SUPPORTED_OPTICAL_DEPTH:
            raise ValueError(
                f"Unsupported optical-depth formulation: "
                f"{optical_depth!r}."
            )

        self._cosmology = cosmology

        self._solver_config = solver_config

        self._spin_config = spin_config

        self._collision_rates = collision_rates

        self._include_protons = bool(include_protons)

        self._optical_depth = optical_depth


    # =====================================================
    # Public configuration properties
    # =====================================================

    @property
    def cosmology(self):
        """Cosmological parameters."""

        return self._cosmology

    @property
    def solver_config(self):
        """Thermal integration configuration."""

        return self._solver_config

    @property
    def spin_config(self):
        """Spin equilibrium configuration."""

        return self._spin_config

    @property
    def collision_rates(self):
        """Published atomic collision-rate evaluator."""

        return self._collision_rates

    @property
    def collision_interpolation(self):
        """Collision-rate interpolation method."""

        return self.collision_rates.method

    @property
    def include_protons(self):
        """Whether proton-hydrogen collisions are included."""

        return self._include_protons

    @property
    def optical_depth(self):
        """Brightness temperature formulation."""

        return self._optical_depth


    # =====================================================
    # Observational frequency domain
    # =====================================================

    @property
    def frequency_bounds(self):
        """Numerically supported frequency bounds in MHz.

        The lower bound is set by the initial integration
        redshift. The upper bound corresponds to z=0.

        These bounds describe the numerical domain, not
        necessarily the physical validity domain of an
        individual cosmological model.
        """

        return (
            float(self.solver_config.initial_frequency),
            float(NU_21_HZ / 1e6),
        )

    def _prepare_frequencies(self, frequencies):
        """Validate frequencies and calculate redshifts."""

        frequencies = np.array(
            frequencies,
            dtype=np.float64,
            copy=True,
        )

        if frequencies.size == 0:
            raise ValueError(
                "Frequency array cannot be empty."
            )

        if not np.all(np.isfinite(frequencies)):
            raise ValueError(
                "Frequencies must be finite."
            )

        if np.any(frequencies <= 0):
            raise ValueError(
                "Frequencies must be positive."
            )

        minimum, maximum = self.frequency_bounds

        if (
            np.any(frequencies < minimum)
            or np.any(frequencies > maximum)
        ):
            raise ValueError(
                f"Frequencies must lie within "
                f"[{minimum:.8g}, {maximum:.8g}] MHz."
            )

        redshift = np.asarray(
            frequency_to_redshift(frequencies),
            dtype=np.float64,
        )

        return frequencies, redshift


    # =====================================================
    # Scientific provenance
    # =====================================================

    @property
    def model_parameters(self):
        """Parameters specific to the individual model.

        Subclasses should override this property when
        additional model-specific parameters are present.

        Return a dictionary containing JSON-compatible
        scientific parameter values.
        """

        return {}

    def metadata(self):
        """Return reproducibility metadata for this model."""

        from .. import __version__

        return {
            "package": "py21cmsig",
            "package_version": __version__,
            "model_name": self.model_name,
            "cosmology": asdict(self.cosmology),
            "model_parameters": dict(
                self.model_parameters
            ),
            "solver_configuration": asdict(
                self.solver_config
            ),
            "spin_configuration": asdict(
                self.spin_config
            ),
            "physical_prescriptions": {
                "collision_interpolation": (
                    self.collision_interpolation
                ),
                "include_protons": (
                    self.include_protons
                ),
                "optical_depth": self.optical_depth,
            },
            "atomic_constants": {
                "A10_s_inverse": A_10,
                "nu_21_Hz": NU_21_HZ,
                "A10_reference_DOI": (
                    "10.1063/1.3077727"
                ),
            },
        }


    # =====================================================
    # Public scientific evaluation
    # =====================================================

    def evaluate(self, frequencies):
        """Evaluate the complete cosmological signal.

        Parameters
        ----------
        frequencies : array_like
            Observed frequencies in MHz. Scalar,
            one-dimensional, and multidimensional inputs
            are supported.

        Returns
        -------
        SignalResult
            Complete scientific result, including the
            differential brightness spectrum, physical
            histories, and reproducibility metadata.

        The original frequency order and shape are
        preserved.
        """

        frequencies, redshift = (
            self._prepare_frequencies(frequencies)
        )

        result = self._evaluate(
            frequencies,
            redshift,
        )

        if not isinstance(result, SignalResult):
            raise TypeError(
                "Model evaluation must return "
                "a SignalResult instance."
            )

        if not np.array_equal(
            result.frequencies,
            frequencies,
        ):
            raise ValueError(
                "Model evaluation did not preserve "
                "the input frequencies."
            )

        if not np.array_equal(
            result.redshift,
            redshift,
        ):
            raise ValueError(
                "Model evaluation did not preserve "
                "the calculated redshifts."
            )

        return result

    @abstractmethod
    def _evaluate(self, frequencies, redshift):
        """Implement the model-specific physical calculation.

        Frequencies and redshifts have already been
        validated by the public evaluation interface.

        Implementations must return a SignalResult.
        """

        raise NotImplementedError


    # =====================================================
    # Brightness-only evaluation
    # =====================================================

    def brightness_temperature(
        self,
        frequencies,
        *,
        units="K",
    ):
        """Return only the differential brightness temperature.

        Parameters
        ----------
        frequencies : array_like
            Observed frequencies in MHz.

        units : {"K", "mK"}
            Output brightness temperature units.

        Returns
        -------
        numpy.ndarray
            Brightness spectrum with the input shape
            preserved.

        Notes
        -----
        Subclasses may implement an optimized
        _evaluate_brightness method that avoids constructing
        the complete SignalResult.
        """

        if units not in {"K", "mK"}:
            raise ValueError(
                "Brightness units must be 'K' or 'mK'."
            )

        frequencies, redshift = (
            self._prepare_frequencies(frequencies)
        )

        brightness = np.asarray(
            self._evaluate_brightness(
                frequencies,
                redshift,
            ),
            dtype=np.float64,
        )

        if brightness.shape != frequencies.shape:
            raise ValueError(
                "Brightness evaluation did not preserve "
                "the input frequency shape."
            )

        if not np.all(np.isfinite(brightness)):
            raise ValueError(
                "Brightness evaluation returned "
                "non-finite values."
            )

        # Return an independent, writable array suitable
        # for downstream numerical analysis and inference.

        brightness = brightness.copy()

        if units == "mK":
            brightness *= 1e3

        return brightness

    def _evaluate_brightness(
        self,
        frequencies,
        redshift,
    ):
        """Default brightness-only implementation.

        Concrete models can override this method with a
        more efficient implementation.
        """

        result = self.evaluate(frequencies)

        return result.dTb

    def __call__(self, frequencies):
        """Evaluate brightness temperature in Kelvin."""

        return self.brightness_temperature(
            frequencies,
            units="K",
        )

    def __repr__(self):

        return (
            f"{type(self).__name__}("
            f"cosmology={self.cosmology!r}, "
            f"optical_depth={self.optical_depth!r}, "
            f"radiative_feedback="
            f"{self.spin_config.radiative_feedback!r})"
        )
