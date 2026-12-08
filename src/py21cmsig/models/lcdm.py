"""Standard LambdaCDM global Dark Ages 21-cm signal.

This model assembles the validated scientific components
of py21cmsig without duplicating their physical equations.

Physical assumptions
--------------------
- Homogeneous expanding intergalactic medium.
- Standard LambdaCDM cosmological expansion.
- CAMB recombination history.
- Adiabatic and Compton thermal evolution.
- CMB incident radiation background.
- Published atomic collision coefficients.
- No astrophysical Lyman-alpha radiation.
- No astrophysical heating or reionization.
- Self-consistent radiative spin equilibrium by default.
- Direct finite optical-depth radiative transfer by default.

The model describes the cosmological Dark Ages rather than
the complete astrophysical Cosmic Dawn and reionization
history.
"""

import numpy as np

from .base import BaseSignalModel

from ..ionization import get_ionization_history
from ..solver import get_thermal_history
from ..coupling import CollisionalCoupling
from ..radiative_transfer import RadiativeTransfer
from ..results import SignalResult


class LambdaCDM(BaseSignalModel):
    """Standard LambdaCDM global Dark Ages 21-cm model.

    Cosmological parameters and numerical configurations
    are inherited from BaseSignalModel.

    Frequencies are supplied in MHz. Differential
    brightness temperatures are returned in Kelvin,
    unless millikelvin is explicitly requested.

    Examples
    --------
    >>> import numpy as np
    >>> import py21cmsig as sig
    >>> model = sig.LambdaCDM()
    >>> frequencies = np.linspace(1.5, 50, 971)
    >>> result = model.evaluate(frequencies)
    >>> brightness = model(frequencies)
    """

    model_name = "LambdaCDM"

    def metadata(self):
        """Return model configuration and physical assumptions."""

        metadata = super().metadata()

        metadata["physical_assumptions"] = {
            "cosmological_expansion": "LambdaCDM",
            "ionization_history": "CAMB",
            "thermal_evolution": "adiabatic_and_Compton",
            "radio_background": "CMB",
            "astrophysical_lyman_alpha": False,
            "astrophysical_heating": False,
            "astrophysical_reionization": False,
            "hyperfine_population_equilibrium": True,
            "high_spin_temperature_approximation": True,
            "Rayleigh_Jeans_approximation": True,
            "homogeneous_IGM": True,
            "hyperfine_thermal_feedback": False,
        }

        return metadata

    def _calculate(self, redshift):
        """Execute the shared physical calculation.

        Both full scientific evaluation and brightness-only
        evaluation call this method.

        Flattening the input provides a consistent interface
        to the vectorized scientific components. The original
        shape is restored by the public evaluation paths.
        """

        z = np.asarray(
            redshift,
            dtype=np.float64,
        ).reshape(-1)

        # -------------------------------------------------
        # Cosmological ionization history
        # -------------------------------------------------

        ionization = get_ionization_history(
            self.cosmology,
            self.solver_config,
        )

        x_e = ionization.x_e(z)

        x_HII = ionization.x_HII(z)

        x_HI = ionization.x_HI(z)

        # -------------------------------------------------
        # Gas thermal evolution
        # -------------------------------------------------

        thermal = get_thermal_history(
            self.cosmology,
            self.solver_config,
        )

        T_k = thermal.T_k(z)

        # -------------------------------------------------
        # Standard CMB radiation background
        # -------------------------------------------------

        T_CMB = self.cosmology.T_CMB(z)

        T_radio = T_CMB

        # No astrophysical Lyman-alpha background.

        x_alpha = np.zeros_like(z)

        # -------------------------------------------------
        # Collisional coupling and spin equilibrium
        # -------------------------------------------------

        coupling = CollisionalCoupling(
            cosmology=self.cosmology,
            rates=self.collision_rates,
            include_protons=self.include_protons,
            spin_config=self.spin_config,
        ).evaluate(
            redshift=z,
            T_k=T_k,
            T_radio=T_radio,
            x_e=x_e,
            x_HII=x_HII,
            x_alpha=x_alpha,
        )

        # -------------------------------------------------
        # Radiative transfer
        # -------------------------------------------------

        radiation = RadiativeTransfer(
            cosmology=self.cosmology,
        ).evaluate(
            redshift=z,
            T_s=coupling.T_s,
            T_radio=T_radio,
            x_HI=x_HI,
        )

        # Select the requested brightness formulation.

        dTb = radiation.brightness_temperature(
            formulation=self.optical_depth,
        )

        return (
            dTb,
            T_k,
            T_CMB,
            T_radio,
            x_e,
            x_HI,
            x_HII,
            coupling,
            radiation,
        )

    def _evaluate(self, frequencies, redshift):
        """Construct the complete scientific result."""

        (
            dTb,
            T_k,
            T_CMB,
            T_radio,
            x_e,
            x_HI,
            x_HII,
            coupling,
            radiation,
        ) = self._calculate(redshift)

        shape = frequencies.shape

        def restore(values):
            """Restore the original observational shape."""

            return np.asarray(
                values,
                dtype=np.float64,
            ).reshape(shape)

        return SignalResult(
            frequencies=frequencies,
            redshift=redshift,
            dTb=restore(dTb),
            T_k=restore(T_k),
            T_s=restore(coupling.T_s),
            T_radio=restore(T_radio),
            T_CMB=restore(T_CMB),
            T_color=None,
            x_e=restore(x_e),
            x_HI=restore(x_HI),
            x_HII=restore(x_HII),
            x_c=restore(coupling.x_c),
            x_c_HH=restore(coupling.x_c_HH),
            x_c_eH=restore(coupling.x_c_eH),
            x_c_pH=restore(coupling.x_c_pH),
            x_alpha=restore(coupling.x_alpha),
            x_rad=restore(coupling.x_rad),
            tau_21=restore(radiation.tau_21),
            model_name=self.model_name,
            metadata=self.metadata(),
        )

    def _evaluate_brightness(
        self,
        frequencies,
        redshift,
    ):
        """Evaluate brightness without constructing SignalResult.

        Uses exactly the same physical calculation as
        the complete scientific evaluation.
        """

        dTb = self._calculate(redshift)[0]

        return np.asarray(
            dTb,
            dtype=np.float64,
        ).reshape(frequencies.shape)
