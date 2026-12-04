# Cosmology-only baseline extracted from the uploaded py21cmsig.py.
# Original scientific code preserved; unrelated imports and sky initialization omitted.
import numpy as np
import scipy
import camb
from scipy.integrate import solve_ivp
from tqdm import tqdm

# Some basic constants
kb = 1.3807e-16    # Boltzman's constant [ergs per Kelvin]
kb_ev = 8.617e-5   # Boltzman's constant [electron volts per Kelvin]
h_pl = 6.6260755e-27 # Planck's constant [erg seconds]
c = 3e10        # speed of light [cm/s]
# Parameters  (Taking the Lambda CDM ones from Planck collaboration 2020 pg.19 (without BAO because of no real reason))
H0 = 67.49# Hubble constant 67.49, 72.94
h = H0/100    # H0
omM0h2 = 0.1430
omB0h2 = 0.02237
omC0h2 = 0.1200  
omM0 = 0.1430/h**2   # Omega matter today
omB0 = 0.02237/h**2   # Omega baryons today 
omK0 = 0        # Omega curvature today
# omC0 = 0.1200/h**2   # Omega cold dark matter today 
omC0 = omM0 - omB0
#omR0 = 8.98e-5  # Omega radiation today
omR0=8.600000001024455e-05  # Omega radiation from 21cm FAST
# omL0 = 0.6847   # Omega Dark Energy today
omL0 = 1-omM0
f_He = 0.08    # Fraction of Helium by number
y_P = 0.2454  # Fraction of helium by mass (from Planck VI 2018) 
p_crit = 1.88e-29*h**2  # [g / cm^-3] The critical density of the universe
p_crit_ergs = p_crit*8.99e20  #[ergs/cm^3]
m_p = 1.6727e-24   #[g]  mass of a proton
m_pMev = 938.28   # [MeV/c^2] mass of a proton
m_e = 9.1094e-28   #[g]  mass of an electron
m_eMev = 0.511      # [Mev/c^2] mass of an electron
m_He = 6.644e-24   # [g] mass of helium
fsc = 1/137        # dimensionless fine structure constant
z_array = np.arange(20,1100)
#n_b0 = 2.06e-7   #[baryons per cubic centimeter] Old version from Joshua's comps paper that isn't a function of Omega baryons
n_b0 = (1-y_P)*omB0*p_crit/m_p+y_P*omB0*p_crit/m_He  # number density of baryons (by definition doesn't include electrons)
T_gamma0 = 2.725   # [Kelvin] modern CMB temperature
T_star = 0.068    # [Kelvin] the temperature equivalent of the energy difference of the 21 cm hyperfine spin states
A_10 = 2.85e-15    # [inverse seconds] Einstein coefficient for the spontaneous emission of the hyperfine spin states
# Less neccesary (or at least less understood by me but needed by some code)
As = 2.099e-9  # Amplitude of a power spectrum of adiabatic perturbations
ns = 0.9649    # Spectra index of a power spectrum of adiabatic perturbations

# #####
# H0 = 72.94
# #####

### Common equations:
H = lambda z,omR0,omM0,omK0,omL0,H0=H0: (H0*3.24078e-20)*(1+z)*np.sqrt(omR0*(1+z)**2+omM0*(1+z)+omK0+(omL0/((1+z)**2)))  # Standard Lambda CDM hubble flow in inverse seconds
## Some important functions 



# x_e
# for starters, I'm just going to use CosmoRec. We'll use camb later so it's more flawlessly integrated into python
#NOTE: I don't use the CosmoRec stuff anymore, but it's here if you want it.

# Alternative x_e:



xe_alt = lambda z: 0*(z/z)

# x_e using camb
parameters_camb = camb.set_params(H0=H0, ombh2=omB0*h**2, omch2=omC0*h**2, As=As, ns=ns)
camb_data= camb.get_background(parameters_camb)
camb_xe = camb_data.get_background_redshift_evolution(z_array, ["x_e"], format="array")
# or if you want an interpolated version:
camb_xe_interp = scipy.interpolate.CubicSpline(z_array,camb_xe.flatten())  # Needs a redshift argument


def x_HI_modH0(z, x_e):
    """
    Approximate neutral hydrogen fraction from CAMB's
    free-electron abundance.

    Appropriate as an interim approximation when
    helium contributions are negligible or hydrogen
    is already fully ionized.
    """

    xe = np.asarray(x_e(z), dtype=float)

    if not np.all(np.isfinite(xe)):
        raise ValueError("Non-finite CAMB electron fraction")

    if np.any(xe < 0):
        raise ValueError("Negative CAMB electron fraction")

    if hasattr(x_e, "x_HI"):
        return np.asarray(x_e.x_HI(z), dtype=float)
    return np.clip(1.0 - xe, 0.0, 1.0)


# T_gamma
T_gamma = lambda z: T_gamma0*(1+z)

### Here is the stuff that generally doesn't change

## Here are the k tables from Furlanetto 2006b

k_HH_raw = np.array([[1,1.38e-13],[2,1.43e-13],[4,2.71e-13],[6,6.60e-13],[8,1.47e-12],[10,2.88e-12],[15,9.10e-12],[20,1.78e-11],[25,2.73e-11],[30,3.67e-11],[40,5.38e-11],[50,6.86e-11],[60,8.14e-11],[70,9.25e-11],\
                 [80,1.02e-10],[90,1.11e-10],[100,1.19e-10],[200,1.75e-10],[300,2.09e-10],[500,2.56e-10],[700,2.91e-10],[1000,3.31e-10],[2000,4.27e-10],[3000,4.97e-10],[5000,6.03e-10]])
k_eH_raw = np.array([[1, 2.39e-10],[2,3.37e-10],[5,5.30e-10],[10,7.46e-10],[20,1.05e-9],[50,1.63e-9],[100,2.26e-9],[200,3.11e-9],[500,4.59e-9],[1000,5.92e-9],[2000,7.15e-9],[3000,7.71e-9],[5000,8.17e-9]])

# let's write a function that interpolates this table given whatever value we put in.
k_HH = scipy.interpolate.CubicSpline(k_HH_raw.transpose()[0],k_HH_raw.transpose()[1])   # Needs a temperature (or array of temps) as an argument
k_eH = scipy.interpolate.CubicSpline(k_eH_raw.transpose()[0],k_eH_raw.transpose()[1])   # Needs a temperature (or array of temps) as an argument

## n_H and n_e

n_H = lambda z,x_e: n_b0*(1+z)**3*(1-x_e(z))
n_e = lambda z,x_e: n_b0*(1+z)**3*(x_e(z))
n_tot = lambda z: n_b0*(1+z)**3

# n_H_modH0 = lambda z,x_e,n_b0: n_b0*(1+z)**3*(1-x_e(z))
n_H_modH0 = lambda z, x_e, n_b0: (
    n_b0 * (1 + z)**3 * x_HI_modH0(z, x_e)
)
n_e_modH0 = lambda z,x_e,n_b0: n_b0*(1+z)**3*(x_e(z))


# x_c
x_c = lambda z,x_e,T_k: (T_star)/(T_gamma0*(1+z)*A_10)*(n_H(z,x_e)*k_HH(T_k(z))+n_e(z,x_e)*k_eH(T_k(z)))   # HH and eH
x_c_modH0 = lambda z,x_e,T_k,n_b0: (T_star)/(T_gamma0*(1+z)*A_10)*(n_H_modH0(z,x_e,n_b0)*k_HH(T_k(z))+n_e_modH0(z,x_e,n_b0)*k_eH(T_k(z))) 




# T_S
T_S = lambda z,x_e,T_k: (1+x_c(z,x_e,T_k))/((1/(T_gamma0*(1+z)))+(x_c(z,x_e,T_k)/T_k(z)))
# T_S_modH0 = lambda z,x_e,T_k,n_b0: (1+x_c_modH0(z,x_e,T_k,n_b0))/((1/(T_gamma0*(1+z)))+(x_c_modH0(z,x_e,T_k,n_b0)/T_k(z)))


def T_S_modH0(z, x_e, T_k, n_b0):

    T_gamma = T_gamma0 * (1 + np.asarray(z))
    T_k_values = np.asarray(T_k(z))

    # Calculate collisional coupling only once
    x_c = np.asarray(
        x_c_modH0(z, x_e, T_k, n_b0)
    )

    # Check physical validity
    if np.any(T_k_values <= 0):
        raise ValueError("Non-positive kinetic temperature")

    if np.any(x_c < 0) or not np.all(np.isfinite(x_c)):
        raise ValueError("Invalid collisional coupling")

    T_s = (
        (1 + x_c) /
        (1 / T_gamma + x_c / T_k_values)
    )

    return T_s



# But that's not the actual data. Need to include optical depth:

###
# z is your redshift (can be an array or single value)
# x_e is your fraction of free electrons functions (with z as an argument)
# T_k is your gas temperature functions (with z as an argument)
dTb = lambda z,x_e,T_k,omB0,omM0: 27*(1-x_e(z))*((h**2*omB0)/(0.023))*(((0.15)/(h**2*omM0))*((1+z)/(10)))**(1/2)*(1-((T_gamma0*(1+z))/(T_S(z,x_e,T_k))))
# dTb_modH0 = lambda z,x_e,T_k,omB0,omM0,n_b0,h: 27*(1-x_e(z))*((h**2*omB0)/(0.023))*(((0.15)/(h**2*omM0))*((1+z)/(10)))**(1/2)*(1-((T_gamma0*(1+z))/(T_S_modH0(z,x_e,T_k,n_b0))))


def dTb_modH0(z, x_e, T_k, omB0, omM0, n_b0, h):
    """
    Differential 21-cm brightness temperature including
    optical-depth saturation.

    Returns brightness temperature in mK.

    Uses an effective optical depth derived from the
    standard 27 mK optically thin approximation.
    """

    z = np.asarray(z, dtype=float)

    # =====================================================
    # Spin and CMB temperatures
    # =====================================================

    T_s = np.asarray(
        T_S_modH0(z, x_e, T_k, n_b0),
        dtype=float
    )

    T_cmb = T_gamma0 * (1 + z)

    # =====================================================
    # Neutral hydrogen fraction
    # =====================================================

    x_HI = x_HI_modH0(z, x_e)

    # =====================================================
    # Physical validity checks
    # =====================================================

    if not np.all(np.isfinite(T_s)) or np.any(T_s <= 0):
        raise ValueError("Invalid spin temperature")

    if not np.all(np.isfinite(x_HI)):
        raise ValueError("Invalid neutral hydrogen fraction")

    xe_values = np.asarray(x_e(z), dtype=float)
    z_values = np.asarray(z, dtype=float)

    bad = (xe_values < 0) | (xe_values > 1)

    if np.any(bad):
        print("\nCAMB ionization fraction diagnostic")
        print("----------------------------------")
        print(f"Minimum x_e: {xe_values.min():.10f}")
        print(f"Maximum x_e: {xe_values.max():.10f}")
        print(f"Number of violations: {np.count_nonzero(bad)}")

        for index in np.where(bad)[0][:10]:
            print(
                f"z = {z_values[index]:.3f}, "
                f"x_e = {xe_values[index]:.10f}"
            )

    if np.any((x_HI < 0) | (x_HI > 1)):
        raise ValueError(
            "Neutral fraction outside [0, 1]. "
            "Check CAMB x_e convention."
        )

    if omM0 <= 0 or omB0 < 0 or h <= 0:
        raise ValueError("Invalid cosmological densities")

    # =====================================================
    # Optically thin normalization in Kelvin
    # =====================================================

    A_K = (
        0.027
        * x_HI
        * (h**2 * omB0 / 0.023)
        * np.sqrt(
            (0.15 / (h**2 * omM0))
            * ((1 + z) / 10)
        )
    )

    # =====================================================
    # Effective 21-cm optical depth
    # =====================================================

    tau_21 = A_K * (1 + z) / T_s

    # =====================================================
    # Full radiative transfer
    # =====================================================

    dTb_K = (
        (T_s - T_cmb) / (1 + z)
        * (-np.expm1(-tau_21))
    )

    # Return in mK, preserving original function interface
    return dTb_K * 1000

# Kinetic temperature solver settings
TK_RTOL = 1e-7
TK_ATOL = 1e-8


import numpy as np
from scipy.interpolate import PchipInterpolator

XE_DZ = 1.0

def build_xe_interpolator(camb_data, z_array, dz=XE_DZ):

    z_array = np.asarray(z_array, dtype=float)

    if not np.all(np.isfinite(z_array)):
        raise ValueError("Non-finite redshift")

    if dz <= 0:
        raise ValueError("dz must be positive")

    # Use the COMPLETE requested redshift range
    z_min = float(np.min(z_array))
    z_max = float(np.max(z_array))

    # Include both endpoints explicitly
    n_intervals = max(
        1,
        int(np.ceil((z_max - z_min) / dz))
    )

    z_dense = np.linspace(
        z_min,
        z_max,
        n_intervals + 1
    )

    xe_dense = camb_data.get_background_redshift_evolution(
        z_dense,
        vars=["x_e"],
        format="array"
    )[:, 0]

    if not np.all(np.isfinite(xe_dense)):
        raise ValueError("Non-finite CAMB electron fraction")

    if np.any(xe_dense < 0):
        raise ValueError("Negative CAMB electron fraction")

    # Shape-preserving interpolation
    xe_interp = PchipInterpolator(
        z_dense,
        xe_dense,
        extrapolate=False
    )

    return xe_interp



import numpy as np
from scipy.interpolate import PchipInterpolator
# Recfast++ is optional and is used only for independent validation.
try:
    from recfast4py import recfast
except ImportError:
    recfast = None


class IonizationHistory:

    def __init__(self, z, x_e, x_HII):

        z = np.asarray(z, dtype=float).ravel()
        x_e = np.asarray(x_e, dtype=float).ravel()
        x_HII = np.asarray(x_HII, dtype=float).ravel()

        if not (len(z) == len(x_e) == len(x_HII)):
            raise ValueError("Ionization arrays have different lengths")

        if not all(np.all(np.isfinite(a))
                   for a in (z, x_e, x_HII)):
            raise ValueError("Non-finite ionization history")

        order = np.argsort(z)

        z = z[order]
        x_e = x_e[order]
        x_HII = x_HII[order]

        if np.any(np.diff(z) <= 0):
            raise ValueError("Duplicate or unordered redshifts")

        if np.any(x_e < 0):
            raise ValueError("Negative electron fraction")

        if np.any((x_HII < -1e-6) | (x_HII > 1 + 1e-6)):
            raise ValueError("Invalid hydrogen ionization fraction")

        # Permit only negligible floating-point excursions.
        x_HII = np.clip(x_HII, 0.0, 1.0)

        self.z_min = z[0]
        self.z_max = z[-1]

        self._xe = PchipInterpolator(
            z, x_e, extrapolate=False
        )

        self._xHII = PchipInterpolator(
            z, x_HII, extrapolate=False
        )

    def _check_z(self, z):

        z = np.asarray(z, dtype=float)

        if not np.all(np.isfinite(z)):
            raise ValueError("Non-finite redshift")

        if np.any((z < self.z_min) | (z > self.z_max)):
            raise ValueError("Redshift outside ionization history")

        return z

    def __call__(self, z):
        return self._xe(self._check_z(z))

    def x_HII(self, z):
        return self._xHII(self._check_z(z))

    def x_HI(self, z):
        return 1.0 - self.x_HII(z)


def build_recfast_ionization_history(
    omega_m_h2,
    omega_b_h2,
    H0=67.49,
    Omega_r0=8.600000001024455e-05,
    YHe=0.245,
    T0=2.7255,
    Nnu=3.046,
    npz=10000
):

    if recfast is None:
        raise ImportError("Recfast++ validation requires the optional recfast4py package")
    h = H0 / 100.0

    Omega_m0 = omega_m_h2 / h**2
    Omega_b0 = omega_b_h2 / h**2
    Omega_k0 = 0.0

    Omega_L0 = (
        1.0 - Omega_r0 - Omega_m0
    )

    if not (0 < Omega_b0 <= Omega_m0):
        raise ValueError("Invalid baryon/matter parameters")

    z_rf, x_HII, x_HeII, x_e, T_m = recfast.Xe_frac(
        YHe,
        T0,
        Omega_m0,
        Omega_b0,
        Omega_L0,
        Omega_k0,
        h,
        Nnu,
        1.14,     # RECFAST hydrogen fudge factor
        0.0,      # No exotic energy injection
        npz=npz,
        zstart=10000,
        zend=0.001
    )

    return IonizationHistory(
        z=z_rf,
        x_e=x_e,
        x_HII=x_HII
    )


from scipy import constants as const

def optical_depth_diagnostic(
    frequencies,
    omega_m_h2,
    omega_b_h2,
    H0=67.49
):
    """
    Compare three 21-cm brightness-temperature calculations:

    1. Original optically thin 27 mK approximation
    2. Effective optical depth from 27 mK normalization
    3. Direct optical depth from physical constants

    All brightness temperatures are returned in Kelvin.
    """

    frequencies = np.asarray(frequencies, dtype=float)

    if np.any(frequencies <= 0):
        raise ValueError("Frequencies must be positive")

    if not (0 < omega_b_h2 <= omega_m_h2):
        raise ValueError("Invalid matter/baryon densities")

    # =====================================================
    # Cosmological parameters
    # =====================================================

    hubble_h = H0 / 100.0

    Omega_r0 = 8.600000001024455e-05
    Omega_m0 = omega_m_h2 / hubble_h**2
    Omega_b0 = omega_b_h2 / hubble_h**2
    Omega_k0 = 0.0

    Omega_L0 = (
        1.0 - Omega_r0 - Omega_m0 - Omega_k0
    )

    z = 1420.4 / frequencies - 1.0

    # Tk integration expects ascending redshift.
    z_ascending = np.sort(z)

    # =====================================================
    # CAMB ionization history
    # =====================================================

    camb_parameters = camb.set_params(
        H0=H0,
        ombh2=omega_b_h2,
        omch2=omega_m_h2 - omega_b_h2,
        As=As,
        ns=ns
    )

    camb_data = camb.get_background(camb_parameters)

    x_e = build_xe_interpolator(
        camb_data,
        z_ascending
    )

    # =====================================================
    # Kinetic temperature
    # =====================================================

    T_k = Tk(
        z_ascending,
        Omega_r0,
        omega_m_h2,
        Omega_k0,
        Omega_L0,
        omega_b_h2,
        H0
    )[1]

    # =====================================================
    # Present-day hydrogen number density [cm^-3]
    # Use the same normalization as the corrected model.
    # =====================================================

    p_crit = 1.88e-29 * hubble_h**2

    n_H0 = (
        (1.0 - y_P)
        * Omega_b0
        * p_crit
        / m_p
    )

    # =====================================================
    # Spin temperature and neutral hydrogen fraction
    # =====================================================

    T_s = np.asarray(
        T_S_modH0(z, x_e, T_k, n_H0),
        dtype=float
    )

    x_HI = np.asarray(
        x_HI_modH0(z, x_e),
        dtype=float
    )

    T_CMB = T_gamma0 * (1.0 + z)

    if not np.all(np.isfinite(T_s)) or np.any(T_s <= 0):
        raise ValueError("Invalid spin temperature")

    # =====================================================
    # Method 1: Original 27 mK approximation
    # =====================================================

    A_K = (
        0.027
        * x_HI
        * (omega_b_h2 / 0.023)
        * np.sqrt(
            (0.15 / omega_m_h2)
            * ((1.0 + z) / 10.0)
        )
    )

    dTb_thin = A_K * (1.0 - T_CMB / T_s)

    # =====================================================
    # Method 2: Effective optical depth
    # =====================================================

    tau_effective = A_K * (1.0 + z) / T_s

    prefactor = (T_s - T_CMB) / (1.0 + z)

    dTb_effective = (
        prefactor * (-np.expm1(-tau_effective))
    )

    # =====================================================
    # Method 3: Direct physical optical depth
    # =====================================================

    H_z = H(
        z,
        Omega_r0,
        Omega_m0,
        Omega_k0,
        Omega_L0,
        H0
    )

    # Convert hydrogen number density:
    # cm^-3 --> m^-3
    n_HI_SI = (
        n_H0 * 1e6
        * (1.0 + z)**3
        * x_HI
    )

    A10_SI = 2.85e-15
    nu21_SI = 1.42040575177e9

    tau_direct = (
        3.0
        * const.h
        * const.c**3
        * A10_SI
        * n_HI_SI
        / (
            32.0
            * np.pi
            * const.k
            * nu21_SI**2
            * T_s
            * H_z
        )
    )

    dTb_direct = (
        prefactor * (-np.expm1(-tau_direct))
    )

    # =====================================================
    # Final checks
    # =====================================================

    for values in (
        tau_effective,
        tau_direct,
        dTb_thin,
        dTb_effective,
        dTb_direct
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError("Non-finite diagnostic result")

    if np.any(tau_direct < 0):
        raise ValueError("Negative physical optical depth")

    if np.any(dTb_direct < -T_gamma0 - 1e-10):
        raise ValueError("Brightness below CMB absorption floor")

    return {
        "frequencies": frequencies,
        "redshift": z,
        "T_s": T_s,
        "T_k": T_k(z),
        "x_HI": x_HI,
        "tau_effective": tau_effective,
        "tau_direct": tau_direct,
        "dTb_thin": dTb_thin,
        "dTb_effective": dTb_effective,
        "dTb_direct": dTb_direct
    }


# Kinetic gas temperature with a  Runge-Kutta method of order 5(4)

def Tk(z_array, omR0, omM0h2, omK0, omL0, omB0h2, H0, x_e_history=None):
    """Integrate gas temperature over an ascending redshift grid.

    ``x_e_history`` is a callable x_e(z). When omitted, use CAMB for the
    requested cosmology; pass a Recfast++ history for consistency with x_HI.
    Returns (integration samples, callable temperature, cosmology parameters).
    """
    z_array = np.asarray(z_array, dtype=float).ravel()
    if z_array.size < 2 or not np.all(np.isfinite(z_array)):
        raise ValueError("z_array must contain at least two finite redshifts")
    if z_array[0] < 0 or np.any(np.diff(z_array) <= 0):
        raise ValueError("z_array must be strictly increasing and nonnegative")
    h_local = H0 / 100.0
    omM0 = omM0h2 / h_local**2
    omB0 = omB0h2 / h_local**2
    if not (0 < omB0 <= omM0):
        raise ValueError("Require 0 < Omega_b <= Omega_m")

    if x_e_history is None:
        parameters_camb = camb.set_params(
            H0=H0, ombh2=omB0h2, omch2=omM0h2 - omB0h2,
            As=As, ns=ns
        )
        camb_data_local = camb.get_background(parameters_camb)
        # Give the interpolator a small margin around the ODE endpoints.
        # Radau may evaluate just outside the nominal integration interval
        # due to floating-point rounding at its collocation nodes.
        z_margin = max(1e-5, 1e-7 * float(z_array[-1]))
        z_xe_bounds = np.array([
            max(0.0, float(z_array[0]) - z_margin),
            float(z_array[-1]) + z_margin
        ])
        x_e_history = build_xe_interpolator(camb_data_local, z_xe_bounds)

    def rhs(z, T):
        xe = float(np.asarray(x_e_history(z)))
        if not np.isfinite(xe) or xe < 0:
            raise ValueError(f"Invalid electron fraction at z={z}: {xe}")
        Hz = H(z, omR0, omM0, omK0, omL0, H0)
        t_c = 1.172e8 * ((1 + z) / 10)**(-4) * 3.154e7
        return 2 * T / (1 + z) - (
            xe / (1 + f_He + xe)
        ) * (T_gamma(z) - T) / (Hz * (1 + z) * t_c)

    sol = solve_ivp(
        rhs, (float(z_array[-1]), float(z_array[0])),
        [float(T_gamma(z_array[-1]))], method="Radau",
        dense_output=True, rtol=TK_RTOL, atol=TK_ATOL
    )
    if not sol.success:
        raise RuntimeError(f"Kinetic temperature integration failed: {sol.message}")

    def Tk_function(z_eval):
        z_eval = np.asarray(z_eval, dtype=float)
        if np.any(~np.isfinite(z_eval)) or np.any(z_eval < z_array[0]) or np.any(z_eval > z_array[-1]):
            raise ValueError("Temperature evaluation outside integrated redshift range")
        return sol.sol(z_eval)[0]

    return (np.vstack((sol.t, sol.y[0])), Tk_function,
            np.array([omR0, omM0, omK0, omL0]))


def fiducial_thermal_history():
    """Return the shared fiducial CAMB electron and gas-temperature histories."""
    z_thermal = np.linspace(float(z_array[0]), 2000.0, 4000)
    params = camb.set_params(
        H0=H0, ombh2=omB0h2, omch2=omM0h2 - omB0h2,
        As=As, ns=ns
    )
    background = camb.get_background(params)
    history = build_xe_interpolator(background, z_thermal)
    thermal = Tk(
        z_thermal, omR0, omM0h2, 0.0,
        1.0 - omR0 - omM0h2 / (H0 / 100.0)**2,
        omB0h2, H0, x_e_history=history
    )
    return history, thermal


# Initialize lazily: importing this module must not launch a stiff ODE solve.
_fiducial_history_cache = None


def get_fiducial_thermal_history():
    global _fiducial_history_cache
    if _fiducial_history_cache is None:
        _fiducial_history_cache = fiducial_thermal_history()
    return _fiducial_history_cache


def lambdaCDM_training_set(frequency_array, parameters, N, verbose=True):
    """Generate ΛCDM signals with consistent CAMB x_e and T_k.

    Parameters are (Omega_r, omega_m h^2, Omega_k, Omega_L,
    omega_b h^2, H0). Flatness is imposed, so sampled curvature and
    dark-energy values are replaced by Omega_k=0 and closure Omega_L.
    Retains the original four-value return signature.
    """
    frequency_array = np.asarray(frequency_array, dtype=float)
    if frequency_array.ndim != 1 or frequency_array.size < 2 or np.any(frequency_array <= 0):
        raise ValueError("frequency_array must be a positive 1-D array")
    if np.any(np.diff(frequency_array) <= 0):
        raise ValueError("frequency_array must be strictly increasing")
    parameters = np.asarray(parameters, dtype=float)
    if parameters.shape != (6, 2):
        raise ValueError("parameters must have shape (6, 2)")
    if np.any(parameters[:, 1] < 0):
        raise ValueError("Parameter standard deviations must be nonnegative")
    training_set = np.empty((N, frequency_array.size))
    training_set_params = np.empty((N, 6))
    redshift_array = (1420.4 / frequency_array - 1.0)[::-1]
    if redshift_array[0] < 0 or np.any(np.diff(redshift_array) <= 0):
        raise ValueError("Frequencies must correspond to increasing nonnegative redshift")

    iterator = tqdm(range(N)) if verbose else range(N)
    for n in iterator:
        R, Mh2, _K, _L, Bh2, H0_sample = np.random.normal(
            parameters[:, 0], parameters[:, 1]
        )
        h_local = H0_sample / 100.0
        if h_local <= 0 or not (0 < Bh2 <= Mh2):
            raise ValueError("Sampled unphysical H0, omega_b h^2, or omega_m h^2")
        M = Mh2 / h_local**2
        B = Bh2 / h_local**2
        K = 0.0
        L = 1.0 - R - M
        if L < 0:
            raise ValueError("Sampled negative Omega_L under flatness closure")
        training_set_params[n] = [R, Mh2, K, L, Bh2, H0_sample]

        params = camb.set_params(
            H0=H0_sample, ombh2=Bh2, omch2=Mh2 - Bh2,
            As=As, ns=ns
        )
        background = camb.get_background(params)
        # Integrate from z=2000, above the full 1–50 MHz observing band.
        z_thermal = np.linspace(
            float(redshift_array[0]),
            max(2000.0, float(redshift_array[-1]) + 1.0),
            4000
        )
        # Extend the electron-history interpolation slightly beyond
        # the thermal integration boundaries.
        z_margin = max(1e-5, 1e-7 * float(z_thermal[-1]))

        z_xe = np.linspace(
         max(0.0, float(z_thermal[0]) - z_margin),
            float(z_thermal[-1]) + z_margin,
            len(z_thermal)
        )

        history = build_xe_interpolator(background, z_xe)
        T_k = Tk(
            z_thermal, R, Mh2, K, L, Bh2, H0_sample,
            x_e_history=history
        )[1]
        p_crit = 1.88e-29 * h_local**2
        n_b0_local = (
            (1 - y_P) * B * p_crit / m_p
            + y_P * B * p_crit / m_He
        )
        # CAMB supplies free electrons per hydrogen nucleus; 1-clip(x_e,0,1)
        # approximates the hydrogen neutral fraction (validated for our band).
        signal = dTb_modH0(
            redshift_array, history, T_k, B, M, n_b0_local, h_local
        ) * 1e-3
        training_set[n] = np.asarray(signal)[::-1]

    return training_set, training_set_params, n_b0_local, p_crit

# This is our custom T_k code with Dark Matter Self-Annihilation
def Tk_DMAN (z_array,f_dman_e_0,omR0=omR0,omM0=omM0,omK0=omK0,omL0=omL0,C_Tk=5.5,C_dxe=0.25):
    """Creates an array evolving the IGM temperature based on adiabatic cooling, compton scattering, and dark matter sefl-annihilation. Only works for the cosmic 
    Dark Ages, as it does not include UV.
    
    ===================================================================
    Parameters
    ===================================================================
    z_array: an array of increasing redshift values. Needs to be a sufficiently fine grid. 
    As of now there is some considerable numerical instabilities when your z grid is > 0.01

    f_dman_e_0: Parameter governing the effects of this exotic model.

    ===================================================================
    Output
    ===================================================================
    Tk_array:  A 2-D array with each entry being the redshift and IGM temperature
    Tk_function: Interpolated version of your Tk_array that acts like a function with
    redshift for its argument. Useful for future calculations.
    xe_function: Interpolation function for the fraction of free electrons
    xe_array: Array created from the x_e function."""

    num=len(z_array)
    t_c = lambda z: 1.172e8*((1+z)/10)**(-4) * 3.154e7 #[seconds] timescale of compton scattering
    old_x_e = camb_xe_interp   # this is our model for fraction of free electrons
    Tk_array = np.ones((num-1,2))   # creates a blank array for use below
    z_start = z_array[-1]
    z_end = z_array[0]

    # This defines our right hand side function
    delta_z = np.abs(z_array[1]-z_array[0])
    standard_dxe_dz = scipy.interpolate.CubicSpline(z_array,np.gradient(old_x_e(z_array))*(1/delta_z)) # standard electron fraction model based on camb
    annihilation_dxe_dz = lambda z,xe: 0.0735*f_dman_e_0*1/((1-xe)*(1+f_He))*(1-xe)/3*(1+z)**2*1/H(z,omR0,omM0,omK0,omL0,H0)
      # self-annihilation addition to the rate of change very non physical right now
    # annihilation_dxe_dz = lambda z,xe : 0.0735*(1+z)**2*f_dman_e_0*1/(H(z,omR0,omM0,omK0,omL0,H0)*(1+f_He))+xe*0
    func_xe = lambda z,xe: standard_dxe_dz(z)-annihilation_dxe_dz(z,xe)*C_dxe # total rate of change of free electrons

    # Initial conditions
    xe_0 = np.array([old_x_e(z_array[-1])])    # sets our initial condition at our starting redshift (usually 1100 for dark age stuff)

    # Time span
    z_span = (z_start, z_end)

    # Solve the differential equation
    sol = solve_ivp(func_xe, z_span, xe_0, dense_output=True, method='Radau')

    # Access the solution
    z = sol.t
    xe = sol.y[0]

    
    xe_function=scipy.interpolate.CubicSpline(z[::-1],xe[::-1])
    x_e = xe_function
    xe_array = np.array([z,xe])
         
    g_h = lambda z: (1+2*x_e(z))/3


### Let's code up T_k
    ## The heating / cooling processes ##
    
    adiabatic = lambda zs,T:(1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*(2*H(zs,omR0,omM0,omK0,omL0,H0)*T)
    compton = lambda zs,T: (1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*((x_e(zs))/(1+f_He+x_e(zs)))*((T_gamma(zs)-T)/(t_c(zs)))
    dman = lambda zs,T: (2/3)*(1.6e-12/(H(zs,omR0,omM0,omK0,omL0,H0)*kb))*f_dman_e_0*g_h(zs)*n_H(zs,x_e)/n_tot(zs)*(1+zs)**2     # dark matter self-annihilation


    T0 = np.array([T_gamma(z_array[-1])])   # your initial temperature at the highest redshift. This assumes it is coupled fully to the CMB at that time.
    z0 = z_array[-1]    # defines your starting z (useful for the loop below)
    z_span = (z_start,z_end)
    func = lambda z,T: adiabatic(z,T) - compton(z,T) - dman(z,T)*C_Tk

    # Solve the differential equation
    sol = solve_ivp(func, z_span, T0, dense_output=True, method='Radau')

    # Access the solution
    z = sol.t
    T = sol.y[0]

    Tk_function=scipy.interpolate.CubicSpline(z[::-1],T[::-1])  # Turns our output into a function with redshift as an argument  
    Tk_array = np.array([z,T])   
    return Tk_array, Tk_function,xe_function, xe_array,xe_0

def DMAN_training_set(frequency_array,parameters,N,gaussian=False,B = omB0, M=omM0,C_Tk=4,C_dxe=0.15,verbose=True):
    """"Creates a training set of singal curves based on the parameter range of the dark matter self-annihilation model.
    
    Parameters
    ===================================================
    frequency_array: array of frequencies to calculate the curve at. array-like.
    parameters: Set of mean values and standard deviation of your parameters if gaussian. If Gaussian, first column is mean, second column is standard deviation
                If not Gaussian, then each row is a parameter and each column represents a value of that parameter that will be included
                in the interpolation to get new parameters. I don't linearly sample this because it usually weights the distribution
                heavily towards one end of the parameter space. Better to interpolate and space out the curves equally.
    N: The number of curves you would like to have in your training set. Interger
    gaussian: See parameters description. Defaults to False
    B: Density parameter for baryons. Only here because dTb needs it for optical depth. Defaults to global omB0 value.
    M: Density parameter for matter. Only here because dTb needs it for optical depth. Defaults to global omM0 value.
    
    Returns
    ====================================================
    training_set: An array with your desired number of varied 21 cm curves
    training_set_params: Parameters associated with each curve"""
    derp = parameters[0][1]
    if T_k is None or x_e is None:
        history, thermal = get_fiducial_thermal_history()
        if T_k is None:
            T_k = thermal[1]
        if x_e is None:
            x_e = history
    redshift_array=np.linspace(20, 1099, 107901)
    training_set_rs = np.ones((N,len(redshift_array)))    # dummy array for the expanded training set in redshift
    training_set = np.ones((N,len(frequency_array)))      # dummy array for the expanded training set in frequency
    if N == 1:
        pass
    else:
        training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.
    
    # This creates an interpolator that can sample the parameters in a more equal way than a linear randomization.
    if N == 1:
        pass
    else:
        parameter_interpolators = {}
        for p in range(len(parameters)):
            x = range(len(parameters[p]))
            y = parameters[p]
            parameter_interpolator = scipy.interpolate.interp1d(x,y)
            parameter_interpolators[p] = parameter_interpolator
        
        for n in range(N):   # this will create our list of new parameters that will be randomly chosen from within the original training set's parameter space.
            new_params = np.array([])
            if gaussian:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,np.random.normal(loc=parameters[k][0],scale=parameters[k][1]))
                training_set_params[n] = new_params
            else:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,parameter_interpolators[k](np.random.random()*(len(parameters[k])-1)))
                training_set_params[n] = new_params
    if N == 1:
        training_set_params = parameters
    if verbose:
        for n in tqdm(range(N)):
            fDMAN=training_set_params[n][0]
            DMAN_Tk = Tk_DMAN(redshift_array,fDMAN,C_Tk=C_Tk,C_dxe=C_dxe)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,DMAN_Tk[2],DMAN_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element
    else:
        for n in range(N):
            fDMAN=training_set_params[n][0]
            DMAN_Tk = Tk_DMAN(redshift_array,fDMAN,C_Tk=C_Tk,C_dxe=C_dxe)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,DMAN_Tk[2],DMAN_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element
    # Now we need to interpolate back to frequency
    redshift_array_mod = 1420.4/frequency_array-1   
    for n in range(N):
        interpolator = scipy.interpolate.CubicSpline(redshift_array,training_set_rs[n])
        training_set[n] = interpolator(redshift_array_mod)
    
    return training_set, training_set_params
# def Tk_DMAN (z_array,f_dman_e_0,omR0=omR0,omM0=omM0,omK0=omK0,omL0=omL0):
#     """Creates an array evolving the IGM temperature based on adiabatic cooling, compton scattering, and dark matter sefl-annihilation. Only works for the cosmic 
#     Dark Ages, as it does not include UV.
    
#     ===================================================================
#     Parameters
#     ===================================================================
#     z_array: an array of increasing redshift values. Needs to be a sufficiently fine grid. 
#     As of now there is some considerable numerical instabilities when your z grid is > 0.01

#     f_dman_e_0: Parameter governing the effects of this exotic model.

#     ===================================================================
#     Output
#     ===================================================================
#     Tk_array:  A 2-D array with each entry being the redshift and IGM temperature
#     Tk_function: Interpolated version of your Tk_array that acts like a function with
#     redshift for its argument. Useful for future calculations.
#     xe_function: Interpolation function for the fraction of free electrons
#     xe_array: Array created from the x_e function."""

#     num=len(z_array)
#     t_c = lambda z: 1.172e8*((1+z)/10)**(-4) * 3.154e7 #[seconds] timescale of compton scattering
#     old_x_e = camb_xe_interp   # this is our model for fraction of free electrons
#     Tk_array = np.ones((num-1,2))   # creates a blank array for use below
#     z_start = z_array[-1]
#     z_end = z_array[0]

#     # This defines our right hand side function
#     delta_z = np.abs(z_array[1]-z_array[0])
#     standard_dxe_dz = scipy.interpolate.CubicSpline(z_array,np.gradient(old_x_e(z_array))*(1/delta_z)) # standard electron fraction model based on camb
#     annihilation_dxe_dz = lambda z,xe: (0.0735*f_dman_e_0*((1-xe)/3)*(1+(z))**2*1/(1+f_He)*1/H(z,omR0,omM0,omK0,omL0)*1/(1-xe))*0.03  # self-annihilation addition to the rate of change very non physical right now
#     func_xe = lambda z,xe: standard_dxe_dz(z)-(1/2*scipy.special.erf(0.01*(z-900))+1/2)*annihilation_dxe_dz(z,xe)  # total rate of change of free electrons

#     # Initial conditions
#     xe_0 = np.array([old_x_e(z_array[-1])])    # sets our initial condition at our starting redshift (usually 1100 for dark age stuff)

#     # Time span
#     z_span = (z_start, z_end)

#     # Solve the differential equation
#     sol = solve_ivp(func_xe, z_span, xe_0, dense_output=True, method='Radau')

#     # Access the solution
#     z = sol.t
#     xe = sol.y[0]

    
#     xe_function=scipy.interpolate.CubicSpline(z[::-1],xe[::-1])
#     x_e = xe_function
#     xe_array = np.array([z,xe])
         
#     g_h = lambda z: (1+2*x_e(z))/3


# ### Let's code up T_k
#     ## The heating / cooling processes ##
    
#     adiabatic = lambda zs,T:(1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*(2*H(zs,omR0,omM0,omK0,omL0,H0)*T)
#     compton = lambda zs,T: (1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*((x_e(zs))/(1+f_He+x_e(zs)))*((T_gamma(zs)-T)/(t_c(zs)))
#     dman = lambda zs,T,f_dman_e_0,g_h: (2/3)*(1/(H(zs,omR0,omM0,omK0,omL0,H0)*kb_ev))*f_dman_e_0*g_h(zs)*1/(1+f_He+x_e(zs))*(1+zs)**2*0.3     # dark matter self-annihilation


#     T0 = np.array([T_gamma(z_array[-1])])   # your initial temperature at the highest redshift. This assumes it is coupled fully to the CMB at that time.
#     z0 = z_array[-1]    # defines your starting z (useful for the loop below)
#     z_span = (z_start,z_end)
#     func = lambda z,T: adiabatic(z,T) - compton(z,T) - dman(z,T,f_dman_e_0,g_h)

#     # Solve the differential equation
#     sol = solve_ivp(func, z_span, T0, dense_output=True, method='Radau')

#     # Access the solution
#     z = sol.t
#     T = sol.y[0]

#     Tk_function=scipy.interpolate.CubicSpline(z[::-1],T[::-1])  # Turns our output into a function with redshift as an argument  
#     Tk_array = np.array([z,T])   
#     return Tk_array, Tk_function,xe_function, xe_array

# def DMAN_training_set(frequency_array,parameters,N,gaussian=False,B = omB0, M=omM0, verbose=True):
#     """"Creates a training set of singal curves based on the parameter range of the dark matter self-annihilation model.
    
#     Parameters
#     ===================================================
#     frequency_array: array of frequencies to calculate the curve at. array-like.
#     parameters: Set of mean values and standard deviation of your parameters if gaussian. If Gaussian, first column is mean, second column is standard deviation
#                 If not Gaussian, then each row is a parameter and each column represents a value of that parameter that will be included
#                 in the interpolation to get new parameters. I don't linearly sample this because it usually weights the distribution
#                 heavily towards one end of the parameter space. Better to interpolate and space out the curves equally.
#                 NOTE: In order to get this to work with pylinex, i had to add a dummy variable. So now you have to have a shape of 
#                 (number of curves, 2), but the second parameter per row can be anything. Doesn't matter.
#     N: The number of curves you would like to have in your training set. Interger
#     gaussian: See parameters description. Defaults to False
#     B: Density parameter for baryons. Only here because dTb needs it for optical depth. Defaults to global omB0 value.
#     M: Density parameter for matter. Only here because dTb needs it for optical depth. Defaults to global omM0 value.
    
#     Returns
#     ====================================================
#     training_set: An array with your desired number of varied 21 cm curves
#     training_set_params: Parameters associated with each curve"""
#     derp = parameters[0][1]
#     redshift_array=np.arange(20,1100,0.01)
#     training_set_rs = np.ones((N,len(redshift_array)))    # dummy array for the expanded training set in redshift
#     training_set = np.ones((N,len(frequency_array)))      # dummy array for the expanded training set in frequency
#     training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.
    
#     # This creates an interpolator that can sample the parameters in a more equal way than a linear randomization.
#     if N == 1:
#         pass
#     else:
#         parameter_interpolators = {}
#         for p in range(len(parameters)):
#             x = range(len(parameters[p]))
#             y = parameters[p]
#             parameter_interpolator = scipy.interpolate.CubicSpline(x,y)
#             parameter_interpolators[p] = parameter_interpolator
    
#     if N == 1:
#         training_set_params = parameters
#     else:
#         for n in range(N):   # this will create our list of new parameters that will be randomly chosen from within the original training set's parameter space.
#             new_params = np.array([])
#             if gaussian:
#                 for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
#                     new_params = np.append(new_params,np.random.normal(loc=parameters[k][0],scale=parameters[k][1]))
#                 training_set_params[n] = new_params
#             else:
#                 for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
#                     new_params = np.append(new_params,parameter_interpolators[k](np.random.random()*len(parameters)))
#                 training_set_params[n] = new_params

#     if verbose:
#         for n in tqdm(range(N)):
#             fDMAN=training_set_params[n][0]
#             DMAN_Tk = Tk_DMAN(redshift_array,fDMAN)  # calculate our kinetic temperature to plug into the dTb function
#             dTb_element=dTb(redshift_array,DMAN_Tk[2],DMAN_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
#             training_set_rs[n] = dTb_element
#     else:
#         for n in range(N):
#             fDMAN=training_set_params[n][0]
#             DMAN_Tk = Tk_DMAN(redshift_array,fDMAN)  # calculate our kinetic temperature to plug into the dTb function
#             dTb_element=dTb(redshift_array,DMAN_Tk[2],DMAN_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
#             training_set_rs[n] = dTb_element
#     # Now we need to interpolate back to frequency
#     redshift_array_mod = 1420.4/frequency_array-1   
#     for n in range(N):
#         interpolator = scipy.interpolate.CubicSpline(redshift_array,training_set_rs[n])
#         training_set[n] = interpolator(redshift_array_mod)
    
#     return training_set, training_set_params

def Tk_DMD (z_array,time_scale,C,omC0=omC0,h=h,omR0=omR0,omM0=omM0,omK0=omK0,omL0=omL0):
    """Creates an array evolving the IGM temperature based on adiabatic cooling, compton scattering, and dark matter sefl-annihilation. Only works for the cosmic 
    Dark Ages, as it does not include UV.
    
    ===================================================================
    Parameters
    ===================================================================
    z_array: an array of increasing redshift values. Needs to be a sufficiently fine grid. 
    As of now there is some considerable numerical instabilities when your z grid is > 0.01
    time_scale: time parameter for dark matter decay.
    C: An arbitrary factor to make up for the odd units they've used in the original equation. Need to better understand why I have to do this.
    omC0: dark matter density parameter
    h: cosmological h
    
    
    ===================================================================
    Output
    ===================================================================
    Tk_array:  A 2-D array with each entry being the redshift and IGM temperature
    Tk_function: Interpolated version of your Tk_array that acts like a function with
    redshift for its argument. Useful for future calculations.
    xe_function: Interpolation function for the fraction of free electrons
    xe_array: Array created from the x_e function."""

    num=len(z_array)
    z_start = z_array[-1]
    z_end = z_array[0]
    t_c = lambda z: 1.172e8*((1+z)/10)**(-4) * 3.154e7 #[seconds] timescale of compton scattering
    old_x_e = camb_xe_interp   # this is our model for fraction of free electrons
    Tk_array = np.ones((num-1,2))   # creates a blank array for use below
    f_dmd_tau = time_scale**-1     # inverse of the time scale for convenience later
    g_h = 1/3  # amount of energy going to heating

    #This defines our right hand side function
    delta_z = np.abs(z_array[1]-z_array[0])
    standard_dxe_dz = scipy.interpolate.CubicSpline(z_array,np.gradient(old_x_e(z_array))*(1/delta_z)) # standard electron fraction model based on camb
    decay_dxe_dz = lambda z,xe : C*(1+1100/z)**2*1/H(z,omR0,omM0,omK0,omL0)*f_dmd_tau*(xe/xe)  # self-annihilation addition to the rate of change very non physical right now (xe/xe is because you HAVE TO have the y variable in there, even if it's pointless)
    func_xe = lambda z,xe: standard_dxe_dz(z)-decay_dxe_dz(z,xe)  # total rate of change of free electrons  # total rate of change of free electrons
    # This defines our right hand side function

    # Initial conditions
    xe_0 = np.array([old_x_e(z_array[-1])])    # sets our initial condition at our starting redshift (usually 1100 for dark age stuff)

    # Time span
    z_span = (z_start, z_end)

    # Solve the differential equation
    sol = solve_ivp(func_xe, z_span, xe_0, dense_output=True, method='Radau')

    # Access the solution
    z = sol.t
    xe = sol.y[0]

    
    xe_function=scipy.interpolate.CubicSpline(z[::-1],xe[::-1])
    x_e = xe_function
    xe_array = np.array([z,xe])
         
    g_h = lambda z: (1+2*x_e(z))/3

### Let's code up T_k
    # The heating / cooling processes ##
        
    adiabatic = lambda zs,T:(1/(H(zs,omR0,omM0,omK0,omL0)*(1+zs)))*(2*H(zs,omR0,omM0,omK0,omL0)*T)
    compton = lambda zs,T: (1/(H(zs,omR0,omM0,omK0,omL0)*(1+zs)))*((x_e(zs))/(1+f_He+x_e(zs)))*((T_gamma(zs)-T)/(t_c(zs)))
    dmd = lambda zs,T,f_dmd_tau,g_h: (2/3)*(1/(H(zs,omR0,omM0,omK0,omL0)*kb))*(1.69e-8*f_dmd_tau*g_h(zs)*(omC0*h**2/0.12)*(1+1100/zs)**2)*200

    T0 = np.array([T_gamma(z_array[-1])])   # your initial temperature at the highest redshift. This assumes it is coupled fully to the CMB at that time.
    z_span = (z_start, z_end)
    func = lambda z,T: adiabatic(z,T) - compton(z,T) - dmd(z,T,f_dmd_tau,g_h)
    
    # Solve the differential equation
    sol = solve_ivp(func, z_span, T0, dense_output=True, method='Radau')

    # Access the solution
    z = sol.t
    T = sol.y[0]

    Tk_function=scipy.interpolate.CubicSpline(z[::-1],T[::-1])  # Turns our output into a function with redshift as an argument  
    Tk_array = np.array([z,T])      
    return Tk_array, Tk_function,xe_function, xe_array

def DMD_training_set(frequency_array,parameters,N,gaussian=False,B = omB0, M=omM0,C=100000,verbose=True):
    """"Creates a training set of singal curves based on the parameter range of the dark matter decay model.
    
    Parameters
    ===================================================
    frequency_array: array of frequencies to calculate the curve at. array-like.
    parameters: Set of mean values and standard deviation of your parameters if gaussian. If Gaussian, first column is mean, second column is standard deviation
                If not Gaussian, then the first column is the minimum value and the second is the maximum. Each row is a different parameter.
                This is what generally should be used: parameters = [[0.5*10e26, 1*10e26, 3*10e26, 10*10e26, 30*10e26, 100*10e26, 500*10e26]]

    N: The number of curves you would like to have in your training set. Interger
    B: Density parameter for baryons. Only here because dTb needs it for optical depth. 
    M: Density parameter for matter. Only here because dTb needs it for optical depth.
    C: An arbitrary factor to make up for the odd units they've used in the original equation. Need to better understand why I have to do this.
    
    Returns
    ====================================================
    training_set: An array with your desired number of varied 21 cm curves
    training_set_params: Parameters associated with each curve."""
    derp = parameters[1]
    redshift_array=np.arange(20,1100,0.01)
    training_set_rs = np.ones((N,len(redshift_array)))    # dummy array for the expanded training set in redshift
    training_set = np.ones((N,len(frequency_array)))      # dummy array for the expanded training set in frequency
    training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.

     # This creates an interpolator that can sample the parameters in a more equal way than a linear randomization.
    if N == 1:
        pass
    else:
        parameter_interpolators = {}
        for p in range(len(parameters)):
            x = range(len(parameters[p]))
            y = parameters[p]
            parameter_interpolator = scipy.interpolate.CubicSpline(x,y)
            parameter_interpolators[p] = parameter_interpolator
    
    if N == 1:
        training_set_params = parameters
    else:
        for n in range(N):   # this will create our list of new parameters that will be randomly chosen from within the original training set's parameter space.
            new_params = np.array([])
            if gaussian:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,np.random.normal(loc=parameters[k][0],scale=parameters[k][1]))
                training_set_params[n] = new_params
            else:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,parameter_interpolators[k](np.random.random()*5))
                training_set_params[n] = new_params

    if verbose:
        for n in tqdm(range(N)):

            fDMD=training_set_params[n]
            DMD_Tk = Tk_DMD(redshift_array,fDMD,C)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,DMD_Tk[2],DMD_Tk[1],B,M)*1e-3 # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element
    else:
        for n in range(N):
            fDMD=training_set_params[n]
            DMD_Tk = Tk_DMD(redshift_array,fDMD,C)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,DMD_Tk[2],DMD_Tk[1],B,M)*1e-3 # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element
    # Now we need to interpolate back to frequency
    redshift_array_mod = 1420.4/frequency_array-1   
    for n in range(N):
        interpolator = scipy.interpolate.CubicSpline(redshift_array,training_set_rs[n])
        training_set[n] = interpolator(redshift_array_mod)
    
    return training_set, training_set_params

# Millicoulumb simplified
# This is our custom T_k code with additional cooling

def Tk_cool_simp (z_array,C):
    """Creates an array evolving the IGM temperature based on adiabatic cooling, compton scattering, and an additional cooling term. Only works for the cosmic 
    Dark Ages, as it does not include UV
    
    ===================================================================
    Parameters
    ===================================================================
    z_array: an array of increasing redshift values
    C: Phenomenological parameter that represents the effect of additional cooling from this model
    ===================================================================
    Output
    ===================================================================
    Tk_array:  A 2-D array with each entry being the redshift and IGM temperature
    Tk_function: Interpolation function that creates the Tk_array
    TX_array: Array of dark matter temperature values as a function of frequency."""
### Let's code up T_k
    num=len(z_array)
    t_c = lambda z: 1.2e8*((1+z)/10)**(-4) * 3.154e7 #[seconds] timescale of compton scattering

    x_e = camb_xe_interp   # this is our model for fraction of free electrons
    Tk_array = np.zeros((num-1,2))



    ## T_X stuff (Temperature of dark matter)

    TX_array = np.zeros((num-1,2))
    rate_dm = lambda z: 1/(C)*(1/(1+z)**(1))*10e16
    
    ### Heating and Cooling Processes ###
    adiabatic = lambda z,T:(1/(H(z,omR0,omM0,omK0,omL0)*(1+z)))*(2*H(z,omR0,omM0,omK0,omL0)*T)
    compton = lambda z,T: (1/(H(z,omR0,omM0,omK0,omL0)*(1+z)))*((x_e(z))/(1+f_He+x_e(z)))*((T_gamma(z)-T)/(t_c(z)))
    Millicharged = lambda z,T,T_X: (1/(H(z,omR0,omM0,omK0,omL0)*(1+z)))*((T-T_X)/(rate_dm(z)))

    # Define the differential equation system
    def equations(z, y):
        T, TX = y
        dT_dz = adiabatic(z,T)-compton(z,T) + Millicharged(z,T,TX)
        dTX_dz = adiabatic(z,TX)-(omB0/(10*omC0))*Millicharged(z,T,TX)
        return [dT_dz, dTX_dz]

    # Initial conditions
    z0 = [3000, 3000]

    # Time span
    z_span = (1100, 20)

    # Solve the differential equation
    sol = solve_ivp(equations, z_span, z0, dense_output=True, method='Radau')

    # Access the solution
    t = sol.t
    T, TX = sol.y

    Tk_array = np.array([t,T])
    TX_array = np.array([t,TX])
    Tk_function=scipy.interpolate.CubicSpline(t[::-1],T[::-1])  # Turns our output into a function with redshift as an argument    
    return Tk_array, Tk_function, TX_array

def MCDM_training_set(frequency_array,parameters,N,gaussian=False,B = omB0, M=omM0,verbose=True):
    """"Creates a training set of singal curves based on the parameter range of the dark matter decay model.
    
    Parameters
    ===================================================
    frequency_array: array of frequencies to calculate the curve at. array-like.
    parameters: Set of mean values and standard deviation of your parameters if gaussian. If Gaussian, first column is mean, second column is standard deviation
                If not Gaussian, then each column is a different value within that parameter space that will be interpolated.
                 This allows the parameter space to be sampled in a nonlinear way in order to avoid too many curves in one area. Each row is a different parameter.
    N: The number of curves you would like to have in your training set. Interger
    B: Density parameter for baryons. Only here because dTb needs it for optical depth. 
    M: Density parameter for matter. Only here because dTb needs it for optical depth.
    
    Returns
    ====================================================
    training_set: An array with your desired number of varied 21 cm curves
    training_set_params: Parameters associated with each curve."""
    # derp = parameters[0][1]
    redshift_array=np.arange(20,1100,0.01)
    training_set_rs = np.ones((N,len(redshift_array)))    # dummy array for the expanded training set in redshift
    training_set = np.ones((N,len(frequency_array)))      # dummy array for the expanded training set in frequency
    training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.

     # This creates an interpolator that can sample the parameters in a more equal way than a linear randomization.
    if N == 1:
        pass
    else:
        parameter_interpolators = {}
        for p in range(len(parameters)):
            x = range(len(parameters[p]))
            y = parameters[p]
            parameter_interpolator = scipy.interpolate.CubicSpline(x,y)
            parameter_interpolators[p] = parameter_interpolator
    
    if N == 1:
        training_set_params = [parameters]
    else:
        for n in range(N):   # this will create our list of new parameters that will be randomly chosen from within the original training set's parameter space.
            new_params = np.array([])
            if gaussian:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,np.random.normal(loc=parameters[k][0],scale=parameters[k][1]))
                training_set_params[n] = new_params
            else:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,parameter_interpolators[k](np.random.random()*5))
                training_set_params[n] = new_params

    if verbose:
        for n in tqdm(range(N)):
            MCDM_C=training_set_params[n][0]
            MCDM_Tk = Tk_cool_simp(redshift_array,MCDM_C)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,camb_xe_interp,MCDM_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element
    else:
        for n in range(N):
            MCDM_C=training_set_params[n][0]
            MCDM_Tk = Tk_cool_simp(redshift_array,MCDM_C)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,camb_xe_interp,MCDM_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element
    # Now we need to interpolate back to frequency
    redshift_array_mod = 1420.4/frequency_array-1   
    for n in range(N):
        interpolator = scipy.interpolate.CubicSpline(redshift_array,training_set_rs[n])
        training_set[n] = interpolator(redshift_array_mod)
    
    return training_set, training_set_params

def Tk_EDE (z_array,Omega_ee,z_c):
    """Creates an array evolving the IGM temperature based on adiabatic cooling and compton scattering, and adjusts the hubble flow according to the early dark energy model. 
    Only works for the cosmic Dark Ages, as it does not include UV.
    
    ===================================================================
    Parameters
    ===================================================================
    z_array: an array of increasing redshift values. Needs to be a sufficiently fine grid. 
    As of now there is some considerable numerical instabilities when your z grid is > 0.01

    Omega_ee:  The density parameter of early dark energy at z=0

    z_c:  The redshift at which early dark energy's equation of state switches from 1 to -1 (turning point in the H function)
    ===================================================================
    Output
    ===================================================================
    Tk_array:  A 2-D array with each entry being the redshift and IGM temperature
    Tk_function: Interpolated version of your Tk_array that acts like a function with
    redshift for its argument. Useful for future calculations."""
### Let's code up T_k
    num=len(z_array)
    oee = Omega_ee
    t_c = lambda z: 1.172e8*((1+z)/10)**(-4) * 3.154e7 #[seconds] timescale of compton scattering
    a_c = lambda z: 1/(1+z)
    x_e = camb_xe_interp
    H_EDE = lambda z: (H0*3.24078e-20)*np.sqrt(omR0*(1+z)**4+omM0*(1+z)**3+omK0*(1+z)**2+oee*((1+a_c(z_c)**6)/((1/(1+z))**6+a_c(z_c)**6)))
    z_start = z_array[-1]
    z_end = z_array[0]
    adiabatic = lambda z,T:(1/(H_EDE(z)*(1+z)))*(2*H_EDE(z)*T)
    compton = lambda z,T: (1/(H_EDE(z)*(1+z)))*((x_e(z))/(1+f_He+x_e(z)))*((T_gamma(z)-T)/(t_c(z)))

    ### Let's code up T_k
    ## The heating / cooling processes ##

    T0 = np.array([T_gamma(z_array[-1])])   # your initial temperature at the highest redshift. This assumes it is coupled fully to the CMB at that time.
    z0 = z_array[-1]    # defines your starting z (useful for the loop below)
    z_span = (z_start,z_end)
    func = lambda z,T: adiabatic(z,T) - compton(z,T)

    # Solve the differential equation
    sol = solve_ivp(func, z_span, T0, dense_output=True, method='Radau')  # solve_ivp is WAY WAY WAY faster and plenty precise enough for what we're doing

    # Access the solution
    z = sol.t
    T = sol.y[0]

    Tk_function=scipy.interpolate.CubicSpline(z[::-1],T[::-1])  # Turns our output into a function with redshift as an argument  
    T_array = np.array([z,T])  

    Tk_function=scipy.interpolate.CubicSpline(z[::-1],T[::-1])  # Turns our output into a function with redshift as an argument 
    cosmological_parameters = np.array([omR0,omM0,omK0,omL0])


    return T_array, Tk_function, cosmological_parameters

def EDE_training_set(frequency_array,parameters,N,gaussian=False,B = omB0, M=omM0,verbose=True):
    """"Creates a training set of singal curves based on the parameter range of the early dark energy model.
    
    Parameters
    ===================================================
    frequency_array: array of frequencies to calculate the curve at. array-like.
    parameters: Set of mean values and standard deviation of your parameters if gaussian. If Gaussian, first column is mean, second column is standard deviation
                If not Gaussian, then each row is a parameter and each column represents a value of that parameter that will be included
                in the interpolation to get new parameters. I don't linearly sample this because it usually weights the distribution
                heavily towards one end of the parameter space. Better to interpolate and space out the curves equally.
    N: The number of curves you would like to have in your training set. Interger
    B: Density parameter for baryons. Only here because dTb needs it for optical depth. 
    M: Density parameter for matter. Only here because dTb needs it for optical depth.
    
    Returns
    ====================================================
    training_set: An array with your desired number of varied 21 cm curves
    training_set_params: Parameters associated with each curve."""

    redshift_array=np.arange(20,1100,0.01)
    training_set_rs = np.ones((N,len(redshift_array)))    # dummy array for the expanded training set in redshift
    training_set = np.ones((N,len(frequency_array)))      # dummy array for the expanded training set in frequency
    training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.
    
    # This creates an interpolator that can sample the parameters in a more equal way than a linear randomization.
    
    if N == 1:
        pass
    else:
        parameter_interpolators = {}
        for p in range(len(parameters)):
            x = range(len(parameters[p]))
            y = parameters[p]
            parameter_interpolator = scipy.interpolate.CubicSpline(x,y)
            parameter_interpolators[p] = parameter_interpolator
    
    if N == 1:
        training_set_params = [parameters]
    else:
        for n in range(N):   # this will create our list of new parameters that will be randomly chosen from within the original training set's parameter space.
            new_params = np.array([])
            if gaussian:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,np.random.normal(loc=parameters[k][0],scale=parameters[k][1]))
                training_set_params[n] = new_params
            else:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,parameter_interpolators[k](np.random.random()*(len(parameters[k])-1)))
                training_set_params[n] = new_params
    
    if verbose:
        for n in tqdm(range(N)):
            oee,z_c=training_set_params[n]
            EDE_Tk = Tk_EDE(redshift_array,oee,z_c)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,camb_xe_interp,EDE_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element

    else:
        for n in range(N):
            oee,z_c=training_set_params[n]
            EDE_Tk = Tk_EDE(redshift_array,oee,z_c)  # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(redshift_array,camb_xe_interp,EDE_Tk[1],B,M)*1e-3  # Need to convert back to Kelvin
            training_set_rs[n] = dTb_element
    # Now we need to interpolate back to frequency
    redshift_array_mod = 1420.4/frequency_array-1   
    for n in range(N):
        interpolator = scipy.interpolate.CubicSpline(redshift_array,training_set_rs[n])
        training_set[n] = interpolator(redshift_array_mod)
    
    return training_set, training_set_params

# This will be our ERB model


def ERB_model (z_array,A_r_value,frequency,starting_point,smoothing,T_k=None,x_e=None,smoothing_factor = 0):
    """Creates the Excess Radio Background model to see how it effects the 21cm dark ages trough
    
    Parameters
    ===================================================
    z_array: an array of increasing redshift values. Needs to be a sufficiently fine grid. 
    As of now there is some considerable numerical instabilities when your z grid is > 0.01

    A_r_value: Non-dimensional amplitude of the ERB

    frequency: Has to do with the shape. It makes sure you get a good trough at that frequency. In MHz

    starting_point = the redshift it whicht to turn the ERB on (it isn't necessarily ubiquitous at all z)

    smoothing = this determines the value of the error function which determines how dramatic the smoothing for the curve
                is.  This is done to emulate the fact that the source of the ERB isn't necessarily going to immediately turn on,
                but will instead slowly turn on depending on how you adjust this number.

    Tk:  The function that creates your gas temperature.  Takes z as an argument, though other parameters are necessary for non standard Tk's.

    x_e:  The equation that defines your evolution of free electron fraction. Requires z as an argument

    smoothing_factor = affects the shape of the curve based on starting position. Defaults to 0.
    ===================================================
    ERB_function: The interpolation function created from the ERB model. Can input redshift to get a plot"""

    if T_k is None or x_e is None:
        history, thermal = get_fiducial_thermal_history()
        if T_k is None:
            T_k = thermal[1]
        if x_e is None:
            x_e = history

    # The upper limit of the 21 cm temperature:
    lambda_21 = 21  # wavelength of 21cm line [cm]
    max_temp = lambda z,x_e,T_k: -1000*(n_H(z,x_e)*k_HH(T_k(z))+n_e(z,x_e)*k_eH(T_k(z)))*(3*h_pl*c*lambda_21**2*n_H(z,x_e)*T_star)/(32*np.pi*kb*(1+z)*H(z,omR0,omM0,omK0,omL0)*T_k(z))  #[mK]
    max_temp_interp=scipy.interpolate.CubicSpline(z_array,max_temp(z_array,x_e,T_k))

    alpha = -2.6   # dimensionless quantity that defines the spectral index of the signal
    nu_obs = lambda z: 1420/(1+z)  # [MHz] observed frequency of the 21 cm line
    #T_k = Tk_ERB(z_array,A_r,frequency)[1]   # converts the T_k raw function into the spline function
    x_c = lambda z,x_e,T_k: (T_star)/(T_gamma0*(1+z)*A_10)*(n_H(z,x_e)*k_HH(T_k(z))+n_e(z,x_e)*k_eH(T_k(z)))
    A_r = lambda z: -A_r_value/2*scipy.special.erf(smoothing*(z-starting_point+smoothing_factor))+A_r_value/2
    T_R = lambda z: T_gamma(z)*(1+A_r(z)*(nu_obs(z)/frequency)**alpha)
 
    dTb = lambda z,x_e,T_k: 27*(1-x_e(z))*((h**2*omB0)/(0.023))*(((0.15)/(h**2*omM0))*((1+z)/(10)))**(1/2)*((x_c(z,x_e,T_k)*T_gamma(z)/T_R(z))/\
                                                                                                            (1+((x_c(z,x_e,T_k)*T_gamma(z)/T_R(z)))))*(1-(T_R(z)/T_k(z)))*1e-3  # convert to Kelvin
    
    ERB_function = scipy.interpolate.CubicSpline(z_array,dTb(z_array,x_e,T_k))
    return ERB_function

def ERB_training_set(frequency_array,parameters,N,T_k=None,x_e=None,gaussian=False,B = omB0, M=omM0,verbose=True):
    """"Creates a training set of singal curves based on the parameter range of the excess radio background model.
    
    Parameters
    ===================================================
    frequency_array: array of frequencies to calculate the curve at. array-like.
    parameters: Set of mean values and standard deviation of your parameters if gaussian. If Gaussian, first column is mean, second column is standard deviation
                If not Gaussian, then the first column is the minimum value and the second is the maximum. Each row is a different parameter.
    N: The number of curves you would like to have in your training set. Interger
    Tk:  The function that creates your gas temperature.  Takes z as an argument, though other parameters are necessary for non standard Tk's.
    x_e:  The equation that defines your evolution of free electron fraction. Requires z as an argument
    gaussian: Randomly sample the parameter set using a gaussian rather than uniformly. Defaults to False
    B: Density parameter for baryons. Only here because dTb needs it for optical depth. 
    M: Density parameter for matter. Only here because dTb needs it for optical depth.
    
    Returns
    ====================================================
    training_set: An array with your desired number of varied 21 cm curves"""
    redshift_array=np.arange(20,1100,0.01)
    training_set_rs = np.ones((N,len(redshift_array)))    # dummy array for the expanded training set in redshift
    training_set = np.ones((N,len(frequency_array)))      # dummy array for the expanded training set in frequency
    training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.

     # This creates an interpolator that can sample the parameters in a more equal way than a linear randomization.
    if N==1:
        pass
    else:
        parameter_interpolators = {}
        for p in range(len(parameters)):
            x = range(len(parameters[p]))
            y = parameters[p]
            parameter_interpolator = scipy.interpolate.CubicSpline(x,y)
            parameter_interpolators[p] = parameter_interpolator
    
    if N==1:
        training_set_params = parameters
    else:
        for n in range(N):   # this will create our list of new parameters that will be randomly chosen from within the original training set's parameter space.
            new_params = np.array([])
            if gaussian:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,np.random.normal(loc=parameters[k][0],scale=parameters[k][1]))
                training_set_params[n] = new_params
            else:
                for k in range(len(parameters)):  # this will create a new set of random parameters for each instance
                    new_params = np.append(new_params,parameter_interpolators[k](np.random.random()*5))
                training_set_params[n] = new_params

    if verbose:
        for n in tqdm(range(N)):
            z_s,Ar=training_set_params[n]
            ERB_function = ERB_model(redshift_array,Ar,78,z_s,0.2,T_k,x_e)  # calculates the ERB model
            ERB_element=ERB_function(redshift_array)  # Need to convert back to Kelvin
            training_set_rs[n] = ERB_element
    else:
        for n in tqdm(range(N)):
            z_s,Ar=training_set_params[n]
            ERB_function = ERB_model(redshift_array,Ar,78,z_s,0.2,T_k,x_e)  # calculates the ERB model
            ERB_element=ERB_function(redshift_array)  # Need to convert back to Kelvin
            training_set_rs[n] = ERB_element
        # Now we need to interpolate back to frequency
    redshift_array_mod = 1420.4/frequency_array-1   
    for n in range(N):
        interpolator = scipy.interpolate.CubicSpline(redshift_array,training_set_rs[n])
        training_set[n] = interpolator(redshift_array_mod)
    
    return training_set, training_set_params, training_set_rs

    # we need to test out a different version of n_H:
n_H_mod = lambda z,x_e: n_b0*(1+z)**3*(1-x_e) 
n_e_mod = lambda z,x_e: n_b0*(1+z)**3*(x_e)

def Tk_PBH (z_array,m_bh,obh0,omR0=omR0,omM0=omM0,omK0=omK0,omL0=omL0,H0=H0):
    """Creates an array evolving the IGM temperature based on adiabatic cooling, compton scattering, and dark matter sefl-annihilation. Only works for the cosmic 
    Dark Ages, as it does not include UV.
    
    ===================================================================
    Parameters
    ===================================================================
    z_array: an array of increasing redshift values. Needs to be a sufficiently fine grid. 
    As of now there is some considerable numerical instabilities when your z grid is > 0.01

    m_bh = mass of the primordial black holes
    obh0 = density parameter of primordial black holes today.

    ===================================================================
    Output
    ===================================================================
    Tk_array:  A 2-D array with each entry being the redshift and IGM temperature
    Tk_function: Interpolated version of your Tk_array that acts like a function with
    redshift for its argument. Useful for future calculations.
    xe_function: Interpolation function for the fraction of free electrons
    xe_array: Array created from the x_e function."""

    num=len(z_array)
    t_c = lambda z: 1.172e8*((1+z)/10)**(-4) * 3.154e7 #[seconds] timescale of compton scattering
    old_x_e = camb_xe_interp   # this is our model for fraction of free electrons
    Tk_array = np.ones((num-1,2))   # creates a blank array for use below
    z_start = z_array[-1]
    z_end = z_array[0]
    ## Some important constants
    g_i = 0.3333      # fraction of energy deposited into ionization
    g_e = 0.3333      # fraction of energy depostied into excitation of hydrogen and helium
    g_h = 0.3333      # fraction of energy deposited into the IGM
    E_i = 13.6     # [eV] energy of ground state hydrogen
    E_e = 3.4      # [eV] energy of other states of hydrogen (took the next largest)
    C = 0.5     # efficiency of the excitation in transfering energy to ionizing the IGM. Should be between 0 to 1. 1 being maximally inefficient.
    phi_e = 0.142     # portion of the Hawking radiation spectrum that goes towards creating electron positron pairs
    phi_gamma = 0.06        # portion of the Hawking radiation spectrum that goes towards creating photons
    g2eV = 5.61e32      #[ev/gram] converts from grams to eV (need to have the critical density of the universe in units of energy, not mass for this.)

    #This defines our right hand side function (turns out dxe/dz isn't needed. Too weak to cause any major effects during the dark ages.)
    delta_z = np.abs(z_array[1]-z_array[0])
    standard_dxe_dz = scipy.interpolate.CubicSpline(z_array,np.gradient(old_x_e(z_array))*(1/delta_z)) # standard electron fraction model based on camb
    PBH_dxe_dz = lambda z,xe:  (g_i/(n_H_mod(z,xe)*E_i)+(1-C)*(g_e/(n_H_mod(z,xe)*E_e)))*(5.34e25*(phi_e+phi_gamma)**2*p_crit*g2eV*obh0*(1+z)**2/(m_bh**3*H(z,omR0,omM0,omK0,omL0,H0)))
    
    ################ We are right here in our conversion from DMD to PBH
    
    func_xe = lambda z,xe: standard_dxe_dz(z)-PBH_dxe_dz(z,xe)  # total rate of change of free electrons

    #Initial conditions
    xe_0 = np.array([old_x_e(z_array[-1])])    # sets our initial condition at our starting redshift (usually 1100 for dark age stuff)

    # Time span
    z_span = (z_start, z_end)

    # Solve the differential equation
    sol = solve_ivp(func_xe, z_span, xe_0, dense_output=True, method='Radau')

    # Access the solution
    z = sol.t
    xe = sol.y[0]

    xe_function=scipy.interpolate.CubicSpline(z[::-1],xe[::-1])
    x_e = xe_function
    xe_array = np.array([z,xe])
         
    # g_h = lambda z: (1+2*x_e(z))/3


## Let's code up T_k
    ## The heating / cooling processes ##
    
    adiabatic = lambda zs,T:(1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*(2*H(zs,omR0,omM0,omK0,omL0,H0)*T)
    compton = lambda zs,T: (1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*((x_e(zs))/(1+f_He+x_e(zs)))*((T_gamma(zs)-T)/(t_c(zs)))
    pbh = lambda zs,m_bh,obh0: (2*g_h/(kb_ev*n_H_mod(zs,x_e(zs))*(1+f_He+x_e(zs))))*(5.34e25*(phi_e+phi_gamma)**2*p_crit*g2eV*obh0*(1+zs)**2/(m_bh**3*H(zs,omR0,omM0,omK0,omL0,H0)))    # primordial black holes

    T0 = np.array([T_gamma(z_array[-1])])   # your initial temperature at the highest redshift. This assumes it is coupled fully to the CMB at that time.
    z0 = z_array[-1]    # defines your starting z (useful for the loop below)
    z_span = (z_start,z_end)
    func = lambda z,T: adiabatic(z,T) - compton(z,T) - pbh(z,m_bh,obh0)

    # Solve the differential equation
    sol = solve_ivp(func, z_span, T0, dense_output=True, method='Radau')

    # Access the solution
    z = sol.t
    T = sol.y[0]

    Tk_function=scipy.interpolate.CubicSpline(z[::-1],T[::-1])  # Turns our output into a function with redshift as an argument  
    Tk_array = np.array([z,T])   
    return Tk_array, Tk_function, x_e, xe_array


def PBH_training_set(frequency_array,parameters,N,verbose=True):
    """"Creates a training set based on the formulation of the Primordial Black Hole (PBH) theory in Clark et al. 2018.

    Parameters
    ===================================================
    frequency_array: array of frequencies to calculate the curve at. array-like.
    parameters: Set of lower and upper bounds for each parameter. Should be shape (2,2), one row each for the mass of the black holes (m_bh)
                and the density parameter of primordial black holes (obh0). NOTE: set obh0 = 0 if you want it to follow the linear
                restrictions from Clark et al. 2018 based on the corresponding mass of the black hole.
    N: The number of curves you would like to have in your training set. Interger
    
    Returns
    ====================================================
    training_set: An array with your desired number of varied fiducial 21 cm curves
    training_set_params: Parameters associated with each curve."""
    conversion = lambda f: 1420.4/f-1 # converts between redshift and frequency
    max_z = conversion(frequency_array[0])
    if max_z > 1100:
        max_z = 1100
        #print(f"Your largest redshift is {max_z}, which is before recombination. This functions will set your largest redshift equal to recombination for calculation. \
#This will likely make your plot look odd at frequencies larger than around 1.5 MHz")
    else:
        max_z = max_z
    redshift_array = np.arange(conversion(frequency_array[-1]),max_z)
    new_redshift_array = 1420.4/frequency_array-1 
    new_redshift_array = new_redshift_array[::-1]
    training_set = np.ones((N,len(new_redshift_array)))    # dummy array for the expanded training set
    training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.
    x_e = camb_xe_interp

    if N ==1:
        training_set_params = parameters
    else:
        if parameters[1][0] == 0:
            power_mbh_low = np.log10(parameters[0][0])
            power_mbh_high = np.log10(parameters[0][1])
            random_power_mbh = np.random.uniform(power_mbh_low,power_mbh_high,N)
            training_set_params[:,0] = 10**random_power_mbh
            power_obh0_func = lambda power_m_bh: 3*power_m_bh-52
            power_obh0_high=power_obh0_func(random_power_mbh)
            power_obh0_low = -9
            random_power_obh0 = np.random.uniform(power_obh0_low,power_obh0_high,N)
            training_set_params[:,1] = 10**random_power_obh0

        else:
            training_set_params[:,0] = np.random.uniform(parameters[0][0],parameters[0][1],N)
            training_set_params[:,1] = np.random.uniform(parameters[1][0],parameters[1][1],N)        


    if verbose:
        for n in tqdm(range(N)):
            m_bh,obh0=training_set_params[n]
            T_k = Tk_PBH(redshift_array,m_bh,obh0)   # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(new_redshift_array,T_k[2],T_k[1],omB0,omM0)*10**(-3)   # Need to convert back to Kelvin
            dTb_element=dTb_element[::-1]   # You have to flip it again because of the way dTb calculates based on redshift (needs previous higher redshift to calculate next redshift)
            training_set[n] = dTb_element
    else:
        for n in range(N):
            m_bh,obh0=training_set_params[n]
            T_k = Tk_PBH(redshift_array,m_bh,obh0)   # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(new_redshift_array,T_k[2],T_k[1],omB0,omM0)*10**(-3)   # Need to convert back to Kelvin
            dTb_element=dTb_element[::-1]   # You have to flip it again because of the way dTb calculates based on redshift (needs previous higher redshift to calculate next redshift)
            training_set[n] = dTb_element
    # interpolator = scipy.interpolate.CubicSpline(redshift_array,dTb_element)


    
    
    return training_set, training_set_params, redshift_array

# we need to test out a different version of n_H:
# n_H_mod = lambda z,x_e: n_b0*(1+z)**3*(1-x_e) 
# n_e_mod = lambda z,x_e: n_b0*(1+z)**3*(x_e)

def Tk_PMF (z_array,n_b,B_0,omR0=omR0,omM0=omM0,omK0=omK0,omL0=omL0,H0=H0):
    """Creates an array evolving the IGM temperature based on adiabatic cooling, compton scattering, and dark matter sefl-annihilation. Only works for the cosmic 
    Dark Ages, as it does not include UV.
    
    ===================================================================
    Parameters
    ===================================================================
    z_array: an array of increasing redshift values. Needs to be a sufficiently fine grid. 
    As of now there is some considerable numerical instabilities when your z grid is > 0.01

    n_b: spectral index of the power spectrum of the primordial black holes
    B_0: Average strength of the primordial magnetic field

    ===================================================================
    Output
    ===================================================================
    Tk_array:  A 2-D array with each entry being the redshift and IGM temperature
    Tk_function: Interpolated version of your Tk_array that acts like a function with
    redshift for its argument. Useful for future calculations.
    xe_function: Interpolation function for the fraction of free electrons
    xe_array: Array created from the x_e function."""

    num=len(z_array)
    t_c = lambda z: 1.172e8*((1+z)/10)**(-4) * 3.154e7 #[seconds] timescale of compton scattering
    x_e = camb_xe_interp   # this is our model for fraction of free electrons
    Tk_array = np.ones((num-1,2))   # creates a blank array for use below
    z_start = z_array[-1]
    z_end = z_array[0]
    g2eV = 5.61e32 
    z_rec = 1100    # redshift of recombination
    m = 2*(n_b+3)/(n_b+5)
    kd_rec = (30.3*(1+z_rec)**(5/2)*np.pi**n_b*(1/B_0)**2*x_e(z_rec)*np.sqrt(omM0)*omB0*h**5)**(1/(n_b+5))
    fL = 0.8313*(n_b+3)**1.105*(1.0-0.0102*(n_b+3))
    ## Some important constants


    ## Some important equations
    f_D = lambda z, rho_mf: ((rho_mf)/(3.98e-20*B_0**2*(1+z)**4))**(1/(n_b+3))
    a = lambda z, rho_mf: np.log(1+(14.8)/(B_0*f_D(z,rho_mf)*kd_rec))
    Gamma_dt = lambda z,rho_mf: 5.97e-20*(B_0)**2*(1+z)**4*H(z,omR0,omM0,omK0,omL0,H0)*f_D(z,rho_mf)**(n_b+3)*(m*a(z,rho_mf)**m)/((a(z,rho_mf)+1.5*np.log((1+z_rec)/(1+z)))**(m+1))  
    rho_mf_0_func = lambda B_0: 3.98e-20*B_0**2*(1+z_rec)**4

    ## rho_mf is a differential equation
    rho_mf_0 = np.array([rho_mf_0_func(B_0)])
    z0 = z_array[-1]
    z_span = (z_start,z_end)
    func = lambda z,rho_mf: 4*rho_mf/(1+z) + (Gamma_dt(z,rho_mf))/((1+z)*H(z,omR0,omM0,omK0,omL0,H0))

    # Solve the differential equation
    sol = solve_ivp(func, z_span, rho_mf_0, dense_output=True, method='Radau')
    
    # Access the solution
    z = sol.t
    rho_mf = sol.y[0]

    rhomf_function=scipy.interpolate.CubicSpline(z[::-1],rho_mf[::-1])  # Turns our output into a function with redshift as an argument  
    rhomf_array = np.array([z,rho_mf])   


    f_D = lambda z: (((rhomf_function(z))/(3.98e-20*B_0**2*(1+z)**4))**(1/(n_b+3)))
    a = lambda z: np.log(1+(14.8)/(B_0*f_D(z)*kd_rec))
    Gamma_dt = lambda z: 5.97e-20*(B_0)**2*(1+z)**4*H(z,omR0,omM0,omK0,omL0,H0)*f_D(z)**(n_b+3)*(m*a(z)**m)/((a(z)+1.5*np.log((1+z_rec)/(1+z)))**(m+1)) 
    Gamma_amb = lambda z,T: (8.52e-103*x_e(z))/(T**0.375*(1-x_e(z)))*f_D(z)**(2*n_b+8)*(((B_0)**2*(1+z)**5)*kd_rec/(p_crit_ergs*(1+z)**3*omB0))**2*fL
    Gamma_pmf = lambda z,T: Gamma_dt(z)+Gamma_amb(z,T)
    f_Dnb = lambda z: (rhomf_function(z))/(3.98e-20*B_0**2*(1+z)**4)

## Let's code up T_k
    # The heating / cooling processes ##
    
    adiabatic = lambda zs,T:(1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*(2*H(zs,omR0,omM0,omK0,omL0,H0)*T)
    compton = lambda zs,T: (1/(H(zs,omR0,omM0,omK0,omL0,H0)*(1+zs)))*((x_e(zs))/(1+f_He+x_e(zs)))*((T_gamma(zs)-T)/(t_c(zs)))
    pmf = lambda zs,T: -(2*Gamma_pmf(zs,T))/(3*n_tot(zs)*kb*(1+zs)*(H(zs,omR0,omM0,omK0,omL0,H0)))    # primordial magnetic fields

    T0 = np.array([T_gamma(z_array[-1])])   # your initial temperature at the highest redshift. This assumes it is coupled fully to the CMB at that time.
    z0 = z_array[-1]    # defines your starting z (useful for the loop below)
    z_span = (z_start,z_end)
    func = lambda z,T: adiabatic(z,T) - compton(z,T) + pmf(z,T)

    # Solve the differential equation
    sol = solve_ivp(func, z_span, T0, dense_output=True, method='Radau')

    # Access the solution
    z = sol.t
    T = sol.y[0]

    Tk_function=scipy.interpolate.CubicSpline(z[::-1],T[::-1])  # Turns our output into a function with redshift as an argument  
    Tk_array = np.array([z,T])   
    a_func = lambda z: (a(z)+1.5*np.log((1+z_rec)/(1+z)))**(m+1)*f_Dnb(z)
    return Tk_array, Tk_function, rhomf_function, rhomf_array, f_Dnb


def PMF_training_set(frequency_array,parameters,N,verbose=True):
    """"Creates a training set based on the formulation of the Primordial Black Hole (PBH) theory in Clark et al. 2018.

    Parameters
    ===================================================
    frequency_array: array of frequencies to calculate the curve at. array-like.
    parameters: Set of lower and upper bounds for each parameter. Should be shape (2,2), one row each for the mass of the black holes (m_bh)
                and the density parameter of primordial black holes (obh0). NOTE: set obh0 = 0 if you want it to follow the linear
                restrictions from Clark et al. 2018 based on the corresponding mass of the black hole.
    N: The number of curves you would like to have in your training set. Interger
    
    Returns
    ====================================================
    training_set: An array with your desired number of varied fiducial 21 cm curves
    training_set_params: Parameters associated with each curve."""
    conversion = lambda f: 1420.4/f-1 # converts between redshift and frequency
    max_z = conversion(frequency_array[0])
    if max_z > 1100:
        max_z = 1100
        print(f"Your largest redshift is {max_z}, which is before recombination. This functions will set your largest redshift equal to recombination for calculation. \
This will likely make your plot look odd at frequencies larger than around 1.5 MHz")
    else:
        max_z = max_z
    redshift_array = np.arange(conversion(frequency_array[-1]),max_z)
    new_redshift_array = 1420.4/frequency_array-1 
    new_redshift_array = new_redshift_array[::-1]
    training_set = np.ones((N,len(new_redshift_array)))    # dummy array for the expanded training set
    training_set_params = np.ones((N,len(parameters)))  # dummy array for the parameters of this expanded set.
    x_e = camb_xe_interp
    if N == 1:
            training_set_params = parameters
    else:
        if parameters[1][0] == 0:
            power_mbh_low = np.log10(parameters[0][0])
            power_mbh_high = np.log10(parameters[0][1])
            random_power_mbh = np.random.uniform(power_mbh_low,power_mbh_high,N)
            training_set_params[:,0] = 10**random_power_mbh
            power_obh0_func = lambda power_m_bh: 3*power_m_bh-52
            power_obh0_high=power_obh0_func(random_power_mbh)
            power_obh0_low = -9
            random_power_obh0 = np.random.uniform(power_obh0_low,power_obh0_high,N)
            training_set_params[:,1] = 10**random_power_obh0
        else:
            training_set_params[:,0] = np.random.uniform(parameters[0][0],parameters[0][1],N)
            training_set_params[:,1] = np.random.uniform(parameters[1][0],parameters[1][1],N)        


    if verbose:
        for n in tqdm(range(N)):
            n_b,B_0=training_set_params[n]
            T_k = Tk_PMF(redshift_array,n_b,B_0)   # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(new_redshift_array,x_e,T_k[1],omB0,omM0)*10**(-3)   # Need to convert back to Kelvin
            dTb_element=dTb_element[::-1]   # You have to flip it again because of the way dTb calculates based on redshift (needs previous higher redshift to calculate next redshift)
            training_set[n] = dTb_element
    else:
        for n in range(N):
            n_b,B_0=training_set_params[n]
            T_k = Tk_PMF(redshift_array,n_b,B_0)   # calculate our kinetic temperature to plug into the dTb function
            dTb_element=dTb(new_redshift_array,x_e,T_k[1],omB0,omM0)*10**(-3)   # Need to convert back to Kelvin
            dTb_element=dTb_element[::-1]   # You have to flip it again because of the way dTb calculates based on redshift (needs previous higher redshift to calculate next redshift)
            training_set[n] = dTb_element
    # interpolator = scipy.interpolate.CubicSpline(redshift_array,dTb_element)


    
    
    return training_set, training_set_params, redshift_array
