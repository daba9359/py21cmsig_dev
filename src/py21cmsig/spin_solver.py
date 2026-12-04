"""Numerical solution of the hydrogen 21-cm spin equilibrium.

Physical model
--------------
The spin temperature is determined by the competition between
radiative, collisional, and Lyman-alpha coupling:

    1 / Ts = (
        x_rad / T_radio
        + x_c / T_k
        + x_alpha / T_color
    ) / (x_rad + x_c + x_alpha)

For a homogeneous expanding medium, finite optical depth
modifies the effective radiative coupling:

    x_rad = (1 - exp(-tau_21)) / tau_21

Since tau_21 depends on Ts, the equilibrium equation must
generally be solved self-consistently.

References
----------
Fialkov, A. & Barkana, R. (2019),
"Signature of excess radio background in the 21-cm
global signal and power spectrum",
MNRAS, 486, 1763-1773.

Equations (3)-(4).
DOI: 10.1093/mnras/stz873
arXiv:1902.02438

Reis, I., Fialkov, A. & Barkana, R. (2021),
"The subtlety of Ly-alpha photons: changing the
expected range of the 21-cm signal",
MNRAS, 506, 5479-5493.

See the discussion of iterative spin-temperature and
radiative-coupling convergence.
arXiv:2101.01777

Physical assumptions
--------------------
- Equilibrium hyperfine level populations.
- High-spin-temperature and Rayleigh-Jeans approximations.
- Homogeneous expanding medium.
- Sobolev escape probability.
- Prescribed gas and incident radiation temperatures.

This module solves the spin equilibrium only. It does not
include the associated radiative heating or cooling of the
gas in the thermal evolution equation.

Units
-----
Temperatures and the optical-depth normalization D: Kelvin.
Coupling coefficients and optical depth: dimensionless.

Numerical methods
-----------------
auto:
    Default. Safeguarded vectorized Newton iteration,
    followed by scalar Brent root finding for channels
    that fail to converge.

newton:
    Safeguarded vectorized Newton iteration without
    automatic fallback.

fixed_point:
    Vectorized successive substitution. Fast for weak
    radiative feedback but not guaranteed to converge
    in strongly coupled or optically thick regimes.

brent:
    Independent scalar bracketed root finding.
    Robust numerical reference, but significantly slower.

Physical feedback prescriptions
-------------------------------
self_consistent:
    Solve the implicit spin equilibrium with finite
    optical-depth feedback. Recommended default.

first_order:
    Expand x_rad around zero optical depth and retain
    the leading spin-temperature correction. Faster,
    but introduces an O(tau_21**2) approximation error
    for fixed physical inputs.

none:
    Set x_rad = 1. Traditional spin-temperature
    calculation without finite optical-depth feedback.

    This does not require the emergent brightness
    temperature itself to be evaluated in the
    optically thin approximation.
"""

from dataclasses import dataclass

import numpy as np

from scipy.optimize import brentq


# =========================================================
# Supported configuration options
# =========================================================

FEEDBACK_OPTIONS = (
    "self_consistent",
    "first_order",
    "none",
)

SPIN_SOLVER_OPTIONS = (
    "auto",
    "newton",
    "fixed_point",
    "brent",
)


class SpinConvergenceError(RuntimeError):
    """The requested spin equilibrium failed to converge."""


@dataclass(frozen=True, slots=True)
class SpinSolverConfig:
    """Numerical and physical configuration for spin equilibrium.

    Parameters
    ----------
    radiative_feedback : str
        Physical prescription.

        "self_consistent":
            Include finite optical-depth radiative coupling
            and solve the implicit equilibrium equation.

        "first_order":
            Use a first-order Taylor approximation.

        "none":
            Neglect optical-depth feedback on spin equilibrium.

    spin_solver : str
        Numerical algorithm used for self-consistent feedback.

        "auto":
            Vectorized Newton with automatic Brent fallback.

        "newton":
            Safeguarded vectorized Newton without fallback.

        "fixed_point":
            Vectorized successive substitution.

        "brent":
            Scalar bracketed reference solver.

        Ignored when radiative_feedback is "first_order"
        or "none".

    rtol : float
        Relative spin-temperature convergence tolerance.

    atol : float
        Absolute spin-temperature convergence tolerance [K].

    max_iterations : int
        Maximum iterations for vectorized solvers.

        The automatic Brent fallback has its own iteration
        allowance and is not disabled by reducing this value.
    """

    radiative_feedback: str = "self_consistent"

    spin_solver: str = "auto"

    rtol: float = 1e-12

    atol: float = 1e-10

    max_iterations: int = 100

    def __post_init__(self):

        if self.radiative_feedback not in FEEDBACK_OPTIONS:
            raise ValueError(
                f"Unknown radiative feedback prescription: "
                f"{self.radiative_feedback!r}. "
                f"Choose from {FEEDBACK_OPTIONS}."
            )

        if self.spin_solver not in SPIN_SOLVER_OPTIONS:
            raise ValueError(
                f"Unknown spin solver: {self.spin_solver!r}. "
                f"Choose from {SPIN_SOLVER_OPTIONS}."
            )

        if not np.isfinite(self.rtol) or self.rtol <= 0:
            raise ValueError("rtol must be finite and positive.")

        if not np.isfinite(self.atol) or self.atol <= 0:
            raise ValueError("atol must be finite and positive.")

        if (
            isinstance(self.max_iterations, bool)
            or not isinstance(
                self.max_iterations, (int, np.integer)
            )
            or self.max_iterations < 1
        ):
            raise ValueError(
                "max_iterations must be a positive integer."
            )


@dataclass(frozen=True, slots=True)
class SpinEquilibriumResult:
    """Solution and numerical diagnostics.

    T_s : float or ndarray
        Spin temperature [K].

    tau_21 : float or ndarray
        Optical depth evaluated at the final spin temperature.

    x_rad : float or ndarray
        Effective radiative coupling used in the equilibrium.

        For self-consistent feedback, this is the escape
        probability evaluated at the converged optical depth.

        For first-order feedback, this is the first-order
        expansion evaluated at the initial spin temperature.
        The spin temperature itself is also expanded to
        first order.

        For no feedback, this is unity.

    escape_probability : float or ndarray
        Physical escape probability calculated from the
        final optical depth, regardless of feedback mode.

    iterations : int
        Number of vectorized solver updates.

    fallback_count : int
        Number of channels requiring automatic Brent fallback.

    solver_used : str
        Description of the numerical algorithm used.
    """

    T_s: float | np.ndarray

    tau_21: float | np.ndarray

    x_rad: float | np.ndarray

    escape_probability: float | np.ndarray

    iterations: int

    fallback_count: int

    solver_used: str


# =========================================================
# Radiative escape probability
# =========================================================

def escape_probability(tau):
    """Sobolev escape probability for nonnegative optical depth.

    Fialkov & Barkana (2019), Equation (4):

        x_rad = (1 - exp(-tau)) / tau

    The zero optical-depth limit is exactly one.

    expm1 avoids subtractive cancellation at small tau.
    No optical-depth clipping is performed.
    """

    tau = np.asarray(tau, dtype=float)

    if np.any(~np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError(
            "Optical depth must be finite and nonnegative."
        )

    return _escape_probability(tau)


def _escape_probability(tau):
    """Internal escape probability for validated inputs."""

    return np.divide(
        -np.expm1(-tau),
        tau,
        out=np.ones_like(tau),
        where=tau != 0,
    )


def _escape_derivative(T_s, tau, beta):
    """Analytical derivative d(x_rad)/d(T_s).

    With tau = D / Ts:

        d(beta)/d(Ts) = (beta - exp(-tau)) / Ts

    For small optical depth, use the Taylor expansion

        beta - exp(-tau)
            = tau/2 - tau**2/3 + tau**3/8 + ...

    This numerical branch prevents loss of precision from
    subtracting two nearly identical floating-point values.
    It does not impose a physical optical-depth cutoff.
    """

    numerator = beta - np.exp(-tau)

    small = tau < 1e-4

    # Evaluate the series only in its intended domain.
    # This also prevents overflow from unnecessary powers
    # of very large optical depths.

    t = tau[small]

    numerator[small] = (
        t / 2
        - t**2 / 3
        + t**3 / 8
    )

    return numerator / T_s


# =========================================================
# Equilibrium utilities
# =========================================================

def _equilibrium(T_radio, X, Q, beta):
    """Spin equilibrium for a prescribed radiative coupling.

    X = x_c + x_alpha

    Q = x_c/T_k + x_alpha/T_color

    Combining the nonradiative terms avoids unnecessary
    repeated operations within the numerical solver.
    """

    return (
        (beta + X)
        / (beta / T_radio + Q)
    )


def _residual(T_s, T_radio, X, Q, D):
    """Temperature-space equilibrium residual [K]."""

    beta = _escape_probability(D / T_s)

    return T_s - _equilibrium(
        T_radio, X, Q, beta
    )


def _tolerance(T_s, config):

    return config.atol + config.rtol * np.abs(T_s)


# =========================================================
# Scalar Brent reference solver
# =========================================================

def _solve_brent(
    T_radio,
    X,
    Q,
    D,
    low,
    high,
    config,
):
    """Solve each requested channel using bracketed root finding.

    The bracket is derived from the physical reservoir
    temperatures. It is not an artificial temperature cutoff.

    Brent is used as a numerical reference and as a fallback
    for channels that do not converge with vectorized Newton.
    """

    result = np.empty_like(T_radio)

    for i in range(T_radio.size):

        tr = T_radio[i]

        x = X[i]

        q = Q[i]

        d = D[i]

        lo = low[i]

        hi = high[i]

        if x == 0:

            result[i] = tr

            continue

        if d == 0:

            result[i] = (1 + x) / (1 / tr + q)

            continue

        if lo == hi:

            result[i] = lo

            continue

        def f(t):

            tau = d / t

            beta = (
                -np.expm1(-tau) / tau
                if tau != 0 else 1.0
            )

            return (
                beta * (t / tr - 1)
                + q * t - x
            )

        # Exact endpoint roots can acquire tiny nonzero
        # residuals from floating-point arithmetic.

        lo_error = abs(
            lo - _equilibrium(
                tr, x, q,
                _escape_probability(
                    np.asarray(d / lo)
                )
            )
        )

        hi_error = abs(
            hi - _equilibrium(
                tr, x, q,
                _escape_probability(
                    np.asarray(d / hi)
                )
            )
        )

        if lo_error <= _tolerance(lo, config):

            result[i] = lo

            continue

        if hi_error <= _tolerance(hi, config):

            result[i] = hi

            continue

        try:

            result[i] = brentq(
                f,
                lo,
                hi,
                xtol=min(1e-12, config.atol),
                rtol=max(
                    4 * np.finfo(float).eps,
                    min(1e-14, config.rtol),
                ),
                maxiter=1000,
            )

        except (RuntimeError, ValueError) as error:

            raise SpinConvergenceError(
                f"Brent solver failed for channel {i}."
            ) from error

    return result


# =========================================================
# Vectorized fixed-point iteration
# =========================================================

def _solve_fixed_point(
    T_radio,
    X,
    Q,
    D,
    initial,
    config,
):
    """Successive substitution of the implicit equilibrium.

    All channels are updated simultaneously.

    This method is inexpensive but can converge slowly or
    fail to converge for extreme physical configurations.
    """

    T_s = initial.copy()

    for iteration in range(
        1, config.max_iterations + 1
    ):

        beta = _escape_probability(D / T_s)

        updated = _equilibrium(
            T_radio, X, Q, beta
        )

        small_update = np.all(
            np.abs(updated - T_s)
            <= _tolerance(updated, config)
        )

        T_s = updated

        if small_update:

            error = _residual(
                T_s, T_radio, X, Q, D
            )

            if np.all(
                np.abs(error)
                <= _tolerance(T_s, config)
            ):

                return T_s, iteration

    raise SpinConvergenceError(
        "Fixed-point spin solver failed to converge "
        f"within {config.max_iterations} iterations. "
        "Use spin_solver='auto' or 'brent'."
    )


# =========================================================
# Safeguarded vectorized Newton iteration
# =========================================================

def _solve_newton(
    T_radio,
    X,
    Q,
    D,
    initial,
    physical_low,
    physical_high,
    config,
):
    """Vectorized Newton iteration with analytical derivatives.

    The root equation is

        F(Ts) = Ts - (beta + X)/(beta/T_radio + Q).

    Its derivative is

        F'(Ts) = 1 - d(Teq)/d(beta) * d(beta)/d(Ts),

    where

        d(Teq)/d(beta)
            = (Q - X/T_radio)/(beta/T_radio + Q)**2.

    Newton steps that leave the physical root bracket
    are replaced by bisection steps.

    Converged channels are not disturbed by subsequent
    iterations of the remaining channels.

    Returns a per-channel convergence mask so that the
    automatic solver can apply Brent only where needed.
    """

    T_s = initial.copy()

    low = physical_low.copy()

    high = physical_high.copy()

    converged = np.zeros(
        T_s.shape, dtype=bool
    )

    for iteration in range(config.max_iterations):

        tau = D / T_s

        beta = _escape_probability(tau)

        denominator = beta / T_radio + Q

        T_equilibrium = (
            (beta + X) / denominator
        )

        F = T_s - T_equilibrium

        converged = (
            np.isfinite(F)
            & (
                np.abs(F)
                <= _tolerance(T_s, config)
            )
        )

        if np.all(converged):

            return T_s, converged, iteration

        # Preserve the root bracket using residual signs.

        active = ~converged

        low = np.where(
            active & (F < 0),
            T_s,
            low,
        )

        high = np.where(
            active & (F > 0),
            T_s,
            high,
        )

        dbeta_dTs = _escape_derivative(
            T_s, tau, beta
        )

        derivative = (
            1
            - (Q - X / T_radio)
            * dbeta_dTs
            / denominator**2
        )

        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore",
        ):

            proposed = T_s - F / derivative

        # Safeguard: use bisection when the Newton step
        # is nonfinite or leaves the physical bracket.

        invalid = (
            ~np.isfinite(proposed)
            | (proposed <= low)
            | (proposed >= high)
        )

        proposed = np.where(
            invalid,
            low + 0.5 * (high - low),
            proposed,
        )

        T_s = np.where(
            converged,
            T_s,
            proposed,
        )

    # Check the residual after the final allowed update.
    # Without this check, a valid final iteration could
    # incorrectly be reported as a convergence failure.

    F = _residual(
        T_s, T_radio, X, Q, D
    )

    converged = (
        np.isfinite(F)
        & (
            np.abs(F)
            <= _tolerance(T_s, config)
        )
    )

    return T_s, converged, config.max_iterations


# =========================================================
# Public spin equilibrium interface
# =========================================================

def solve_spin_equilibrium(
    T_k,
    T_radio,
    x_c,
    D,
    x_alpha=0.0,
    T_color=None,
    config=None,
):
    """Solve hydrogen spin equilibrium.

    Parameters
    ----------
    T_k : float or array_like
        Gas kinetic temperature [K].

    T_radio : float or array_like
        Incident radiation temperature at the rest-frame
        21-cm frequency [K].

    x_c : float or array_like
        Total collisional coupling, normalized to the
        incident radio temperature.

    D : float or array_like
        Optical-depth normalization [K], defined by

            tau_21 = D / T_s.

        For a homogeneous IGM:

            D = 3*h*c**3*A10*n_HI /
                (32*pi*k_B*nu_21**2*H).

    x_alpha : float or array_like, optional
        Lyman-alpha coupling, normalized to the incident
        radio temperature. Defaults to zero.

    T_color : float or array_like, optional
        Lyman-alpha color temperature [K].
        Defaults to the gas kinetic temperature.

    config : SpinSolverConfig, optional
        Selects physical feedback and numerical method.
        Defaults to self-consistent feedback with
        safeguarded Newton and automatic Brent fallback.

    Returns
    -------
    SpinEquilibriumResult
        Spin temperature, optical depth, radiative
        coupling, and numerical convergence diagnostics.

    Notes
    -----
    Inputs support NumPy broadcasting, including scalar
    temperatures and multidimensional model grids.

    No physical temperature or optical-depth clipping
    is performed. Invalid inputs and failed equilibrium
    solutions produce explicit exceptions.
    """

    if config is None:

        config = SpinSolverConfig()

    if T_color is None:

        T_color = T_k

    arrays = np.broadcast_arrays(
        np.asarray(T_k, dtype=float),
        np.asarray(T_radio, dtype=float),
        np.asarray(x_c, dtype=float),
        np.asarray(D, dtype=float),
        np.asarray(x_alpha, dtype=float),
        np.asarray(T_color, dtype=float),
    )

    shape = arrays[0].shape

    T_k, T_radio, x_c, D, x_alpha, T_color = (
        a.ravel() for a in arrays
    )

    if not all(
        np.all(np.isfinite(a))
        for a in arrays
    ):

        raise ValueError(
            "Spin equilibrium inputs must be finite."
        )

    if (
        np.any(T_k <= 0)
        or np.any(T_radio <= 0)
        or np.any(T_color <= 0)
    ):

        raise ValueError(
            "Temperatures must be positive."
        )

    if (
        np.any(x_c < 0)
        or np.any(x_alpha < 0)
        or np.any(D < 0)
    ):

        raise ValueError(
            "Couplings and optical-depth normalization "
            "must be nonnegative."
        )

    X = x_c + x_alpha

    Q = x_c / T_k + x_alpha / T_color

    initial = _equilibrium(
        T_radio, X, Q, 1.0
    )

    if not (
        np.all(np.isfinite(X))
        and np.all(np.isfinite(Q))
        and np.all(np.isfinite(initial))
        and np.all(initial > 0)
    ):

        raise ValueError(
            "Inputs exceed representable numerical range."
        )

    # The physical spin temperature lies between the
    # temperatures of the active coupling reservoirs.
    #
    # Inactive reservoirs do not enlarge the root bracket.

    low = np.minimum(
        T_radio,
        np.where(x_c > 0, T_k, T_radio)
    )

    high = np.maximum(
        T_radio,
        np.where(x_c > 0, T_k, T_radio)
    )

    low = np.minimum(
        low,
        np.where(x_alpha > 0, T_color, T_radio)
    )

    high = np.maximum(
        high,
        np.where(x_alpha > 0, T_color, T_radio)
    )

    feedback = config.radiative_feedback

    fallback_count = 0

    iterations = 0

    # -----------------------------------------------------
    # Traditional spin equilibrium without feedback
    # -----------------------------------------------------

    if feedback == "none":

        T_s = initial

        x_rad = np.ones_like(T_s)

        solver_used = "none"

    # -----------------------------------------------------
    # First-order physical approximation
    # -----------------------------------------------------

    elif feedback == "first_order":

        tau0 = D / initial

        derivative = (
            (Q - X / T_radio)
            / (1 / T_radio + Q)**2
        )

        T_s = initial - 0.5 * tau0 * derivative

        x_rad = 1 - 0.5 * tau0

        iterations = 1

        solver_used = "first_order"

        # A first-order approximation can become unphysical
        # at sufficiently large optical depth.
        #
        # Reject such results explicitly rather than clipping
        # them into an apparently valid temperature range.

        if (
            np.any(x_rad < 0)
            or np.any(
                T_s < low - _tolerance(low, config)
            )
            or np.any(
                T_s > high + _tolerance(high, config)
            )
        ):

            raise ValueError(
                "First-order radiative feedback produced "
                "an unphysical result. Use "
                "radiative_feedback='self_consistent'."
            )

    # -----------------------------------------------------
    # Self-consistent physical treatment
    # -----------------------------------------------------

    else:

        method = config.spin_solver

        if method == "brent":

            T_s = _solve_brent(
                T_radio,
                X,
                Q,
                D,
                low,
                high,
                config,
            )

            solver_used = "brent"

        elif method == "fixed_point":

            T_s, iterations = _solve_fixed_point(
                T_radio,
                X,
                Q,
                D,
                initial,
                config,
            )

            solver_used = "fixed_point"

        else:

            T_s, converged, iterations = _solve_newton(
                T_radio,
                X,
                Q,
                D,
                initial,
                low,
                high,
                config,
            )

            failed = ~converged

            if np.any(failed):

                if method == "newton":

                    raise SpinConvergenceError(
                        f"Newton failed for "
                        f"{np.count_nonzero(failed)} channels."
                    )

                # Automatic fallback is restricted to
                # channels that did not converge.
                #
                # There is no need to recompute successful
                # Newton solutions with scalar root finding.

                fallback_count = int(
                    np.count_nonzero(failed)
                )

                T_s[failed] = _solve_brent(
                    T_radio[failed],
                    X[failed],
                    Q[failed],
                    D[failed],
                    low[failed],
                    high[failed],
                    config,
                )

                solver_used = "newton+brent"

            else:

                solver_used = "newton"

        x_rad = _escape_probability(D / T_s)

        # Verify the final physical equilibrium independently
        # of the numerical algorithm that produced it.

        error = _residual(
            T_s, T_radio, X, Q, D
        )

        if np.any(
            ~np.isfinite(error)
            | (
                np.abs(error)
                > _tolerance(T_s, config)
            )
        ):

            raise SpinConvergenceError(
                "Final spin equilibrium residual "
                "exceeds the requested tolerance."
            )

    # -----------------------------------------------------
    # Final validation and output
    # -----------------------------------------------------

    if (
        np.any(~np.isfinite(T_s))
        or np.any(T_s <= 0)
    ):

        raise SpinConvergenceError(
            "Invalid final spin temperature."
        )

    if (
        np.any(
            T_s < low - _tolerance(low, config)
        )
        or np.any(
            T_s > high + _tolerance(high, config)
        )
    ):

        raise SpinConvergenceError(
            "Spin temperature outside physical bounds."
        )

    tau_21 = D / T_s

    beta = escape_probability(tau_21)

    def restore(array):

        array = np.asarray(array).reshape(shape)

        if shape == ():

            return float(array)

        return array

    return SpinEquilibriumResult(
        T_s=restore(T_s),
        tau_21=restore(tau_21),
        x_rad=restore(x_rad),
        escape_probability=restore(beta),
        iterations=iterations,
        fallback_count=fallback_count,
        solver_used=solver_used,
    )
