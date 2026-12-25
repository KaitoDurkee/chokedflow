"""Sonic (throat) state from upstream stagnation conditions (p0, T0).

The throat state of an isentropic, choked flow is found by solving two
equations in x = (ln T*, ln rho*), with rho the molar density:

    F1 = s/R - s0/R                  = 0   (isentropic)
    F2 = (T E - h0/R) / T_s          = 0   (energy, with u = a at the throat)

where E = h/(R T) + M a^2 / (2 R T), so that T E = (h + M a^2 / 2) / R.
T_s is a fixed scaling temperature (T0) that makes F2 dimensionless.

The Jacobian is analytic, built from the Helmholtz groups, and the system is
solved by damped Newton iteration. The critical flow function follows from
the throat mass flux.
"""

import math
from collections.abc import Sequence

from chokedflow._numerics import limit_step, solve_2x2
from chokedflow.backends.protocol import NAN, Backend, FluidConstants
from chokedflow.groups import NAN_DERIVED, Derived, derived
from chokedflow.inputs import StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.states import rho_from_pT
from chokedflow.status import CheckLevel, Status
from chokedflow.validation import check_eos_range


def initial_guess(T0: float, rho0: float, W0: float) -> tuple[float, float]:
    """Ideal-gas estimate of the sonic state.

    Treats the gas as ideal with exponent gamma = W0, the dimensionless
    sound-speed group M a^2 / (R T) at the stagnation state, and uses the
    closed-form throat ratios

        T* / T0   = 2 / (gamma + 1)
        rho* / rho0 = (2 / (gamma + 1)) ** (1 / (gamma - 1)).

    For an ideal gas this is the exact solution.

    Args:
        T0: Stagnation temperature, K.
        rho0: Stagnation molar density, mol/m^3.
        W0: Dimensionless sound-speed group at stagnation; W0 > 1 assumed.

    Returns:
        (ln T*, ln rho*), the starting point for solve_sonic.

    """
    # W0 is the effective gamma (equals gamma exactly for an ideal gas)
    ctr: float = 2.0 / (W0 + 1.0)  # T* / T0 (critical temperature ratio)
    cdr: float = ctr ** (1.0 / (W0 - 1.0))  # rho* / rho0 (crit. density ratio)
    return (math.log(ctr * T0), math.log(cdr * rho0))


def residuals(
    d: Derived, T: float, sigma0: float, h0_R: float, T_s: float
) -> tuple[float, float]:
    """Evaluate the sonic-state residuals at one candidate state.

        F1 = S - sigma0
        F2 = (T E - h0/R) / T_s

    F1 is zero on the stagnation isentrope. F2 is zero when the static
    enthalpy plus the kinetic energy at sonic velocity equals the stagnation
    enthalpy.

    Args:
        d: Derived quantities at the candidate state.
        T: Temperature of the candidate state, K.
        sigma0: Stagnation entropy, s0/R (dimensionless).
        h0_R: Stagnation enthalpy divided by R, K.
        T_s: Scaling temperature, K.

    Returns:
        (F1, F2), both dimensionless.

    """
    return (d.S - sigma0, (T * d.E - h0_R) / T_s)


def jacobian(
    d: Derived, T: float, T_s: float
) -> tuple[float, float, float, float]:
    """Analytic Jacobian of the residuals with respect to (ln T, ln rho).

        J11 = dF1/d ln T   = C               (c_v / R)
        J12 = dF1/d ln rho = -B              (Maxwell relation)
        J21 = dF2/d ln T   = (T / T_s) (E - D_tau E)
        J22 = dF2/d ln rho = (T / T_s) D_delta E

    The E term in J21 comes from differentiating the explicit factor T;
    the minus sign on D_tau E arises because D_tau = d/d ln(1/T).

    Args:
        d: Derived quantities at the state.
        T: Temperature of the state, K.
        T_s: Scaling temperature, K (the same value used in residuals).

    Returns:
        (J11, J12, J21, J22), row by row.

    """
    T_ratio: float = T / T_s
    return (d.C, -d.B, T_ratio * (d.E - d.Dt_E), T_ratio * d.Dd_E)


def solve_sonic(
    backend: Backend,
    z: Sequence[float],
    sigma0: float,
    h0_R: float,
    T_s: float,
    x0: tuple[float, float],
    opts: SolverOptions,
) -> tuple[Status, tuple[float, float], Derived, int, float]:
    """Solve for the sonic state by damped Newton iteration.

    Solves F1 = S - sigma0 = 0 and F2 = (T E - h0/R) / T_s = 0 for
    x = (ln T*, ln rho*), using the analytic Jacobian. Each Newton step is
    found with solve_2x2 and scaled by limit_step so that no component
    exceeds opts.max_step, preserving the step direction.

    Convergence requires |F1| < opts.tol_F and |F2| < opts.tol_F, tested on
    each residual separately so that a NaN residual can never pass. The test
    is made before any step, so the returned Derived always belongs to the
    returned x.

    Args:
        backend: Property backend.
        z: Mole fractions, passed through to the backend.
        sigma0: Stagnation entropy, s0/R (dimensionless).
        h0_R: Stagnation enthalpy divided by R, K.
        T_s: Scaling temperature for F2, K (normally T0).
        x0: Starting point (ln T, ln rho), e.g. from initial_guess or a
            neighboring solution.
        opts: Solver options; uses tol_F, max_iter and max_step.

    Returns:
        A tuple (status, x, d, iterations, F_norm), where x is
        (ln T*, ln rho*), d holds the derived quantities at x, iterations is
        the number of Newton steps applied, and F_norm is max(|F1|, |F2|)
        at x. Status is:

        - Status.OK: converged.
        - Status.NOT_CONVERGED: opts.max_iter steps taken without meeting
          tol_F; x, d and F_norm are the last evaluated state.
        - Status.SINGULAR_JACOBIAN: the Newton system could not be solved;
          x, d and F_norm are the state at which it failed.
        - Any non-OK status returned by the backend; x and F_norm are NaN
          and d is NAN_DERIVED.

    """
    x: tuple[float, float] = (x0[0], x0[1])
    for ii in range(opts.max_iter + 1):
        T: float = math.exp(x[0])
        rho: float = math.exp(x[1])
        status, Lr, L0 = backend.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, (NAN, NAN), NAN_DERIVED, ii, NAN)
        d: Derived = derived(Lr, L0, T, rho)
        F1, F2 = residuals(d, T, sigma0, h0_R, T_s)
        aF1: float = abs(F1)
        aF2: float = abs(F2)
        # Catch NaNs, if one appears
        Fn: float = max(aF1, aF2) if (aF1 == aF1 and aF2 == aF2) else NAN
        if aF1 < opts.tol_F and aF2 < opts.tol_F:  # split for NaN safety
            # Solver tolerance has been met - success!
            return (Status.OK, x, d, ii, Fn)
        # Otherwise, keep iterating...
        if ii == opts.max_iter:
            break  # Out of steps: save compute, don't take another step
        status, dx1, dx2 = solve_2x2(*jacobian(d, T, T_s), -F1, -F2)
        if status != Status.OK:
            return (status, x, d, ii, Fn)
        dx: tuple[float, ...] = limit_step((dx1, dx2), opts.max_step)
        x = (x[0] + dx[0], x[1] + dx[1])
    # The solution never converges within opts.max_iter steps, so report
    # the last set of values
    return (Status.NOT_CONVERGED, x, d, opts.max_iter, Fn)


def critical_flow_function(
    R: float, g_star: float, T0: float, p0: float
) -> float:
    """Critical flow function C* from the throat state.

        C* = R sqrt(g* T0) / p0,    g* = rho*^2 T* W*,

    defined so that the ideal mass flow through a throat of area A* is

        mdot = A* C* p0 sqrt(M / (R T0)).

    For an ideal gas this reduces to
    sqrt(gamma) (2 / (gamma + 1)) ** ((gamma + 1) / (2 (gamma - 1))).

    Args:
        R: Universal gas constant used by the backend, J/(mol-K).
        g_star: Mass-flux group at the throat; g* > 0 assumed.
        T0: Stagnation temperature, K.
        p0: Stagnation pressure, Pa.

    Returns:
        C*, dimensionless.

    """
    return R * math.sqrt(g_star * T0) / p0


def sensitivities(
    d0: Derived,
    d_star: Derived,
    T0: float,
    J: tuple[float, float, float, float],
    T_s: float,
) -> tuple[float, float]:
    """Get d ln C* / d ln p0 and d ln C* / d ln T0 via implicit func. theo."""
    raise NotImplementedError


def run(
    backend: Backend,
    z: Sequence[float],
    inp: StagnationInput,
    opts: SolverOptions,
    guess: tuple[float, float] | None = None,
) -> Result:
    """Full stagnation inout calculation pipeline.

    1. checks (if requested): input sanity, EOS range, stagnation phase
    2. stagnation state: rho0 from (p0, T0); sigma0 = S, h0/R = T0 H
    3. initial guess (or warm-start guess)
    4. sonic Newton solve with T_s = T0
    5. C*, throat properties
    6. checks (if requested): throat saturation margin; FULL -> max-flux
         cross-check
    7. sensitivities (if requested)
    8. fill Result, including provenance

    """
    p0: float = inp.p0
    T0: float = inp.T0

    res: Result = Result(
        mode=inp.mode,
        p0=p0,
        T0=T0,
        checks=opts.checks,
        backend=backend.name,
        backend_version=backend.version,
        fluid_id=backend.fluid_id,
    )

    if not (0.0 < p0 < math.inf and 0.0 < T0 < math.inf):
        res.status = Status.INVALID_INPUT
        res.message = (
            f'p0 and T0 must be finite and positive, got p0={p0!r}, T0={T0!r}'
        )
        return res

    # guess is (T*, rho*)
    if guess is not None and not (
        0.0 < guess[0] < math.inf and 0.0 < guess[1] < math.inf
    ):
        res.status = Status.INVALID_INPUT
        res.message = (
            'guess T* and rho* must be finite and positive, '
            f'got T*={guess[0]!r}, rho*={guess[1]!r}'
        )
        return res

    c: FluidConstants = backend.constants()
    basic: bool = opts.checks >= CheckLevel.BASIC
    if basic and check_eos_range(c, p0, T0) != Status.OK:
        res.status = Status.OUT_OF_RANGE
        res.message = (
            'stagnation state outside EOS range: '
            f'p0={p0!r}, T0={T0!r}; '
            f'limits T_min={c.T_min!r}, T_max={c.T_max!r}, '
            f'p_max={c.p_max!r}'
        )
        return res

    # Calculate stagnation state (rho0, sigma0, h0)
    status, rho0, Lr, L0, _ = rho_from_pT(backend, c.R, p0, T0, z, opts)
    if status != Status.OK:
        res.status = status
        res.message = (
            f'stagnation density solve failed ({status.name}) at '
            f'p0={p0!r}, T0={T0!r}'
        )
        return res

    d0: Derived = derived(Lr, L0, T0, rho0)
    sigma0: float = d0.S  # dimensionless, s0/R
    h0_R: float = T0 * d0.H  # K, h0/R
    x0: tuple[float, float]
    if guess is not None:
        x0 = (math.log(guess[0]), math.log(guess[1]))
    else:
        x0 = initial_guess(T0, rho0, d0.W)

    # Calculate throat static state (T*, rho*, p*)
    status, x, d, n, Fn = solve_sonic(backend, z, sigma0, h0_R, T0, x0, opts)
    res.iterations = n
    res.residual_norm = Fn
    if status != Status.OK:
        res.status = status
        res.message = (
            f'sonic solve failed ({status.name}) after {n} iterations, '
            f'residual {Fn:.3g}'
        )
        return res

    T_star: float = math.exp(x[0])  # K
    rho_star: float = math.exp(x[1])  # mol/m^3
    p_star: float = rho_star * c.R * T_star * d.Z  # Pa
    a_star: float = math.sqrt(d.W * c.R * T_star / c.M)  # m/s
    C_star: float = critical_flow_function(c.R, d.g, T0, p0)  # dimensionless

    # Save results
    res.rho0 = rho0  # mol/m^3, stagnation density
    res.T_star = T_star  # K, throat static temperature
    res.rho_star = rho_star  # mol/m^3, throat static molar density
    res.p_star = p_star  # Pa, throat static pressure
    res.a_star = a_star  # m/s, throat frozen composition sound speed
    res.G_star = rho_star * c.M * a_star  # kg/(m^2-s), throat mass flux
    res.C_star = C_star  # dimensionless, critical flow function
    res.status = Status.OK

    # Construct message (zero or more parts)
    notes: list[str] = []
    if basic and check_eos_range(c, p_star, T_star) != Status.OK:
        res.status = Status.OUT_OF_RANGE
        notes.append(
            'throat state outside EOS range: '
            f'p*={p_star!r}, T*={T_star!r}; '
            f'limits T_min={c.T_min!r}, T_max={c.T_max!r}, '
            f'p_max={c.p_max!r}'
        )
    if opts.sensitivities:
        notes.append('sensitivities not implemented yet')
    res.message = '; '.join(notes)

    return res
