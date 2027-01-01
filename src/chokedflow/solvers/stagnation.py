"""Sonic (throat) state from upstream stagnation conditions (p0, T0).

Applies the shared sonic kernel (solvers.sonic) with the stagnation state as
the reference state, no approach kinetic energy (k = 0), and T_s = T0, then
computes the critical flow function C* and, optionally, the sensitivities of
ln C* to ln p0 and ln T0.
"""

import math
from collections.abc import Sequence

from chokedflow.backends.protocol import NAN, Backend, FluidConstants
from chokedflow.groups import Derived
from chokedflow.inputs import Meter, StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers.meter import mass_flow, record_meter
from chokedflow.solvers.sonic import (
    critical_flow_function,
    jacobian,
    reference_response,
    solve_sonic,
    sonic_response,
    stagnation_initial_guess,
)
from chokedflow.states import state_from_pT
from chokedflow.status import Status
from chokedflow.validation import check_state


def sensitivities(
    d0: Derived,
    d_star: Derived,
    T0: float,
    J: tuple[float, float, float, float],
    T_s: float,
) -> tuple[float, float]:
    """Return the sensitivities of ln C* to ln p0 and ln T0.

    Uses the implicit function theorem at the converged sonic state, so no
    equation-of-state calls are needed beyond those already made. For each
    parameter direction (a_p, a_T) = (d ln p0, d ln T0), taken as (1, 0)
    and then (0, 1):

        d ln rho0 = (Z0 a_p - B0 a_T) / Q0
        d sigma0  = C0 a_T - B0 d ln rho0
        d(h0/R)   = T0 [(H0 - D_tau H0) a_T + D_delta H0 d ln rho0]
        J (du, dv) = (d sigma0, d(h0/R) / T_s)
        d ln g*   = (-D_tau g* du + D_delta g* dv) / g*
        d ln C*   = d ln g* / 2 + a_T / 2 - a_p

    where du = d ln T* and dv = d ln rho*. The first three lines are the
    response of the stagnation state at fixed T0 or p0; the fourth solves
    for the response of the sonic state; the last two follow from
    C* = R sqrt(g* T0) / p0. Because F1 = 0 at convergence, the dependence
    of T_s on T0 does not contribute.

    Args:
        d0: Derived quantities at the stagnation state (T0, rho0).
        d_star: Derived quantities at the converged sonic state.
        T0: Stagnation temperature, K.
        J: Jacobian (J11, J12, J21, J22) of the residuals with respect to
            (ln T, ln rho) at the converged sonic state, as returned by
            jacobian().
        T_s: Scaling temperature used in the residuals, K (normally T0).

    Returns:
        A tuple (dlnCstar_dlnp0, dlnCstar_dlnT0). Both are NaN if the
        Jacobian is singular.

    """
    # solve for partial derivative of ln C* with respect to ln p0, at fixed T0
    dsigma0: float
    dh0_R: float
    _, dh0_R, dsigma0 = reference_response(d0, T0, 1.0, 0.0)
    dlngstar: float
    status, dlngstar = sonic_response(J, d_star, T_s, dh0_R, dsigma0)
    if status != Status.OK:
        return (NAN, NAN)
    dlnCstar_dlnp0: float = 0.5 * dlngstar - 1.0

    # solve for partial derivative of ln C* with respect to ln T0, at fixed p0
    _, dh0_R, dsigma0 = reference_response(d0, T0, 0.0, 1.0)
    status, dlngstar = sonic_response(J, d_star, T_s, dh0_R, dsigma0)
    if status != Status.OK:
        return (NAN, NAN)
    dlnCstar_dlnT0: float = 0.5 * dlngstar + 0.5

    return (dlnCstar_dlnp0, dlnCstar_dlnT0)


def run(
    backend: Backend,
    inp: StagnationInput,
    z: Sequence[float],
    opts: SolverOptions,
    guess: tuple[float, float] | None = None,
    *,
    meter: Meter | None = None,
) -> Result:
    """Solve for the sonic state and C* from stagnation inputs (p0, T0).

    The pipeline is:

    1. Input guards (always): p0, T0, and guess, if given, must be finite
       and positive.
    2. Checks of the stagnation state enabled in opts.checks (EOS range,
       compressed liquid, saturation, in that order); the first failure
       sets the status, and a state out of range, liquid-like, at or
       inside the saturation dome, or possibly solid stops before solving.
    3. Stagnation state: rho0_molar from (p0, T0), then sigma0 = S and
       h0/R = T0 H.
    4. Starting point: the logarithms of guess, or the polytropic estimate.
    5. Sonic Newton solve with T_s = T0.
    6. Throat properties: T*, rho*, p* = rho*_molar R T* Z*,
       a* = sqrt(W* R T* / M), G* = rho* a*, and C*; and
       mdot = Cd A* G* if a meter is given.
    7. The same checks of the throat state; a throat that fails one is
       flagged but keeps its values and its sensitivities, and
       sat_margin_K holds the throat margin.
    8. Sensitivities of ln C* and ln mdot to ln p0 and ln T0, if
       opts.sensitivities is set.

    Physical failures never raise. Inputs, mode, check flags, and
    provenance are recorded on every result. Any solve failure leaves
    every state property NaN, while iterations and residual_norm still
    report the sonic solve's progress. message explains every failure and
    is empty on a clean success.

    Args:
        backend: Property backend.
        inp: Stagnation pressure p0 (Pa) and temperature T0 (K).
        z: Mole fractions, passed through to the backend.
        opts: Solver options: tolerances, iteration and step limits,
            check flags, and whether to compute sensitivities.
        guess: Optional starting point (T*, rho*) in K and kg/m^3, such
            as the throat state of a neighboring solution. If None, the
            polytropic estimate is used.
        meter: Meter geometry and discharge coefficient, keyword-only.
            It does not affect the throat state or C* for stagnation inputs;
            it sets mdot. If None, mdot is NaN.

    Returns:
        A Result. Its status is:

        - Status.OK: solved, and every enabled check passed.
        - Status.INVALID_INPUT: p0, T0, or guess is not finite and
          positive.
        - Status.OUT_OF_RANGE: a checked state is outside the EOS limits.
        - Status.COMPRESSED_LIQUID: a checked state is liquid-like
          (T < T_c and p >= p_c).
        - Status.TWO_PHASE: a checked state is at or inside the saturation
          dome, or below the triple-point pressure and at or below
          T_triple.
        - Status.BACKEND_ERROR: the saturation check failed.
        - Status.MECHANICALLY_UNSTABLE, Status.THERMALLY_UNSTABLE, or
          Status.NEGATIVE_PRESSURE: a solve converged to an unstable state
          (Q <= 0, or C <= 0) or to one with p <= 0; every state property
          is NaN.
        - The status of the failed stagnation-density or sonic solve.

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
    record_meter(res, meter)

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
    status: Status
    margin: float  # K
    note: str
    status, margin, note = check_state(
        backend, p0, T0, z, opts.checks, 'stagnation', 'p0', 'T0'
    )
    res.sat_margin_K = margin
    if status != Status.OK:
        res.status = status
        res.message = note
        return res

    # Calculate stagnation state (rho0_molar, rho0, sigma0, h0)
    rho0_molar: float  # mol/m^3, stagnation molar density
    d0: Derived
    status, rho0_molar, d0, _ = state_from_pT(backend, c.R, p0, T0, z, opts)
    if status != Status.OK:
        res.status = status
        res.message = (
            f'stagnation density solve failed ({status.name}) at '
            f'p0={p0!r}, T0={T0!r}'
        )
        return res
    rho0: float = rho0_molar * c.M  # kg/m^3, stagnation mass density
    sigma0: float = d0.S  # dimensionless, s0/R
    h0_R: float = T0 * d0.H  # K, h0/R

    # Set up initial guess
    x0: tuple[float, float]  # guess of (ln T*, ln rho_star_molar)
    if guess is not None:
        rho_star_guess_molar: float = guess[1] / c.M  # mol/m^3
        x0 = (math.log(guess[0]), math.log(rho_star_guess_molar))
    else:
        x0 = stagnation_initial_guess(T0, rho0_molar, d0)

    # Calculate throat static state (T*, rho_star_molar, rho*, p*)
    status, x, d, n, Fn = solve_sonic(backend, h0_R, sigma0, z, T0, x0, opts)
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
    rho_star_molar: float = math.exp(x[1])  # mol/m^3
    rho_star: float = rho_star_molar * c.M  # kg/m^3
    p_star: float = rho_star_molar * c.R * T_star * d.Z  # Pa
    a_star: float = math.sqrt(d.W * c.R * T_star / c.M)  # m/s
    C_star: float = critical_flow_function(c.R, p0, T0, d.g)  # dimensionless

    # Save results
    res.rho0 = rho0  # kg/m^3, stagnation mass density
    res.rho0_molar = rho0_molar  # mol/m^3, stagnation molar density
    res.p_star = p_star  # Pa, throat static pressure
    res.T_star = T_star  # K, throat static temperature
    res.rho_star = rho_star  # kg/m^3, throat static mass density
    res.rho_star_molar = rho_star_molar  # mol/m^3, throat static molar density
    res.a_star = a_star  # m/s, throat frozen composition sound speed
    res.G_star = rho_star * a_star  # kg/(m^2-s), throat mass flux
    res.C_star = C_star  # dimensionless, critical flow function
    res.mdot = mass_flow(res.G_star, meter)  # kg/s, actual mass flow rate
    res.status = Status.OK

    status, margin, note = check_state(
        backend, p_star, T_star, z, opts.checks, 'throat', 'p*', 'T*'
    )
    res.sat_margin_K = margin
    if status != Status.OK:
        res.status = status
        res.message = note

    if opts.sensitivities:
        J: tuple[float, float, float, float] = jacobian(d, T_star, T0)
        res.dlnCstar_dlnp0, res.dlnCstar_dlnT0 = sensitivities(
            d0, d, T0, J, T0
        )
        res.dlnmdot_dlnp0 = res.dlnCstar_dlnp0 + 1.0
        res.dlnmdot_dlnT0 = res.dlnCstar_dlnT0 - 0.5
        res.dlnmdot_dlnCd = 1.0
        res.dlnmdot_dlnd = 2.0
        res.dlnmdot_dlnD = 0.0

    return res
