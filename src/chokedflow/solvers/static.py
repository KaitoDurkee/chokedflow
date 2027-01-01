"""Sonic (throat) state from upstream static conditions (p1, T1).

The static pressure and temperature are measured at a tap in the upstream
pipe (station 1). The approach velocity follows from continuity with the
actual mass flow, so the solve applies the shared sonic kernel
(solvers.sonic) with station 1 as the reference state, the approach kinetic
energy k g* / 2 with k = (Cd beta^2 / rho1_molar)^2, and T_s = T1. The
stagnation state (p0, T0) is then derived from h0 = h1 + u1^2 / 2 and
s0 = s1, so that C* is defined on it, as in every mode.
"""

import math
from collections.abc import Sequence

from chokedflow.backends.protocol import NAN, Backend, FluidConstants
from chokedflow.groups import Derived
from chokedflow.inputs import Meter, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers.meter import mass_flow, record_meter
from chokedflow.solvers.sonic import (
    critical_flow_function,
    jacobian,
    reference_response,
    solve_sonic,
    sonic_response,
    static_initial_guess,
)
from chokedflow.states import state_from_hs, state_from_pT
from chokedflow.status import Checks, Status
from chokedflow.validation import (
    check_compressed_liquid,
    check_eos_range,
    check_state,
)


def sensitivities(
    d1: Derived,
    d_star: Derived,
    T1: float,
    J: tuple[float, float, float, float],
    k: float,
) -> tuple[float, float, float]:
    """Return the sensitivities of ln mdot for static inputs.

    Uses the implicit function theorem at the converged sonic state, so no
    equation-of-state calls are needed beyond those already made. Station 1
    is fixed by (p1, T1), and the meter enters only through
    q = Cd beta^2, via k = (q / rho1_molar)^2. For the directions d ln p1 and
    d ln T1, station 1 moves as given by reference_response, and k changes
    with it through d ln k = -2 d ln rho1. For the q direction, station 1
    is fixed and d ln k = 2 d ln q. In each direction, sonic_response gives
    d ln g*, and since mdot = Cd A* G* with G* = sqrt(M R g*),

        d ln mdot / d ln p1 = d ln g* / 2      (Cd, A* fixed)
        d ln mdot / d ln T1 = d ln g* / 2      (Cd, A* fixed)
        d ln G* / d ln q    = d ln g* / 2      (station 1 fixed)

    The caller forms the meter terms from the last: with q = Cd d^2 / D^2
    and A* = pi d^2 / 4, d ln mdot / d ln Cd = 1 + d ln G*/d ln q,
    d ln mdot / d ln d = 2 + 2 d ln G*/d ln q, and
    d ln mdot / d ln D = -2 d ln G*/d ln q. With k = 0 (beta = 0),
    d ln G*/d ln q is exactly 0. Because F1 = 0 at convergence, the
    dependence of T_s = T1 on T1 does not contribute.

    Args:
        d1: Derived quantities at station 1 (T1, rho1).
        d_star: Derived quantities at the converged sonic state.
        T1: Static temperature at station 1, K; also the scaling
            temperature T_s used in the solve.
        J: Jacobian (J11, J12, J21, J22) at the converged sonic state,
            evaluated with T_s = T1 and the same k as the solve.
        k: Approach kinetic-energy coefficient (q / rho1_molar)^2 used in
            the solve, m^6/mol^2.

    Returns:
        A tuple (dlnmdot_dlnp1, dlnmdot_dlnT1, dlnGstar_dlnq). All three
        are NaN if the Jacobian is singular.

    """
    # solve for partial derivatives with respect to p1, at fixed T1
    dsigma1: float
    dh1_R: float
    dlnrho1: float
    dlnrho1, dh1_R, dsigma1 = reference_response(d1, T1, 1.0, 0.0)
    dlngstar: float
    status: Status
    status, dlngstar = sonic_response(
        J, d_star, T1, dh1_R, dsigma1, k=k, dlnk=-2.0 * dlnrho1
    )
    if status != Status.OK:
        return (NAN, NAN, NAN)
    dlnmdot_dlnp1: float = 0.5 * dlngstar

    # solve for partial derivatives with respect to T1, at fixed p1
    dlnrho1, dh1_R, dsigma1 = reference_response(d1, T1, 0.0, 1.0)
    status, dlngstar = sonic_response(
        J, d_star, T1, dh1_R, dsigma1, k=k, dlnk=-2.0 * dlnrho1
    )
    if status != Status.OK:
        return (NAN, NAN, NAN)
    dlnmdot_dlnT1: float = 0.5 * dlngstar

    # solve for partial derivatives in the q direction: (p1, T1) fixed,
    # k = (q / rho1)^2 changes
    status, dlngstar = sonic_response(J, d_star, T1, 0.0, 0.0, k=k, dlnk=2.0)
    if status != Status.OK:
        return (NAN, NAN, NAN)
    dlnGstar_dlnq: float = 0.5 * dlngstar

    return (dlnmdot_dlnp1, dlnmdot_dlnT1, dlnGstar_dlnq)


def run(
    backend: Backend,
    inp: StaticInput,
    z: Sequence[float],
    opts: SolverOptions,
    guess: tuple[float, float] | None = None,
    *,
    meter: Meter | None = None,
) -> Result:
    """Solve for the sonic state and C* from static inputs (p1, T1).

    The static pressure and temperature are measured at station 1, in a
    pipe of diameter D upstream of a throat of diameter d, so the gas
    approaches with a velocity u1. The pipeline is:

    1. Input guards (always): p1, T1, and guess, if given, must be finite
       and positive; with a meter, d must be finite and positive with
       d < D (D may be inf), Cd must be finite and positive, and
       q = Cd beta^2 must be below 1, without which no subsonic inlet
       state exists.
    2. Checks of station 1 enabled in opts.checks (EOS range, compressed
       liquid, saturation, in that order); the first failure sets the
       status and stops before solving.
    3. Station 1 state: rho1_molar from (p1, T1), then sigma1 = S,
       h1/R = T1 H, and k = (q / rho1_molar)^2.
    4. Starting point: the logarithms of guess, or the polytropic
       area-Mach estimate.
    5. Sonic Newton solve with T_s = T1 and the approach kinetic energy
       k g* / 2, from continuity with the actual mass flow.
    6. Stagnation state: (T0, rho0_molar) from h0/R = h1/R + k g* / 2 and
       s0 = s1, starting from station 1, then p0 = rho0_molar R T0 Z0.
    7. Results: a1 = sqrt(W1 R T1 / M), u1 = q rho* a* / rho1, Ma1 = u1 / a1,
       the throat properties, C* on the derived (p0, T0), and
       mdot = Cd A* G* if a meter is given.
    8. Checks after solving, as enabled in opts.checks: the throat's EOS
       range, compressed liquid, and saturation, then the stagnation
       state's EOS range and compressed liquid.
    9. Sensitivities of ln mdot to ln p1, ln T1, ln Cd, ln d, and ln D,
       if opts.sensitivities is set, from the implicit function theorem
       at the converged state; computed without a meter too, since none
       depends on the value of d. The C* and stagnation-input mdot
       sensitivities stay NaN.

    Physical failures never raise. Inputs, meter, mode, check flags, and
    provenance are recorded on every result. Any solve failure leaves
    every state property NaN, while iterations and residual_norm still
    report the sonic solve's progress. message explains every failure and
    is empty on a clean success.

    Args:
        backend: Property backend.
        inp: Static pressure p1 (Pa) and temperature T1 (K) at station 1.
        z: Mole fractions, passed through to the backend.
        opts: Solver options: tolerances, iteration and step limits,
            check flags, and whether to compute sensitivities.
        guess: Optional starting point (T*, rho*) in K and kg/m^3, such
            as the throat state of a neighboring solution. If None, the
            polytropic area-Mach estimate is used.
        meter: Meter geometry and discharge coefficient, keyword-only. If
            None, beta = 0 and Cd = 1, the result equals the stagnation
            solve at (p1, T1), and mdot is NaN.

    Returns:
        A Result. Its status is:

        - Status.OK: solved, and every enabled check passed.
        - Status.INVALID_INPUT: p1, T1, guess, or the meter is invalid
          (see the input guards above).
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
        - The status of the failed station 1, sonic, or stagnation-state
          solve.

    """
    p1: float = inp.p1  # Pa, station 1 static pressure
    T1: float = inp.T1  # K, station 1 static temperature

    res: Result = Result(
        mode=inp.mode,
        p1=p1,
        T1=T1,
        checks=opts.checks,
        backend=backend.name,
        backend_version=backend.version,
        fluid_id=backend.fluid_id,
    )
    record_meter(res, meter)

    if not (0.0 < p1 < math.inf and 0.0 < T1 < math.inf):
        res.status = Status.INVALID_INPUT
        res.message = (
            f'p1 and T1 must be finite and positive, got p1={p1!r}, T1={T1!r}'
        )
        return res

    if guess is not None and not (
        0.0 < guess[0] < math.inf and 0.0 < guess[1] < math.inf
    ):
        res.status = Status.INVALID_INPUT
        res.message = (
            'guess T* and rho* must be finite and positive, '
            f'got T*={guess[0]!r}, rho*={guess[1]!r}'
        )
        return res

    beta: float = 0.0
    Cd: float = 1.0
    if meter is not None:
        if not (
            0.0 < meter.d < math.inf
            and meter.d < meter.D
            and 0.0 < meter.Cd < math.inf
        ):
            res.status = Status.INVALID_INPUT
            res.message = (
                'meter d and Cd must be finite and positive '
                f'and d < D, got d={meter.d!r}, D={meter.D!r}, '
                f'Cd={meter.Cd!r}'
            )
            return res
        else:
            beta = meter.beta
            Cd = meter.Cd
    q: float = Cd * (beta * beta)
    if not (q < 1.0):
        res.status = Status.INVALID_INPUT
        res.message = f'Cd beta^2 must be < 1, got {q!r}'
        return res

    c: FluidConstants = backend.constants()
    status: Status
    margin: float  # K
    note: str
    status, margin, note = check_state(
        backend, p1, T1, z, opts.checks, 'station 1', 'p1', 'T1'
    )
    res.sat_margin_K = margin
    if status != Status.OK:
        res.status = status
        res.message = note
        return res

    # Calculate static state (T1, rho1_molar, rho1, sigma1, h1)
    rho1_molar: float  # mol/m^3, station 1 molar density
    d1: Derived
    status, rho1_molar, d1, _ = state_from_pT(backend, c.R, p1, T1, z, opts)
    if status != Status.OK:
        res.status = status
        res.message = (
            f'station 1 density solve failed ({status.name}) at '
            f'p1={p1!r}, T1={T1!r}'
        )
        return res
    rho1: float = rho1_molar * c.M  # kg/m^3, station 1 mass density
    sigma1: float = d1.S  # dimensionless, s1/R
    h1_R: float = T1 * d1.H  # K, h1/R
    k: float = (q * q) / (rho1_molar * rho1_molar)  # k = (q/rho1_molar)^2

    # Set up initial guess
    x0: tuple[float, float]
    if guess is not None:
        rho_star_guess_molar: float = guess[1] / c.M  # mol/m^3
        x0 = (math.log(guess[0]), math.log(rho_star_guess_molar))
    else:
        x0 = static_initial_guess(T1, rho1_molar, d1, q)

    # Calculate throat static state (T*, rho*, p*)
    status, x, d, n, Fn = solve_sonic(
        backend, h1_R, sigma1, z, T1, x0, opts, k=k
    )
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

    # Calculate additional station 1 parameters
    a1: float = math.sqrt(d1.W * c.R * T1 / c.M)  # m/s, station 1 sound speed
    u1: float = q * rho_star * a_star / rho1  # m/s, approach velocity
    Ma1: float = u1 / a1  # dimensionless, approach Mach number

    # Calculate stagnation state (T0, rho0, p0); sigma1 == sigma0 (isentrope)
    h0_R: float = h1_R + 0.5 * k * d.g
    T0: float
    rho0_molar: float
    d0: Derived
    status, T0, rho0_molar, d0, _ = state_from_hs(
        backend, h0_R, sigma1, z, (math.log(T1), math.log(rho1_molar)), opts
    )
    if status != Status.OK:
        res.status = status
        res.message = (
            f'stagnation state solve failed ({status.name}) at '
            f'h0_R={h0_R!r}, sigma0={sigma1!r}'
        )
        return res
    rho0: float = rho0_molar * c.M  # kg/m^3
    p0: float = rho0_molar * c.R * T0 * d0.Z  # Pa
    C_star: float = critical_flow_function(c.R, p0, T0, d.g)  # dimensionless

    # Save results
    res.p0 = p0  # Pa, stagnation pressure
    res.T0 = T0  # K, stagnation temperature
    res.rho0 = rho0  # kg/m^3, stagnation mass density
    res.rho0_molar = rho0_molar  # mol/m^3, stagnation molar density
    res.rho1 = rho1  # kg/m^3, station 1 static mass density
    res.rho1_molar = rho1_molar  # mol/m^3, station 1 static molar density
    res.a1 = a1  # m/s, station 1 sound speed
    res.u1 = u1  # m/s, approach velocity
    res.Ma1 = Ma1  # dimensionless, approach Mach number
    res.p_star = p_star  # Pa, throat static pressure
    res.T_star = T_star  # K, throat static temperature
    res.rho_star = rho_star  # kg/m^3, throat static mass density
    res.rho_star_molar = rho_star_molar  # mol/m^3, throat static molar density
    res.a_star = a_star  # m/s, throat frozen composition sound speed
    res.G_star = rho_star * a_star  # kg/(m^2-s), throat mass flux
    res.C_star = C_star  # dimensionless, critical flow function
    res.mdot = mass_flow(res.G_star, meter)  # kg/s, actual mass flow rate
    res.status = Status.OK

    notes: list[str] = []

    status, margin, note = check_state(
        backend, p_star, T_star, z, opts.checks, 'throat', 'p*', 'T*'
    )
    res.sat_margin_K = margin
    if status != Status.OK:
        res.status = status
        notes.append(note)

    if Checks.EOS_RANGE in opts.checks:
        if check_eos_range(c, p0, T0) != Status.OK:
            if res.status == Status.OK:  # the throat takes precedence
                res.status = Status.OUT_OF_RANGE
            notes.append(
                'stagnation state outside EOS range: '
                f'p0={p0!r}, T0={T0!r}; '
                f'limits T_min={c.T_min!r}, T_max={c.T_max!r}, '
                f'p_max={c.p_max!r}'
            )
    if Checks.COMPRESSED_LIQUID in opts.checks:
        if check_compressed_liquid(c, p0, T0) != Status.OK:
            if res.status == Status.OK:  # the throat takes precedence
                res.status = Status.COMPRESSED_LIQUID
            notes.append(
                'stagnation state is compressed liquid: '
                f'p0={p0!r}, T0={T0!r}; T_c={c.T_c!r}, p_c={c.p_c!r}'
            )
    res.message = '; '.join(notes)

    if opts.sensitivities:
        J: tuple[float, float, float, float] = jacobian(d, T_star, T1, k=k)
        dlnGstar_dlnq: float
        res.dlnmdot_dlnp1, res.dlnmdot_dlnT1, dlnGstar_dlnq = sensitivities(
            d1, d, T1, J, k
        )
        res.dlnmdot_dlnCd = 1.0 + dlnGstar_dlnq
        res.dlnmdot_dlnd = 2.0 + 2.0 * dlnGstar_dlnq
        res.dlnmdot_dlnD = -2.0 * dlnGstar_dlnq

    return res
