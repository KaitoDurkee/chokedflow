"""Sonic (throat) state from upstream static conditions (p1, T1).

Not implemented yet.
"""

import math
from collections.abc import Sequence

from chokedflow.backends.protocol import Backend, FluidConstants
from chokedflow.groups import Derived
from chokedflow.inputs import Meter, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers.meter import mass_flow, record_meter
from chokedflow.solvers.sonic import (
    critical_flow_function,
    solve_sonic,
    static_initial_guess,
)
from chokedflow.states import state_from_hs, state_from_pT
from chokedflow.status import CheckLevel, Status
from chokedflow.validation import check_eos_range, check_state


def run(
    backend: Backend,
    z: Sequence[float],
    inp: StaticInput,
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
    2. EOS range and saturation checks of station 1 (CheckLevel.BASIC and
       above); both always run, the range check's status takes
       precedence, and a failure stops before solving.
    3. Station 1 state: rho1 from (p1, T1), then sigma1 = S, h1/R = T1 H,
       and k = (q / rho1)^2.
    4. Starting point: the logarithms of guess, or the ideal-gas
       area-Mach estimate.
    5. Sonic Newton solve with T_s = T1 and the approach kinetic energy
       k g* / 2, from continuity with the actual mass flow.
    6. Stagnation state: (T0, rho0) from h0/R = h1/R + k g* / 2 and
       s0 = s1, starting from station 1, then p0 = rho0 R T0 Z0.
    7. Results: u1 = q rho* a* / rho1, the throat properties, C* on the
       derived (p0, T0), and mdot = Cd A* G* if a meter is given.
    8. Checks after solving (CheckLevel.BASIC and above): the throat's
       EOS range and saturation, then the stagnation state's EOS range.
       A failure is flagged but the values are kept; the first failure
       sets the status, every failure adds a note, and sat_margin_K holds
       the throat margin.

    Physical failures never raise. Inputs, meter, mode, check level, and
    provenance are recorded on every result. Any solve failure leaves
    every state property NaN, while iterations and residual_norm still
    report the sonic solve's progress. message explains every failure and
    is empty on a clean success.

    Args:
        backend: Property backend.
        z: Mole fractions, passed through to the backend.
        inp: Static pressure p1 (Pa) and temperature T1 (K) at station 1.
        opts: Solver options: tolerances, iteration and step limits,
            check level, and whether to compute sensitivities.
        guess: Optional starting point (T*, rho*) in K and mol/m^3, such
            as the throat state of a neighboring solution. If None, the
            ideal-gas area-Mach estimate is used.
        meter: Meter geometry and discharge coefficient, keyword-only. If
            None, beta = 0 and Cd = 1, the result equals the stagnation
            solve at (p1, T1), and mdot is NaN.

    Returns:
        A Result. Status is OK; INVALID_INPUT for a bad p1, T1, guess, or
        meter; OUT_OF_RANGE if a checked state is outside the EOS limits;
        TWO_PHASE if a checked state is at or inside the saturation dome,
        or below the triple-point pressure and at or below T_triple;
        BACKEND_ERROR if the saturation check fails; or the status of the
        failed station 1, sonic, or stagnation-state solve.

    """
    p1: float = inp.p1
    T1: float = inp.T1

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
                f'and d < D, got d={meter.d!r}, D={meter.D!r}, Cd={meter.Cd!r}'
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
    basic: bool = opts.checks >= CheckLevel.BASIC
    status: Status
    if basic:
        margin: float  # K
        note: str
        status, margin, note = check_state(
            backend, z, p1, T1, 'station 1', 'p1', 'T1'
        )
        res.sat_margin_K = margin
        if status != Status.OK:
            res.status = status
            res.message = note
            return res

    # Calculate static state (T1, rho1, sigma1, h1)
    rho1: float
    d1: Derived
    status, rho1, d1, _ = state_from_pT(backend, c.R, p1, T1, z, opts)
    if status != Status.OK:
        res.status = status
        res.message = (
            f'static density solve failed ({status.name}) at '
            f'p1={p1!r}, T1={T1!r}'
        )
        return res
    sigma1: float = d1.S  # dimensionless, s1/R
    h1_R: float = T1 * d1.H  # K, h1/R
    k: float = (q * q) / (rho1 * rho1)  # k = (q/rho1)^2

    # Set up initial guess
    x0: tuple[float, float]
    if guess is not None:
        x0 = (math.log(guess[0]), math.log(guess[1]))
    else:
        x0 = static_initial_guess(T1, rho1, d1, q)

    # Calculate throat static state (T*, rho*, p*)
    status, x, d, n, Fn = solve_sonic(
        backend, z, sigma1, h1_R, T1, x0, opts, k=k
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
    rho_star: float = math.exp(x[1])  # mol/m^3
    p_star: float = rho_star * c.R * T_star * d.Z  # Pa
    a_star: float = math.sqrt(d.W * c.R * T_star / c.M)  # m/s

    # Calculate stagnation state (T0, rho0, p0); sigma1 == sigma0 (isentrope)
    h0_R: float = h1_R + 0.5 * k * d.g
    T0: float
    rho0: float
    d0: Derived
    status, T0, rho0, d0, _ = state_from_hs(
        backend, h0_R, sigma1, z, (math.log(T1), math.log(rho1)), opts
    )
    if status != Status.OK:
        res.status = status
        res.message = (
            f'stagnation state solve failed ({status.name}) at '
            f'h_R={h0_R!r}, sigma={sigma1!r}'
        )
        return res
    p0: float = rho0 * c.R * T0 * d0.Z  # Pa
    C_star: float = critical_flow_function(c.R, d.g, T0, p0)  # dimensionless

    # Save results
    res.p0 = p0  # Pa, stagnation pressure
    res.T0 = T0  # K, stagnation temperature
    res.rho0 = rho0  # mol/m^3, stagnation molar density
    res.p1 = p1  # Pa, upstream static pressure
    res.T1 = T1  # K, upstream static temperature
    res.rho1 = rho1  # mol/m^3, upstream static molar density
    res.u1 = q * rho_star * a_star / rho1  # m/s, approach velocity
    res.T_star = T_star  # K, throat static temperature
    res.rho_star = rho_star  # mol/m^3, throat static molar density
    res.p_star = p_star  # Pa, throat static pressure
    res.a_star = a_star  # m/s, throat frozen composition sound speed
    res.G_star = rho_star * c.M * a_star  # kg/(m^2-s), throat mass flux
    res.C_star = C_star  # dimensionless, critical flow function
    res.mdot = mass_flow(res.G_star, meter)  # kg/s, actual mass flow rate
    res.status = Status.OK

    notes: list[str] = []
    if basic:
        status, margin, note = check_state(
            backend, z, p_star, T_star, 'throat', 'p*', 'T*'
        )
        res.sat_margin_K = margin
        if status != Status.OK:
            res.status = status
            notes.append(note)
        if check_eos_range(c, p0, T0) != Status.OK:
            if res.status == Status.OK:  # the throat takes precedence
                res.status = Status.OUT_OF_RANGE
            notes.append(
                'stagnation state outside EOS range: '
                f'p0={p0!r}, T0={T0!r}; '
                f'limits T_min={c.T_min!r}, T_max={c.T_max!r}, '
                f'p_max={c.p_max!r}'
            )
    res.message = '; '.join(notes)

    return res
