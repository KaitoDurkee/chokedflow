"""Fixing thermodynamic states from measured inputs.

The solvers work in the natural variables (T, rho), but measurements give
pressure and temperature. The functions here convert measured inputs into
full thermodynamic states, using the same backend groups as the rest of the
kernel.

Conventions:

- Molar basis: rho in mol/m^3, and R the gas constant of the backend's
  equation of state, J/(mol-K).
- Each function returns a tuple that starts with a Status. Failures are
  reported through the status, with NaN outputs, not by raising.
- Each solved state is returned with its derived properties (a Derived:
  Z, h, s, c_v, the sound-speed group, and their log-derivatives), so
  callers need no further backend evaluation at that state.
- States are fixed on the root reached from the ideal-gas starting point.
  Phase is not tested here; the checks in validation handle saturation
  and EOS limits.
"""

import math
from collections.abc import Sequence

from chokedflow._numerics import clamp, limit_step, solve_2x2
from chokedflow.backends.protocol import NAN, Backend
from chokedflow.groups import NAN_DERIVED, Derived, derived
from chokedflow.options import SolverOptions
from chokedflow.status import Status


def state_from_pT(
    backend: Backend,
    R: float,
    p: float,
    T: float,
    z: Sequence[float],
    opts: SolverOptions,
) -> tuple[Status, float, Derived, int]:
    """Fix the thermodynamic state at a given pressure and temperature.

    Finds rho such that p(T, rho) = p, by Newton iteration in v = ln(rho)
    on the relative pressure residual

        F(v) = rho R T Z / p - 1,    Z = 1 + Lambda^r_01,

    with slope dF/dv = rho R T Q / p, where Q = 1 + 2 Lambda^r_01 +
    Lambda^r_02 = (dp/drho)_T / (R T). The iteration starts from the ideal
    gas, rho = p / (R T), which selects the vapor or supercritical root.
    Each step in ln(rho) is clamped to +/- opts.max_step, and Q > 0
    (mechanical stability) is required at every iterate. For an ideal gas
    the starting point is the solution, and zero steps are taken.

    Convergence is tested on |F| < opts.tol_F before any step, so the
    returned derived properties always belong to the returned density.

    At a subcritical temperature with p above the saturation pressure, the
    result may be a metastable vapor root rather than the stable liquid.
    This function does not test phase; that is the job of the checks in
    validation.

    A converged state always has Z = p / (rho R T) > 0, since p, rho, and
    T are positive, so the negative-pressure test is not needed here.

    Args:
        backend: Property backend.
        R: Gas constant of the backend's equation of state, J/(mol-K).
        p: Pressure, Pa. Must be finite and > 0.
        T: Temperature, K. Must be finite and > 0.
        z: Mole fractions, passed through to the backend.
        opts: Solver options. Uses tol_F, max_iter, and max_step.

    Returns:
        A tuple (status, rho, d, iterations), where rho is the molar
        density in mol/m^3, d is the Derived at (T, rho), and iterations
        is the number of Newton steps applied. Status is:

        - Status.OK: converged.
        - Status.NOT_CONVERGED: opts.max_iter steps taken without meeting
          tol_F; rho and d are the last evaluated state.
        - Status.MECHANICALLY_UNSTABLE: an iterate had Q <= 0.
        - Status.THERMALLY_UNSTABLE: the converged state has C <= 0.
        - Status.INVALID_INPUT: p or T not finite and positive.
        - Any non-OK status returned by the backend.

        For every status other than OK and NOT_CONVERGED, rho is NaN and
        d is NAN_DERIVED.

    """
    if not (0.0 < p < math.inf and 0.0 < T < math.inf):
        return (Status.INVALID_INPUT, NAN, NAN_DERIVED, 0)
    # Use an initial guess of rho as if the fluid is an ideal gas
    v: float = math.log(p / (R * T))  # rho = exp(v)
    rho: float  # mol/m^3
    for ii in range(opts.max_iter + 1):
        rho = math.exp(v)  # mol/m^3
        status, Lr, L0 = backend.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, NAN, NAN_DERIVED, ii)

        Q: float = 1.0 + 2.0 * Lr.r01 + Lr.r02
        if not (Q > 0.0):
            return (Status.MECHANICALLY_UNSTABLE, NAN, NAN_DERIVED, ii)
        Z: float = 1.0 + Lr.r01

        F: float = rho * R * T * Z / p - 1.0
        if abs(F) < opts.tol_F:
            # Solver tolerance has been met - check for stability before
            # returning success
            d: Derived = derived(Lr, L0, T, rho)
            if not (d.C > 0.0):
                # Thermally unstable: c_v = T ds/dT|_rho <= 0 encountered
                return (Status.THERMALLY_UNSTABLE, NAN, NAN_DERIVED, ii)
            # Success!
            return (Status.OK, rho, d, ii)
        # Otherwise, keep iterating...
        if ii == opts.max_iter:
            break  # Out of steps: save compute, don't take another step
        dv: float = clamp(
            -F * p / (rho * R * T * Q), -opts.max_step, opts.max_step
        )
        v += dv
    # The solution never converges within opts.max_iter steps, so report
    # the last set of values
    return (Status.NOT_CONVERGED, rho, derived(Lr, L0, T, rho), opts.max_iter)


def state_from_hs(
    backend: Backend,
    h_R: float,
    sigma: float,
    z: Sequence[float],
    x0: tuple[float, float],
    opts: SolverOptions,
) -> tuple[Status, float, float, Derived, int]:
    """Fix the thermodynamic state at a given enthalpy and entropy.

    Solves, by damped Newton iteration in x = (ln T, ln rho),

        F1 = (T H - h_R) / T_s      = 0
        F2 = s/R - sigma            = 0

    with H = h/(R T). T_s is the starting temperature exp(x0[0]), held
    fixed for the whole solve so that the analytic Jacobian stays exact;
    F1 is the enthalpy error in units of R T_s, so both residuals are
    dimensionless and are compared with opts.tol_F. h_R is not used as the
    scale, because enthalpy depends on the reference state and h_R may be
    zero or negative.

    Used for the stagnation state of the static and recovery modes, from
    h0 = h1 + kinetic energy and s0 = s1. Phase is not tested here.

    Args:
        backend: Property backend.
        h_R: Enthalpy divided by R, K, on the backend's reference state.
        sigma: Entropy divided by R (dimensionless), on the backend's
            reference state.
        z: Mole fractions, passed through to the backend.
        x0: Starting point (ln T, ln rho), with T in K and rho in mol/m^3,
            such as a nearby known state; the static and recovery solvers
            use station 1. Both components must be finite.
        opts: Solver options: tol_F, max_iter, and max_step.

    Returns:
        A tuple (status, T, rho, d, iterations), with T in K, rho in
        mol/m^3, d the Derived at (T, rho), and iterations the number of
        Newton steps taken. Status is:

        - Status.OK: converged.
        - Status.NOT_CONVERGED: opts.max_iter steps taken without meeting
          tol_F; T, rho, and d are the last evaluated state.
        - Status.MECHANICALLY_UNSTABLE: the converged state has Q <= 0.
        - Status.THERMALLY_UNSTABLE: the converged state has Q > 0 but
          C <= 0.
        - Status.NEGATIVE_PRESSURE: converged to a stable root with Z <= 0.
        - Status.INVALID_INPUT: h_R, sigma, or x0 not finite.
        - Any non-OK status from the backend or the 2x2 solve.

        For every status other than OK and NOT_CONVERGED, T and rho are NaN
        and d is NAN_DERIVED.

    """
    if not (
        -math.inf < h_R < math.inf
        and -math.inf < sigma < math.inf
        and -math.inf < x0[0] < math.inf
        and -math.inf < x0[1] < math.inf
    ):
        return (Status.INVALID_INPUT, NAN, NAN, NAN_DERIVED, 0)
    T_s: float = math.exp(x0[0])  # K, energy residual's scaling temperature
    x: tuple[float, float] = (x0[0], x0[1])
    for ii in range(opts.max_iter + 1):
        T: float = math.exp(x[0])  # K
        rho: float = math.exp(x[1])  # mol/m^3
        status, Lr, L0 = backend.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, NAN, NAN, NAN_DERIVED, ii)

        d: Derived = derived(Lr, L0, T, rho)
        T_ratio: float = T / T_s
        F1: float = T_ratio * d.H - h_R / T_s
        F2: float = d.S - sigma

        # Both comparisons are False for NaN, so a NaN residual never counts
        # as converged
        if abs(F1) < opts.tol_F and abs(F2) < opts.tol_F:
            # Solver tolerance has been met - check for stability before
            # returning success
            if not (d.Q > 0.0):
                # Mechanically unstable: dp/drho|_T <= 0 encountered
                return (
                    Status.MECHANICALLY_UNSTABLE,
                    NAN,
                    NAN,
                    NAN_DERIVED,
                    ii,
                )
            if not (d.C > 0.0):
                # Thermally unstable: c_v = T ds/dT|_rho <= 0 encountered
                return (Status.THERMALLY_UNSTABLE, NAN, NAN, NAN_DERIVED, ii)
            if not (d.Z > 0.0):
                # Negative pressure: p = rho R T Z <= 0 encountered
                return (Status.NEGATIVE_PRESSURE, NAN, NAN, NAN_DERIVED, ii)
            # Success!
            return (Status.OK, T, rho, d, ii)
        # Otherwise, keep iterating...
        if ii == opts.max_iter:
            break  # Out of steps: save compute, don't take another step
        J: tuple[float, float, float, float] = (
            T_ratio * (d.H - d.Dt_H),
            T_ratio * d.Dd_H,
            d.C,
            -d.B,
        )
        status, dx1, dx2 = solve_2x2(*J, -F1, -F2)
        if status != Status.OK:
            return (status, NAN, NAN, NAN_DERIVED, ii)
        dx: tuple[float, ...] = limit_step((dx1, dx2), opts.max_step)
        x = (x[0] + dx[0], x[1] + dx[1])
    # The solution never converges within opts.max_iter steps, so report
    # the last set of values
    return (Status.NOT_CONVERGED, T, rho, d, opts.max_iter)
