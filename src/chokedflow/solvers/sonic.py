"""Shared sonic-state kernel used by every mode solver.

The throat state of an isentropic, choked flow is found by solving two
equations in x = (ln T*, ln rho*), with rho the molar density:

    F1 = (T E - k g / 2 - h_ref/R) / T_s   = 0   (energy, u = a at the throat)
    F2 = s/R - s_ref/R                     = 0   (isentropic)

where E = h/(R T) + M a^2 / (2 R T), so that T E = (h + M a^2 / 2) / R, and
g = rho^2 T W, so that rho^2 a^2 = g R / M. The reference state is the
stagnation state for stagnation inputs, or the upstream static state
(station 1) for static inputs. k = (Cd beta^2 / rho1)^2 makes k g / 2 the
approach kinetic energy per unit R, from continuity with the actual mass
flow; k = 0 for stagnation inputs. T_s is a fixed scaling temperature that
makes F1 dimensionless.

The Jacobian is analytic, built from the Helmholtz groups, and the system is
solved by damped Newton iteration, from an ideal-gas starting estimate
(initial_guess for stagnation inputs, static_initial_guess for static ones).
The critical flow function follows from the throat mass flux. For
sensitivities, reference_response gives how a reference state fixed by
(p, T) moves, and sonic_response the linear response of the throat state,
without further equation of state calls.
"""

import math
from collections.abc import Sequence

from chokedflow._numerics import bisect, limit_step, solve_2x2
from chokedflow.backends.protocol import NAN, Backend
from chokedflow.groups import NAN_DERIVED, Derived, derived
from chokedflow.options import SolverOptions
from chokedflow.status import Status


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
    d: Derived,
    T: float,
    h_ref_R: float,
    sigma_ref: float,
    T_s: float,
    *,
    k: float = 0.0,
) -> tuple[float, float]:
    """Evaluate the sonic-state residuals at one candidate state.

        F1 = (T E - k g / 2 - h_ref/R) / T_s
        F2 = S - sigma_ref

    The reference state is the stagnation state for stagnation inputs
    (k = 0), or the upstream static state for static inputs (k > 0). F1 is
    zero when the static enthalpy plus the kinetic energy at sonic velocity
    equals the reference enthalpy plus the approach kinetic energy,
    k g / 2 per unit R, which uses the actual mass flow. F2 is zero on the
    reference isentrope. The energy equation comes first because it fixes
    mainly the temperature (for an ideal gas it does not depend on density
    at all) and the entropy equation then fixes the density, so with the
    unknowns ordered (ln T, ln rho) the Jacobian is led by its diagonal.

    Args:
        d: Derived quantities at the candidate state.
        T: Temperature of the candidate state, K.
        h_ref_R: Enthalpy of the reference state divided by R, K.
        sigma_ref: Entropy of the reference state, s/R (dimensionless).
        T_s: Scaling temperature, K.
        k: Approach kinetic-energy coefficient (Cd beta^2 / rho1)^2, in
            m^6/mol^2, with rho1 the upstream molar density; 0 for
            stagnation inputs. Keyword-only.

    Returns:
        (F1, F2), both dimensionless.

    """
    return ((T * d.E - 0.5 * k * d.g - h_ref_R) / T_s, d.S - sigma_ref)


def jacobian(
    d: Derived,
    T: float,
    T_s: float,
    *,
    k: float = 0.0,
) -> tuple[float, float, float, float]:
    """Analytic Jacobian of the residuals with respect to (ln T, ln rho).

        J11 = dF1/d ln T   = (T (E - D_tau E) + k D_tau g / 2) / T_s
        J12 = dF1/d ln rho = (T D_delta E - k D_delta g / 2) / T_s
        J21 = dF2/d ln T   = C               (c_v / R)
        J22 = dF2/d ln rho = -B              (Maxwell relation)

    The E term in J11 comes from differentiating the explicit factor T;
    the minus sign on D_tau E, and the plus sign on the k term, arise
    because D_tau = d/d ln(1/T).

    Args:
        d: Derived quantities at the state.
        T: Temperature of the state, K.
        T_s: Scaling temperature, K (the same value used in residuals).
        k: Approach kinetic-energy coefficient (Cd beta^2 / rho1)^2, in
            m^6/mol^2, with rho1 the upstream molar density (the same
            value used in residuals); 0 for stagnation inputs. Keyword-only.

    Returns:
        (J11, J12, J21, J22), row by row.

    """
    T_ratio: float = T / T_s
    g_deriv_factor: float = 0.5 * k / T_s
    return (
        T_ratio * (d.E - d.Dt_E) + g_deriv_factor * d.Dt_g,
        T_ratio * d.Dd_E - g_deriv_factor * d.Dd_g,
        d.C,
        -d.B,
    )


def solve_sonic(
    backend: Backend,
    h_ref_R: float,
    sigma_ref: float,
    z: Sequence[float],
    T_s: float,
    x0: tuple[float, float],
    opts: SolverOptions,
    *,
    k: float = 0.0,
) -> tuple[Status, tuple[float, float], Derived, int, float]:
    """Solve for the sonic state by damped Newton iteration.

    Solves F1 = (T E - k g / 2 - h_ref/R) / T_s = 0 and
    F2 = S - sigma_ref = 0 for
    x = (ln T*, ln rho*), using the analytic Jacobian. Each Newton step is
    found with solve_2x2 and scaled by limit_step so that no component
    exceeds opts.max_step, preserving the step direction.

    Convergence requires |F1| < opts.tol_F and |F2| < opts.tol_F, tested on
    each residual separately so that a NaN residual can never pass. The test
    is made before any step, so the returned Derived always belongs to the
    returned x.

    Args:
        backend: Property backend.
        h_ref_R: Enthalpy of the reference state divided by R, K.
        sigma_ref: Entropy of the reference state, s/R (dimensionless).
        z: Mole fractions, passed through to the backend.
        T_s: Scaling temperature for F1, K (T0 for stagnation inputs, T1
            for static inputs).
        x0: Starting point (ln T, ln rho), e.g. from initial_guess or a
            neighboring solution.
        opts: Solver options; uses tol_F, max_iter, and max_step.
        k: Approach kinetic-energy coefficient (Cd beta^2 / rho1)^2, in
            m^6/mol^2, with rho1 the upstream molar density; 0 for
            stagnation inputs. Keyword-only.

    Returns:
        A tuple (status, x, d, iterations, F_norm), where x is
        (ln T*, ln rho*), d holds the derived quantities at x, iterations is
        the number of Newton steps applied, and F_norm is max(|F1|, |F2|)
        at x. Status is:

        - Status.OK: converged.
        - Status.NOT_CONVERGED: opts.max_iter steps taken without meeting
          tol_F; x, d, and F_norm are the last evaluated state.
        - Status.MECHANICALLY_UNSTABLE: converged to a root with Q <= 0;
          x, d, and F_norm are those of the rejected root.
        - Status.THERMALLY_UNSTABLE: converged to a root with Q > 0 but
          C <= 0; x, d, and F_norm are those of the rejected root.
        - Status.SINGULAR_JACOBIAN: the Newton system could not be solved;
          x, d, and F_norm are the state at which it failed.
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
        F1, F2 = residuals(d, T, h_ref_R, sigma_ref, T_s, k=k)
        aF1: float = abs(F1)
        aF2: float = abs(F2)
        # Catch NaNs, if one appears
        Fn: float = max(aF1, aF2) if (aF1 == aF1 and aF2 == aF2) else NAN
        if aF1 < opts.tol_F and aF2 < opts.tol_F:  # split for NaN safety
            # Solver tolerance has been met - check for stability before
            # returning success
            if not (d.Q > 0.0):
                # Mechanically unstable: dp/drho|_T <= 0 encountered
                return (Status.MECHANICALLY_UNSTABLE, x, d, ii, Fn)
            if not (d.C > 0.0):
                # Thermally unstable: c_v = T ds/dT|_rho <= 0 encountered
                return (Status.THERMALLY_UNSTABLE, x, d, ii, Fn)
            # Success!
            return (Status.OK, x, d, ii, Fn)
        # Otherwise, keep iterating...
        if ii == opts.max_iter:
            break  # Out of steps: save compute, don't take another step
        status, dx1, dx2 = solve_2x2(*jacobian(d, T, T_s, k=k), -F1, -F2)
        if status != Status.OK:
            return (status, x, d, ii, Fn)
        dx: tuple[float, ...] = limit_step((dx1, dx2), opts.max_step)
        x = (x[0] + dx[0], x[1] + dx[1])
    # The solution never converges within opts.max_iter steps, so report
    # the last set of values
    return (Status.NOT_CONVERGED, x, d, opts.max_iter, Fn)


def critical_flow_function(
    R: float, p0: float, T0: float, g_star: float
) -> float:
    """Critical flow function C* from the throat state.

        C* = R sqrt(g* T0) / p0,    g* = rho*^2 T* W*,

    defined so that the ideal mass flow through a throat of area A* is

        mdot = A* C* p0 sqrt(M / (R T0)).

    For an ideal gas this reduces to
    sqrt(gamma) (2 / (gamma + 1)) ** ((gamma + 1) / (2 (gamma - 1))).

    Args:
        R: Gas constant of the backend's equation of state, J/(mol-K).
        p0: Stagnation pressure, Pa.
        T0: Stagnation temperature, K.
        g_star: Mass-flux group at the throat; g* > 0 assumed.

    Returns:
        C*, dimensionless.

    """
    return R * math.sqrt(g_star * T0) / p0


def sonic_response(
    J: tuple[float, float, float, float],
    d_star: Derived,
    T_s: float,
    dh_R: float,
    dsigma: float,
    *,
    k: float = 0.0,
    dlnk: float = 0.0,
) -> tuple[Status, float]:
    """Return d ln g* for a change in the reference state or in k.

    Linear response of the converged sonic state, from the implicit
    function theorem. With x = (ln T*, ln rho*) and parameters h_ref/R,
    sigma_ref, and ln k, the residuals F(x) = 0 give

        J dx = ((dh_R + k g* dlnk / 2) / T_s, dsigma)
        d ln g* = (-D_tau g* d ln T* + D_delta g* d ln rho*) / g*

    J is the Jacobian at the converged state, so no further equation of
    state calls are needed. The response is linear in (dh_R, dsigma,
    dlnk): a unit change in one of them, with the others zero, gives the
    partial derivative of ln g* with respect to that parameter.

    Args:
        J: Jacobian (J11, J12, J21, J22) at the converged state, evaluated
            with the same T_s and k as the solve.
        d_star: Derived quantities at the converged sonic state.
        T_s: Scaling temperature used in the solve, K.
        dh_R: Change in the reference enthalpy divided by R, K.
        dsigma: Change in the reference entropy, s/R (dimensionless).
        k: Approach kinetic-energy coefficient used in the solve, in
            m^6/mol^2; 0 for stagnation inputs. Keyword-only.
        dlnk: Change in ln k (dimensionless); has no effect when k is 0.
            Keyword-only.

    Returns:
        A tuple (status, dlngstar). Status is OK with dlngstar = d ln g* on
        success; otherwise it is the status of the 2x2 solve (for
        example SINGULAR_JACOBIAN) and dlngstar is NaN.

    """
    status: Status
    du: float  # d ln T*
    dv: float  # d ln rho*
    status, du, dv = solve_2x2(
        *J, (dh_R + 0.5 * k * d_star.g * dlnk) / T_s, dsigma
    )
    if status != Status.OK:
        return (status, NAN)
    dlngstar: float = (-d_star.Dt_g * du + d_star.Dd_g * dv) / d_star.g
    return (Status.OK, dlngstar)


def mach_area_residual(Ma: float, q: float, gamma: float) -> float:
    """Return the isentropic area-Mach residual, multiplied through by Ma^2.

        f(Ma) = [2 / (gamma + 1) (1 + (gamma - 1) / 2 Ma^2)]
                    ** ((gamma + 1) / (gamma - 1)) - Ma^2 / q^2

    f = 0 is the ideal-gas relation (A / A*)^2 = 1 / q^2 with A / A* given
    as a function of Ma; multiplying through by Ma^2 removes the
    singularity at Ma = 0 without changing the roots. For 0 < q < 1,
    f(0) > 0 and f(1) = 1 - 1 / q^2 < 0, so [0, 1] brackets the subsonic
    root.

    Args:
        Ma: Mach number (dimensionless).
        q: Effective area ratio A* / A1 = Cd beta^2 (dimensionless),
            0 < q < 1.
        gamma: Ratio of specific heats, c_p / c_v; must exceed 1.

    Returns:
        The residual f(Ma) (dimensionless).

    """
    A_Astar2: float = 1.0 / (q * q)  # (A/A*)^2 = (1/q)^2
    gamma_p1: float = gamma + 1.0
    gamma_m1: float = gamma - 1.0
    Ma2: float = Ma * Ma  # Ma^2
    return (2.0 / gamma_p1 * (1.0 + 0.5 * gamma_m1 * Ma2)) ** (
        gamma_p1 / gamma_m1
    ) - A_Astar2 * Ma2


def static_initial_guess(
    T1: float, rho1: float, d1: Derived, q: float
) -> tuple[float, float]:
    """Ideal-gas estimate of the throat state for static inputs.

    Treats the gas as ideal with gamma = c_p / c_v = W1 / Q1 at station 1,
    which is at least 1 for a stable state and equals gamma for an ideal
    gas. The subsonic inlet Mach number Ma1 solves the area-Mach relation
    with effective area ratio A* / A1 = q, the stagnation state follows
    from

        T0 / T1     = 1 + (gamma - 1) / 2 Ma1^2
        rho0 / rho1 = (T0 / T1) ** (1 / (gamma - 1)),

    and initial_guess gives the throat estimate from it. With q = 0, or if
    the area-Mach solve fails, Ma1 = 0 (the beta = 0 estimate). If gamma is
    not greater than 1, which cannot occur for a gas, the estimate is the
    station 1 state itself.

    For an ideal gas the estimate is exact, up to the bisection tolerance.

    Args:
        T1: Temperature at station 1, K.
        rho1: Molar density at station 1, mol/m^3.
        d1: Derived quantities at station 1.
        q: Effective area ratio Cd beta^2; 0 <= q < 1.

    Returns:
        (ln T*, ln rho*), with T* in K and rho* in mol/m^3.

    """
    gamma: float = d1.W / d1.Q  # c_p / c_v >= 1 for a stable state
    if gamma > 1.0:
        # Ideal-gas estimate: subsonic Ma1 from the area-Mach relation
        Ma1: float = 0.0  # beta = 0 estimate, if the ideal-gas one fails
        if q > 0.0:
            status, Ma1_est = bisect(
                lambda Ma: mach_area_residual(Ma, q, gamma), 0.0, 1.0
            )
            if status == Status.OK:
                Ma1 = Ma1_est
        gamma_m1: float = gamma - 1.0
        T0_T1_est: float = 1.0 + 0.5 * gamma_m1 * Ma1 * Ma1
        T0_est: float = T1 * T0_T1_est
        rho0_est: float = rho1 * T0_T1_est ** (1.0 / gamma_m1)
        x0: tuple[float, float] = initial_guess(T0_est, rho0_est, gamma)
    else:
        # No ideal-gas estimate (c_p = c_v cannot occur for a gas):
        # start from the station 1 state
        x0 = (math.log(T1), math.log(rho1))
    return x0


def reference_response(
    d_ref: Derived, T_ref: float, dlnp: float, dlnT: float
) -> tuple[float, float, float]:
    """Return how a reference state fixed by (p, T) moves when p and T do.

    For relative changes dlnp = d ln p and dlnT = d ln T,

        d ln rho = (Z dlnp - B dlnT) / Q
        d(h/R)   = T [(H - D_tau H) dlnT + D_delta H d ln rho]
        dsigma   = C dlnT - B d ln rho

    from p = rho R T Z and the definitions of Q, B, C, and H, computed in
    that order, since d(h/R) and dsigma depend on d ln rho. The result is
    returned in the same order. d(h/R) and dsigma are the reference-state
    changes that sonic_response takes; static inputs also need d ln rho,
    through k = (q / rho1)^2.

    Args:
        d_ref: Derived quantities at the reference state.
        T_ref: Temperature of the reference state, K.
        dlnp: Relative change in pressure, d ln p.
        dlnT: Relative change in temperature, d ln T.

    Returns:
        A tuple (dlnrho, dh_R, dsigma): the change in ln rho
        (dimensionless), in h/R (K), and in s/R (dimensionless).

    """
    dlnrho: float = (d_ref.Z * dlnp - d_ref.B * dlnT) / d_ref.Q
    dh_R: float = T_ref * (
        (d_ref.H - d_ref.Dt_H) * dlnT + d_ref.Dd_H * dlnrho
    )  # K
    dsigma: float = d_ref.C * dlnT - d_ref.B * dlnrho
    return (dlnrho, dh_R, dsigma)
