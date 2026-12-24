"""Fixing thermodynamic states from measured inputs.

The solvers work in the natural variables (T, rho), but measurements give
pressure and temperature. The functions here convert measured inputs into
(T, rho) states, using the same backend groups as the rest of the kernel.

Conventions:

- Molar basis: rho in mol/m^3, R the universal gas constant used by the
  backend, J/(mol-K).
- Each function returns a tuple that starts with a Status. Failures are
  reported through the status, with NaN outputs, not by raising.
- Each solved state is returned with its Helmholtz groups, so callers can
  compute properties at that state without another backend evaluation.
- States are fixed on the root reached from the ideal-gas starting point.
  Phase is not tested here; the opt-in checks in validation handle
  saturation and EOS limits.
"""

import math
from collections.abc import Sequence

from chokedflow._numerics import clamp
from chokedflow.backends.protocol import (
    NAN,
    NAN_IDEAL,
    NAN_RESIDUAL,
    Backend,
    IdealGroups,
    ResidualGroups,
)
from chokedflow.options import SolverOptions
from chokedflow.status import Status


def rho_from_pT(
    backend: Backend,
    R: float,
    p: float,
    T: float,
    z: Sequence[float],
    opts: SolverOptions,
) -> tuple[Status, float, ResidualGroups, IdealGroups, int]:
    """Solve for the molar density at a given pressure and temperature.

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
    returned groups always belong to the returned density. Because this is
    a scalar solve, opts.tol_x is not used (not applicable).

    At a subcritical temperature with p above the saturation pressure, the
    result may be a metastable vapor root rather than the stable liquid.
    This function does not test phase; that is the job of the opt-in
    checks in validation.

    Args:
        backend: Property backend.
        R: Universal gas constant used by the backend, J/(mol-K).
        p: Pressure, Pa. Must be finite and > 0.
        T: Temperature, K. Must be finite and > 0.
        z: Mole fractions, passed through to the backend.
        opts: Solver options. Uses tol_F, max_iter and max_step.

    Returns:
        A tuple (status, rho, residual, ideal, iterations), where rho is
        the molar density in mol/m^3, residual and ideal are the groups
        evaluated at rho, and iterations is the number of Newton steps
        applied. Status is:

        - Status.OK: converged.
        - Status.NOT_CONVERGED: opts.max_iter steps taken without meeting
          tol_F; rho and the groups are the last evaluated state.
        - Status.MECHANICALLY_UNSTABLE: an iterate had Q <= 0.
        - Status.INVALID_INPUT: p or T not finite and positive.
        - Any non-OK status returned by the backend.

        For every status other than OK and NOT_CONVERGED, rho and the
        groups are NaN.
    """

    if not (0.0 < p < math.inf and 0.0 < T < math.inf):
        return (Status.INVALID_INPUT, NAN, NAN_RESIDUAL, NAN_IDEAL, 0)
    # Use an initial guess of rho as if the fluid is an ideal gas
    rho: float = p / (R * T)
    v: float = math.log(rho)  # rho = exp(v)
    for ii in range(opts.max_iter + 1):
        rho: float = math.exp(v)
        status, Lr, L0 = backend.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, NAN, NAN_RESIDUAL, NAN_IDEAL, ii)

        Q: float = 1.0 + 2.0 * Lr.r01 + Lr.r02
        if not (Q > 0.0):
            return (
                Status.MECHANICALLY_UNSTABLE,
                NAN,
                NAN_RESIDUAL,
                NAN_IDEAL,
                ii,
            )
        Z: float = 1.0 + Lr.r01

        F: float = rho * R * T * Z / p - 1.0
        if abs(F) < opts.tol_F:
            # Solver tolerance has been met - success!
            return (Status.OK, rho, Lr, L0, ii)
        # Otherwise, keep iterating...
        if ii == opts.max_iter:
            break  # Out of steps: save compute, don't take another step
        dv: float = clamp(
            -F * p / (rho * R * T * Q), -opts.max_step, opts.max_step
        )
        v += dv
    # The solution never converges within opts.max_iter steps, so report
    # the last set of values
    return (Status.NOT_CONVERGED, rho, Lr, L0, opts.max_iter)
