"""Opt-in validity checks, applied by the solvers per SolverOptions.checks.

These answer whether a state is physically sensible: within the equation
of state's limits, single-phase, and consistent with an independent
calculation. They are separate from the crash guards at the entry of
kernel functions, which always run.

Each check returns a Status, and a margin where one is meaningful. None of
them raise.
"""

import math
from collections.abc import Sequence

from chokedflow.backends.protocol import Backend, FluidConstants
from chokedflow.status import Status


def check_inputs_pT(p: float, T: float) -> Status:
    """Check that a pressure and temperature are finite and positive.

    Args:
        p: Pressure, Pa.
        T: Temperature, K.

    Returns:
        Status.OK, or Status.INVALID_INPUT if either value is not finite
        and positive (including NaN).

    """
    if not (0.0 < T < math.inf and 0.0 < p < math.inf):
        return Status.INVALID_INPUT
    return Status.OK


def check_eos_range(c: FluidConstants, p: float, T: float) -> Status:
    """Check a state against the equation of state's validity limits.

    Uses only the cached constants; no EOS evaluation.

    Args:
        c: Fluid constants from the backend.
        p: Pressure, Pa.
        T: Temperature, K.

    Returns:
        Status.OK if T_min < T < T_max and p < p_max, otherwise
        Status.OUT_OF_RANGE.

    """
    if not (c.T_min < T < c.T_max and p < c.p_max):
        return Status.OUT_OF_RANGE
    return Status.OK


def saturation_margin(
    backend: Backend, z: Sequence[float], p: float, T: float
) -> tuple[Status, float]:
    """Return the temperature margin of a state above saturation.

    The margin is T - T_sat(p): positive for superheated vapor, zero or
    negative at or inside the saturation dome.

    Args:
        backend: Property backend.
        z: Mole fractions; (1.0,) for a pure fluid.
        p: Pressure, Pa.
        T: Temperature, K.

    Returns:
        A tuple (status, margin) with margin in K. Status is OK for a
        single-phase state, TWO_PHASE if margin <= 0, and OK with margin
        NaN if no saturation exists (supercritical pressure or an ideal
        gas). Backend failures are passed through, with margin NaN.

    """
    raise NotImplementedError


def crosscheck_max_flux(
    backend: Backend,
    z: Sequence[float],
    p0: float,
    T0: float,
    sigma0: float,
    h0_R: float,
    C_star: float,
) -> tuple[Status, float]:
    """Recompute C* independently and compare it with the solver's value.

    Used at CheckLevel.FULL. Maximizes the mass flux rho u, with
    u = sqrt(2 (h0 - h) / M), over temperature along the stagnation
    isentrope, without using the sonic-state residuals. Agreement confirms
    both the solve and the sound-speed formula.

    Args:
        backend: Property backend.
        z: Mole fractions; (1.0,) for a pure fluid.
        p0: Stagnation pressure, Pa.
        T0: Stagnation temperature, K.
        sigma0: Stagnation entropy, s0/R (dimensionless).
        h0_R: Stagnation enthalpy divided by R, K.
        C_star: Critical flow function from the solver.

    Returns:
        A tuple (status, rel_diff), where rel_diff is
        C*_crosscheck / C_star - 1. Status is not OK, with rel_diff NaN,
        if the maximization fails.

    """
    raise NotImplementedError
