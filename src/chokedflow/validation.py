"""Opt-in checks, called by solvers according to SolverOptions.checks.

Each returns a Status (and a margin where meaningful). None of them raise.
"""

from typing import Sequence

from chokedflow.backends.protocol import Backend, FluidConstants
from chokedflow.status import Status


def check_inputs_pT(p: float, T: float) -> Status:
    """Finite and positive."""
    raise NotImplementedError


def check_eos_range(c: FluidConstants, p: float, T: float) -> Status:
    """Within T_min..T_max and below p_max (cached constants, no EOS call)."""
    raise NotImplementedError


def saturation_margin(backend: Backend, z: Sequence[float], p: float, T: float) -> tuple[Status, float]:
    """T - T_sat(p) in K; TWO_PHASE if inside the dome; (OK, nan) if supercritical."""
    raise NotImplementedError


def crosscheck_max_flux(backend: Backend, z: Sequence[float], s0: float, h0: float,
                        C_star: float) -> tuple[Status, float]:
    """FULL only: independent C* from maximizing rho sqrt(2(h0 - h)) on the isentrope.

    Returns (status, relative difference).
    """
    raise NotImplementedError
