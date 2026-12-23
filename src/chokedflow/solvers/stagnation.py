"""Sonic state from stagnation inputs (p0, T0).

Unknowns x = (ln T*, ln rho*), molar rho.
"""

from typing import Sequence

from chokedflow.backends.protocol import Backend, NAN
from chokedflow.groups import Derived
from chokedflow.inputs import StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.status import Status


def initial_guess(T0: float, rho0: float, W0: float) -> tuple[float, float]:
    """Ideal-gas sonic state with exponent W0; returns (ln T*, ln rho*)."""
    raise NotImplementedError


def residuals(d: Derived, T: float, sigma0: float, h0_R: float, T_s: float) -> tuple[float, float]:
    """F1 = S - sigma0,  F2 = (T E - h0/R) / T_s."""
    raise NotImplementedError


def jacobian(d: Derived, T: float, T_s: float) -> tuple[float, float, float, float]:
    """(J11, J12, J21, J22) = (C, -B, T (E - Dt_E) / T_s, T Dd_E / T_s)."""
    raise NotImplementedError


def solve_sonic(backend: Backend, z: Sequence[float], sigma0: float, h0_R: float, T_s: float,
                x0: tuple[float, float],
                opts: SolverOptions) -> tuple[Status, tuple[float, float], Derived, int, float]:
    """Damped 2x2 Newton. Returns (status, x*, derived at x*, iterations, |F|_inf)."""
    raise NotImplementedError


def critical_flow_function(R: float, g_star: float, T0: float, p0: float) -> float:
    """C* = R sqrt(g* T0) / p0, so that mdot = Cd A* C* p0 sqrt(M / (R T0))."""
    raise NotImplementedError


def sensitivities(d0: Derived, d_star: Derived, T0: float,
                  J: tuple[float, float, float, float], T_s: float) -> tuple[float, float]:
    """d ln C* / d ln p0 and d ln C* / d ln T0 via the implicit function theorem."""
    raise NotImplementedError


def run(backend: Backend, z: Sequence[float], inp: StagnationInput, opts: SolverOptions,
        guess: tuple[float, float] | None = None) -> Result:
    """Full stagnation inout calculation pipeline.

    1. checks (if requested): input sanity, EOS range, stagnation phase
    2. stagnation state: rho0 from (p0, T0); sigma0 = S, h0/R = T0 H
    3. initial guess (or warm-start guess)
    4. sonic Newton solve with T_s = T0
    5. C*, throat properties
    6. checks (if requested): throat saturation margin; FULL -> max-flux cross-check
    7. sensitivities (if requested)
    8. fill Result, including provenance
    """
    raise NotImplementedError
