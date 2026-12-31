"""Solver options: tolerances, iteration limits, and check flags.

A plain record with defaults. Options are always passed explicitly to the
solvers, never held in global state, so that every call is reproducible from
its arguments alone.
"""

from dataclasses import dataclass

from chokedflow.status import Checks


@dataclass(frozen=True, slots=True)
class SolverOptions:
    """Tolerances, limits, and validation settings for the kernel solvers.

    Frozen, so one instance can be shared safely across solves. To change
    a field, use dataclasses.replace(opts, max_iter=100).

    Attributes:
        tol_F: Convergence tolerance on each residual (infinity norm).
            Residuals are dimensionless, so this is a relative tolerance.
        max_iter: Maximum number of Newton steps. 0 evaluates the
            starting point only.
        max_step: Largest allowed change per step in each log variable,
            i.e. a factor of exp(max_step) in T or rho.
        checks: Validity checks to apply beyond the solve itself (a Checks
            value); Checks.BASIC, every physical check, by default.
        sensitivities: If True, also compute the sensitivity coefficients
            of ln mdot (and, for stagnation inputs, of ln C*) with respect
            to the logarithms of the inputs.

    """

    tol_F: float = 1e-12  # residual infinity-norm tolerance
    max_iter: int = 50
    max_step: float = 0.5  # cap on |delta ln T|, |delta ln rho| per step
    checks: Checks = Checks.BASIC
    sensitivities: bool = False
