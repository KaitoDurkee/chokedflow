"""Solver options: tolerances, iteration limits and check level.

A plain record with defaults. Options are always passed explicitly to the
solvers, never held in global state, so that every call is reproducible from
its arguments alone.
"""

from dataclasses import dataclass

from chokedflow.status import CheckLevel


@dataclass(frozen=True, slots=True)
class SolverOptions:
    """Tolerances, limits, and validation settings for the kernel solvers.

    Frozen, so one instance can be shared safely across solves. To change
    a field, use dataclasses.replace(opts, max_iter=100).

    Attributes:
        tol_F: Convergence tolerance on each residual (infinity norm).
            Residuals are dimensionless, so this is a relative tolerance.
        tol_x: Step tolerance in log variables. Reserved; the current
            solvers converge on tol_F alone.
        max_iter: Maximum number of Newton steps. 0 evaluates the
            starting point only.
        max_step: Largest allowed change per step in each log variable,
            i.e. a factor of exp(max_step) in T or rho.
        checks: Validation level applied beyond the solve itself.
        sensitivities: If True, also compute sensitivity coefficients
            of the result to the inputs.

    """

    tol_F: float = 1e-12  # residual infinity-norm tolerance
    tol_x: float = 1e-12  # step infinity-norm tolerance (log variables)
    max_iter: int = 50
    max_step: float = 0.5  # cap on |delta ln tau|, |delta ln delta| per step
    checks: CheckLevel = CheckLevel.BASIC
    sensitivities: bool = False
