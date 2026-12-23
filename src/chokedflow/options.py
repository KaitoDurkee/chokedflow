"""Solver options. Plain record with defaults; passed explicitly, never global."""

from dataclasses import dataclass

from chokedflow.status import CheckLevel


@dataclass(frozen=True, slots=True)
class SolverOptions:
    tol_F: float = 1e-12          # residual infinity-norm tolerance
    tol_x: float = 1e-12          # step infinity-norm tolerance (log variables)
    max_iter: int = 50
    max_step: float = 0.5         # cap on |delta ln tau|, |delta ln delta| per step
    checks: CheckLevel = CheckLevel.BASIC
    sensitivities: bool = False
