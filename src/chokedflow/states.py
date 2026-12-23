"""Fixing thermodynamic states from measured inputs (kernel).

All functions return (status, ...) tuples. No exceptions in normal operation.
"""

from typing import Sequence

from chokedflow.backends.protocol import Backend, IdealGroups, ResidualGroups
from chokedflow.options import SolverOptions
from chokedflow.status import Status


def rho_from_pT(backend: Backend, R: float, p: float, T: float, z: Sequence[float],
                opts: SolverOptions) -> tuple[Status, float, ResidualGroups, IdealGroups, int]:
    """Solve rho R T Z / p - 1 = 0 for molar density rho at fixed T.

    1-D Newton in ln(rho) with slope rho R T Q / p; ideal-gas start
    rho = p / (R T) selects the vapor or supercritical root; step limited
    to opts.max_step; Q > 0 required at every iterate.

    Returns (status, rho, residual groups, ideal groups, iterations).
    """
    raise NotImplementedError
