"""chokedflow: real-gas choked flow through critical flow nozzles and orifices.

Layering
--------
kernel  : backends/, groups.py, states.py, solvers/  (portable: floats, fixed
          records, integer status codes, no exceptions in normal operation)
facade  : api.py, fluid.py, results.to_record(), io/ (Pythonic convenience;
          re-implemented per language rather than translated)
"""

from chokedflow.api import solve
from chokedflow.fluid import Fluid
from chokedflow.inputs import Mode, StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.status import CheckLevel, Status

__all__ = [
    'Status',
    'CheckLevel',
    'StagnationInput',
    'Mode',
    'SolverOptions',
    'Result',
    'Fluid',
    'solve',
]
