"""chokedflow: real-gas choked flow through venturis, nozzles, and orifices.

The package has two layers:

- Kernel (backends/, groups.py, states.py, solvers/, validation.py, and
  _numerics.py): portable numerics with plain floats, fixed records, integer
  status codes, and no exceptions in normal operation.
- Facade (api.py, fluid.py, and Result.to_record()): Pythonic conveniences,
  re-implemented per language rather than translated.
"""

from chokedflow.api import solve
from chokedflow.fluid import Fluid
from chokedflow.inputs import Meter, Mode, StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.status import CheckLevel, Status

__all__ = [
    'Status',
    'CheckLevel',
    'StagnationInput',
    'StaticInput',
    'Meter',
    'Mode',
    'SolverOptions',
    'Result',
    'Fluid',
    'solve',
]
