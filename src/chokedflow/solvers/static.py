"""Sonic (throat) state from upstream static conditions (p1, T1).

Not implemented yet.
"""

from collections.abc import Sequence

from chokedflow.backends.protocol import Backend
from chokedflow.inputs import Meter, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result


def run(
    backend: Backend,
    z: Sequence[float],
    inp: StaticInput,
    opts: SolverOptions,
    guess: tuple[float, float] | None = None,
    *,
    meter: Meter | None = None,
) -> Result:
    """Solve for the sonic state from static inputs (p1, T1).

    Not implemented yet; raises NotImplementedError.

    """
    raise NotImplementedError
