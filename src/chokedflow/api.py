"""Public entry point (facade). Dispatches on input type to the mode solver."""

from chokedflow.fluid import Fluid
from chokedflow.inputs import StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers import stagnation

_DEFAULT_OPTIONS = SolverOptions()


def solve(
    fluid: Fluid,
    inp: StagnationInput,
    options: SolverOptions | None = None,
    guess: tuple[float, float] | None = None,
) -> Result:
    """Solve for the sonic state.

    Never raises for physical failures; check result.status.

    """
    opts = options if options is not None else _DEFAULT_OPTIONS
    if isinstance(inp, StagnationInput):
        return stagnation.run(fluid.backend, fluid.z, inp, opts, guess)
    raise TypeError(f'unsupported input type: {type(inp).__name__}')
