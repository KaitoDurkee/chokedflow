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
    """Solve for the sonic state and critical flow function.

    Dispatches on the input type to the matching solver. Physical failures
    never raise: check result.status, and result.message for the reason.

    Args:
        fluid: Fluid and property backend.
        inp: Upstream conditions. Only StagnationInput is supported so far.
        options: Solver options; the defaults if None.
        guess: Optional starting point (T*, rho*) in K and mol/m^3, such as
            the throat state of a neighboring solution.

    Returns:
        A Result holding the throat state, C*, diagnostics, and provenance.

    Raises:
        TypeError: If inp is not a supported input type.

    """
    opts = options if options is not None else _DEFAULT_OPTIONS
    if isinstance(inp, StagnationInput):
        return stagnation.run(fluid.backend, fluid.z, inp, opts, guess)
    raise TypeError(f'unsupported input type: {type(inp).__name__}')
