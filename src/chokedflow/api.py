"""Public entry point (facade): dispatches on input type to a mode solver."""

from chokedflow.fluid import Fluid
from chokedflow.inputs import Meter, StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers import stagnation, static

_DEFAULT_OPTIONS = SolverOptions()


def solve(
    fluid: Fluid,
    inp: StagnationInput | StaticInput,
    options: SolverOptions | None = None,
    guess: tuple[float, float] | None = None,
    *,
    meter: Meter | None = None,
) -> Result:
    """Solve for the sonic state, critical flow function, and mass flow.

    Dispatches on the input type to the matching mode solver: stagnation
    inputs (p0, T0) or static inputs (p1, T1) at the upstream pressure
    tap. Physical failures never raise: check result.status, and
    result.message for the reason.

    Args:
        fluid: Fluid and property backend.
        inp: Upstream conditions: StagnationInput or StaticInput.
            RecoveryInput is not supported yet.
        options: Solver options; the defaults if None.
        guess: Optional starting point (T*, rho*) in K and kg/m^3, such as
            the throat state of a neighboring solution.
        meter: Meter geometry and discharge coefficient, passed to the mode
            solver; keyword-only. Needed for mdot; for static inputs it
            also sets the approach velocity. If None, mdot is NaN and
            static inputs are solved with beta = 0 and Cd = 1.

    Returns:
        A Result holding the inputs, the meter, the throat state, C*,
        mdot, diagnostics, and provenance.

    Raises:
        TypeError: If inp is not a supported input type.

    """
    opts: SolverOptions = options if options is not None else _DEFAULT_OPTIONS
    if isinstance(inp, StagnationInput):
        return stagnation.run(
            fluid.backend, inp, fluid.z, opts, guess, meter=meter
        )
    if isinstance(inp, StaticInput):
        return static.run(
            fluid.backend, inp, fluid.z, opts, guess, meter=meter
        )
    raise TypeError(f'unsupported input type: {type(inp).__name__}')
