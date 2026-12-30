"""Status codes and check levels shared by every kernel function.

Both are IntEnums so that their values map one-to-one onto C enums, Fortran
parameters, and MATLAB constants, and can be stored in output files. Values
are part of the public specification: never renumber or reuse one (i.e., only
append new members).
"""

from enum import IntEnum


class Status(IntEnum):
    """Outcome of a kernel operation.

    Kernel functions return a Status as the first element of their result
    instead of raising. Any status other than OK means the accompanying
    values are either NaN or, where a function documents it, the last valid
    state reached.

    Attributes:
        OK: The operation succeeded.
        NOT_CONVERGED: An iteration used its maximum number of steps
            without meeting the tolerance.
        SINGULAR_JACOBIAN: A Newton system could not be solved because its
            matrix was singular, numerically singular, or contained NaN.
        OUT_OF_RANGE: A state lies outside the equation of state's validity
            limits.
        TWO_PHASE: A state lies at or inside the saturation dome.
        MECHANICALLY_UNSTABLE: A state with (dp/drho)_T <= 0 was
            encountered.
        BACKEND_ERROR: The property backend failed internally.
        INVALID_INPUT: An input was not finite or outside its allowed range.
        NO_SATURATION: No two-phase region exists at the given temperature
            or pressure (an ideal gas, T >= T_c, or p >= p_c).
            Informational: it answers a saturation query and is not an
            error.

    """

    OK = 0
    NOT_CONVERGED = 1
    SINGULAR_JACOBIAN = 2
    OUT_OF_RANGE = 3  # outside EOS validity limits
    TWO_PHASE = 4  # state at or inside the saturation dome
    MECHANICALLY_UNSTABLE = 5  # dp/drho|_T <= 0 encountered
    BACKEND_ERROR = 6
    INVALID_INPUT = 7
    NO_SATURATION = 8  # no two-phase region at this T (ideal gas, or T >= T_c)


class CheckLevel(IntEnum):
    """How much validation a solve performs beyond the solve itself.

    Convergence and input guards (finite, positive inputs) are always
    checked, whatever the level. Higher levels add physical-validity checks
    at a small cost; the level used is recorded in each result.

    Attributes:
        NONE: Solve only.
        BASIC: Also check each state the solve passes through against the
            equation of state's validity limits and for a positive
            saturation margin. The default.
        FULL: Reserved for independent cross-checks, such as recomputing
            C* by maximizing the mass flux along the isentrope. Currently
            the same as BASIC.

    """

    NONE = 0  # solve only (convergence and input guards are always checked)
    BASIC = 1  # EOS range and saturation margin at each solved state
    FULL = 2  # reserved for cross-checks; currently the same as BASIC
