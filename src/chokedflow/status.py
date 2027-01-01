"""Status codes and check flags shared by every kernel function.

Status is an IntEnum and Checks an IntFlag, so that their values map
one-to-one onto C enums and bitmasks, Fortran parameters, and MATLAB
constants, and can be stored in output files. Values are part of the public
specification.
"""

from enum import IntEnum, IntFlag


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
        MECHANICALLY_UNSTABLE: A state with (dp/drho)_T <= 0 (Q <= 0) was
            encountered: a negative isothermal compressibility, which no
            stable single-phase state has.
        BACKEND_ERROR: The property backend failed internally.
        INVALID_INPUT: An input was not finite or outside its allowed range.
        NO_SATURATION: No two-phase region exists at the given temperature
            or pressure (an ideal gas, T >= T_c, or p >= p_c).
            Informational: it answers a saturation query and is not an
            error.
        COMPRESSED_LIQUID: A state is liquid-like (T < T_c and p >= p_c),
            outside the single-phase gas flow the solvers model. A
            convention for pure and pseudo-pure fluids; subcritical liquid
            is caught by the saturation check instead.
        THERMALLY_UNSTABLE: A state with c_v = T (ds/dT)_rho <= 0
            (C <= 0) was encountered, which no stable single-phase state
            has.
        NEGATIVE_PRESSURE: A converged state has p <= 0 (Z <= 0): a liquid
            branch under tension, not the gas the flow model describes.
        NO_VISCOSITY: No viscosity model exists for the fluid.
            Informational, like NO_SATURATION: transport properties
            are unavailable, which is not an error in the solve.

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
    COMPRESSED_LIQUID = 9  # liquid-like state: T < T_c and p >= p_c
    THERMALLY_UNSTABLE = 10  # c_v = T ds/dT|_rho <= 0 encountered
    NEGATIVE_PRESSURE = 11  # p = rho R T Z <= 0 at a converged state
    NO_VISCOSITY = 12  # no viscosity model for this fluid


class Checks(IntFlag):
    """Which validity checks a solve applies beyond the solve itself.

    Convergence and input guards (finite, positive inputs) are always
    checked. Each flag adds one physical check of the states the solve
    passes through; flags combine with |, and membership is tested with
    `in`. The value used is recorded in each result.

    EOS_RANGE asks whether the property model can be trusted at a state;
    COMPRESSED_LIQUID and SATURATION (the phase checks) ask whether the
    state is the single-phase gas the flow model assumes. Enabled checks
    run in the order EOS range, compressed liquid, saturation; the first
    failure sets the status.

    Attributes:
        NONE: Solve only.
        EOS_RANGE: Check states against the equation of state's validity
            limits (T_min < T < T_max, p < p_max). Uses cached constants
            only.
        COMPRESSED_LIQUID: Flag liquid-like states (T < T_c and
            p >= p_c). Uses cached constants only.
        SATURATION: Check for a positive margin above the dew line; one
            saturation calculation per checked state.
        CROSSCHECK: Reserved for independent cross-checks, such as
            recomputing C* by maximizing the mass flux along the
            isentrope. No effect yet.
        BASIC: EOS_RANGE, COMPRESSED_LIQUID, and SATURATION. The default.
        FULL: BASIC plus CROSSCHECK; currently the same as BASIC.

    """

    NONE = 0  # solve only (convergence and input guards are always checked)
    EOS_RANGE = 1  # EOS validity limits
    COMPRESSED_LIQUID = 2  # T < T_c and p >= p_c
    SATURATION = 4  # positive margin above the dew line
    CROSSCHECK = 8  # reserved: independent cross-checks
    BASIC = EOS_RANGE | COMPRESSED_LIQUID | SATURATION  # the default
    FULL = BASIC | CROSSCHECK  # currently the same as BASIC
