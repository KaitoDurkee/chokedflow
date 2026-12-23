"""Integer status codes and check levels.

Kept as IntEnum so values map one-to-one onto C enums, Fortran parameters
and MATLAB constants. Never reorder or reuse values (i.e., only append).
"""

from enum import IntEnum


class Status(IntEnum):
    OK = 0
    NOT_CONVERGED = 1
    SINGULAR_JACOBIAN = 2
    OUT_OF_RANGE = 3          # outside EOS validity limits
    TWO_PHASE = 4             # state at or inside the saturation dome
    MECHANICALLY_UNSTABLE = 5 # dp/drho|_T <= 0 encountered
    BACKEND_ERROR = 6
    INVALID_INPUT = 7
    NO_SATURATION = 8   # no two-phase region at this T (ideal gas, or T >= T_c)


class CheckLevel(IntEnum):
    NONE = 0   # solve only (convergence is always checked)
    BASIC = 1  # inputs, EOS range, saturation margin at stagnation and throat
    FULL = 2   # BASIC + independent cross-checks (e.g. max-flux C*)
