"""Validity checks, applied by the solvers per SolverOptions.checks.

These answer whether a state is physically sensible: within the equation
of state's limits, single-phase, and consistent with an independent
calculation. They are separate from the crash guards at the entry of
kernel functions, which always run.

Each check returns a Status, and a margin where one is meaningful. None of
them raise. check_state applies the checks enabled in a Checks value to one
state, as the solvers do with SolverOptions.checks (Checks.BASIC, every
physical check, by default).
"""

from collections.abc import Sequence

from chokedflow.backends.protocol import NAN, Backend, FluidConstants
from chokedflow.status import Checks, Status


def check_eos_range(c: FluidConstants, p: float, T: float) -> Status:
    """Check a state against the equation of state's validity limits.

    Uses only the cached constants; no EOS evaluation.

    Args:
        c: Fluid constants from the backend.
        p: Pressure, Pa.
        T: Temperature, K.

    Returns:
        Status.OK if T_min < T < T_max and p < p_max, otherwise
        Status.OUT_OF_RANGE.

    """
    if not (c.T_min < T < c.T_max and p < c.p_max):
        return Status.OUT_OF_RANGE
    return Status.OK


def check_compressed_liquid(c: FluidConstants, p: float, T: float) -> Status:
    """Check whether a state is liquid-like.

    A convention for pure and pseudo-pure fluids: liquid-like if
    T < T_c and p >= p_c. Below p_c, liquid is caught by the saturation
    check instead. Uses only the cached constants; no EOS evaluation. A
    NaN critical point (an ideal gas) always passes, since every
    comparison with NaN is false.

    Args:
        c: Fluid constants from the backend.
        p: Pressure, Pa.
        T: Temperature, K.

    Returns:
        Status.COMPRESSED_LIQUID if T < T_c and p >= p_c, otherwise
        Status.OK.

    """
    if T < c.T_c and p >= c.p_c:
        return Status.COMPRESSED_LIQUID
    return Status.OK


def saturation_margin(
    backend: Backend, p: float, T: float, z: Sequence[float]
) -> tuple[Status, float]:
    """Return the temperature margin of a state above saturation.

    The margin is T - T_sat(p): positive for superheated vapor, zero or
    negative at or inside the saturation dome. Below the triple-point
    pressure only solid can form, and the sublimation temperature there is
    below T_triple, so the state passes if T > T_triple and is flagged
    otherwise.

    Args:
        backend: Property backend.
        p: Pressure, Pa.
        T: Temperature, K.
        z: Mole fractions; (1.0,) for a pure fluid.

    Returns:
        A tuple (status, margin) with margin in K. Status is OK for a
        single-phase state, TWO_PHASE if margin <= 0, and OK with margin
        NaN if no saturation exists (supercritical pressure or an ideal
        gas). Below the triple-point pressure, status is OK if
        T > T_triple and TWO_PHASE otherwise, with margin NaN. Backend
        failures are passed through, with margin NaN.

    """
    status: Status
    T_sat: float
    status, T_sat = backend.saturation_temperature(p, z)
    if status == Status.NO_SATURATION:
        return (Status.OK, NAN)
    if status == Status.OUT_OF_RANGE:
        # Below the triple-point pressure: only solid can form, and the
        # sublimation temperature there is always below T_triple
        if T > backend.constants().T_triple:
            return (Status.OK, NAN)
        return (Status.TWO_PHASE, NAN)
    if status != Status.OK:
        return (status, NAN)

    margin: float = T - T_sat  # K
    # Fixed threshold of zero; a SolverOptions.min_sat_margin_K could
    # replace it
    if margin > 0.0:
        return (Status.OK, margin)

    return (Status.TWO_PHASE, margin)


def check_state(
    backend: Backend,
    p: float,
    T: float,
    z: Sequence[float],
    checks: Checks,
    where: str,
    p_label: str,
    T_label: str,
) -> tuple[Status, float, str]:
    """Apply the enabled validity checks to one state.

    Runs the checks enabled in checks, in priority order: EOS range,
    compressed liquid, then saturation margin. The first failure sets
    the status; every failure adds a note. A disabled check adds no
    note and does not affect the status.

    Args:
        backend: Property backend.
        p: Pressure, Pa.
        T: Temperature, K.
        z: Mole fractions; (1.0,) for a pure fluid.
        checks: Which checks to apply; Checks.NONE applies none.
        where: Name of the state used in the notes, e.g. 'stagnation'
            or 'throat'.
        p_label: Label for p in the notes, e.g. 'p0' or 'p*'.
        T_label: Label for T in the notes, e.g. 'T0' or 'T*'.

    Returns:
        A tuple (status, margin, note). Status is OK if every enabled
        check passes, otherwise the status of the first failed check
        (OUT_OF_RANGE, COMPRESSED_LIQUID, TWO_PHASE, or a passed-through
        backend failure). margin is the saturation margin in K, as
        returned by saturation_margin, or NaN if the saturation check is
        off. The notes of every failed check  are joined in note with '; '
        and is empty when all pass.

    """
    status: Status = Status.OK
    notes: list[str] = []
    c: FluidConstants = backend.constants()
    margin: float = NAN  # K; stays NaN unless the saturation check runs

    # Enabled checks run in priority order; the first failure sets the status
    if Checks.EOS_RANGE in checks:
        if check_eos_range(c, p, T) != Status.OK:
            status = Status.OUT_OF_RANGE
            notes.append(
                f'{where} state outside EOS range: '
                f'{p_label}={p!r}, {T_label}={T!r}; '
                f'limits T_min={c.T_min!r}, T_max={c.T_max!r}, '
                f'p_max={c.p_max!r}'
            )

    if Checks.COMPRESSED_LIQUID in checks:
        if check_compressed_liquid(c, p, T) != Status.OK:
            if status == Status.OK:  # earlier checks take precedence
                status = Status.COMPRESSED_LIQUID
            notes.append(
                f'{where} state is compressed liquid: '
                f'{p_label}={p!r}, {T_label}={T!r}; '
                f'T_c={c.T_c!r}, p_c={c.p_c!r}'
            )

    if Checks.SATURATION in checks:
        saturation_status: Status
        saturation_status, margin = saturation_margin(backend, p, T, z)
        if saturation_status != Status.OK:
            if status == Status.OK:  # earlier checks take precedence
                status = saturation_status

            if saturation_status != Status.TWO_PHASE:
                notes.append(
                    f'{where} saturation check failed '
                    f'({saturation_status.name}) at '
                    f'{p_label}={p!r}, {T_label}={T!r}'
                )
            elif margin == margin:  # NaN check; dew line exists
                notes.append(
                    f'{where} state at or inside the saturation dome: '
                    f'{p_label}={p!r}, {T_label}={T!r}; '
                    f'dew temperature {T - margin!r} K, '
                    f'margin {margin!r} K'
                )
            else:  # below the triple-point pressure
                notes.append(
                    f'{where} state may be solid: '
                    f'{p_label}={p!r}, {T_label}={T!r}; '
                    f'below p_triple={c.p_triple!r} and at or below '
                    f'T_triple={c.T_triple!r}'
                )

    note: str = '; '.join(notes)
    return (status, margin, note)


def crosscheck_max_flux(
    backend: Backend,
    p0: float,
    T0: float,
    h0_R: float,
    sigma0: float,
    z: Sequence[float],
    C_star: float,
) -> tuple[Status, float]:
    """Recompute C* independently and compare it with the solver's value.

    Not implemented yet; raises NotImplementedError. The solvers do not
    call it.

    Intended for Checks.CROSSCHECK. Maximizes the mass flux rho u, with
    u = sqrt(2 (h0 - h) / M), over temperature along the stagnation
    isentrope, without using the sonic-state residuals. Agreement confirms
    both the solve and the sound-speed formula.

    Args:
        backend: Property backend.
        p0: Stagnation pressure, Pa.
        T0: Stagnation temperature, K.
        h0_R: Stagnation enthalpy divided by R, K.
        sigma0: Stagnation entropy, s0/R (dimensionless).
        z: Mole fractions; (1.0,) for a pure fluid.
        C_star: Critical flow function from the solver.

    Returns:
        A tuple (status, rel_diff), where rel_diff is
        C*_crosscheck / C_star - 1. Status is not OK, with rel_diff NaN,
        if the maximization fails.

    """
    raise NotImplementedError
