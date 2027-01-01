"""Result record. Fixed fields only; NaN for anything not computed.

Densities are mass densities (kg/m^3) by default, each followed by its
molar counterpart (mol/m^3, suffix _molar), which is the kernel's basis.
to_record() defines the flat output schema used by CSV/JSON writers. Field
names and units are public API: version the schema when either changes.
"""

from dataclasses import dataclass, fields
from enum import Enum

from chokedflow.backends.protocol import NAN
from chokedflow.inputs import Mode
from chokedflow.status import Checks, Status

SCHEMA_VERSION = 2


@dataclass(slots=True)
class Result:
    """Outcome of one solve: inputs, throat state, diagnostics, and provenance.

    Every field has a fixed meaning and units, so a Result maps directly to
    one row of tabular output. Values that were not computed are NaN. A
    failed solve keeps its inputs, check flags, and provenance, so every row
    records what was attempted.

    Densities are mass densities (kg/m^3), each followed by its molar
    counterpart (suffix _molar, mol/m^3).

    Attributes:
        status: Outcome of the solve. OK only if the solve converged and
            every requested check passed.
        mode: Input mode that produced this result.
        d: Throat diameter, m; NaN without a meter.
        D: Upstream pipe diameter, m; NaN without a meter.
        beta: Diameter ratio d / D used in the solve; 0 without a meter.
        Cd: Discharge coefficient used in the solve; 1 without a meter.
        p0: Stagnation pressure, Pa; an input for stagnation inputs, derived
            otherwise.
        T0: Stagnation temperature, K; an input for stagnation inputs,
            derived otherwise.
        rho0: Stagnation mass density, kg/m^3.
        rho0_molar: Stagnation molar density, mol/m^3.
        p1: Static pressure at station 1, Pa; NaN for stagnation inputs.
        T1: Static temperature at station 1, K; NaN for stagnation inputs.
        rho1: Static mass density at station 1, kg/m^3; NaN for
            stagnation inputs.
        rho1_molar: Static molar density at station 1, mol/m^3; NaN for
            stagnation inputs.
        a1: Sound speed at station 1, m/s; NaN for stagnation inputs.
        u1: Approach velocity at station 1, m/s, from continuity with the
            actual mass flow; NaN for stagnation inputs.
        Ma1: Approach Mach number at station 1, from u1 and a1; NaN for
            stagnation inputs.
        p_star: Throat (sonic) static pressure, Pa.
        T_star: Throat (sonic) static temperature, K.
        rho_star: Throat (sonic) static mass density, kg/m^3.
        rho_star_molar: Throat (sonic) static molar density, mol/m^3.
        a_star: Throat (sonic) sound speed, m/s.
        G_star: Ideal throat mass flux, kg/(m^2 s).
        C_star: Critical flow function, dimensionless, defined so that the
            ideal mass flow is A* C* p0 sqrt(M / (R T0)).
        mdot: Actual mass flow Cd (pi d^2 / 4) G*, kg/s; NaN without a
            meter.
        iterations: Newton steps taken by the sonic solve.
        residual_norm: Largest residual magnitude at the returned state;
            NaN if the solve did not reach a finite residual.
        checks: Check flags that were applied (a Checks value).
        sat_margin_K: Saturation margin T - T_dew(p), K: at the throat, or
            at the first checked state (stagnation or station 1) if the
            solve stops there; NaN when the state is supercritical, below
            the triple-point pressure, an ideal gas, or unchecked (the
            SATURATION flag off).
        dlnCstar_dlnp0: Sensitivity d ln C* / d ln p0 (stagnation inputs);
            NaN unless requested.
        dlnCstar_dlnT0: Sensitivity d ln C* / d ln T0 (stagnation inputs);
            NaN unless requested.
        dlnmdot_dlnp0: Sensitivity d ln mdot / d ln p0 (stagnation inputs);
            NaN unless requested.
        dlnmdot_dlnT0: Sensitivity d ln mdot / d ln T0 (stagnation inputs);
            NaN unless requested.
        dlnmdot_dlnp1: Sensitivity d ln mdot / d ln p1 (static inputs); NaN
            unless requested.
        dlnmdot_dlnT1: Sensitivity d ln mdot / d ln T1 (static inputs); NaN
            unless requested.
        dlnmdot_dlnCd: Sensitivity d ln mdot / d ln Cd; NaN unless
            requested.
        dlnmdot_dlnd: Sensitivity d ln mdot / d ln d; NaN unless requested.
        dlnmdot_dlnD: Sensitivity d ln mdot / d ln D; NaN unless requested.
        backend: Name of the property backend.
        backend_version: Version of the property backend.
        fluid_id: Canonical chokedflow fluid identifier.
        message: What status cannot say: where and why a solve failed, or
            a note on a successful one. Empty if there is nothing to add.

    """

    status: Status = Status.NOT_CONVERGED
    mode: Mode | None = None
    # meter
    d: float = NAN  # m, throat diameter
    D: float = NAN  # m, upstream pipe diameter
    beta: float = NAN  # d / D
    Cd: float = NAN  # actual / ideal mass flow
    # stagnation state
    p0: float = NAN  # Pa
    T0: float = NAN  # K
    rho0: float = NAN  # kg/m^3
    rho0_molar: float = NAN  # mol/m^3
    # upstream static state (station 1)
    p1: float = NAN  # Pa
    T1: float = NAN  # K
    rho1: float = NAN  # kg/m^3
    rho1_molar: float = NAN  # mol/m^3
    a1: float = NAN  # m/s
    u1: float = NAN  # m/s, approach velocity
    Ma1: float = NAN  # approach Mach number
    # throat (sonic) state
    p_star: float = NAN  # Pa
    T_star: float = NAN  # K
    rho_star: float = NAN  # kg/m^3
    rho_star_molar: float = NAN  # mol/m^3
    a_star: float = NAN  # m/s
    G_star: float = NAN  # mass flux, kg/(m^2 s)
    C_star: float = NAN  # NIST form: mdot = Cd A* C* p0 sqrt(M/(R T0))
    mdot: float = NAN  # kg/s, Cd (pi d^2 / 4) G*
    # solver diagnostics
    iterations: int = 0
    residual_norm: float = NAN
    checks: Checks = Checks.NONE
    # T - T_dew(p), K, at the throat, or where the solve stopped
    sat_margin_K: float = NAN
    # sensitivities (NaN unless requested)
    dlnCstar_dlnp0: float = NAN
    dlnCstar_dlnT0: float = NAN
    dlnmdot_dlnp0: float = NAN
    dlnmdot_dlnT0: float = NAN
    dlnmdot_dlnp1: float = NAN
    dlnmdot_dlnT1: float = NAN
    dlnmdot_dlnCd: float = NAN
    dlnmdot_dlnd: float = NAN
    dlnmdot_dlnD: float = NAN
    # provenance
    backend: str = ''
    backend_version: str = ''
    fluid_id: str = ''
    message: str = ''

    def to_record(self) -> dict[str, float | int | str | None]:
        """Flatten the result to one row of tabular output.

        Keys are the field names, in field order. Enum fields (status,
        mode, and checks) are written as their member names, which map
        back with Enum[name]. A combination of check flags with no preset
        name is written as its flag names joined with '|' (for example
        'EOS_RANGE|SATURATION'); split on '|' and combine the members with
        | to map it back. Every other value is unchanged; NaN stays NaN.
        The schema version belongs to the file, not the row.

        Returns:
            A new dict of {column_name: value}.

        """
        record: dict[str, float | int | str | None] = {}
        for f in fields(self):
            name: str = f.name
            value: float | int | str | None = getattr(self, name)
            if isinstance(value, Enum):
                record[name] = value.name
            else:
                record[name] = value
        return record

    @property
    def ok(self) -> bool:
        """True if the solve converged and every requested check passed."""
        return self.status == Status.OK
