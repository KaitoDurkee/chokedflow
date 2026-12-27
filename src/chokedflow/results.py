"""Result record. Fixed fields only; NaN for anything not computed.

Densities are molar (mol/m^3), matching the kernel. to_record() defines the
flat output schema used by CSV/JSON writers. Field names are public API:
version the schema when they change.
"""

from dataclasses import dataclass, fields
from enum import Enum

from chokedflow.inputs import Mode
from chokedflow.status import CheckLevel, Status

SCHEMA_VERSION = 1
NAN = float('nan')


@dataclass(slots=True)
class Result:
    """Outcome of one solve: inputs, throat state, diagnostics, and provenance.

    Every field has a fixed meaning and units, so a Result maps directly to
    one row of tabular output. Values that were not computed are NaN. A
    failed solve keeps its inputs, check level, and provenance, so every row
    records what was attempted.

    Densities are molar, matching the kernel.

    Attributes:
        status: Outcome of the solve. OK only if the solve converged and
            every requested check passed.
        mode: Input mode that produced this result.
        p0: Stagnation pressure, Pa.
        T0: Stagnation temperature, K.
        rho0: Stagnation molar density, mol/m^3.
        T_star: Throat (sonic) temperature, K.
        rho_star: Throat molar density, mol/m^3.
        p_star: Throat pressure, Pa.
        a_star: Throat sound speed, m/s.
        G_star: Throat mass flux, kg/(m^2 s).
        C_star: Critical flow function, dimensionless, defined so that the
            ideal mass flow is A* C* p0 sqrt(M / (R T0)).
        iterations: Newton steps taken by the sonic solve.
        residual_norm: Largest residual magnitude at the returned state;
            NaN if the solve did not reach a finite residual.
        checks: Validation level that was applied.
        sat_margin_K: T* - T_dew(p*), or T0 - T_dew(p0) if the solve
            stops at the stagnation state checks, in K; NaN when the state
            is supercritical, below the triple-point pressure, an
            ideal gas, or unchecked (CheckLevel.NONE).
        dlnCstar_dlnp0: Sensitivity d ln C* / d ln p0; NaN unless
            requested.
        dlnCstar_dlnT0: Sensitivity d ln C* / d ln T0; NaN unless
            requested.
        backend: Name of the property backend.
        backend_version: Version of the property backend.
        fluid_id: Canonical chokedflow fluid identifier.
        message: What status cannot say: where and why a solve failed, or
            a note on a successful one. Empty if there is nothing to add.

    """

    status: Status = Status.NOT_CONVERGED
    mode: Mode | None = None
    # stagnation state
    p0: float = NAN  # Pa
    T0: float = NAN  # K
    rho0: float = NAN  # mol/m^3
    # throat (sonic) state
    T_star: float = NAN  # K
    rho_star: float = NAN  # mol/m^3
    p_star: float = NAN  # Pa
    a_star: float = NAN  # m/s
    G_star: float = NAN  # mass flux, kg/(m^2 s)
    C_star: float = NAN  # NIST form: mdot = Cd A* C* p0 sqrt(M/(R T0))
    # solver diagnostics
    iterations: int = 0
    residual_norm: float = NAN
    checks: CheckLevel = CheckLevel.NONE
    # T* - T_sat(p*), K; NaN if not checked or supercritical
    sat_margin_K: float = NAN
    # sensitivities (NaN unless requested)
    dlnCstar_dlnp0: float = NAN
    dlnCstar_dlnT0: float = NAN
    # provenance
    backend: str = ''
    backend_version: str = ''
    fluid_id: str = ''
    message: str = ''

    def to_record(self) -> dict[str, float | int | str | None]:
        """Flatten the result to one row of tabular output.

        Keys are the field names, in field order. Enum fields (status,
        mode, and checks) are written as their member names, which map
        back with Enum[name]. Every other value is unchanged; NaN stays
        NaN. The schema version belongs to the file, not the row.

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
