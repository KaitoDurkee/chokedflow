"""Result record. Fixed fields only; NaN for anything not computed.

Densities are molar (mol/m^3), matching the kernel. to_record() defines the
flat output schema used by CSV/JSON writers. Field names are public API:
version the schema when they change.
"""

from dataclasses import dataclass

from chokedflow.status import CheckLevel, Status

SCHEMA_VERSION = 1
NAN = float('nan')


@dataclass(slots=True)
class Result:
    status: Status = Status.NOT_CONVERGED
    mode: int = 0
    # stagnation state
    p0: float = NAN           # Pa
    T0: float = NAN           # K
    rho0: float = NAN         # mol/m^3
    # throat (sonic) state
    T_star: float = NAN       # K
    rho_star: float = NAN     # mol/m^3
    p_star: float = NAN       # Pa
    a_star: float = NAN       # m/s
    G_star: float = NAN       # mass flux, kg/(m^2 s)
    C_star: float = NAN       # NIST form: mdot = Cd A* C* p0 sqrt(M/(R T0))
    # solver diagnostics
    iterations: int = 0
    residual_norm: float = NAN
    checks: CheckLevel = CheckLevel.NONE
    sat_margin_K: float = NAN      # T* - T_sat(p*), NaN if not checked/supercritical
    # sensitivities (NaN unless requested)
    dlnCstar_dlnp0: float = NAN
    dlnCstar_dlnT0: float = NAN
    # provenance
    backend: str = ''
    backend_version: str = ''
    fluid_id: str = ''
    message: str = ''

    def to_record(self) -> dict:
        """Flatten to {column_name: value} in schema order."""
        raise NotImplementedError

    @property
    def ok(self) -> bool:
        return self.status == Status.OK
