"""Fixed sweep of supply states for regression tests, and its snapshot.

The grid covers every CoolProp fluid over its whole equation-of-state
range: for each fluid, N x N states with T and p log-spaced at the
midpoints of N equal intervals, T from T_min to T_max and p from
max(1 kPa, p_triple) to p_max. Every state is run in both input modes
with the default options: stagnation inputs (p0, T0) = (p, T), and static
inputs (p1, T1) = (p, T) with METER.

The snapshot (SNAPSHOT) records, for each state, its inputs (exact,
written with repr) and, for each mode, the status, the number of Newton
steps, and C* (12 significant digits; nan when not computed). Rows are in
grid order. Lines starting with '#' are comments; the first other line is
the column header.

Regenerate the snapshot only on purpose, when a change is meant to alter
results, and review the diff of the file in the pull request:

    python tests/sweep_grid.py
"""

import csv
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from chokedflow.backends.coolprop import CoolPropBackend
from chokedflow.backends.fluid_names import FLUID_IDS
from chokedflow.backends.protocol import Backend
from chokedflow.inputs import Meter, StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers import stagnation, static

N = 40  # grid points per axis, per fluid
P_FLOOR = 1.0e3  # Pa, lowest grid pressure unless p_triple is higher
METER = Meter(d=0.006, D=0.01, Cd=0.98)  # static inputs: beta = 0.6
OPTS = SolverOptions()
PURE = (1.0,)
SNAPSHOT = Path(__file__).parent / 'data' / 'sweep_snapshot.csv'
COLUMNS = (
    'fluid_id',
    'p',
    'T',
    'stagnation_status',
    'stagnation_iterations',
    'stagnation_C_star',
    'static_status',
    'static_iterations',
    'static_C_star',
)


@dataclass(frozen=True, slots=True)
class Row:
    """One snapshot row: a supply state and its recorded outcomes."""

    fluid_id: str
    p: float  # Pa
    T: float  # K
    stagnation_status: str
    stagnation_iterations: int
    stagnation_C_star: float
    static_status: str
    static_iterations: int
    static_C_star: float


def grid_states() -> Iterator[tuple[str, float, float]]:
    """Yield (fluid_id, p, T) for every grid state, in grid order."""
    for fluid_id in FLUID_IDS:
        c = CoolPropBackend(fluid_id).constants()
        p_lo = P_FLOOR
        if math.isfinite(c.p_triple) and c.p_triple > p_lo:
            p_lo = c.p_triple
        for i in range(N):
            T = c.T_min * (c.T_max / c.T_min) ** ((i + 0.5) / N)
            for j in range(N):
                p = p_lo * (c.p_max / p_lo) ** ((j + 0.5) / N)
                yield (fluid_id, p, T)


def run_both(backend: Backend, p: float, T: float) -> tuple[Result, Result]:
    """Run one supply state in both modes: (stagnation, static) results."""
    res0 = stagnation.run(backend, StagnationInput(p, T), PURE, OPTS)
    res1 = static.run(backend, StaticInput(p, T), PURE, OPTS, meter=METER)
    return (res0, res1)


def read_snapshot(path: Path = SNAPSHOT) -> list[Row]:
    """Read the snapshot rows, in file order."""
    with path.open(newline='') as f:
        lines = (line for line in f if not line.startswith('#'))
        reader = csv.DictReader(lines)
        assert tuple(reader.fieldnames or ()) == COLUMNS
        return [
            Row(
                fluid_id=r['fluid_id'],
                p=float(r['p']),
                T=float(r['T']),
                stagnation_status=r['stagnation_status'],
                stagnation_iterations=int(r['stagnation_iterations']),
                stagnation_C_star=float(r['stagnation_C_star']),
                static_status=r['static_status'],
                static_iterations=int(r['static_iterations']),
                static_C_star=float(r['static_C_star']),
            )
            for r in reader
        ]


def write_snapshot(path: Path = SNAPSHOT) -> int:
    """Run the whole grid and write the snapshot; return the row count."""
    import CoolProp

    backends: dict[str, CoolPropBackend] = {}
    n = 0
    with path.open('w', newline='') as f:
        f.write('# chokedflow sweep snapshot: see tests/sweep_grid.py\n')
        f.write(f'# CoolProp {CoolProp.__version__}; N = {N}; ')
        f.write(f'meter d = {METER.d}, D = {METER.D}, Cd = {METER.Cd}\n')
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(COLUMNS)
        for fluid_id, p, T in grid_states():
            if fluid_id not in backends:
                backends[fluid_id] = CoolPropBackend(fluid_id)
            res0, res1 = run_both(backends[fluid_id], p, T)
            writer.writerow(
                (
                    fluid_id,
                    repr(p),
                    repr(T),
                    res0.status.name,
                    res0.iterations,
                    f'{res0.C_star:.12g}',
                    res1.status.name,
                    res1.iterations,
                    f'{res1.C_star:.12g}',
                )
            )
            n += 1
    return n


if __name__ == '__main__':
    count = write_snapshot()
    print(f'wrote {count} rows to {SNAPSHOT}', file=sys.stderr)
