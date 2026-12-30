"""Benchmark: chokedflow static mode against the CoolProp brute force.

Draws random static-input cases (fluid, p1, T1, beta, Cd) with a fixed
seed, times chokedflow and the brute-force reference (_brute_force_static
in tests/test_coolprop.py) on each, checks that they agree, and reports
the speedup statistics.

Every timing choice favors the brute force, so the reported speedup is a
lower bound:

- chokedflow: each timed run starts from nothing. It builds a new Fluid
  (name resolution, CoolProp state, and fluid constants), then calls
  solve() with no starting guess, the default checks (EOS range and
  saturation margin at station 1, the throat, and the stagnation state),
  and sensitivities turned on. The case time is the slowest of the
  repeats.
- Brute force: computes only p0, T0, C*, and u1, with no checks and no
  sensitivities. The case time is the fastest of the repeats.

Run from the repository root:

    python benchmarks/bench_static.py              # 100 cases, ~7 min
    python benchmarks/bench_static.py --cases 300
    python benchmarks/bench_static.py --brute-repeats 3   # faster run

Lowering --brute-repeats only makes the brute force look slower, so the
default of 30 is the most favorable to it.
"""

import argparse
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))

from chokedflow import Fluid, solve  # noqa: E402
from chokedflow.inputs import Meter, StaticInput  # noqa: E402
from chokedflow.options import SolverOptions  # noqa: E402
from chokedflow.status import Status  # noqa: E402
from test_coolprop import _brute_force_static  # noqa: E402

# Fixed seed: the date and time this benchmark was set up,
# 2026-12-29 17:48 (US Pacific), as YYYYMMDDhhmm
SEED = 202612291748

# (canonical ID, CoolProp name, p1 range in Pa, T1 range in K): single-phase
# gas states with a single-phase throat for every beta below
FLUIDS = [
    ('air', 'Air', (1.0e5, 2.0e7), (250.0, 450.0)),
    ('argon', 'Argon', (1.0e5, 2.0e7), (250.0, 450.0)),
    ('carbon_dioxide', 'CarbonDioxide', (1.0e5, 3.0e6), (300.0, 450.0)),
    ('helium', 'Helium', (1.0e5, 2.0e7), (250.0, 450.0)),
    ('hydrogen', 'Hydrogen', (1.0e5, 3.0e7), (250.0, 450.0)),
    ('methane', 'Methane', (1.0e5, 2.0e7), (270.0, 450.0)),
    ('nitrogen', 'Nitrogen', (1.0e5, 2.0e7), (250.0, 450.0)),
    ('oxygen', 'Oxygen', (1.0e5, 1.5e7), (250.0, 450.0)),
]
BETA = (0.1, 0.7)
CD = (0.5, 1.0)
D_THROAT = 0.01  # m; the speedup does not depend on it
REPEATS = 30  # timed runs of chokedflow per case
REL_AGREE = 1e-7  # agreement check on p0, T0, and C*
OPTS = SolverOptions(sensitivities=True)


def _cases(n, seed):
    rng = random.Random(seed)
    cases = []
    for _ in range(n):
        fluid_id, cp_name, (p_lo, p_hi), (T_lo, T_hi) = rng.choice(FLUIDS)
        p1 = math.exp(rng.uniform(math.log(p_lo), math.log(p_hi)))
        T1 = rng.uniform(T_lo, T_hi)
        beta = rng.uniform(*BETA)
        Cd = rng.uniform(*CD)
        cases.append((fluid_id, cp_name, p1, T1, beta, Cd))
    return cases


def _time_chokedflow(fluid_id, inp, meter):
    """Slowest of REPEATS cold runs, each building its own Fluid."""
    worst = 0.0
    res = None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        res = solve(Fluid(fluid_id), inp, OPTS, meter=meter)
        worst = max(worst, time.perf_counter() - t0)
    return worst, res


def _time_brute(cp_name, p1, T1, beta, Cd, repeats):
    """Fastest of repeats runs of the brute force."""
    best = math.inf
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = _brute_force_static(cp_name, p1, T1, beta, Cd)
        best = min(best, time.perf_counter() - t0)
    return best, out


def main():
    """Time both solvers on random cases and print the statistics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cases', type=int, default=100)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--brute-repeats', type=int, default=REPEATS)
    args = parser.parse_args()

    speedups, t_cf, t_bf, worst_rel = [], [], [], 0.0
    skipped = 0
    for fluid_id, cp_name, p1, T1, beta, Cd in _cases(args.cases, args.seed):
        meter = Meter(D_THROAT, D_THROAT / beta, Cd)
        inp = StaticInput(p1, T1)
        dt_cf, res = _time_chokedflow(fluid_id, inp, meter)
        if res.status != Status.OK:
            skipped += 1
            print(f'skipped ({res.status.name}): {fluid_id} p1={p1:.4g}')
            continue
        dt_bf, (p0, T0, c_star, _) = _time_brute(
            cp_name, p1, T1, beta, Cd, args.brute_repeats
        )
        rel = max(
            abs(res.p0 / p0 - 1.0),
            abs(res.T0 / T0 - 1.0),
            abs(res.C_star / c_star - 1.0),
        )
        worst_rel = max(worst_rel, rel)
        if rel > REL_AGREE:
            print(f'disagree ({rel:.1e}): {fluid_id} p1={p1:.4g} T1={T1:.1f}')
        t_cf.append(dt_cf)
        t_bf.append(dt_bf)
        speedups.append(dt_bf / dt_cf)

    n = len(speedups)
    s = sorted(speedups)
    p5, p95 = s[int(0.05 * n)], s[int(0.95 * n) - 1]
    print(f'seed {args.seed}; {n} cases timed, {skipped} skipped')
    print(f'chokedflow: slowest of {REPEATS} cold runs per case')
    print(f'brute force: fastest of {args.brute_repeats} runs per case')
    print(f'worst relative difference in p0, T0, C*: {worst_rel:.1e}')
    print(
        f'chokedflow time: median {statistics.median(t_cf) * 1e6:.0f} us, '
        f'max {max(t_cf) * 1e6:.0f} us'
    )
    print(
        f'brute force time: median {statistics.median(t_bf) * 1e3:.0f} ms, '
        f'min {min(t_bf) * 1e3:.0f} ms'
    )
    print('speedup (brute force time / chokedflow time):')
    print(f'  mean      {statistics.fmean(s):8.0f}x')
    print(f'  geo. mean {statistics.geometric_mean(s):8.0f}x')
    print(f'  median    {statistics.median(s):8.0f}x')
    print(f'  best      {s[-1]:8.0f}x')
    print(f'  worst     {s[0]:8.0f}x')
    print(f'  5th-95th  {p5:8.0f}x to {p95:.0f}x')


if __name__ == '__main__':
    main()
