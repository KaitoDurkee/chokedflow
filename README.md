<p align="center">
  <img src="https://raw.githubusercontent.com/KaitoDurkee/chokedflow/main/docs/assets/social-preview.png"
       alt="chokedflow: real-gas choked flow through critical flow venturis, nozzles, and orifices"
       width="640">
</p>

# chokedflow

Real-gas choked flow through critical flow venturis, nozzles, and orifices.

`chokedflow` computes the sonic (throat) state and the critical flow function
C\* for choked flow of real gases, using a Helmholtz-energy equation of state
throughout. It is intended for flow metering and propellant feed-system work,
where ideal-gas approximations can bias mass flow by several percent at
elevated pressure or low temperature.

> **Status: pre-release (0.x).** The core solver for stagnation inputs works
> and is tested with ideal-gas and model backends. The CoolProp backend and
> the high-level API are in progress; interfaces may change before 0.1.0.

## Features

- Sonic state and critical flow function from upstream stagnation conditions
- Real-gas thermodynamics through reduced Helmholtz-energy derivatives,
  following the conventions of NIST and the teqp library (molar basis,
  natural variables T and rho)
- Analytic Jacobians: Newton iterations converge quadratically, with no
  numerical derivatives
- Explicit status codes instead of exceptions in the numerical kernel
- Ideal-gas backend for closed-form checks and teaching

Planned: CoolProp backend (default), upstream static and recovery-temperature
inputs with finite inlet area, uncertainty sensitivities, discharge-coefficient
models, CSV batch processing, and a command-line interface.

## Installation

Requires Python 3.13 or newer.

```bash
git clone https://github.com/KaitoDurkee/chokedflow.git
cd chokedflow
python -m pip install -e ".[coolprop]"
```

For development (tests, linting, pre-commit hooks):

```bash
python -m pip install -e ".[test,coolprop,dev]"
pre-commit install
```

## Example

Critical flow of nitrogen, treated as an ideal gas, from a 5 MPa, 300 K
plenum through a 1 mm throat:

```python
import math

from chokedflow.backends.ideal import IdealGasBackend
from chokedflow.groups import derived
from chokedflow.options import SolverOptions
from chokedflow.solvers.stagnation import (
    critical_flow_function,
    initial_guess,
    solve_sonic,
)
from chokedflow.states import rho_from_pT

backend = IdealGasBackend('nitrogen', M=0.0280134, gamma=1.4)
R = backend.constants().R
opts = SolverOptions()
z = (1.0,)

# Stagnation state
p0, T0 = 5.0e6, 300.0
status, rho0, Lr, L0, _ = rho_from_pT(backend, R, p0, T0, z, opts)
d0 = derived(Lr, L0, T0, rho0)

# Sonic state
x0 = initial_guess(T0, rho0, d0.W)
status, x, d, n, _ = solve_sonic(backend, z, d0.S, T0 * d0.H, T0, x0, opts)

C_star = critical_flow_function(R, d.g, T0, p0)
print(status.name, f'T* = {math.exp(x[0]):.2f} K, C* = {C_star:.6f}')
# OK T* = 250.00 K, C* = 0.684731

# Ideal mass flow, Cd = 1:  mdot = Cd A* C* p0 sqrt(M / (R T0))
A_star = math.pi * 1.0e-3**2 / 4
mdot = A_star * C_star * p0 * math.sqrt(backend.M / (R * T0))
print(f'mdot = {mdot * 1e3:.3f} g/s')
# mdot = 9.011 g/s
```

This example uses the low-level kernel functions directly. A single
`solve()` call will replace these steps in the high-level API.

## Conventions

- SI units, molar basis: density in mol/m^3, universal gas constant R
- C\* is defined so that `mdot = Cd * A_star * C_star * p0 * sqrt(M / (R * T0))`,
  the form used in NIST critical-flow-venturi work
- Kernel functions return a `Status` first and never raise in normal
  operation; failed results are NaN-filled

## Testing

```bash
python -m pytest -rs
```

Tests that need the CoolProp backend are skipped until it is available.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and feature requests are
welcome through GitHub issues.

## License

MIT. See [LICENSE](LICENSE).
