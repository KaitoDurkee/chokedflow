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

> **Status: early release (0.x).** Stagnation inputs (p0, T0) are supported
> and tested with the CoolProp and ideal-gas backends. Interfaces may still
> change between minor versions before 1.0.

## Features

- Sonic state, throat mass flux, mass flow, and critical flow function from
  upstream stagnation conditions, or from the static pressure and
  temperature in a pipe of finite diameter, with the approach velocity from
  continuity with the actual mass flow
- Real-gas thermodynamics through reduced Helmholtz-energy derivatives,
  following the conventions of NIST and the teqp library (molar basis,
  natural variables T and rho)
- CoolProp backend for air, argon, carbon dioxide, helium, hydrogen, methane,
  nitrogen, nitrous oxide, oxygen, and water; fluids can be named by ID
  (`'carbon_dioxide'`), CoolProp or REFPROP name, or chemical formula
  (`'CO2'`)
- Analytic Jacobians: Newton iterations converge quadratically, with no
  numerical derivatives
- Opt-in sensitivities for uncertainty propagation: d ln C\* with respect
  to ln p0 and ln T0, and d ln mdot with respect to the logarithms of the
  measured pressure and temperature, Cd, and the throat and pipe diameters
- Equation-of-state range and saturation-margin checks at the stagnation and
  throat states, on by default: states outside the EOS limits, at or inside
  the saturation dome, or possibly solid are flagged with explicit status
  codes instead of exceptions in the numerical kernel
- Ideal-gas backend for closed-form checks and teaching

Planned: REFPROP backend, recovery-temperature inputs, discharge-coefficient
models, CSV batch processing, and a command-line interface.

## Installation

Requires Python 3.13 or newer. chokedflow is not yet on PyPI; install it from
the repository:

```bash
git clone https://github.com/KaitoDurkee/chokedflow.git
cd chokedflow
python -m pip install -e ".[coolprop]"
```

For development (tests, linting, pre-commit hooks), see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Example

Critical flow of nitrogen from a 5 MPa, 300 K plenum through a 1 mm throat,
as a real gas and as an ideal gas:

```python
import math

from chokedflow import Fluid, SolverOptions, StagnationInput, solve

inp = StagnationInput(p0=5.0e6, T0=300.0)
real = Fluid('N2')  # CoolProp backend
ideal = Fluid('nitrogen', backend='ideal', M=0.0280134, gamma=1.4)

for fluid in (real, ideal):
    res = solve(fluid, inp)
    print(fluid, res.status.name)
    print(f'  T* = {res.T_star:.2f} K, C* = {res.C_star:.6f}')

    # Ideal mass flow, Cd = 1:  mdot = Cd A* G*
    A_star = math.pi * 1.0e-3**2 / 4
    print(f'  mdot = {A_star * res.G_star * 1e3:.3f} g/s')

# Fluid('nitrogen', backend='coolprop') OK
#   T* = 247.82 K, C* = 0.696457
#   mdot = 9.166 g/s
# Fluid('nitrogen', backend='ideal') OK
#   T* = 250.00 K, C* = 0.684731
#   mdot = 9.011 g/s

res = solve(real, inp, SolverOptions(sensitivities=True))
print(f'{res.dlnCstar_dlnp0:.4f}, {res.dlnCstar_dlnT0:.4f}')
# 0.0163, -0.0671
```

At these conditions the ideal-gas model underestimates the mass flow by 1.7%.
`solve()` never raises for a physical failure: check `res.status`, and
`res.message` for the reason.

## Conventions

- SI units, molar basis: density in mol/m^3, and each equation of state's own
  gas constant R
- C\* is defined so that `mdot = Cd * A_star * C_star * p0 * sqrt(M / (R * T0))`,
  the form used in NIST critical-flow-venturi work
- Kernel functions return a `Status` first and never raise in normal
  operation; failed results are NaN-filled

## Testing

```bash
python -m pytest -rs
```

Tests that need CoolProp are skipped if it is not installed.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and feature requests are
welcome through GitHub issues.

## License

MIT. See [LICENSE](LICENSE).
