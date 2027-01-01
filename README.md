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

> **Status: early release (0.x).** Stagnation inputs (p0, T0) and static
> inputs (p1, T1) are supported and tested with the CoolProp and ideal-gas
> backends. Interfaces may still change between minor versions before 1.0.

## Features

- Sonic state, throat mass flux, mass flow, and critical flow function from
  upstream stagnation conditions, or from the static pressure and
  temperature in a pipe of finite diameter, with the approach velocity from
  continuity with the actual mass flow
- Real-gas thermodynamics through reduced Helmholtz-energy derivatives,
  following the conventions of NIST and the teqp library (natural
  variables T and rho, molar basis internally)
- CoolProp backend for air, argon, carbon dioxide, helium, hydrogen, methane,
  nitrogen, nitrous oxide, oxygen, and water; fluids can be named by ID
  (`'carbon_dioxide'`), CoolProp or REFPROP name, or chemical formula
  (`'CO2'`)
- Analytic Jacobians: Newton iterations converge quadratically, with no
  numerical derivatives
- Opt-in sensitivities for uncertainty propagation: d ln C\* with respect
  to ln p0 and ln T0, and d ln mdot with respect to the logarithms of the
  measured pressure and temperature, Cd, and the throat and pipe diameters
- Equation-of-state range, compressed-liquid, and saturation-margin checks
  at the measured upstream state and the throat, and the first two at the
  derived stagnation state for static inputs; on by default and
  selectable one by one. States outside the EOS limits, liquid-like, at or
  inside the saturation dome, or possibly solid below the triple-point
  pressure are flagged with explicit status codes instead of exceptions
  in the numerical kernel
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

## Examples

Critical flow of nitrogen from a 5 MPa, 300 K plenum through a 1 mm throat,
as a real gas and as an ideal gas:

```python
from chokedflow import Fluid, Meter, SolverOptions, StagnationInput, solve

meter = Meter(d=1.0e-3)  # 1 mm throat, Cd = 1
inp = StagnationInput(p0=5.0e6, T0=300.0)
real = Fluid('N2')  # CoolProp backend
ideal = Fluid('nitrogen', backend='ideal', M=0.0280134, gamma=1.4)

for fluid in (real, ideal):
    res = solve(fluid, inp, meter=meter)
    print(fluid, res.status.name)
    print(f'  T* = {res.T_star:.2f} K, C* = {res.C_star:.6f}')
    print(f'  mdot = {res.mdot * 1e3:.3f} g/s')

# Fluid('nitrogen', backend='coolprop') OK
#   T* = 247.82 K, C* = 0.696457
#   mdot = 9.166 g/s
# Fluid('nitrogen', backend='ideal') OK
#   T* = 250.00 K, C* = 0.684731
#   mdot = 9.011 g/s

res = solve(real, inp, SolverOptions(sensitivities=True), meter=meter)
print(f'{res.dlnCstar_dlnp0:.4f}, {res.dlnCstar_dlnT0:.4f}')
# 0.0163, -0.0671
```

At these conditions the ideal-gas model underestimates the mass flow by 1.7%.
`solve()` never raises for a physical failure: check `res.status`, and
`res.message` for the reason.

The same nitrogen measured as a static pressure and temperature at a tap in a
4 mm pipe upstream of the throat, with a discharge coefficient of 0.99. The
approach velocity, and with it the stagnation state, follow from continuity
with the actual mass flow:

```python
from chokedflow import StaticInput

pipe = Meter(d=1.0e-3, D=4.0e-3, Cd=0.99)
opts = SolverOptions(sensitivities=True)
res = solve(real, StaticInput(p1=5.0e6, T1=300.0), opts, meter=pipe)
print(f'p0 = {res.p0 / 1e6:.4f} MPa, T0 = {res.T0:.3f} K')
print(f'u1 = {res.u1:.3f} m/s, mdot = {res.mdot * 1e3:.3f} g/s')
# p0 = 5.0046 MPa, T0 = 300.082 K
# u1 = 12.826 m/s, mdot = 9.081 g/s

# Sensitivity coefficients of ln mdot, for an uncertainty budget
for x in ('p1', 'T1', 'Cd', 'd', 'D'):
    print(x, f'{getattr(res, "dlnmdot_dln" + x):.4f}')
# p1 1.0163
# T1 -0.5671
# Cd 1.0016
# d 2.0032
# D -0.0032
```

Treating the measured static state as the stagnation state here would
underestimate the mass flow by 0.08%.

## Conventions

- SI units. `Result` densities are mass densities in kg/m^3, each followed by
  a `_molar` field in mol/m^3; the kernel works in molar units, with each
  equation of state's own gas constant R
- C\* is defined so that `mdot = Cd * A_star * C_star * p0 * sqrt(M / (R * T0))`,
  the form used in NIST critical-flow-venturi work
- Kernel functions return a `Status` first and never raise in normal
  operation; failed results are NaN-filled

## Performance

Each solve is a few Newton iterations with analytic Jacobians. To check
both accuracy and speed, `benchmarks/bench_static.py` compares the
static-input solve with an independent brute-force reference that uses
CoolProp only: nested one-dimensional searches that maximize the mass flux
along the isentrope and enforce continuity directly. On 100 random cases
(eight gases, 0.1 to 30 MPa, 250 to 450 K, beta from 0.1 to 0.7, and Cd from
0.5 to 1.0) the two agree to within 3e-9 in p0, T0, and C*. Every timing
choice favors the brute force: each chokedflow run builds a new `Fluid` and
includes all checks and the sensitivities, timed as the slowest of 30 runs,
while the brute force is timed as the fastest of 30. Even so, chokedflow was
about 300 to 400 times faster (median), and at least 70 times faster in every
case; a solve takes about half a millisecond.

```bash
python benchmarks/bench_static.py
```

The numbers depend on the machine; the script prints the full statistics.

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
