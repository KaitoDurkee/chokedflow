# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `Backend.viscosity`: the dynamic viscosity at (T, rho), from CoolProp,
  or a constant `mu` given to the ideal-gas backend; `Status.NO_VISCOSITY`
  where no viscosity model exists (the ideal-gas backend without `mu`, and
  nitrous oxide in CoolProp)

### Fixed

- The ideal-gas backend's `saturation_pressure` and
  `saturation_temperature` return `INVALID_INPUT` for a temperature or
  pressure that is not finite and positive, as the backend protocol
  requires, instead of `NO_SATURATION`

## [0.2.0] - 2027-01-01

### Added

- Saturation-margin check at the measured upstream state and the throat
  (`Checks.SATURATION`, on by default), reported in `Result.sat_margin_K`;
  states at or inside the saturation dome, or possibly solid below the
  triple-point pressure, are flagged `TWO_PHASE`
- `Backend.saturation_temperature`, and `T_triple` and `p_triple` in
  `FluidConstants`
- `solvers.sonic.sonic_response`: the implicit-function step shared by the
  sensitivities of every input mode
- `validation.check_state`: the enabled checks of one state, with a note
  for each failed check
- Compressed-liquid check (`Checks.COMPRESSED_LIQUID`, on by default):
  liquid-like states (T < T_c and p >= p_c), which the single-phase gas
  flow model does not describe, are flagged with the new status
  `Status.COMPRESSED_LIQUID`. A supply state stops before solving; the
  throat and the derived stagnation state are flagged with their values
  kept. A convention for pure and pseudo-pure fluids
- `validation.check_compressed_liquid`
- `Status.THERMALLY_UNSTABLE`: a state with c_v <= 0 (C <= 0) was
  encountered
- Static inputs (`StaticInput`: p1, T1 at the upstream pressure tap),
  solved with the approach velocity from continuity with the actual mass
  flow; the stagnation state (`p0`, `T0`, `rho0`) and C* are derived from
  it, and the station 1 state is recorded in `Result.p1`, `T1`, `rho1`, and
  `u1`
- `Result.mdot`, the actual mass flow Cd (pi d^2 / 4) G*, for every input
  mode when a meter is given
- Sensitivities of ln mdot (`Result.dlnmdot_dln*`) with respect to the
  measured pressure and temperature, Cd, d, and D
- `states.state_from_hs`: the state from enthalpy and entropy
- `solvers.sonic.reference_response` and `static_initial_guess`: the
  response of a state fixed by (p, T), and the polytropic area-Mach
  starting estimate for static inputs
- `Meter` and `StaticInput` exported from the package
- `benchmarks/bench_static.py`: accuracy and speed of the static-input solve
  against an independent CoolProp-only brute force
- The meter (`d`, `D`, `beta`, `Cd`) is recorded in every `Result`
- `Status.NEGATIVE_PRESSURE`: a converged, stable root with p <= 0 (a
  liquid branch under tension)
- `Result.a1` and `Result.Ma1`: the sound speed and approach Mach number
  at station 1
- `py.typed` marker, so type checkers use chokedflow's annotations

### Changed

- The shared solver kernel moved from `solvers/stagnation.py` to
  `solvers/sonic.py`; `residuals`, `jacobian`, and `solve_sonic` accept an
  approach kinetic-energy coefficient `k` (0 for stagnation inputs)
- Every enabled check now runs at the stagnation state, so
  `Result.sat_margin_K` and a note from each failed check are recorded even
  when the state is out of range
- `states.rho_from_pT` renamed to `states.state_from_pT`; it returns the
  derived properties (`Derived`) at the solved density instead of the raw
  Helmholtz groups
- `Meter` takes the throat diameter `d` (required) and the upstream pipe
  diameter `D` (default inf) instead of `beta`, which is now derived as
  d / D; `solve()` and the mode solvers take it as the keyword-only `meter`
- Kernel arguments and return values follow one order: state variables
  as p, T, rho, h, s (those that apply), then the mole fractions `z`, then
  any other inputs. Changed: `solvers.sonic.solve_sonic`,
  `validation.check_state`, `validation.saturation_margin`,
  `validation.crosscheck_max_flux`, and the `run()` entry point of each
  input mode (`z` after the state inputs); `solvers.sonic.residuals`,
  `solve_sonic`, `sonic_response`, and `validation.crosscheck_max_flux`
  (enthalpy before entropy);
  `solvers.sonic.critical_flow_function(R, p0, T0, g_star)`; and
  `solvers.sonic.reference_response`, which now returns
  `(dlnrho, dh_R, dsigma)`
- The sonic-state residuals are ordered (energy, entropy) against the
  unknowns (ln T, ln rho), so `solvers.sonic.residuals` returns the energy
  residual first and `jacobian` returns the energy row first;
  `states.state_from_hs` uses the same order. Results are unchanged to
  rounding (the last bit of a few sensitivities), since the Newton step
  does not depend on the order of the equations
- `CheckLevel` replaced by `Checks`, a set of flags: `EOS_RANGE`,
  `COMPRESSED_LIQUID`, and `SATURATION` turn on one check each and combine
  with `|`; the presets `NONE`, `BASIC` (all three, the default), and
  `FULL` replace the old levels. `SolverOptions.checks` and `Result.checks`
  take a `Checks` value, and `check_state` takes the flags to apply
- `solvers.sonic.initial_guess` renamed
  `stagnation_initial_guess(T0, rho0, d0)`; it now uses a polytropic estimate
  with the real gas's isentropic exponents kappa = W / Z and theta = B / C
  at the stagnation state, instead of the ideal-gas exponent W
  (`static_initial_guess` uses the same estimate at station 1). Exact for
  an ideal gas as before; far fewer Newton steps for dense and
  near-critical real gases
- The output schema version is now 2: mass densities with molar columns
  added (below), `p_star` before `T_star` (the p -> T -> rho order), and
  the new columns `a1` and `Ma1`
- `Result.rho0`, `rho1`, and `rho_star` are now mass densities in kg/m^3,
  with the molar densities in the new `rho0_molar`, `rho1_molar`, and
  `rho_star_molar`; the guess density is in kg/m^3

### Fixed

- README no longer describes the equation-of-state range checks as opt-in;
  they run by default
- `run()` no longer raises `ValueError` when the sonic solve converges to
  an unstable root with W < 0. A converged sonic, stagnation, or station 1
  state must now be stable (Q > 0 and C > 0, so W > 0): unstable roots are
  rejected with `MECHANICALLY_UNSTABLE` or `THERMALLY_UNSTABLE` at every
  check level, where they were previously reported as OK or as a failed
  saturation check
- A sonic root with negative pressure (a liquid branch under tension) is
  rejected with `NEGATIVE_PRESSURE`, where it was previously reported as
  a failed throat saturation check (`INVALID_INPUT`)

## [0.1.0] - 2026-12-25

### Added
- Backend protocol with residual and ideal-gas Helmholtz groups (Bell/teqp
  conventions, molar basis), NaN and zero sentinels
- Calorically perfect ideal-gas backend
- Derived properties and log-derivatives from the Helmholtz groups
  (`groups.derived`, `mechanically_stable`, `NAN_DERIVED`)
- `states.rho_from_pT`: density from pressure and temperature
- Numerical helpers: `clamp`, `limit_step`, `solve_2x2` (Kahan determinant)
- Stagnation-input sonic solver core: `initial_guess`, `residuals`,
  `jacobian`, `solve_sonic`, `critical_flow_function`
- Input records (`StagnationInput`, `StaticInput`, `RecoveryInput`), `Mode`
  enum, and instrument records (`Meter`, `TemperatureProbe`)
- Test suite with ideal-gas, constant-virial, and NaN-injecting test backends
- CI (lint, type checks, and tests on Linux and Windows), pre-commit hooks,
  ruff and mypy configuration, contribution guidelines, and templates
- `solve()` for stagnation inputs (p0, T0): throat state, mass flux, and
  critical flow function C*, with opt-in EOS range checks and warm starts
- `Fluid` facade (ideal-gas and CoolProp backends)
- `Result.to_record()` for flat tabular output
- CoolProp backend: air, argon, carbon dioxide, helium, hydrogen,
  methane, nitrogen, nitrous oxide, oxygen, and water; fluids named by
  canonical ID, CoolProp or REFPROP name, or chemical formula
- Sensitivities d ln C*/d ln p0 and d ln C*/d ln T0 (opt-in via
  `SolverOptions.sensitivities`), from the implicit function theorem

[Unreleased]: https://github.com/KaitoDurkee/chokedflow/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/KaitoDurkee/chokedflow/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/KaitoDurkee/chokedflow/releases/tag/v0.1.0
