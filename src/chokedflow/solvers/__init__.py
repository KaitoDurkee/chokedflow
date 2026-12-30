"""Sonic-state solvers: one module per input mode, plus shared code.

- stagnation, static: the mode solvers, each with a run() entry point.
- sonic: the shared sonic-state kernel (residuals, Jacobian, Newton solve,
  starting estimates, and the implicit-function steps for sensitivities).
- meter: recording the meter and forming the mass flow.
"""
