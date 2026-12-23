"""Step-2 tests: Mode 1 sonic solve."""

import pytest

pytestmark = pytest.mark.skip(reason='skeleton: not implemented yet')


def test_ideal_backend_matches_closed_form_C_star():
    """C* equals sqrt(g)(2/(g+1))^((g+1)/(2(g-1))); converges in one iteration."""


def test_methane_reference_case():
    """CH4, p0 = 10 MPa, T0 = 300 K: T* = 254.2119 K, C* = 0.744134 (CoolProp 8.1 HEOS)."""


def test_low_pressure_limit_approaches_ideal():
    """CoolProp C* -> thermally perfect C*_I as p0 -> 0."""


def test_max_flux_cross_check():
    """C* agrees with max of rho sqrt(2(h0 - h)) along the isentrope."""


def test_jacobian_vs_finite_difference():
    """mode1.jacobian matches central differences of mode1.residuals in (ln T, ln rho)."""


def test_sensitivities_vs_finite_difference():
    """d ln C*/d(ln p0, ln T0) match FD of the full solve."""


def test_johnson_tables():
    """C* within tolerance of Johnson's NASA tables for O2, N2, CH4."""


def test_warm_start_reduces_iterations():
    """A neighboring solution as guess converges in <= 2 iterations."""
