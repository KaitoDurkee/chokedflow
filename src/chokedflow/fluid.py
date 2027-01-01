"""Fluid handle: a fluid, its composition, and a constructed backend.

This is part of the Pythonic facade. Build a Fluid once and reuse it for
every solve: it holds the backend instance, the cached fluid constants, and
the composition z, so repeated solves pay no setup cost.
"""

from collections.abc import Sequence
from typing import Any

from chokedflow.backends.protocol import Backend, FluidConstants

DEFAULT_BACKEND: str = 'coolprop'
BACKENDS: tuple[str, ...] = ('coolprop', 'ideal')


class Fluid:
    """A fluid paired with the property backend that evaluates it.

    Attributes:
        fluid_id: Fluid name or formula, e.g. 'methane', 'CH4', or
            'CarbonDioxide'; stored as the backend's canonical ID.
        z: Mole fractions, as a tuple; (1.0,) for a pure fluid.
        backend: The constructed property backend.
        constants: Fixed fluid constants, cached from the backend.

    """

    def __init__(
        self,
        fluid_id: str,
        backend: str = DEFAULT_BACKEND,
        z: Sequence[float] = (1.0,),
        **backend_kwargs: Any,
    ) -> None:
        """Construct the named backend for fluid_id and cache its constants.

        Construction is setup, not kernel code, so failures raise.

        Args:
            fluid_id: Fluid name or formula, e.g. 'methane', 'CH4', or
                'CarbonDioxide'; stored as the backend's canonical ID.
            backend: Name of the property backend: 'coolprop' (default) or
                'ideal', in any case.
            z: Mole fractions; (1.0,) for a pure fluid.
            **backend_kwargs: Passed to the backend's constructor, e.g. M
                and gamma for the ideal-gas backend.

        Raises:
            ValueError: If the backend name is unknown, or the backend
                rejects fluid_id or backend_kwargs.

        """
        backend_key: str = backend.lower()
        if backend_key not in BACKENDS:
            raise ValueError(
                f'backend must be one of {BACKENDS}, got {backend!r}'
            )

        self.backend: Backend
        if backend_key == 'coolprop':
            from chokedflow.backends.coolprop import CoolPropBackend

            self.backend = CoolPropBackend(fluid_id, **backend_kwargs)
        elif backend_key == 'ideal':
            from chokedflow.backends.ideal import IdealGasBackend

            self.backend = IdealGasBackend(fluid_id, **backend_kwargs)
        else:  # every name in BACKENDS must have a branch above
            raise AssertionError(
                f'unreachable: unhandled backend {backend_key!r}'
            )
        self.fluid_id: str = self.backend.fluid_id
        self.z: tuple[float, ...] = tuple(z)
        self.constants: FluidConstants = self.backend.constants()

    def __repr__(self) -> str:
        """Return a short description naming the fluid and backend."""
        return f'Fluid({self.fluid_id!r}, backend={self.backend.name!r})'
