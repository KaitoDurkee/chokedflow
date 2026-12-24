"""Fluid handle: a fluid, its composition and a constructed backend.

This is part of the Pythonic facade. Build a Fluid once and reuse it for
every solve: it holds the backend instance, the cached fluid constants and
the composition z, so repeated solves pay no setup cost.
"""

from collections.abc import Sequence

from chokedflow.backends.protocol import Backend, FluidConstants

DEFAULT_BACKEND: str = 'coolprop'


class Fluid:
    """A fluid paired with the property backend that evaluates it.

    Attributes:
        fluid_id: Canonical chokedflow fluid identifier, e.g. 'methane'.
        z: Mole fractions, as a tuple; (1.0,) for a pure fluid.
        backend: The constructed property backend.
        constants: Fixed fluid constants, cached from the backend.

    """

    def __init__(
        self,
        fluid_id: str,
        backend: str = DEFAULT_BACKEND,
        z: Sequence[float] = (1.0,),
        **backend_kwargs,
    ) -> None:
        """Construct the named backend for fluid_id and cache its constants.

        Construction is setup, not kernel code, so failures raise.

        Args:
            fluid_id: Canonical chokedflow fluid identifier, e.g. 'methane'.
            backend: Name of the property backend: 'coolprop' (default) or
                'ideal'.
            z: Mole fractions; (1.0,) for a pure fluid.
            **backend_kwargs: Passed to the backend's constructor, e.g. M
                and gamma for the ideal-gas backend.

        Raises:
            ValueError: If the fluid or backend name is unknown.

        """
        self.fluid_id = fluid_id
        self.z = tuple(z)
        self.backend: Backend
        self.constants: FluidConstants
        raise NotImplementedError

    def __repr__(self) -> str:
        """Return a short description naming the fluid and backend."""
        return f'Fluid({self.fluid_id!r}, backend={self.backend.name!r})'
