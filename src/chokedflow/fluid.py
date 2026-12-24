"""Fluid handle (facade): pairs a fluid id and composition with a constructed backend.

Build once, reuse for every solve. Holds the cached constants and z.
"""

from collections.abc import Sequence

from chokedflow.backends.protocol import Backend, FluidConstants

DEFAULT_BACKEND = 'coolprop'


class Fluid:
    def __init__(
        self,
        fluid_id: str,
        backend: str = DEFAULT_BACKEND,
        z: Sequence[float] = (1.0,),
        **backend_kwargs,
    ) -> None:
        """Construct the named backend for fluid_id and cache its constants.

        z is the mole-fraction vector (pure fluid: (1.0,)). Raises ValueError
        for unknown fluids or backends (facade layer may raise).
        """
        self.fluid_id = fluid_id
        self.z = tuple(z)
        self.backend: Backend
        self.constants: FluidConstants
        raise NotImplementedError

    def __repr__(self) -> str:
        return f'Fluid({self.fluid_id!r}, backend={self.backend.name!r})'
