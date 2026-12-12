"""PennyLane plugin for C++ Pauli propagation."""

from ._channels import CorrelatedXXFlip
from ._core import __version__

__all__ = ["CorrelatedXXFlip", "__version__"]
