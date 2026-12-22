"""PennyLane plugin for C++ Pauli propagation."""

from ._channels import CorrelatedXXFlip
from ._core import ResourceLimitError, __version__

__all__ = ["CorrelatedXXFlip", "ResourceLimitError", "__version__"]
