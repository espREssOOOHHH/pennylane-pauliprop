"""Fixed noise channels supported by PauliProp."""

import math

import numpy as np
from pennylane import math as qml_math
from pennylane.operation import Channel


def noise_probability(value):
    """Validate a fixed real scalar before crossing the native boundary."""
    value = np.asarray(value)
    if value.ndim != 0 or value.dtype.kind not in "iuf":
        raise ValueError("Noise probability must be a real scalar")
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Noise probability must be finite and in [0, 1]")
    return probability


class CorrelatedXXFlip(Channel):
    """Apply X on both wires with probability p and identity otherwise.

    Two distinct wires and a fixed real probability in [0, 1] are required.
    """

    num_wires = 2
    num_params = 1
    ndim_params = (0,)
    grad_method = None

    def __init__(self, p, wires, id=None):
        # Reject a leading batch dimension before queuing can split the tape.
        if qml_math.ndim(p) != 0:
            raise ValueError("Noise probability must be a real scalar")
        super().__init__(p, wires=wires, id=id)

    @staticmethod
    def compute_kraus_matrices(p):
        probability = noise_probability(p)
        identity = np.eye(4)
        return [math.sqrt(1 - probability) * identity, math.sqrt(probability) * identity[:, ::-1]]
