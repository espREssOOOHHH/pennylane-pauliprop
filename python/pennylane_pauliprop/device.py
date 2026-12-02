"""PennyLane Device API scaffold for the CPU Pauli propagation backend."""

from pennylane.devices import Device


class PauliPropagationDevice(Device):
    """CPU Pauli propagation device; execution will be added with the core engine."""

    name = "PennyLane Pauli Propagation (CPU)"

    def execute(self, circuits, execution_config=None):
        """Execute a batch of quantum scripts.

        The Device API entry point is present so plugin discovery and packaging can be set up.
        The simulator implementation is not part of this environment scaffold yet.
        """
        del circuits, execution_config
        raise NotImplementedError(
            "The Pauli propagation execution engine has not been implemented."
        )
