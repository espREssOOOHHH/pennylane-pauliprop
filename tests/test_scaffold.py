from importlib.metadata import entry_points, version

import pennylane as qml
import pytest
from pennylane_pauliprop import __version__, _core
from pennylane_pauliprop.device import PauliPropagationDevice


def test_package_version() -> None:
    assert __version__ == version("pennylane-pauliprop")


def test_pennylane_plugin_entry_point() -> None:
    plugins = entry_points(group="pennylane.plugins")
    assert any(
        plugin.name == "pauliprop.cpu"
        and plugin.value == "pennylane_pauliprop.device:PauliPropagationDevice"
        for plugin in plugins
    )


def test_device_can_be_constructed() -> None:
    device = PauliPropagationDevice(wires=2)
    assert device.name == "PennyLane Pauli Propagation (CPU)"


def test_native_word_weight() -> None:
    # This calls the compiled core, detecting a stale installed extension.
    assert _core.pauli_word_weight("IXYZI") == 3
    assert _core.pauli_word_weight("I" * 63 + "XY") == 2
    with pytest.raises(ValueError, match="Pauli strings"):
        _core.pauli_word_weight("A")


def test_public_plugin_discovery_and_empty_batch() -> None:
    device = qml.device("pauliprop.cpu", wires=["first", 7])
    assert isinstance(device, PauliPropagationDevice)
    assert list(device.wires) == ["first", 7]
    assert device.execute(()) == ()


@pytest.mark.parametrize(
    "gates,observables,threshold",
    [
        ([("Hadamard", [99], 0.0)], [], 0.0),
        ([("RX", [0], float("nan"))], [], 0.0),
        ([], [], -1.0),
        ([("Identity", [99], 0.0)], [[("Z", 1.0)]], 0.0),
        ([("GlobalPhase", [], float("nan"))], [[("Z", 1.0)]], 0.0),
    ],
)
def test_native_binding_validates_empty_and_noop_inputs(gates, observables, threshold):
    with pytest.raises(ValueError):
        _core.execute_native_with_stats(1, [], gates, observables, threshold, None, None, None)
