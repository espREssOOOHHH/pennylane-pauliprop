from importlib.metadata import entry_points

from pennylane_pauliprop import __version__
from pennylane_pauliprop.device import PauliPropagationDevice


def test_package_version() -> None:
    assert __version__ == "0.1.0"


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
