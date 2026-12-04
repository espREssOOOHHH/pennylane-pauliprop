# M3 forward propagation parity

The SDS applies coefficient and weight truncation to the merged map after each
serialized gate except Identity and GlobalPhase. The Julia reference exporter
records this policy as J-SDS and separately records the output of the pinned
PauliPropagation.jl v0.9.2 native PauliSum path.

| Witness | J-SDS and C++ | Native Julia |
|---|---|---|
| H on wire 0, observable 0.05 X, epsilon 0.1, unbounded weight | Empty map, expectation 0 | Clifford shortcut retains 0.05 Z |
| Same H with max_weight 1 | Empty map, expectation 0 | Empty map, expectation 0 |
| RZ(0.37), observable 0.05 Z, epsilon 0.1 | Empty map, expectation 0 | PauliSum rotation applies the cutoff |
| SX on wire 0, observable 0.05 Y, epsilon 0.1 | PennyLane's lowered RZ/RY/RZ schedule yields an empty map | Native SX Clifford retains -0.05 Z |

All witnesses use the zero basis state. These differences are reproduced with
the pinned runtime. They preserve the documented device contract and define
which Julia path to use for comparable lossy results. An all-I Pauli rotation
is accepted by the pinned PauliSum implementation and applies the cutoff in the
covered case. Other Julia storage backends can take different shortcuts and are
outside this acceptance matrix.

The internal binding requires distinct wire indices in a multiwire generator.
Overwriting a generator factor would silently change the observable evolution.
