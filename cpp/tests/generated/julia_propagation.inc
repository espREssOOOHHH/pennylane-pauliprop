// Generated from tests/fixtures/julia/pauliprop_v0.9.2.json.
// Run scripts/generate_julia_fixture.py --check to verify drift.
const std::vector<JuliaCase> julia_cases{
    {
        Circuit{2, BasisState::zero(2), {PauliRotationOperation{Word::from_string("XI"), 0.37}, PauliRotationOperation{Word::from_string("IY"), -0.41}, PauliRotationOperation{Word::from_string("ZI"), 0.23}, CliffordOperation{CliffordGate::CNOT, {0, 1}}}},
        {term("IX", 0.5), term("XI", 0.4), term("ZI", 1.0), term("ZZ", 0.25)},
        0.0,
        {
            {3, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.4), term("ZI", 1.0)}, {true, true, true, true}, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.4), term("ZI", 1.0)}, 1.25},
            {2, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.38946655800214997), term("YX", -0.09119100941407537), term("ZI", 1.0)}, {true, true, true, true, true}, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.38946655800214997), term("YX", -0.09119100941407537), term("ZI", 1.0)}, 1.25},
            {1, {term("IX", 0.5582127434044083), term("IZ", 0.029975541711939835), term("XX", 0.3571878901344828), term("XZ", -0.15524500295764326), term("YX", -0.08363317358731359), term("YZ", 0.03634958698076576), term("ZI", 1.0)}, {true, true, true, true, true, true, true}, {term("IX", 0.5582127434044083), term("IZ", 0.029975541711939835), term("XX", 0.3571878901344828), term("XZ", -0.15524500295764326), term("YX", -0.08363317358731359), term("YZ", 0.03634958698076576), term("ZI", 1.0)}, 1.0299755417119398},
            {0, {term("IX", 0.5582127434044083), term("IZ", 0.029975541711939835), term("XX", 0.3571878901344828), term("XZ", -0.15524500295764326), term("YI", 0.361615431964962), term("YX", -0.0779734947352688), term("YZ", 0.03388971394365301), term("ZI", 0.9323273456060345), term("ZX", 0.030243046193377053), term("ZZ", -0.013144571597797569)}, {true, true, true, true, true, true, true, true, true, true}, {term("IX", 0.5582127434044083), term("IZ", 0.029975541711939835), term("XX", 0.3571878901344828), term("XZ", -0.15524500295764326), term("YI", 0.361615431964962), term("YX", -0.0779734947352688), term("YZ", 0.03388971394365301), term("ZI", 0.9323273456060345), term("ZX", 0.030243046193377053), term("ZZ", -0.013144571597797569)}, 0.9491583157201767},
        },
        {term("IX", 0.5582127434044083), term("IZ", 0.029975541711939835), term("XX", 0.3571878901344828), term("XZ", -0.15524500295764326), term("YI", 0.361615431964962), term("YX", -0.0779734947352688), term("YZ", 0.03388971394365301), term("ZI", 0.9323273456060345), term("ZX", 0.030243046193377053), term("ZZ", -0.013144571597797569)},
        0.9491583157201767,
    },
    {
        Circuit{2, BasisState::zero(2), {PauliRotationOperation{Word::from_string("XI"), 0.37}, PauliRotationOperation{Word::from_string("IY"), -0.41}, PauliRotationOperation{Word::from_string("ZI"), 0.23}, CliffordOperation{CliffordGate::CNOT, {0, 1}}}},
        {term("IX", 0.5), term("XI", 0.4), term("ZI", 1.0), term("ZZ", 0.25)},
        0.2,
        {
            {3, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.4), term("ZI", 1.0)}, {true, true, true, true}, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.4), term("ZI", 1.0)}, 1.25},
            {2, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.38946655800214997), term("YX", -0.09119100941407537), term("ZI", 1.0)}, {true, true, true, false, true}, {term("IX", 0.5), term("IZ", 0.25), term("XX", 0.38946655800214997), term("ZI", 1.0)}, 1.25},
            {1, {term("IX", 0.5582127434044083), term("IZ", 0.029975541711939835), term("XX", 0.3571878901344828), term("XZ", -0.15524500295764326), term("ZI", 1.0)}, {true, false, true, false, true}, {term("IX", 0.5582127434044083), term("XX", 0.3571878901344828), term("ZI", 1.0)}, 1.0},
            {0, {term("IX", 0.5582127434044083), term("XX", 0.3571878901344828), term("YI", 0.361615431964962), term("ZI", 0.9323273456060345)}, {true, true, true, true}, {term("IX", 0.5582127434044083), term("XX", 0.3571878901344828), term("YI", 0.361615431964962), term("ZI", 0.9323273456060345)}, 0.9323273456060345},
        },
        {term("IX", 0.5582127434044083), term("XX", 0.3571878901344828), term("YI", 0.361615431964962), term("ZI", 0.9323273456060345)},
        0.9323273456060345,
    },
};
