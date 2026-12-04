# Development-only oracle: values come from the pinned PauliPropagation package.
using JSON
using PauliPropagation
using SHA
using TOML

const UPSTREAM_COMMIT = "26d7f2d33c0ee986c876727901f7e196b08c55e8"
const ENVIRONMENT_DIR = @__DIR__
const DEFAULT_OUTPUT = normpath(joinpath(@__DIR__, "..", "..", "tests", "fixtures", "julia", "pauliprop_v0.9.2.json"))

VERSION == v"1.12.7" || error("Use Julia 1.12.7 for the committed reference baseline")
pkgversion(PauliPropagation) == v"0.9.2" || error("Unexpected PauliPropagation version")
pkgversion(JSON) == v"0.21.4" || error("Unexpected JSON version")
Threads.nthreads() == 1 || error("Run with JULIA_NUM_THREADS=1")
manifest = TOML.parsefile(joinpath(ENVIRONMENT_DIR, "Manifest.toml"))
reference_entry = only(manifest["deps"]["PauliPropagation"])
get(reference_entry, "repo-rev", nothing) == UPSTREAM_COMMIT || error("Unexpected upstream revision")
get(reference_entry, "repo-url", nothing) == "https://github.com/SparqleSim/PauliPropagation.jl.git" ||
    error("Unexpected upstream source")

function pauli_string(word, coeff=1.0)
    symbols = [Symbol(string(char)) for char in word]
    return PauliString(length(word), symbols, collect(1:length(word)), coeff)
end

# Fixture ordering is explicitly lexicographic in wire-ascending I/X/Y/Z strings.
# Consumers should compare canonical maps, not rely on a backend's traversal order.
function canonical_terms(psum)
    terms = [(word=inttostring(term, nqubits(psum)), coeff=Float64(coeff))
             for (term, coeff) in psum if coeff != 0.0]
    return sort!(terms; by=term -> term.word)
end

function algebra_fixture()
    result = []
    for lhs in "IXYZ", rhs in "IXYZ"
        left = pauli_string(string(lhs))
        right = pauli_string(string(rhs))
        product = pauliprod(left, right)
        # Encode phase as an exact exponent k in i^k, matching the C++ Phase enum.
        phases = (1.0 + 0.0im, 0.0 + 1.0im, -1.0 + 0.0im, 0.0 - 1.0im)
        phase = findfirst(==(product.coeff), phases)
        isnothing(phase) && error("Unexpected unit product phase")
        push!(result, (lhs=string(lhs), rhs=string(rhs),
                       product=inttostring(product.term, 1), phase_exponent=phase - 1,
                       commutes=commutes(left, right), weight=countweight(product)))
    end
    return result
end

function boundary_fixture(wires, lower_wire)
    lhs = fill('I', wires)
    rhs = fill('I', wires)
    lhs[lower_wire + 1] = lhs[lower_wire + 2] = 'X'
    rhs[lower_wire + 1] = rhs[lower_wire + 2] = 'Y'
    left = pauli_string(String(lhs))
    right = pauli_string(String(rhs))
    product = pauliprod(left, right)
    return (num_wires=wires, lower_wire=lower_wire, lhs=String(lhs), rhs=String(rhs),
            product=inttostring(product.term, wires),
            phase_real=real(product.coeff), phase_imag=imag(product.coeff),
            commutes=commutes(left, right), weight=countweight(product))
end

rotation(generator, wires, parameter) =
    (name="PauliRot", wires=wires, parameter=Float64(parameter), generator=generator)
clifford(name, wires) = (name=name, wires=wires, parameter=nothing, generator=nothing)
observable(terms) = [(word=word, coeff=coeff) for (word, coeff) in terms]

function julia_gate(gate)
    wires = gate.wires .+ 1
    if gate.name == "PauliRot"
        return PauliRotation(Symbol.(collect(string(c) for c in gate.generator)), wires, gate.parameter)
    elseif gate.name in ("Identity", "GlobalPhase")
        return nothing
    end
    return CliffordGate(Symbol(gate.name), wires)
end

function propagation_fixture(id, n, circuit, contributions, threshold=0.0, weight=nothing;
                             one_bits=Int[], native_circuit=circuit)
    initial = PauliSum([pauli_string(t.word, t.coeff) for t in contributions])
    current = initial
    native = initial
    steps = []
    gates = julia_gate.(circuit)
    native_weight = isnothing(weight) ? Inf : weight
    expectation(sum) = isempty(one_bits) ? overlapwithzero(sum) :
        overlapwithcomputational(sum, one_bits .+ 1)
    for gate_index in reverse(eachindex(circuit))
        gate = gates[gate_index]
        merged = isnothing(gate) ? deepcopy(current) :
            propagate(gate, current; min_abs_coeff=0.0, max_weight=Inf, thread=false)
        current = deepcopy(merged)
        if !isnothing(gate)
            truncate!((term, coeff) -> abs(coeff) < threshold ||
                      countweight(term) > native_weight, current; thread=false)
            native = propagate(gate, native; min_abs_coeff=threshold,
                               max_weight=native_weight, thread=false)
        end
        merged_terms = canonical_terms(merged)
        retained = canonical_terms(current)
        kept_words = Set(t.word for t in retained)
        push!(steps, (circuit_gate_index=gate_index - 1, merged_terms=merged_terms,
                      kept_mask=[t.word in kept_words for t in merged_terms],
                      terms=retained, expectation=expectation(current),
                      lowered_native_terms=canonical_terms(native), lowered_native_expectation=expectation(native)))
    end
    native_gates = filter(!isnothing, julia_gate.(native_circuit))
    direct = isempty(native_gates) ? initial : propagate(native_gates, initial;
        min_abs_coeff=threshold, max_weight=native_weight, thread=false)
    if native_circuit == circuit
        @assert canonical_terms(direct) == canonical_terms(native) id
    end
    return (case_id=id, oracle_semantics="J-SDS", native_backend="PauliSum",
            num_wires=n, one_bits=one_bits, circuit=circuit, native_circuit=native_circuit,
            initial_terms=contributions,
            canonical_initial_terms=canonical_terms(initial), min_abs_coeff=threshold,
            max_weight=weight, steps=steps, final_terms=canonical_terms(current),
            expectation=expectation(current), native_final_terms=canonical_terms(direct),
            native_expectation=expectation(direct))
end

function word_at(n, pairs...)
    letters = fill('I', n)
    for (wire, letter) in pairs
        letters[wire + 1] = letter
    end
    return String(letters)
end

function forward_cases()
    base = [rotation("X", [0], .37), rotation("Y", [1], -.41),
            rotation("Z", [0], .23), clifford("CNOT", [0,1])]
    obs = observable(["ZI"=>1., "IX"=>.5, "ZZ"=>.25, "XI"=>.4])
    cases = NamedTuple[propagation_fixture("original-exact", 2, base, obs),
             propagation_fixture("original-threshold", 2, base, obs, .2)]
    add(id, n, circuit, terms, threshold=0., weight=nothing; one_bits=Int[]) =
        push!(cases, propagation_fixture(id, n, circuit, observable(terms),
                                         threshold, weight; one_bits))
    for (id, gate) in [("clifford-shortcut", clifford("H", [0])),
                       ("clifford-weight", clifford("H", [0])),
                       ("commuting-rotation", rotation("Z", [0], .37)),
                       ("identity", clifford("Identity", Int[])),
                       ("global-phase", clifford("GlobalPhase", Int[])),
                       ("zero-angle", rotation("X", [0], 0.)),
                       ("all-identity-generator", rotation("I", [0], .37))]
        add(id, 1, [gate], [((startswith(id, "clifford") ? "X" : "Z"))=>.05],
            .1, id == "clifford-weight" ? 1 : nothing)
    end
    add("empty-basis", 3, [], ["XII"=>2., "IYI"=>3., "ZII"=>.5, "IIZ"=>-.25,
        "ZIZ"=>.75, "III"=>.2], .8, 0; one_bits=[0,2])
    commuting = ["II"=>.05, "ZI"=>.1, "IZ"=>-.1, "ZZ"=>.4, "XX"=>.03]
    for (mode, threshold, weight) in [("exact", 0., nothing), ("coeff", .1, nothing),
                                       ("weight", 0., 1), ("both", .1, 1), ("zero", .1, 0)]
        add("commuting-mask-$mode", 2, [rotation("ZZ", [0,1], .37)],
            commuting, threshold, weight)
    end
    add("binary-threshold", 3, [rotation("Z", [0], .37)],
        ["ZII"=>.125, "IZI"=>-.125, "IIZ"=>prevfloat(.125), "ZZI"=>-prevfloat(.125),
         "IZZ"=>nextfloat(.125), "ZIZ"=>-nextfloat(.125)], .125, 3)
    add("gate-created-collision", 1, [rotation("Y", [0], pi/4)], ["X"=>.009,"Z"=>.009], .01)
    merge_case = merge_truncate_fixture()
    push!(cases, propagation_fixture("merge-raw-input", 2, [rotation("X", [0], 0.)],
                                     merge_case.contributions, merge_case.min_abs_coeff))
    for name in ("X", "Y", "Z", "H", "S"), letter in "IXYZ"
        add("clifford-$name-$letter", 1, [clifford(name, [0])], [string(letter)=>1.])
    end
    for name in ("CNOT", "CZ", "SWAP"), left in "IXYZ", right in "IXYZ"
        add("clifford-$name-$left$right", 2, [clifford(name, [1,0])],
            [string(left, right)=>1.])
    end
    for generator in ("XX", "YY", "ZZ", "XY", "XYZ", "XIY"), angle in (-.4, 0., pi/2, pi)
        n = length(generator)
        add("rotation-$generator-$angle", n, [rotation(generator, reverse(collect(0:n-1)), angle)],
            [word_at(n, 0=>'Z')=>.75, word_at(n, n-1=>'Y')=>-.25])
    end
    push!(cases, propagation_fixture("sx-lowering-shortcut", 1,
        [rotation("Z", [0], pi/2), rotation("Y", [0], pi/2),
         rotation("Z", [0], -pi/2), clifford("GlobalPhase", [0])],
        observable(["Y"=>.05]), .1; native_circuit=[clifford("SX", [0])]))
    add("weight-decrease", 2, [clifford("CNOT", [0,1])], ["ZZ"=>1.], 0., 1; one_bits=[1])
    add("weight-increase", 2, [clifford("CNOT", [0,1])], ["XI"=>1.], 0., 1)
    add("ordered-xy", 2, [rotation("XY", [1,0], .4)], ["ZI"=>1.])
    add("rotation-fusion-witness", 1, [rotation("Y", [0], pi/4), rotation("Y", [0], -pi/4)],
        ["Z"=>1.], .8)
    add("independent-single", 1, [clifford("Z", [0])], ["Z"=>.006], .01, 1)
    add("merged-measurement", 1, [clifford("Z", [0])], ["Z"=>.006,"Z"=>.006], .01, 1)
    for (n, lo) in [(33,31), (65,63), (129,127), (257,255), (512,447), (512,510)]
        hi = lo + 1
        for weight in (nothing, 1)
            add("wide-rotation-$lo-$weight", n, [rotation("XX", [lo,hi], .4)],
                [word_at(n, hi=>'Z')=>1.], 0., weight; one_bits=[hi])
        end
        add("wide-reversed-cnot-$lo", n, [clifford("CNOT", [hi,lo])],
            [word_at(n, lo=>'Y')=>.75, word_at(n, lo=>'Z')=>1.]; one_bits=[hi])
    end
    for n in (2,4,8,12)
        chain = vcat([rotation("Y", [j], .1+.03*j) for j in 0:n-1],
                     [clifford("CNOT", [j,j+1]) for j in 0:n-2])
        add("all-active-chain-$n", n, chain, [word_at(n, n-1=>'Z')=>1.]; one_bits=[0])
        # Deterministic angle sets exported explicitly so consumers need no shared RNG.
        for seed in (17,43)
            mixed = vcat([rotation("Y", [j], (mod(seed*(j+1),19)-9)*.067) for j in 0:n-1],
                         [clifford("CZ", [j+1,j]) for j in 0:n-2],
                         [rotation(isodd(j) ? "YY" : "XY", [j+1,j],
                                   (mod(seed+j*7,13)-6)*.083) for j in 0:n-2],
                         [clifford("CNOT", [n-1,0])])
            measurements = ([word_at(n, 0=>'Z')=>.7, word_at(n, n-1=>'X')=>-.3],
                            [word_at(n, 0=>'Y', n-1=>'Y')=>.35, word_at(n, n-1=>'Z')=>-.8])
            for (i, terms) in enumerate(measurements)
                for (mode, eps, w) in [("exact", 0., nothing), ("coeff", .07, nothing),
                                       ("weight", 0., 2), ("both", .07, 2)]
                    add("mixed-$n-$seed-$i-$mode", n, mixed, terms, eps, w; one_bits=[0])
                end
            end
        end
    end
    return cases
end

function merge_truncate_fixture()
    contributions = [(word="XI", coeff=0.006), (word="XI", coeff=0.006),
                     (word="YI", coeff=0.01), (word="ZI", coeff=-0.01),
                     (word="IZ", coeff=0.004), (word="IZ", coeff=-0.004)]
    merged = PauliSum([pauli_string(term.word, term.coeff) for term in contributions])
    truncated = deepcopy(merged)
    threshold = 0.01
    truncate!(truncated; min_abs_coeff=threshold, thread=false)
    terms = canonical_terms(merged)
    kept_words = Set(term.word for term in canonical_terms(truncated))
    return (num_wires=2, contributions=contributions, min_abs_coeff=threshold,
            merged_terms=terms, kept_mask=[term.word in kept_words for term in terms],
            terms=canonical_terms(truncated), expectation_zero=overlapwithzero(truncated))
end

function gradient_fixture()
    circuit = [PauliRotation(:Y, 1)]
    observable = PauliSum(pauli_string("X"))
    parameters = [0.0]
    expectation, gradient = rewindgradient(circuit, observable, parameters, overlapwithzero;
                                            min_abs_coeff=0.0, thread=false)
    shifted = [overlapwithzero(propagate(circuit, observable, [shift];
                                        min_abs_coeff=0.0, thread=false))
               for shift in (pi / 2, -pi / 2)]
    @assert expectation == 0.0
    @assert gradient == [1.0]
    return (num_wires=1, circuit=[(name="RY", wires=[0], parameter=0.0)],
            observable=canonical_terms(observable), min_abs_coeff=0.0,
            expectation_zero=expectation, gradient=gradient,
            parameter_shift_gradient=[(shifted[1] - shifted[2]) / 2],
            gradient_source="upstream rewindgradient; independent parameter-shift cross-check")
end

fixture = (
    schema_version=2,
    provenance=(upstream="https://github.com/SparqleSim/PauliPropagation.jl",
                tag="v0.9.2", commit=UPSTREAM_COMMIT, julia_version=string(VERSION),
                json_version=string(pkgversion(JSON)),
                project_sha256=bytes2hex(sha256(read(joinpath(ENVIRONMENT_DIR, "Project.toml")))),
                manifest_sha256=bytes2hex(sha256(read(joinpath(ENVIRONMENT_DIR, "Manifest.toml")))),
                exporter_sha256=bytes2hex(sha256(read(@__FILE__))),
                license="Apache-2.0"),
    conventions=(wire_index_base=0, string_order="ascending internal wire index",
                 picture="Heisenberg U† O U, reverse circuit order",
                 rotation="R_P(theta) = exp(-i theta P / 2)",
                 coefficient_type="Float64", threads=1,
                 canonical_order="lexicographic Pauli string; exact zeros omitted",
                 truncation="merge then remove abs(coeff) < min_abs_coeff"),
    algebra=algebra_fixture(),
    multi_limb_algebra=[boundary_fixture(65, 63), boundary_fixture(129, 127),
                        boundary_fixture(257, 255), boundary_fixture(512, 510)],
    propagation=forward_cases(),
    merge_truncate=merge_truncate_fixture(),
    zero_primal_nonzero_gradient=gradient_fixture(),
)

output = isempty(ARGS) ? DEFAULT_OUTPUT : abspath(only(ARGS))
mkpath(dirname(output))
open(output, "w") do io
    println(io, "{")
    for (key, value) in pairs(fixture)
        print(io, "  ", JSON.json(string(key)), ": ")
        if key == :propagation
            println(io, "[")
            for (index, case) in enumerate(value)
                println(io, "    {")
                for (field, entry) in pairs(case)
                    print(io, "      ", JSON.json(string(field)), ": ")
                    if field == :steps
                        println(io, "[")
                        for (step_index, step) in enumerate(entry)
                            println(io, "        ", JSON.json(step),
                                    step_index == length(entry) ? "" : ",")
                        end
                        print(io, "      ]")
                    else
                        print(io, JSON.json(entry))
                    end
                    println(io, field == last(keys(case)) ? "" : ",")
                end
                println(io, index == length(value) ? "    }" : "    },")
            end
            print(io, "  ]")
        else
            JSON.print(io, value, 2)
        end
        println(io, key == last(keys(fixture)) ? "" : ",")
    end
    println(io, "}")
end
println(output)
