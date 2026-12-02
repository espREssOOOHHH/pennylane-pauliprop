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

const CIRCUIT = [PauliRotation(:X, 1), PauliRotation(:Y, 2),
                 PauliRotation(:Z, 1), CliffordGate(:CNOT, [1, 2])]
const PARAMETERS = [0.37, -0.41, 0.23]
const GATE_DESCRIPTIONS = [(name="RX", wires=[0], parameter=PARAMETERS[1]),
                           (name="RY", wires=[1], parameter=PARAMETERS[2]),
                           (name="RZ", wires=[0], parameter=PARAMETERS[3]),
                           (name="CNOT", wires=[0, 1], parameter=nothing)]

initial_sum() = PauliSum([pauli_string("ZI"), pauli_string("IX", 0.5),
                          pauli_string("ZZ", 0.25), pauli_string("XI", 0.4)])

function propagation_fixture(threshold)
    current = initial_sum()
    steps = []
    for gate_index in reverse(eachindex(CIRCUIT))
        gate = CIRCUIT[gate_index]
        parameter = GATE_DESCRIPTIONS[gate_index].parameter
        # A one-gate Heisenberg call records U† O U. Truncation is deliberately
        # performed separately so the fixture contains merged pre-truncation terms.
        merged = if isnothing(parameter)
            propagate(gate, current; min_abs_coeff=0.0, thread=false)
        else
            propagate(gate, current, parameter; min_abs_coeff=0.0, thread=false)
        end
        current = deepcopy(merged)
        truncate!(current; min_abs_coeff=threshold, thread=false)
        merged_terms = canonical_terms(merged)
        kept_words = Set(term.word for term in canonical_terms(current))
        push!(steps, (circuit_gate_index=gate_index - 1,
                      merged_terms=merged_terms,
                      kept_mask=[term.word in kept_words for term in merged_terms],
                      terms=canonical_terms(current),
                      expectation_zero=overlapwithzero(current)))
    end
    direct = propagate(CIRCUIT, initial_sum(), PARAMETERS;
                       min_abs_coeff=threshold, thread=false)
    @assert canonical_terms(direct) == canonical_terms(current)
    return (num_wires=2, circuit=GATE_DESCRIPTIONS, parameters=PARAMETERS,
            initial_terms=canonical_terms(initial_sum()), min_abs_coeff=threshold,
            steps=steps, final_terms=canonical_terms(current),
            expectation_zero=overlapwithzero(current))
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
    schema_version=1,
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
    propagation=[propagation_fixture(0.0), propagation_fixture(0.2)],
    merge_truncate=merge_truncate_fixture(),
    zero_primal_nonzero_gradient=gradient_fixture(),
)

output = isempty(ARGS) ? DEFAULT_OUTPUT : abspath(only(ARGS))
mkpath(dirname(output))
open(output, "w") do io
    JSON.print(io, fixture, 2)
end
println(output)
