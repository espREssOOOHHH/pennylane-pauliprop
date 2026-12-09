# M4 development oracle. Run in the same locked environment as export_fixtures.jl.
using JSON
using Pkg
using PauliPropagation
using SHA
using TOML

const UPSTREAM_COMMIT = "26d7f2d33c0ee986c876727901f7e196b08c55e8"
const DEFAULT_OUTPUT = joinpath(@__DIR__, "..", "..", "tests", "fixtures", "julia", "rewind_v0.9.2.json")
VERSION == v"1.12.7" || error("Use Julia 1.12.7")
pkgversion(PauliPropagation) == v"0.9.2" || error("Unexpected PauliPropagation version")
pkgversion(JSON) == v"0.21.4" || error("Unexpected JSON version")
Threads.nthreads() == 1 || error("Run with JULIA_NUM_THREADS=1")
const PROJECT_PATH = joinpath(@__DIR__, "Project.toml")
const MANIFEST_PATH = joinpath(@__DIR__, "Manifest.toml")
manifest = only(TOML.parsefile(MANIFEST_PATH)["deps"]["PauliPropagation"])
manifest["repo-rev"] == UPSTREAM_COMMIT || error("Unexpected upstream revision")
manifest["repo-url"] == "https://github.com/SparqleSim/PauliPropagation.jl.git" ||
    error("Unexpected upstream source")
installed_tree = bytes2hex(Pkg.GitTools.tree_hash(dirname(dirname(pathof(PauliPropagation)))))
installed_tree == manifest["git-tree-sha1"] || error("Unexpected installed package tree")

rotation(word, wires, angle) = (word, wires, Float64(angle))
clifford(name, wires) = (name, wires, nothing)
symbols(word) = Symbol.(string.(collect(word)))

pauli(width, word, coeff=1.0) = PauliString(width, symbols(word), collect(1:width), coeff)
untruncated(gate, sum; undo=false) =
    propagate(gate, sum; heisenberg=!undo, min_abs_coeff=0.0, max_weight=Inf, thread=false)
frozen(word, wires, angle) = isnothing(angle) ? CliffordGate(Symbol(word), wires .+ 1) :
    PauliRotation(symbols(word), wires .+ 1, angle)

function terms_for_record(sum)
    rows = [(word=inttostring(term, nqubits(sum)), coeff=Float64(coeff))
            for (term, coeff) in sum if coeff != 0.0]
    return sort!(rows; by=row -> row.word)
end

function normalized_step(gate, sum, support, cutoff, weight; undo=false)
    merged = untruncated(frozen(gate...), sum; undo)
    raw = terms_for_record(merged)
    retained = deepcopy(merged)
    truncate!((term, coeff) -> abs(coeff) < cutoff || countweight(term) > weight,
              retained; thread=false)
    rows = terms_for_record(retained)
    kept = Set(row.word for row in rows)
    # Generic-angle images define structural support independently of zero-valued
    # storage keys and cancellations in the actual rotation.
    if cutoff == 0.0
        word, wires, angle = gate
        generic = frozen(word, wires, isnothing(angle) ? nothing : 0.37)
        width = nqubits(sum)
        for source in support
            image = untruncated(generic, PauliSum(pauli(width, source)); undo)
            for (key, coeff) in image
                if coeff != 0.0 && countweight(key) <= weight
                    push!(kept, inttostring(key, width))
                end
            end
        end
    end
    removed = [row.coeff for row in raw if !(row.word in kept)]
    record = (merged=raw, retained=rows, support=sort!(collect(kept)),
              discarded_terms=length(removed),
              discarded_l1=sum_abs(removed), discarded_l2_squared=sum_squares(removed))
    return retained, kept, record
end

sum_abs(values) = sum(abs, values; init=0.0)
sum_squares(values) = sum(abs2, values; init=0.0)

function project!(sum, words)
    width = nqubits(sum)
    truncate!((key, _) -> !(inttostring(key, width) in words), sum; thread=false)
    return sum
end

function normalized_reference(gates, obs, overlap, threshold, weight, slots)
    primal = deepcopy(obs)
    support = Set(row.word for row in terms_for_record(obs))
    trace = []
    masks = Dict{Int, Set{String}}()
    for index in reverse(eachindex(gates))
        before = terms_for_record(primal)
        primal, support, step = normalized_step(gates[index], primal, support, threshold, weight)
        masks[index] = support
        push!(trace, (; gate=index-1, before, step...))
    end
    value = overlap(primal)
    # A shift at one gate is exact with all forward masks held fixed.
    function masked_shift(slot, shift)
        evolved = deepcopy(obs)
        for index in reverse(eachindex(gates))
            word, wires, angle = gates[index]
            shifted = index == slot ? angle + shift : angle
            evolved = project!(untruncated(frozen(word, wires, shifted), evolved), masks[index])
        end
        return overlap(evolved)
    end
    local_gradient = [(masked_shift(slot, pi / 2) - masked_shift(slot, -pi / 2)) / 2
                      for slot in slots]

    width = nqubits(obs)
    dual = PauliSum(width)
    for word in sort!(collect(support))
        seed = pauli(width, word)
        add!(dual, pauli(width, word, overlap(PauliSum(seed))))
    end
    initial_dual = terms_for_record(dual)
    undo_trace = []
    gradient = Float64[]
    for (index, gate) in enumerate(gates)
        word, wires, _ = gate
        component = if index in slots
            plus = untruncated(frozen(word, wires, pi / 2), primal)
            minus = untruncated(frozen(word, wires, -pi / 2), primal)
            derivative = (scalarproduct(dual, plus) - scalarproduct(dual, minus)) / 2
            push!(gradient, derivative)
            derivative
        else
            nothing
        end
        before = terms_for_record(primal)
        primal, support, step = normalized_step(gate, primal, support, threshold, weight; undo=true)
        dual = project!(untruncated(frozen(gate...), dual; undo=true), support)
        push!(undo_trace, (; gate=index-1, before, step..., dual=terms_for_record(dual), component))
    end
    return (; value, local_gradient, gradient, initial_dual, forward_trace=trace, undo_trace)
end

function rewind_case(id, gates, terms; threshold=0.0, weight=nothing, one_bits=Int[],
                     trainable=nothing)
    width = length(first(terms).first)
    obs = PauliSum([pauli(width, word, coeff) for (word, coeff) in terms])
    slots = findall(gate -> !isnothing(gate[3]), gates)
    selected = isnothing(trainable) ? collect(eachindex(slots)) : trainable
    circuit = [isnothing(angle) ? frozen(word, wires, angle) :
               PauliRotation(symbols(word), wires .+ 1) for (word, wires, angle) in gates]
    parameters = Float64[gates[slot][3] for slot in slots]
    overlap(sum) = isempty(one_bits) ? overlapwithzero(sum) :
        overlapwithcomputational(sum, one_bits .+ 1)
    max_weight = something(weight, Inf)
    value, gradient = rewindgradient(circuit, obs, parameters, overlap;
                                     min_abs_coeff=threshold, max_weight, thread=false)
    exact_value = overlap(propagate(circuit, obs, parameters; min_abs_coeff=0.0, thread=false))
    shifted = map(selected) do slot
        plus, minus = copy(parameters), copy(parameters)
        plus[slot] += pi / 2
        minus[slot] -= pi / 2
        (overlap(propagate(circuit, obs, plus; min_abs_coeff=0.0, thread=false)) -
         overlap(propagate(circuit, obs, minus; min_abs_coeff=0.0, thread=false))) / 2
    end
    normalized = normalized_reference(gates, obs, overlap, threshold, max_weight, slots[selected])
    return (id=id, width=width, one_bits=one_bits,
            gates=[(word=word, wires=wires, angle=angle) for (word, wires, angle) in gates],
            terms=[(word=word, coeff=coeff) for (word, coeff) in terms],
            threshold=threshold, weight=weight, trainable=selected .- 1,
            julia_native=(; value, gradient=gradient[selected]),
            sds_normalized=normalized, exact=(value=exact_value, gradient=shifted))
end

cases = [
    rewind_case("zero", [rotation("Y", [0], 0.0)], ["X"=>1.0]),
    rewind_case("half-turn", [rotation("Y", [0], pi / 2)], ["X"=>1.0]),
    rewind_case("cancellation", [rotation("Y", [0], .4), rotation("Y", [0], -.4)], ["X"=>1.0]),
    rewind_case("truncated-zero", [rotation("Y", [0], .4)], ["X"=>1.0]; threshold=.5),
    rewind_case("weight", [rotation("XX", [0, 1], .6)], ["YI"=>.9, "ZI"=>-.8]; weight=1),
    rewind_case("basis-one", [clifford("H", [0]), rotation("X", [0], .29),
                               clifford("CNOT", [0, 1]), rotation("YX", [1, 0], -.34)],
                ["ZZ"=>.7, "ZY"=>-.45, "XX"=>.37]; one_bits=[0]),
]
for depth in (2, 6, 16, 32)
    block = [rotation("Y", [0], .41), rotation("YX", [1, 0], -.37),
             rotation("X", [1], .25), rotation("ZX", [0, 1], .57)]
    gates = [block[mod1(i, length(block))] for i in 1:depth]
    push!(cases, rewind_case("depth-$depth", gates,
                             ["ZI"=>.7, "IZ"=>-.55, "XY"=>.31, "YY"=>.27]; threshold=.15))
end

sparse = [clifford("H", [0]), rotation("X", [0], .21), clifford("S", [0]),
          rotation("Y", [0], -.32), clifford("S", [0]), rotation("X", [0], .4)]
for (label, cutoff) in (("exact", 0.0), ("cutoff", .13))
    push!(cases, rewind_case("sparse-slots-$label", sparse, ["X"=>.7, "Y"=>.4, "Z"=>-.3];
                            threshold=cutoff, one_bits=[0], trainable=[1, 3]))
end
for weight in (nothing, 1)
    push!(cases, rewind_case("clifford-shortcut-$weight", [clifford("H", [0])],
                            ["X"=>.05]; threshold=.1, weight))
end
push!(cases, rewind_case("undo-loss", [rotation("Y", [0], 1.2)], ["X"=>1.0]; threshold=.5))
push!(cases, rewind_case("combined-crossing", [clifford("H", [63]), rotation("XX", [63,64], .41)],
                        [repeat("I", 64)*"Y"=>1.0]; threshold=.2, weight=1, one_bits=[64]))
for (label, angle) in (("below", prevfloat(pi / 2)), ("above", nextfloat(pi / 2)))
    push!(cases, rewind_case("half-turn-$label", [rotation("Y", [0], angle)], ["X"=>1.0]))
end

payload = (schema=2, julia_version=string(VERSION), upstream_commit=UPSTREAM_COMMIT,
           upstream_version=string(pkgversion(PauliPropagation)),
           upstream_tree=installed_tree, json_version=string(pkgversion(JSON)),
           project_sha256=bytes2hex(sha256(read(PROJECT_PATH))),
           manifest_sha256=bytes2hex(sha256(read(MANIFEST_PATH))),
           exporter_sha256=bytes2hex(sha256(read(@__FILE__))), cases=cases)
open(isempty(ARGS) ? DEFAULT_OUTPUT : only(ARGS), "w") do io
    JSON.print(io, payload, 2)
end
