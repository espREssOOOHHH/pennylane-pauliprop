# M4 development oracle. Run in the same locked environment as export_fixtures.jl.
using JSON
using PauliPropagation
using SHA
using TOML

const UPSTREAM_COMMIT = "26d7f2d33c0ee986c876727901f7e196b08c55e8"
const DEFAULT_OUTPUT = joinpath(@__DIR__, "..", "..", "tests", "fixtures", "julia", "rewind_v0.9.2.json")
VERSION == v"1.12.7" || error("Use Julia 1.12.7")
pkgversion(PauliPropagation) == v"0.9.2" || error("Unexpected PauliPropagation version")
pkgversion(JSON) == v"0.21.4" || error("Unexpected JSON version")
Threads.nthreads() == 1 || error("Run with JULIA_NUM_THREADS=1")
manifest = only(TOML.parsefile(joinpath(@__DIR__, "Manifest.toml"))["deps"]["PauliPropagation"])
manifest["repo-rev"] == UPSTREAM_COMMIT || error("Unexpected upstream revision")

rotation(word, wires, angle) = (word, wires, Float64(angle))
clifford(name, wires) = (name, wires, nothing)
symbols(word) = Symbol.(string.(collect(word)))

function rewind_case(id, gates, terms; threshold=0.0, weight=nothing, one_bits=Int[])
    width = length(first(terms).first)
    obs = PauliSum([PauliString(width, symbols(word), collect(1:width), coeff)
                    for (word, coeff) in terms])
    circuit = [isnothing(angle) ? CliffordGate(Symbol(word), wires .+ 1) :
               PauliRotation(symbols(word), wires .+ 1) for (word, wires, angle) in gates]
    parameters = Float64[angle for (_, _, angle) in gates if !isnothing(angle)]
    overlap(sum) = isempty(one_bits) ? overlapwithzero(sum) :
        overlapwithcomputational(sum, one_bits .+ 1)
    value, gradient = rewindgradient(circuit, obs, parameters, overlap;
                                     min_abs_coeff=threshold, max_weight=something(weight, Inf),
                                     thread=false)
    shifted = map(eachindex(parameters)) do slot
        plus, minus = copy(parameters), copy(parameters)
        plus[slot] += pi / 2
        minus[slot] -= pi / 2
        (overlap(propagate(circuit, obs, plus; min_abs_coeff=0.0, thread=false)) -
         overlap(propagate(circuit, obs, minus; min_abs_coeff=0.0, thread=false))) / 2
    end
    return (id=id, width=width, one_bits=one_bits,
            gates=[(word=word, wires=wires, angle=angle) for (word, wires, angle) in gates],
            terms=[(word=word, coeff=coeff) for (word, coeff) in terms],
            threshold=threshold, weight=weight, value=value, gradient=gradient,
            exact_parameter_shift=shifted)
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

payload = (schema=1, julia_version=string(VERSION), upstream_commit=UPSTREAM_COMMIT,
           upstream_version=string(pkgversion(PauliPropagation)),
           exporter_sha256=bytes2hex(sha256(read(@__FILE__))), cases=cases)
open(isempty(ARGS) ? DEFAULT_OUTPUT : only(ARGS), "w") do io
    JSON.print(io, payload, 2)
end
