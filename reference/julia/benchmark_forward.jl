# Raw samples for the same lossless 16-wire Hadamard workload as pauliprop_bench.
using PauliPropagation
using Statistics: median

VERSION == v"1.12.7" || error("Use Julia 1.12.7")
pkgversion(PauliPropagation) == v"0.9.2" || error("Use the pinned PauliPropagation revision")
Threads.nthreads() == 1 || error("Run with JULIA_NUM_THREADS=1")

function h_workload(input)
    observable = PauliSum(input)
    result = propagate(CliffordGate(:H, 1), observable; min_abs_coeff=0.0, thread=false)
    # Materialize the canonical output as the C++ native benchmark does.
    snapshot = sort!(collect(result); by=first)
    return length(snapshot), overlapwithzero(result)
end

println("backend,limbs,input_terms,phase,sample,elapsed_ns,output_terms,expectation,steady_median_ns,steady_mad_ns")
for count in (2000, 4000, 8000, 16000)
    width = 16
    terms = [PauliString(width, [iszero(index & (1 << wire)) ? :I : :Z
                               for wire in 0:width-1], collect(1:width), 1.0)
             for index in 0:count-1]
    phases = ("first_call", "warmup", "warmup", "steady", "steady", "steady", "steady", "steady")
    durations = Int[]
    for _ in phases
        start = time_ns()
        length_out, value = h_workload(terms)
        elapsed = time_ns() - start
        length_out == count && value == count / 2 || error("Hadamard oracle mismatch")
        push!(durations, elapsed)
    end
    steady = durations[4:end]
    center = median(steady)
    mad = median(abs.(steady .- center))
    for (index, (phase, elapsed)) in enumerate(zip(phases, durations))
        println(join(("julia_hash", "", count, phase, index - 1, elapsed, count,
                      count / 2, center, mad), ','))
    end
end
