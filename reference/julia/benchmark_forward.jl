# Raw samples for the same lossless 16-wire Hadamard workload as pauliprop_bench.
using PauliPropagation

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

println("backend,input_terms,phase,sample,elapsed_ns,output_terms,expectation")
for count in (2000, 4000, 8000, 16000)
    width = 16
    terms = [PauliString(width, [iszero(index & (1 << wire)) ? :I : :Z
                               for wire in 0:width-1], collect(1:width), 1.0)
             for index in 0:count-1]
    for (phase, samples) in (("first_call", 1), ("warmup", 2), ("steady", 5))
        for sample in 1:samples
            start = time_ns()
            length_out, value = h_workload(terms)
            elapsed = time_ns() - start
            length_out == count && value == count / 2 || error("Hadamard oracle mismatch")
            println(join(("julia_hash", count, phase, sample, elapsed, length_out, value), ','))
        end
    end
end
