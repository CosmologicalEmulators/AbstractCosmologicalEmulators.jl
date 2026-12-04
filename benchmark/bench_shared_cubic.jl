# Run this script on both revisions with the same environment and CPU affinity.
using AbstractCosmologicalEmulators, BenchmarkTools, Reactant, Statistics

function three_calls(U, t, q)
    return hcat(ntuple(j -> cubic_spline_interpolation(U[:, j], t, q), 3)...)
end

function bench_shared_cubic()
    Reactant.set_default_backend("cpu")
    t = collect(range(0.01, 0.4; length=69))
    q = repeat(collect(range(0.007, 0.402; length=501)); outer=8)
    U = hcat(sin.(10 .* t), cos.(12 .* t), exp.(-t))
    ref = three_calls(U, t, q)
    d, k, x = Reactant.to_rarray.((U, t, q))
    separate = Reactant.@compile sync=true donated_args=:none three_calls(d, k, x)
    shared = Reactant.@compile sync=true donated_args=:none cubic_spline_interpolation(d, k, x)
    for f in (separate, shared)
        @assert isapprox(Array(f(d,k,x)), ref; rtol=1e-10, atol=1e-11)
    end
    for cases in (((:three, separate), (:matrix, shared)), ((:matrix, shared), (:three, separate)))
        for (name, f) in cases
            trial = @benchmark $f($d, $k, $x) samples=100 evals=1
            println((; name, median_us=median(trial).time/1e3, min_us=minimum(trial).time/1e3))
        end
    end
end

bench_shared_cubic()
