using AbstractCosmologicalEmulators, Enzyme, ForwardDiff, Reactant, Test

@testset "Reactant natural cubic with shared dynamic queries" begin
    Reactant.set_default_backend("cpu")
    ext = Base.get_extension(AbstractCosmologicalEmulators, :ExtReactant)
    t = [0.0, 0.1, 0.25, 0.4, 0.55, 0.81, 1.0]
    q = [-0.1, 0.0, prevfloat(t[3]), t[3], nextfloat(t[3]), t[5], 1.0, 1.1]
    U = hcat(sin.(t), t.^2, cos.(3 .* t))
    tR, qR, UR = Reactant.to_rarray.((t, q, U))
    W = reshape(sin.(1.0:(3 * length(q))), :, 3)
    WR = Reactant.to_rarray(W)
    interp = cubic_spline_interpolation
    lookup = ext._interval_indices
    indices = Reactant.@compile sync=true donated_args=:none lookup(tR, qR)
    forward = Reactant.@compile sync=true donated_args=:none interp(UR, tR, qR)
    loss(U, t, q, W) = sum(cubic_spline_interpolation(U, t, q) .* W)
    pull(U, t, q, W) = Enzyme.gradient(Enzyme.Reverse, loss, U, Enzyme.Const(t), q, Enzyme.Const(W))
    reverse_call = Reactant.@compile sync=true donated_args=:none pull(UR, tR, qR, WR)
    reference(u, x) = hcat((interp(v, t, x) for v in eachcol(u))...)
    for (u, x) in ((U, q), (reverse(U; dims=1), reverse(q) .+ 0.07), (U, q))
        uR, xR = Reactant.to_rarray.((u, x))
        @test Array(indices(tR, xR)) == clamp.(searchsortedlast.(Ref(t), x), 1, length(t)-1)
        @test Array(forward(uR, tR, xR)) ≈ reference(u, x) atol=1e-11
        gu, _, gx, _ = reverse_call(uR, tR, xR, WR)
        du = ForwardDiff.gradient(v -> sum(reference(reshape(v, size(u)), x) .* W), vec(u))
        dx = ForwardDiff.gradient(v -> sum(reference(u, v) .* W), x)
        @test Array(gu) ≈ reshape(du, size(u)) atol=1e-9
        @test Array(gx) ≈ dx atol=1e-9
    end
end
