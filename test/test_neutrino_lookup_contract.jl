using QuadGK: quadgk

@testset "Neutrino quadrature is initialization-only" begin
    @test isassigned(ext.F_three_mass_interpolant)
    @test isassigned(ext.dFdy_three_mass_interpolant)

    # Guard the source contract as well as the numerical fixtures: direct
    # momentum integration belongs only in the table builders, never in a
    # background, distance, growth or differentiation evaluation.
    function runtime_quadrature_calls(node)
        node isa Expr || return Symbol[]
        if node.head === :function
            signature = first(node.args)
            if signature isa Expr && signature.head === :call &&
                    first(signature.args) in (:_neutrino_momentum_tables, :__init__)
                return Symbol[]
            end
            return reduce(vcat, runtime_quadrature_calls.(node.args[2:end]); init=Symbol[])
        end
        found = Symbol[]
        if node.head === :call && first(node.args) === :_neutrino_momentum_tables
            push!(found, first(node.args))
        end
        for arg in node.args
            append!(found, runtime_quadrature_calls(arg))
        end
        return found
    end
    root = joinpath(@__DIR__, "..", "ext", "BackgroundCosmologyExt")
    for file in ("BackgroundCosmologyExt.jl", "background.jl", "utils.jl", "growth_queries.jl", "rrules.jl")
        @test isempty(runtime_quadrature_calls(Meta.parseall(read(joinpath(root, file), String))))
    end
    # Ensure the guard itself rejects introducing a quadrature call.
    @test runtime_quadrature_calls(:(bad(grid) = _neutrino_momentum_tables(grid))) == [:_neutrino_momentum_tables]
end

@testset "Momentum table knots against adaptive quadrature" begin
    F = ext.F_three_mass_interpolant[]
    dFdy = ext.dFdy_three_mass_interpolant[]
    @test F.t == dFdy.t
    @test iszero(dFdy.u[1])
    # Include the first few positive knots, grid transitions, and the far tail.
    indices = unique(vcat(1:8, 1:37:length(F.t), [2001, 2901, 3351, length(F.t)]))
    for i in indices
        y = F.t[i]
        f = first(quadgk(q -> q^2 * sqrt(q^2 + y^2) / (1 + exp(q)), 0.0, 1.0, Inf; rtol=1e-13))
        df = first(quadgk(q -> q^2 * (y / sqrt(q^2 + y^2)) / (1 + exp(q)), 0.0, 1.0, Inf; rtol=1e-13))
        @test F.u[i] ≈ f rtol=2e-13
        @test dFdy.u[i] ≈ df rtol=2e-13
    end
end
