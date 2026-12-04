using Test

include("ci_environment.jl")
# Diagnostics only: the complete test selection below is unchanged in CI.
if haskey(ENV, "ACE_TEST_ENVIRONMENT_DIR")
    fingerprint = CITestEnvironment.snapshot(ENV["ACE_TEST_ENVIRONMENT_DIR"])
    @info "Resolved test environment" VERSION Threads.nthreads(:default) fingerprint
    if haskey(ENV, "GITHUB_ENV") && haskey(ENV, "ACE_TEST_CACHE_PREFIX")
        open(ENV["GITHUB_ENV"], "a") do io
            println(io, "ACE_TEST_CACHE_KEY=$(ENV["ACE_TEST_CACHE_PREFIX"])-$fingerprint")
        end
    end
end
include("test_ci_environment.jl")

include("download_fixtures.jl")
ReferenceFixtures.ensure_fixtures()
include("test_fixture_download.jl")

if "fixture_bootstrap" in ARGS
    nothing # The restoration checks above are also part of every full run.
elseif "fixture_consumers" in ARGS
    include("test_core_functionality.jl")
    include("test_input_validation.jl")
elseif "reactant_scalar" in ARGS
    include("test_cubic_b_spline_scalar_reactant.jl")
elseif "bspline_review_host" in ARGS
    # Focused AD compatibility gate, without importing an unrelated compiler
    # backend. The default Pkg.test() path below still runs every extension.
    include("test_bspline_review_regressions.jl")
    include("test_bspline_final_edges.jl")
    include("test_performance_regressions.jl")
elseif "lux_mlp_mooncake" in ARGS
    include("test_lux_mlp_mooncake.jl")
    include("test_lux_mlp_preferences.jl")
elseif "lowlevel_spline_pullbacks" in ARGS
    include("test_lowlevel_spline_pullbacks.jl")
elseif "extension_boundaries" in ARGS
    include("test_extension_boundary_contracts.jl")
elseif "aqua" in ARGS
    include("test_aqua.jl")
elseif "distance_ad_callers" in ARGS
    include("test_distance_ad_callers.jl")
elseif "background_repairs" in ARGS
    include("test_neutrino_lookup.jl")
    include("test_curvature_gradients.jl")
    include("test_distance_ad_callers.jl")
elseif "growth_query_ad" in ARGS
    include("test_growth_query_ad.jl")
elseif "neutrino_hybrid" in ARGS
    include("test_neutrino_hybrid.jl")
elseif "neutrino_lookup" in ARGS
    include("test_neutrino_lookup.jl")
elseif "reactant_akima" in ARGS
    include("test_reactant_akima_edges.jl")
else
# Include all test dependencies at the top level
using JSON
using NPZ
using SimpleChains
using ForwardDiff
using Zygote
using DifferentiationInterface
using Enzyme
import ADTypes: AutoForwardDiff, AutoZygote, AutoMooncake
using Mooncake
using OrdinaryDiffEqTsit5
using LinearAlgebra
using FastGaussQuadrature
using FiniteDifferences
using SciMLSensitivity
using JET
using Aqua
using DataInterpolations
using Reactant
using AbstractCosmologicalEmulators

if "require-jet-012" in ARGS
    @test v"0.12" <= Base.pkgversion(JET) < v"0.13"
end
if "require-datainterpolations-10" in ARGS
    @test v"10" <= Base.pkgversion(DataInterpolations) < v"11"
end

# Focused runs: Pkg.test(test_args=["neutrino_three_mass"]) or ["extensions"]; no args runs everything.
if "dependency_bumps" in ARGS
    include("test_type_stability.jl")
    include("test_cubic_spline.jl")
elseif "background_struct" in ARGS
    const ext = Base.get_extension(AbstractCosmologicalEmulators, :BackgroundCosmologyExt)
    include("test_background_struct_api.jl")
elseif "background" in ARGS
    const ext = Base.get_extension(AbstractCosmologicalEmulators, :BackgroundCosmologyExt)
    using .ext: AbstractCosmology, w0waCDMCosmology, E_z, E_a, r_z, D_z, f_z, dM_z, dA_z, dL_z, S_of_K, D_f_z
    include("test_background.jl")
    include("test_background_struct_api.jl")
    include("test_background_performance.jl")
elseif "official_artifacts" in ARGS
    include("test_official_artifacts.jl")
elseif "growth_prescriptions" in ARGS
    const ext = Base.get_extension(AbstractCosmologicalEmulators, :BackgroundCosmologyExt)
    include("test_growth_prescriptions.jl")
elseif "neutrino_neff" in ARGS
    const ext = Base.get_extension(AbstractCosmologicalEmulators, :BackgroundCosmologyExt)
    include("test_neutrino_neff.jl")
elseif "neutrino_three_mass" in ARGS
    const ext = Base.get_extension(AbstractCosmologicalEmulators, :BackgroundCosmologyExt)
    using .ext: w0waCDMCosmology
    include("test_neutrino_three_mass.jl")
elseif "extensions" in ARGS
    include("test_extensions.jl")
elseif "ci_efficiency" in ARGS
    # Focused validation of test reuse; normal Pkg.test still runs every file.
    include("test_extensions.jl")
    include("test_growth_query_ad.jl")
    include("test_cubic_b_spline_ad.jl")
    include("test_ext_reactant.jl")
    include("test_reactant_shared_cubic.jl")
    include("test_reactant_akima_edges.jl")
else
@testset "AbstractEmulators test" begin
    for file in (
        "test_aqua.jl",
        "test_extensions.jl",
        "test_extension_boundary_contracts.jl",
        "test_neutrino_lookup.jl",
        "test_curvature_gradients.jl",
        "test_growth_query_ad.jl",
        "test_neutrino_hybrid.jl",
        "test_official_artifacts.jl",
        "test_core_functionality.jl",
        "test_type_stability.jl",
        "test_input_validation.jl",
        "test_numerical_safety.jl",
        "test_generic_emulator.jl",
        "test_emulator_autodiff.jl",
        "test_lux_emulator_autodiff.jl",
        "test_lux_mlp_mooncake.jl",
        "test_lux_mlp_preferences.jl",
        "test_akima_interpolation.jl",
        "test_ext_reactant.jl",
        "test_reactant_shared_cubic.jl",
        "test_reactant_akima_edges.jl",
        "test_cubic_spline.jl",
        "test_cubic_spline_ad.jl",
        "test_spline_plans.jl",
        "test_cubic_b_spline_basis.jl",
        "test_cubic_b_spline_solver.jl",
        "test_cubic_b_spline_host_solver.jl",
        "test_cubic_b_spline.jl",
        "test_cubic_b_spline_plan.jl",
        "test_cubic_b_spline_ad.jl",
        "test_cubic_b_spline_plan_pullback.jl",
        "test_bspline_review_regressions.jl",
        "test_bspline_final_edges.jl",
        "test_bspline_review_reactant.jl",
        "test_cubic_b_spline_streamed_geometry.jl",
        "test_threads.jl",
        "test_cubic_b_spline_gaps.jl",
        "test_lowlevel_spline_pullbacks.jl",
        "test_cubic_b_spline_dense_operator.jl",
        "test_cubic_b_spline_one_shot_reactant.jl",
        "test_cubic_b_spline_scalar_reactant.jl",
        "test_cubic_b_spline_affine_reactant.jl",
        "test_cubic_b_spline_abstract_inputs.jl",
        "test_reference_scipy.jl",
        "test_edge_cases.jl",
        "test_chebyshev.jl",
        "test_performance_regressions.jl",
        "test_background_performance.jl",
        "test_distance_ad_callers.jl",
    )
        @info "Starting test file" file
        flush(stderr)
        started = time_ns()
        if "isolate-akima" in ARGS && file == "test_reactant_akima_edges.jl"
            # Run the same assertions once, without inheriting prior compiler state.
            script = joinpath(@__DIR__, file)
            # Keep the child's own test summary visible. Record its exit status
            # in the parent without aborting the remaining test files on failure.
            @test success(pipeline(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $script`; stdout, stderr))
        else
            include(file)
        end
        @info "Finished test file" file seconds=round((time_ns() - started) / 1e9; digits=1)
    end
end
end
end
