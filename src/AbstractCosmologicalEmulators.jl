module AbstractCosmologicalEmulators

using Base: @kwdef
using Adapt
using ChainRulesCore
using JSON
using Lux
using NPZ
using SimpleChains
using LinearAlgebra
using FFTW
using ForwardDiff
using ForwardDiff: Dual, value, partials, tagtype, Partials
using Artifacts

export AbstractTrainedEmulators, LuxEmulator, SimpleChainsEmulator, GenericEmulator
export maximin, inv_maximin, run_emulator, get_emulator_description, init_emulator, load_trained_emulator
export to_reactant
export validate_nn_dict_structure, validate_parameter_ranges, validate_layer_structure, safe_dict_access
export akima_interpolation, cubic_spline_interpolation, cubic_b_spline_interpolation
export AkimaSpline, CubicSpline, AkimaSplinePlan, CubicSplinePlan
export CubicBSplineBasis, CubicBSpline, CubicBSplinePlan
export knot_vector, internal_knots, nbasis, bspline_domain, basis_support
export basis_row, basis_stencil, basis_matrix, bspline_basis, bspline_coefficients
export ChebyshevPlan, chebpoints
export prepare_chebyshev_plan, chebyshev_polynomials, chebyshev_decomposition
export set_threads, set_fft_threads

include("core.jl")
include("initialization.jl")
include("utils.jl")
include("neutrino_lookup.jl")
include("growth_queries.jl")
include("threads.jl")
include("chebyshev.jl")
include("cubic_b_spline.jl")
include("chainrules.jl")

const trained_emulators = Dict{String,GenericEmulator}()

function __init__()
    empty!(trained_emulators)

    for geometry in ("mnuw0waCDM", "mnuOkLCDM"), masses in ("onemassiveneutrino", "threedegenerateneutrinos"),
        helium in ("", "_freeYHe"), basis in ("ln10As", "sigma8")
        name = "$(geometry)_$(masses)$(helium)_$(basis)"
        trained_emulators[name] = load_trained_emulator(@artifact_str(name))
    end

    return nothing
end

"""
    to_reactant(emu)

Move emulator weights/state arrays onto the active Reactant device so that
they enter `Reactant.@compile`d functions as traced inputs rather than being
constant-folded into MLIR.

Methods are provided by the `ExtReactant` extension. Load `Reactant` to
activate them.
"""
function to_reactant end

end # module AbstractCosmologicalEmulators
