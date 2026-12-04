using Test, Reactant, AbstractCosmologicalEmulators

@testset "Published scalar emulator registry" begin
    registry = AbstractCosmologicalEmulators.trained_emulators
    @test length(registry) == 16
    for (geometry, cosmo) in (("flat", "mnuw0waCDM"), ("curved", "mnuOkLCDM")),
        (masses, nu) in (("single", "onemassiveneutrino"), ("degenerate", "threedegenerateneutrinos")),
        (he, suffix) in (("default", ""), ("free", "_freeYHe"))
        pair = "$(cosmo)_$(nu)$(suffix)_"
        input = [0.7, 3.044, 0.965, 67.0, 0.0224, 0.12]
        append!(input, geometry == "flat" ? [-1.0, 0.0, 3.044] : [0.0, 3.044])
        he == "free" && push!(input, 0.245)
        masses == "degenerate" && push!(input, 0.12)
        for basis in ("ln10As", "sigma8")
            model = registry[pair * basis]
            description = model.TrainedEmulator.Description["emulator_description"]
            @test description["amplitude_basis"] == (basis == "sigma8" ? "sigma8_m_0" : basis)
            @test description["variant"] == "$(masses)_$(he)"
            @test description["neutrino_prescription"] == "hybrid"
            y = run_emulator(input, model)
            @test length(y) == 11 && all(isfinite, y)
            if basis == "ln10As"
                input[2] = first(y) # use the forward model's sigma8 for the inverse
            else
                @test first(y) ≈ 3.044 atol=0.01
            end
        end
    end
    Reactant.set_default_backend("cpu")
    for (basis, amplitude) in (("ln10As", 3.044), ("sigma8", 0.8))
        host = registry["mnuw0waCDM_onemassiveneutrino_" * basis]
        input = [0.7, amplitude, 0.965, 67., 0.0224, 0.12, -1., 0., 3.044]
        x, device = Reactant.to_rarray(input), to_reactant(host)
        compiled = Reactant.@compile sync=true donated_args=:none run_emulator(x, device)
        @test Array(compiled(x, device)) ≈ run_emulator(input, host) rtol=1e-10 atol=1e-10
    end
end
