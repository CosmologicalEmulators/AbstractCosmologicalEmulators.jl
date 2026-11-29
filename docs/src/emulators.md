# Emulators and artifacts

## The evaluation contract

`run_emulator(input, emulator)` always receives an explicit emulator. A
[`GenericEmulator`](@ref) applies four operations:

1. Normalize features with the stored `InMinMax` matrix.
2. Evaluate its trained Lux or SimpleChains backend.
3. Denormalize with `OutMinMax`.
4. Apply `Postprocessing(input, output, emulator)`.

Network inputs are feature vectors, or feature-by-sample matrices. A custom
postprocessor must explicitly support the desired batch shape and AD backend;
the wrapper does not make arbitrary Julia code differentiable or traceable.
Normalization matrices have two columns (minimum and maximum). Inputs outside
the training ranges are not automatically clipped or certified as accurate.

`LuxEmulator` evaluates with stored inference states and discards the new state
returned by `Lux.apply`; it is not a training-state update API. `SimpleChainsEmulator`
is a CPU backend. Use Lux for the [supported Reactant path](reactant.md).

## Official artifacts

The registry contains 16 [scalar emulators](https://doi.org/10.5281/zenodo.24639058).
Keys have the form `<cosmology>_<neutrinos>[_freeYHe]_<amplitude>`:
`mnuw0waCDM` or `mnuOkLCDM`, `onemassiveneutrino` or `threedegenerateneutrinos`,
and `ln10As` or `sigma8` (total matter at redshift zero). Omit `_freeYHe` for
CLASS-default helium. The thermal prescription is in the emulator description,
not its key. These models predict **11 outputs**, not the retired pair's seven;
consult `schema.json` for the ordered features and labels. Internal validation
is not an independent accuracy test; some fits predict nonpositive distances.

```@example emulator
using AbstractCosmologicalEmulators
models = AbstractCosmologicalEmulators.trained_emulators
names = sort!(collect(keys(models)))  # loaded models
emu = models["mnuw0waCDM_onemassiveneutrino_ln10As"]
# z, ln10As, ns, H0, omega_b, omega_c, w0, wa, Neff
prediction = run_emulator([0.5, 3.044, 0.96, 67., 0.022, 0.12, -1., 0., 3.044], emu)
@assert length(prediction) == 11 && all(isfinite, prediction)
```

## Load another trained artifact

```julia
emu = AbstractCosmologicalEmulators.load_trained_emulator("/path/to/artifact")
prediction = run_emulator(input, emu)
```

The qualified loader is used deliberately: it is not currently exported. Its
default backend is `LuxEmulator`; pass `backend=SimpleChainsEmulator` explicitly
for that host backend. Loading is separate from evaluation; reuse the returned
emulator throughout an inference run.

| Default file | Content |
|:--|:--|
| `nn_setup.json` | Architecture and emulator metadata |
| `weights.npy` | Flat trained weights |
| `inminmax.npy` | Feature-by-two input ranges |
| `outminmax.npy` | Output-by-two ranges |
| `postprocessing.jl` | Optional custom Julia postprocessor |

A configured built-in postprocessor takes precedence; unknown identifiers raise
an error. Without one, the loader evaluates the optional Julia file, otherwise
uses identity. **Only load trusted artifacts:** evaluating postprocessing code
is not sandboxed, even with validation enabled. Keep validation enabled during
normal use. [`init_emulator`](@ref) is the lower-level constructor for an already
loaded architecture dictionary and weight array, without normalization.
