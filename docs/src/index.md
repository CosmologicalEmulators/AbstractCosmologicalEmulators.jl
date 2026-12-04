# AbstractCosmologicalEmulators.jl

**AbstractCosmologicalEmulators.jl** is the shared backend for the Julia emulators
in the [CosmologicalEmulators](https://github.com/CosmologicalEmulators) ecosystem.
It defines a common interface for loading and evaluating trained neural networks,
with shared routines for normalization and postprocessing. It also provides
differentiable interpolation and analytic routines for cosmological background
and growth calculations, so emulator packages can reuse the same numerical
building blocks.

## Choose a path

| Goal | Guide |
|:--|:--|
| Install AbstractCosmologicalEmulators.jl and run a first calculation | [Getting started](getting_started.md) |
| Load a trained network or use the bundled artifacts | [Emulators and artifacts](emulators.md) |
| Interpolate values, reuse grids, or work with batches | [Interpolation](interpolation.md) |
| Prepare reverse-mode gradients for inference | [Automatic differentiation](autodiff.md) |
| Compile supported emulator/spline kernels | [Reactant](reactant.md) |
| Compute distances and approximate growth with three neutrino masses | [Analytic cosmology](background.md) |
| Understand Neff, neutrino temperatures and matched CLASS comparisons | [Neutrino thermal prescriptions](neutrinos.md) |
| Look up callable signatures and keyword contracts | [API reference](api.md) |
| Run tests, build documentation, or update fixtures | [Development and validation](development.md) |

The guides contain executable examples and doctests. CI builds this same site
with warnings treated as errors, in addition to the separate full package suite.
