```@meta
CurrentModule = VisionTransformer
```

# Getting Started

```@contents
Pages = ["getting_started.md"]
Depth = 2
```

## Installation

`VisionTransformer.jl` requires **Julia 1.11** or later. Since the package is not registered in the Julia General registry, you can either install it directly from GitHub using `Pkg`, or clone the repository and instantiate the local project environment from the repository root:

```julia
using Pkg

# Option 1: Install directly from GitHub
Pkg.add(url="[https://github.com/Svenxdxcdx/VisionTransformer.jl](https://github.com/Svenxdxcdx/VisionTransformer.jl)")

# Option 2: Use a local clone (run from the repository root)
Pkg.activate(".")
Pkg.instantiate()
```

## Model Weights and Test Images

TODO

## Quick Example

TODO

## Running the Test Suite

To verify your local setup, run the package test suite from the repository root. You can do this either inside the Julia REPL or directly from the command line:

```julia
# Inside the Julia REPL (from the repository root)
using Pkg
Pkg.activate(".")
Pkg.test()
```

Alternatively, press `]` in the Julia REPL to enter `pkg>` mode and run `activate .` followed by `test`, or run the one-liner below from your terminal:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```
