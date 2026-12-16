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
Pkg.add(url="https://github.com/Svenxdxcdx/ViT.jl")

# Option 2: Use a local clone (run from the repository root)
Pkg.activate(".")
Pkg.instantiate()
```

## Model Weights and Test Images

!!! note "Model binaries are not tracked in Git"
    To keep the repository lightweight and fast to clone, pre-trained model weight files (`.bin`) are excluded from Git history and distributed via GitHub Releases instead.

### Model Weights

Pre-trained GGML model binaries compatible with the current implementation (`f16` precision) are available on the [`models_binary_milestone_01`](https://github.com/Svenxdxcdx/ViT.jl/releases/tag/models_binary_milestone_01) release page:

| Model | Precision | Size | Download |
| :--- | :--- | :--- | :--- |
| `tiny-f16.bin` | `Float16` | ~11.1 MB | [Download](https://github.com/Svenxdxcdx/ViT.jl/releases/download/models_binary_milestone_01/tiny-f16.bin) |
| `small-f16.bin` | `Float16` | ~42.4 MB | [Download](https://github.com/Svenxdxcdx/ViT.jl/releases/download/models_binary_milestone_01/small-f16.bin) |

Download at least `tiny-f16.bin` and place it in `test/data/models/` (gitignored) so both examples and the full model-loader test suite can find it.

### Test Images

Download `<images.zip>` from the [`models_binary_milestone_01`](https://github.com/Svenxdxcdx/ViT.jl/releases/tag/models_binary_milestone_01) release and extract the image files into `test/data/images/` (relative to the repository root):

```bash
mkdir -p test/data/images
unzip <images.zip> -d test/data/
```

Make sure the image files sit directly inside `test/data/images/` (not nested in `test/data/images/images/`) so preprocessing examples and tests can find them.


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

## Test Coverage

You can measure test coverage to see how much of the package source code is exercised by the test suite. Coverage data is generated using Julia's built-in coverage instrumentation and processed with [`Coverage.jl`](https://github.com/JuliaCI/Coverage.jl).

Run the following commands from the repository root:

```julia
using Pkg
Pkg.activate(".")

# Run the test suite with coverage instrumentation
Pkg.test(coverage=true)

# Install Coverage.jl if it is not already available
Pkg.add("Coverage")

using Coverage

# Process coverage data from the source directory
covered, total = get_summary(process_folder("src"))

# Display the overall coverage percentage
println("Coverage: ", round(100 * covered / total; digits=2), "%")
```

**Note:** Coverage data files (`.cov`) are generated alongside the source files during testing. The `process_folder("src")` command collects these files and calculates the overall coverage. Make sure to run the tests with `coverage=true` before processing the coverage data.
```
