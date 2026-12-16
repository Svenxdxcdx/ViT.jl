# VisionTransformer

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://Svenxdxcdx.github.io/VisionTransformer.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://Svenxdxcdx.github.io/VisionTransformer.jl/dev/)
[![Build Status](https://github.com/Svenxdxcdx/VisionTransformer.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/Svenxdxcdx/VisionTransformer.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Coverage](https://codecov.io/gh/Svenxdxcdx/VisionTransformer.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/Svenxdxcdx/VisionTransformer.jl)


VisionTransformer.jl is a Julia implementation of the Vision Transformer (ViT), based on [vit.cpp](https://github.com/staghado/vit.cpp).
It classifies images using pre-trained models and supports both full-precision and quantized weights.

## Architecture Overview
![Vision Transformer architecture](docs/pictures/vit_figure.png)
*Figure: Dosovitskiy et al., "An Image is Worth 16x16 Words" (2020).*

## Installation
```julia
using Pkg

# Option 1: Install directly from GitHub
Pkg.add(url="[https://github.com/Svenxdxcdx/VisionTransformer.jl](https://github.com/Svenxdxcdx/VisionTransformer.jl)")

# Option 2: Use a local clone (run from the repository root)
Pkg.activate(".")
Pkg.instantiate()
```

## Example


## Documentation

The documentation is generated with Documenter.jl and includes a getting started guide and the API reference.
To build it locally from the repository root use the following commands:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
python3 -m http.server -d docs/build 8000
```

Then open http://localhost:8000 in your browser.

## Links

- [vit.cpp](https://github.com/staghado/vit.cpp) (original C++ implementation)
- [ggml](https://github.com/ggml-org/ggml) (tensor library for machine learning, used by vit.cpp)
- ViT paper:  [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)