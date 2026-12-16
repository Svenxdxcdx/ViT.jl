# VisionTransformer

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://Svenxdxcdx.github.io/ViT.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://Svenxdxcdx.github.io/ViT.jl/dev/)
[![Build Status](https://github.com/Svenxdxcdx/ViT.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/Svenxdxcdx/ViT.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Coverage](https://codecov.io/gh/Svenxdxcdx/ViT.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/Svenxdxcdx/ViT.jl)



VisionTransformer.jl is a Julia implementation of a small inference engine for vision transformers, based on [vit.cpp](https://github.com/staghado/vit.cpp). It will classify images using pre-trained models and supports both full-precision and quantized weights.

![Vision Transformer architecture](docs/pictures/vit_figure.png)
*Figure: Dosovitskiy et al., "An Image is Worth 16x16 Words" (2021).*

## Installation
```julia
using Pkg

# Option 1: Install directly from GitHub
Pkg.add(url="https://github.com/Svenxdxcdx/ViT.jl")

# Option 2: Use a local clone (run from the repository root)
Pkg.activate(".")
Pkg.instantiate()
```

## Documentation and Usage Example

Check out our [documentation](https://svenxdxcdx.github.io/ViT.jl/dev/) for a quick start guide, a usage example and the API reference. To build documentation locally, use the following commands from the repository root:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
python3 -m http.server -d docs/build 8000
```

Then, open http://localhost:8000 in your browser.

## Links

- [vit.cpp](https://github.com/staghado/vit.cpp) (original C++ implementation)
- [ggml](https://github.com/ggml-org/ggml) (tensor library for machine learning, used by vit.cpp)
- ViT paper:  [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
