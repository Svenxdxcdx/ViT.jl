```@meta
CurrentModule = VisionTransformer
```

# VisionTransformer.jl

This package contains a port of [vit.cpp](https://github.com/staghado/vit.cpp), an inference engine for image classification with vision transformers in pure Julia, developed as a group project for the [Julia for Machine Learning](https://juml-tub.github.io/julia-ml-course/) course at TU Berlin 🧠

## Overview

Currently, our port already supports model loading for f16 and f32 GGML model files, image preprocessing and patch embedding of the imported images. Besides writing a full forward pass of the vision transformer architecture, we plan on supporting weights in quantised formats `q8_0`, `q5_1`, `q5_0`, `q4_1`, and `q4_0`. Furthermore, we will benchmark our port against the C++ reference implementation.

## Documentation

- [Getting Started](@ref): Installation Guide, local model setup and reference examples
- [Software Architecture and Interface](@ref) explains how the source files work together.
- [API Reference](@ref): Exports docstrings

## References

- [vit.cpp](https://github.com/staghado/vit.cpp)
- ["An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", Dosovitskiy et al. (2021)](https://arxiv.org/pdf/2010.11929)
