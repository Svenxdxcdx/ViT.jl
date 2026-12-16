"""
    ViTHyperparams(; kwargs...)

Configure the Vision Transformer architecture and image preprocessing.
All fields can be set by keyword.

# Fields
- `hidden_size::Int32`: Embedding dimension per token (default `192`).
- `num_hidden_layers::Int32`: Number of encoder blocks (default `12`).
- `num_attention_heads::Int32`: Attention heads per block (default `3`).
- `num_classes::Int32`: Number of output classes (default `1000`).
- `patch_size::Int32`: Side length of a square patch in pixels (default `16`).
- `img_size::Int32`: Side length of the resized image in pixels (default `224`).
- `ftype::Int32`: GGML weight storage type code (default `1`).
- `eps::Float32`: Epsilon for layer normalization (default `1f-6`).
- `interpolation::String`: Resize method, either `"bicubic"` (default) or `"bilinear"`.
- `labels::Dict{Int, String}`: Class names indexed by class ID (empty by default).

# Examples
```julia
config = ViTHyperparams()
config = ViTHyperparams(hidden_size=384, num_attention_heads=6)
```
"""
Base.@kwdef struct ViTHyperparams
    hidden_size::Int32 = 192
    num_hidden_layers::Int32 = 12
    num_attention_heads::Int32 = 3
    num_classes::Int32 = 1000
    patch_size::Int32 = 16
    img_size::Int32 = 224
    ftype::Int32 = 1
    eps::Float32 = 1f-6

    interpolation::String = "bicubic"
    labels::Dict{Int, String} = Dict{Int, String}()
end

"""
    n_enc_head_dim(config::ViTHyperparams)

Return the embedding dimension per attention head, `hidden_size ÷ num_attention_heads`.
"""
function n_enc_head_dim(config::ViTHyperparams)
    return config.hidden_size ÷ config.num_attention_heads
end

"""
    n_img_size(config::ViTHyperparams)

Return the expected side length of the square input image in pixels.
"""
function n_img_size(config::ViTHyperparams)
    return config.img_size
end

"""
    n_patch_size(config::ViTHyperparams)

Return the side length of a square image patch in pixels.
"""
function n_patch_size(config::ViTHyperparams)
    return config.patch_size
end

"""
    n_img_embd(config::ViTHyperparams)

Return the number of complete patches along one image axis, `img_size ÷ patch_size`.
The default configuration gives a 14 × 14 grid of 196 patches.
"""
function n_img_embd(config::ViTHyperparams)
    return n_img_size(config) ÷ n_patch_size(config)
end

"""
    ViTBlock{T<:AbstractFloat}

Store the parameters of one transformer encoder block with element type `T`.
Let `D` be the token embedding dimension and `M` the hidden width of the
multilayer perceptron (MLP).

# Fields
- `norm1_w`, `norm1_b`: Scale and bias vectors of length `D` for normalization before attention.
- `qkv_w`, `qkv_b`: Combined query, key and value projection from `D` to `3D` features and its bias.
- `proj_w`, `proj_b`: Attention output projection from `D` to `D` features and its bias.
- `norm2_w`, `norm2_b`: Scale and bias vectors of length `D` for normalization before the MLP.
- `mlp_lin1_w`, `mlp_lin1_b`: First MLP projection from `D` to `M` features and its bias.
- `mlp_lin2_w`, `mlp_lin2_b`: Second MLP projection from `M` to `D` features and its bias.
"""
struct ViTBlock{T<:AbstractFloat}
    # Norm
    norm1_w::Vector{T}
    norm1_b::Vector{T}

    # QKV projection
    qkv_w::Matrix{T}
    qkv_b::Vector{T}

    proj_w::Matrix{T}
    proj_b::Vector{T}

    norm2_w::Vector{T}
    norm2_b::Vector{T}

    mlp_lin1_w::Matrix{T}
    mlp_lin1_b::Vector{T}

    mlp_lin2_w::Matrix{T}
    mlp_lin2_b::Vector{T}
end

"""
    ClassifierHead{T<:AbstractFloat}

Store the final normalization and linear projection that map the class token
to one score per class.

# Fields
- `norm_w`, `norm_b`: Scale and bias vectors of length `hidden_size`.
- `head_w`: Projection matrix from `hidden_size` features to `num_classes` scores.
- `head_b`: Bias vector of length `num_classes`.
"""
struct ClassifierHead{T<:AbstractFloat}
    norm_w::Vector{T}
    norm_b::Vector{T}

    head_w::Matrix{T}
    head_b::Vector{T}
end

"""
    ViTImageEncoder{T<:AbstractFloat}

Store the patch embedding parameters and transformer blocks. Let `D = hidden_size`,
`P = patch_size` and `N = n_img_embd(config)^2` be the number of image patches.

# Fields
- `pe`: Positional embeddings of size `(D, N + 1, 1)`, with the class token first.
- `cls_token`: Learned class token containing `D` values, prepended to the patch sequence.
- `proj_w`: Convolution filters of size `(P, P, 3, D)` for RGB patches.
- `proj_b`: Bias of size `(1, 1, D)` shared across patch positions.
- `layers`: Encoder blocks in execution order.

# See also
- [`patch_embed`](@ref)
- [`ViTBlock`](@ref)
"""
struct ViTImageEncoder{T<:AbstractFloat}
    pe::Array{T,3}
    cls_token::Array{T,3}

    proj_w::Array{T,4}
    proj_b::Array{T,3}

    layers::Vector{ViTBlock{T}}
end

"""
    ViTModel{T<:AbstractFloat}

Group the model configuration, image encoder and classifier for inference.
The encoder and classifier share the parameter element type `T`.

# Fields
- `hparams::ViTHyperparams`: Architecture, preprocessing settings and class labels.
- `enc_img::ViTImageEncoder{T}`: Patch embedding parameters and transformer blocks.
- `classifier::ClassifierHead{T}`: Final normalization and classification weights.
- `tensors::Dict{String, Array}`: Model tensors indexed by name.
"""
struct ViTModel{T<:AbstractFloat}
    hparams::ViTHyperparams
    enc_img::ViTImageEncoder{T}
    classifier::ClassifierHead{T}
    tensors::Dict{String, Array}
end

"""
    ViTImage{T<:Real}

Represent an RGB image with interleaved channels in row-major order.
The preprocessing pipeline uses `UInt8` for raw values in `0:255` and
`Float32` for normalized values.

# Fields
- `nx::Int32`: Image width in pixels.
- `ny::Int32`: Image height in pixels.
- `data::Vector{T}`: Flat vector of length `3 * nx * ny`. Each pixel occupies
  three consecutive entries in red, green, blue order.

# See also
- [`load_image`](@ref)
- [`normalize_image`](@ref)
"""
struct ViTImage{T<:Real}
    nx::Int32
    ny::Int32
    data::Vector{T}
end

"""
    ViTParams(; seed, n_threads, topk, model, fname_inp, eps=1e-6)

Specify runtime options for classifying an image. All keywords except `eps`
are required.

# Fields
- `seed::Int32`: Random number generator seed.
- `n_threads::Int32`: Requested number of threads.
- `topk::Int32`: Number of highest-scoring classes to report.
- `model::String`: Path to the model file.
- `fname_inp::String`: Path to the input image.
- `eps::Float32`: Numerical stability constant (default `1e-6`).
"""
Base.@kwdef struct ViTParams
    seed::Int32
    n_threads::Int32
    topk::Int32
    model::String # Model path, e.g., "../ggml-model-f16.gguf".
    fname_inp::String # Image path, e.g., "../assets/tench.jpg".
    eps::Float32 =  1e-6
end
