


"""
Base.@kwdef defines default values that can still be overridden later. The default values are based
    on vit.h's vit_hparams. (It is a macro.)
    Example:
    config = ViTHyperparams()
    # Override a default value:
    config = ViTHyperparams(hidden_size=512)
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
Functions from vit.h that are implemented externally.
"""
function n_enc_head_dim(config::ViTHyperparams)
    return config.hidden_size ÷ config.num_attention_heads
end

function n_img_size(config::ViTHyperparams)
    return config.img_size
end

function n_patch_size(config::ViTHyperparams)
    return config.patch_size
end

function n_img_embd(config::ViTHyperparams)
    return n_img_size(config) ÷ n_patch_size(config)
end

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


struct ClassifierHead{T<:AbstractFloat}
    norm_w::Vector{T}
    norm_b::Vector{T}

    head_w::Matrix{T}
    head_b::Vector{T}
end

"""
Array types:
Array{Float32, 1}  # Vector
Array{Float32, 2}  # Matrix
Array{Float32, 3}  # 3D tensor
Array{Float32, 4}  # 4D tensor

The dimensions are defined in vit.cpp, starting at line 512.
"""
struct ViTImageEncoder{T<:AbstractFloat}
    pe::Array{T,3}
    cls_token::Array{T,3}

    proj_w::Array{T,4}
    proj_b::Array{T,3}

    # How to initialize a vector:
    # layers = ViTBlock{Float16}[]
    # push!(layers, block)
    layers::Vector{ViTBlock{T}}
end


struct ViTModel{T<:AbstractFloat}
    hparams::ViTHyperparams
    enc_img::ViTImageEncoder{T}
    classifier::ClassifierHead{T}
    tensors::Dict{String, Array}
end



struct ViTImage{T<:Real}
    nx::Int32
    ny::Int32
    # Data must be UInt8 for u8 and Float32 for f32.
    data::Vector{T}
end


Base.@kwdef struct ViTParams
    seed::Int32
    n_threads::Int32
    topk::Int32
    model::String # Model path, e.g., "../ggml-model-f16.gguf".
    fname_inp::String # Image path, e.g., "../assets/tench.jpg".
    eps::Float32 =  1e-6
end
