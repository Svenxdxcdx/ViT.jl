"""
    image_to_input_loop(img::ViTImage{Float32})

Convert the interleaved pixel data of `img` into a `(nx, ny, 3, 1)` array, using explicit loops.

Literal translation of the input-copy loop in `vit_encode_image` of vit.cpp. It serves as the
reference implementation for [`image_to_input`](@ref)

# Arguments
- `img::ViTImage{Float32}`: Preprocessed image with interleaved RGB data `[R1, G1, B1, R2, ...]`,
  stored row by row, of length `3 * nx * ny`.

# Returns
- `Array{Float32,4}`: Array of size `(nx, ny, 3, 1)`, indexed as `[x, y, channel, 1]`.

# See also
- [`image_to_input`](@ref)
"""
function image_to_input_loop(img::ViTImage{Float32})
    nx = img.nx
    ny = img.ny
    n = nx * ny
    data = Array{Float32, 4}(undef, nx,ny,3,1)

    for k=1:3, y=1:ny, x=1:nx
        data[(k-1) * n + (y-1) * nx + x] = img.data[3 * ((y-1) * nx + (x-1)) + k]
    end
    
    
    return data
end

"""
    image_to_input(img::ViTImage{Float32})

Convert the interleaved pixel data of `img` into a `(nx, ny, 3, 1)` array using `reshape` and `permutedims`.

Produces the same result as [`image_to_input_loop`](@ref). The result is a contiguous copy
(a plain `Array`, not a lazy view).

# Arguments
- `img::ViTImage{Float32}`: Preprocessed image with interleaved RGB data of length `3 * nx * ny`.

# Returns
- `Array{Float32,4}`: Array of size `(nx, ny, 3, 1)`, indexed as `[x, y, channel, 1]`.

# Throws
- `DimensionMismatch`: If `length(img.data)` is not `3 * nx * ny`.

# See also
- [`image_to_input_loop`](@ref)
"""
function image_to_input(img::ViTImage{Float32})
    nx = img.nx
    ny = img.ny

    data = permutedims(reshape(img.data, (3,nx,ny,1)), (2,3,1,4))

    return data
end

"""
    conv2d_sk_p0_loop(kernel::AbstractArray{<:Real,4}, inp::AbstractArray{<:Float32,4})

Convolution with stride equal to the kernel size and no padding, written with explicit loops.

Emulates `ggml_conv_2d_sk_p0` from ggml. The windows do not overlap, so each output entry is
the sum over one `kw × kh × c_in` window multiplied elementwise with one filter. The kernel is not flipped.

# Arguments
- `kernel::AbstractArray{<:Real,4}`: Filters of size `(kw, kh, c_in, c_out)`.
- `inp::AbstractArray{Float32,4}`: Input of size `(w, h, c_img, 1)`.

# Returns
- `Array{Float32,4}`: Output of size `(w ÷ kw, h ÷ kh, c_out, 1)`.

# Throws
- `DimensionMismatch`: If the channel counts of `kernel` and `inp` differ.
- `ArgumentError`: If the batch size of `inp` is not `1`.
- `DimensionMismatch`: If `w` or `h` is not divisible by `kw` or `kh`.

# See also
- [`add_bias!`](@ref)
- [`patch_embed`](@ref)
"""
function conv2d_sk_p0_loop(kernel::AbstractArray{<:Real,4}, inp::AbstractArray{Float32,4})
    kw, kh, c_in, c_out = size(kernel)
    w, h, c_img, n_batch = size(inp)

    c_img == c_in || throw(DimensionMismatch("Channel count is not same for inp and kernel"))
    n_batch == 1 || throw(ArgumentError("Batch size greater than 1 not supported"))
    w % kw == 0 && h % kh == 0 || throw(DimensionMismatch("The width or height of inp is not divisible without rest through kw/kh"))

    ow = w ÷ kw
    oh = h ÷ kh
    out = zeros(Float32, ow, oh, c_out, 1)

    for f in 1:c_out, j in 1:(oh), i in 1:(ow)
        patch_sum = Float32(0)

        for c in 1:c_in, b in 1:kh, a in 1:kw
            x = (i-1) * kw + a
            y =  (j-1) * kh + b
            patch_sum += kernel[a,b,c,f] * inp[x,y,c,1]
        end
        out[i,j,f,1] = patch_sum
    end
    return out
end

"""
    add_bias(out::AbstractArray{Float32,4}, bias::AbstractArray{<:Real,3})

Add one bias value per filter to `out`, in place.

Entry `bias[1, 1, f]` is added to every position of the `f`-th filter of `out`.
Corresponds to the `ggml_repeat` and `ggml_add_inplace` pair in vit.cpp.

# Arguments
- `out::AbstractArray{Float32,4}`: Array of size `(w, h, c, 1)`. Modified in place.
- `bias::AbstractArray{<:Real,3}`: Bias of size `(1, 1, c)`. Not modified.

# Returns
- `out`: The same array, after adding the bias.

# Throws
- `DimensionMismatch`: If `size(bias)` is not `(1, 1, size(out, 3))`.

# See also
- [`conv2d_sk_p0_loop`](@ref)
"""
function add_bias!(out::AbstractArray{Float32,4}, bias::AbstractArray{<:Real,3})
    size(bias) == (1,1,size(out,3)) || throw(DimensionMismatch("expected bias of size (1, 1, $(size(out,3))), got $(size(bias))"))

    out .+= bias
    return out
end

"""
    patch_embed(model::ViTModel, img::ViTImage)

Turn a preprocessed image into the token matrix that enters the transformer blocks.

Splits the image into non-overlapping patches and projects each patch linearly
(convolution plus bias), prepends the class token and adds the position embedding.
Port of the patch embedding part of `vit_encode_image` in vit.cpp.

# Arguments
- `model::ViTModel`: Model providing `hparams` and the encoder weights `proj_w`, `proj_b`, `cls_token` and `pe`.
- `img::ViTImage`: Preprocessed image of size `img_size × img_size`.

# Returns
- `Array{Float32,4}`: Token matrix of size `(hidden_size, n_patches + 1, 1, 1)`, e.g. `(192, 197, 1, 1)`
  for the tiny model. Column 1 is the class token, followed by the patch tokens ordered row by row.

# Throws
- `ArgumentError`: If the image size is not `n_img_size(model.hparams)` in both directions.
- `DimensionMismatch`: If the shapes of the intermediate results or of the position embedding do not match.

# See also
- [`preprocess_image`](@ref)
- [`conv2d_sk_p0_loop`](@ref)
- [`add_bias!`](@ref)
"""
function patch_embed(model::ViTModel, img::ViTImage)
    hparams = model.hparams
    enc = model.enc_img

    hidden_size = hparams.hidden_size
    grid_size = n_img_embd(hparams)

    img_size = n_img_size(hparams)

    img.nx == img_size && img.ny == img_size || throw(ArgumentError("Image size does not match expected size"))

    data = image_to_input_loop(img)
    cur = conv2d_sk_p0_loop(enc.proj_w, data)

    add_bias!(cur,enc.proj_b)

    cur = permutedims(cur, (3,1,2,4))
    size(cur) == (hidden_size, grid_size, grid_size, 1) || throw(DimensionMismatch("unexpected permuted output size"))
    cur = reshape(cur, hidden_size, grid_size * grid_size, 1, 1)

    cls = reshape(enc.cls_token,hidden_size,1,1,1)
    cur = cat(cls, cur;dims=2)

    pe = reshape(enc.pe, size(enc.pe)..., 1)

    size(pe) == size(cur) || throw(DimensionMismatch("Positional embedding dimensions do not match patch embeddings"))
    cur .+= enc.pe
    
    return cur
end