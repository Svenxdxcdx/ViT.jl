"""
    image_to_input_loop(img::ViTImage{Float32})

converts img.data into shape (nx,ny,3,1)
Very literal translation of cpp version, more efficient version coming later 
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
    conv2d_sk_p0_loop(kernel::AbstractArray{<:Real,4}, inp::AbstractArray{<:Float32,4})

Emulates result of ggml_conv_2d_sk_p0 with loops to first ensure correctness. Later will add a function without loop.
Input shapes kernel: (kw, kh, c_in, c_out), inp: (w, h, c_in,1), output: (w ÷ kw, h ÷ kh, c_out,1)
returns Float32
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

out: (w, h, c, 1), bias: (1, 1, c)
"""
function add_bias!(out::AbstractArray{Float32,4}, bias::AbstractArray{<:Real,3})
    size(bias) == (1,1,size(out,3)) || throw(DimensionMismatch("expected bias of size (1, 1, $(size(out,3))), got $(size(bias))"))

    out .+= bias
    return out
end

"""
    patch_embed(model::ViTModel, img::ViTImage)

Embeds an image into patches for the Vision Transformer.
Further explanation will be added later during development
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