

"""
    load_image(path::AbstractString)::ViTImage{UInt8}

Load an image from `path` and convert it into a `ViTImage{UInt8}` with interleaved RGB pixels
as a flat `Vector{UInt8}` of length `3 * nx * ny` in row-major order.

# Arguments
- `path::AbstractString`: Path to the input image file.

# Returns
- `ViTImage{UInt8}`: Loaded image with width `nx`, height `ny`, and interleaved RGB byte data.

# Throws
- `ArgumentError`: If no file exists at `path`.

# See also
- [`preprocess_image`](@ref)
"""
function load_image(path::AbstractString)::ViTImage{UInt8}
    isfile(path) || throw(ArgumentError("Image file not found: $path"))

    img = RGB{N0f8}.(FileIO.load(path))
    ny, nx = size(img)

    data = Vector{UInt8}(undef, 3 * nx * ny)
    idx = 1
    for y in 1:ny, x in 1:nx
        px = img[y, x]
        data[idx] = reinterpret(UInt8, px.r)
        data[idx + 1] = reinterpret(UInt8, px.g)
        data[idx + 2] = reinterpret(UInt8, px.b)
        idx += 3
    end

    return ViTImage{UInt8}(Int32(nx), Int32(ny), data)
end

"""
    resize_bilinear(img::ViTImage{UInt8}, target_size::Integer)::ViTImage{UInt8}

Resize an RGB image to `target_size × target_size` using [bilinear interpolation][wiki-bilinear].

# Arguments
- `img::ViTImage{UInt8}`: Input RGB image with pixel values in `0:255`.
- `target_size::Integer`: Desired output width and height in pixels (e.g., `224`).

# Returns
- `ViTImage{UInt8}`: Resized square RGB image of dimensions `target_size × target_size`.

[wiki-bilinear]: https://en.wikipedia.org/wiki/Bilinear_interpolation#Application_in_image_processing
"""
function resize_bilinear(img::ViTImage{UInt8}, target_size::Integer)::ViTImage{UInt8}
    w_in, h_in = Int(img.nx), Int(img.ny)
    w_out = h_out = Int(target_size)

    x_scale = Float32(w_in) / Float32(w_out)
    y_scale = Float32(h_in) / Float32(h_out)

    data = Vector{UInt8}(undef, 3 * w_out * h_out)
    idx = 0

    for y_out in 0:(h_out - 1)
        sy = (Float32(y_out) + 0.5f0) * y_scale - 0.5f0
        y0 = max(0, floor(Int, sy))
        y1 = min(h_in - 1, y0 + 1)
        dy = sy - Float32(y0)

        for x_out in 0:(w_out - 1)
            sx = (Float32(x_out) + 0.5f0) * x_scale - 0.5f0
            x0 = max(0, floor(Int, sx))
            x1 = min(w_in - 1, x0 + 1)
            dx = sx - Float32(x0)

            w00 = (1.0f0 - dx) * (1.0f0 - dy)
            w10 = dx * (1.0f0 - dy)
            w01 = (1.0f0 - dx) * dy
            w11 = dx * dy

            idx00 = 3 * (y0 * w_in + x0)
            idx10 = 3 * (y0 * w_in + x1)
            idx01 = 3 * (y1 * w_in + x0)
            idx11 = 3 * (y1 * w_in + x1)

            for c in 1:3
                v = w00 * Float32(img.data[idx00 + c]) +
                    w10 * Float32(img.data[idx10 + c]) +
                    w01 * Float32(img.data[idx01 + c]) +
                    w11 * Float32(img.data[idx11 + c])
                data[idx + c] = round(UInt8, clamp(v, 0.0f0, 255.0f0))
            end

            idx += 3
        end
    end

    return ViTImage{UInt8}(Int32(w_out), Int32(h_out), data)
end


function cubic_interpolate(p0::Float32, p1::Float32, p2::Float32, p3::Float32, t::Float32)::Float32
    return p1 + 0.5f0 * t * (
        (p2 - p0) +
        t * (
            (2.0f0 * p0 - 5.0f0 * p1 + 4.0f0 * p2 - p3) +
            t * (3.0f0 * (p1 - p2) + p3 - p0)
        )
    )
end

"""
    resize_bicubic(img::ViTImage{UInt8}, target_size::Integer)::ViTImage{UInt8}

Resize an RGB image to `target_size × target_size` using separable [bicubic interpolation][wiki-bicubic].

# Arguments
- `img::ViTImage{UInt8}`: Input RGB image with pixel values in `0:255`.
- `target_size::Integer`: Desired output width and height in pixels (e.g., `224`).

# Returns
- `ViTImage{UInt8}`: Resized square RGB image of dimensions `target_size × target_size`.

[wiki-bicubic]: https://en.wikipedia.org/wiki/Bicubic_interpolation
"""
function resize_bicubic(img::ViTImage{UInt8}, target_size::Integer)::ViTImage{UInt8}
    w_in, h_in = Int(img.nx), Int(img.ny)
    w_out = h_out = Int(target_size)

    x_scale = Float32(w_in) / Float32(w_out)
    y_scale = Float32(h_in) / Float32(h_out)

    data = Vector{UInt8}(undef, 3 * w_out * h_out)
    idx = 0

    for y_out in 0:(h_out - 1)
        sy = Float32(y_out) * y_scale
        y_base = floor(Int, sy)
        dy = sy - Float32(y_base)

        row0 = clamp(y_base - 1, 0, h_in - 1) * w_in
        row1 = clamp(y_base,     0, h_in - 1) * w_in
        row2 = clamp(y_base + 1, 0, h_in - 1) * w_in
        row3 = clamp(y_base + 2, 0, h_in - 1) * w_in

        for x_out in 0:(w_out - 1)
            sx = Float32(x_out) * x_scale
            x_base = floor(Int, sx)
            dx = sx - Float32(x_base)

            x0 = clamp(x_base - 1, 0, w_in - 1)
            x1 = clamp(x_base,     0, w_in - 1)
            x2 = clamp(x_base + 1, 0, w_in - 1)
            x3 = clamp(x_base + 2, 0, w_in - 1)

            for c in 1:3
                r0 = cubic_interpolate(
                    Float32(img.data[3 * (row0 + x0) + c]),
                    Float32(img.data[3 * (row0 + x1) + c]),
                    Float32(img.data[3 * (row0 + x2) + c]),
                    Float32(img.data[3 * (row0 + x3) + c]),
                    dx
                )
                r1 = cubic_interpolate(
                    Float32(img.data[3 * (row1 + x0) + c]),
                    Float32(img.data[3 * (row1 + x1) + c]),
                    Float32(img.data[3 * (row1 + x2) + c]),
                    Float32(img.data[3 * (row1 + x3) + c]),
                    dx
                )
                r2 = cubic_interpolate(
                    Float32(img.data[3 * (row2 + x0) + c]),
                    Float32(img.data[3 * (row2 + x1) + c]),
                    Float32(img.data[3 * (row2 + x2) + c]),
                    Float32(img.data[3 * (row2 + x3) + c]),
                    dx
                )
                r3 = cubic_interpolate(
                    Float32(img.data[3 * (row3 + x0) + c]),
                    Float32(img.data[3 * (row3 + x1) + c]),
                    Float32(img.data[3 * (row3 + x2) + c]),
                    Float32(img.data[3 * (row3 + x3) + c]),
                    dx
                )

                v = cubic_interpolate(r0, r1, r2, r3, dy)
                data[idx + c] = round(UInt8, clamp(v, 0.0f0, 255.0f0))
            end

            idx += 3
        end
    end

    return ViTImage{UInt8}(Int32(w_out), Int32(h_out), data)
end

"""
    normalize_image(img::ViTImage{UInt8})::ViTImage{Float32}

Normalize RGB pixel values from `UInt8` to `Float32` using ImageNet channel statistics.

Applies `(pixel - mean) / std` per channel with:
- `mean = (123.675, 116.280, 103.530)` (R, G, B)
- `std  = (58.395, 57.120, 57.375)` (R, G, B)

# Arguments
- `img::ViTImage{UInt8}`: Input RGB image with pixel values in `0:255`.

# Returns
- `ViTImage{Float32}`: Normalized image with the same dimensions.
"""
function normalize_image(img::ViTImage{UInt8})::ViTImage{Float32}
    m = (123.675f0, 116.280f0, 103.530f0)
    d = (58.395f0, 57.120f0, 57.375f0)
    out = Vector{Float32}(undef, 3 * img.nx * img.ny)

    for idx in 1:3:length(img.data)
        out[idx] = (Float32(img.data[idx]) - m[1]) / d[1]
        out[idx+1] = (Float32(img.data[idx+1]) - m[2]) / d[2]
        out[idx+2] = (Float32(img.data[idx+2]) - m[3]) / d[3]
    end

    return ViTImage{Float32}(img.nx, img.ny, out)
end

"""
    preprocess_image(img::ViTImage{UInt8}, config::ViTHyperparams)::ViTImage{Float32}

Resizes `img` to `n_img_size(config) × n_img_size(config)` using the interpolation
method specified by `config.interpolation`, then applies normalization.

# Arguments
- `img::ViTImage{UInt8}`: Input RGB image.
- `config::ViTHyperparams`: Model hyperparameters specifying `img_size` and `interpolation`.

# Returns
- `ViTImage{Float32}`: Resized and normalized image ready for patch embedding.

# Throws
- `ArgumentError`: If `config.interpolation` is neither `"bicubic"` nor `"bilinear"`.

# See also
- [`load_image`](@ref)
"""
function preprocess_image(img::ViTImage{UInt8}, config::ViTHyperparams)::ViTImage{Float32}
    target_size = n_img_size(config)

    resized = if config.interpolation == "bicubic"
        resize_bicubic(img, target_size)
    elseif config.interpolation == "bilinear"
        resize_bilinear(img, target_size)
    else
        throw(ArgumentError("Unsupported interpolation mode: $(config.interpolation)"))
    end

    return normalize_image(resized)
end