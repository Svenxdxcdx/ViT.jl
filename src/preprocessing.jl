using FileIO
using JpegTurbo
using Images: RGB, N0f8


function load_image(path::AbstractString)::ViTImage{UInt8}
    isfile(path) || throw(SystemError("Image file not found: $path"))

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

function resize_bilinear(img::ViTImage{UInt8}, target_size::Integer)::ViTImage{UInt8}
    w_in, h_in = Int(img.nx), Int(img.ny)
    w_out = h_out = Int(target_size)

    x_scale = Float32(w_in) / Float32(w_out)
    y_scale = Float32(h_in) / Float32(h_out)

    data = Vector{UInt8}(undef, 3 * w_out * h_out)
    out_idx = 0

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
                out_data[out_idx + c] = round(UInt8, clamp(v, 0.0f0, 255.0f0))
            end

            out_idx += 3
        end
    end

    return ViTImage{UInt8}(Int32(w_out), Int32(h_out), out_data)
end

function normalize_image(img::ViTImage{UInt8})::ViTImage{Float32}
    m = (123.675f0, 116.280f0, 103.530f0)
    d = (58.395f0, 57.120f0, 57.375f0)
    out = Vector{Float32}(undef, 3 * img.nx * img.ny)

    for idx in 1:3:size(img.data)
        out[idx] = (Float32(img.data[idx]) - m[1]) / d[1]
        out[idx+1] = (Float32(img.data[idx+1]) - m[2]) / d[2]
        out[idx+2] = (Float32(img.data[idx+2]) - m[2]) / d[3]
    end

    return ViTImage{Float32}(img.nx, img.ny, out)
end
