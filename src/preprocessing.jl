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
