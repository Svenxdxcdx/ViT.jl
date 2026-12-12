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

