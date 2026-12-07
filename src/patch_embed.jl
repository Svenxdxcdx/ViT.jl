"""
    image_to_input_loop(img::ViTImage)

converts img.data into shape (nx,ny,3,1)
Very literal translation of cpp version, more efficient version coming later 
"""
function image_to_input_loop(img::ViTImage)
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
    patch_embed(model::ViTModel, img::ViTImage)

Embeds an image into patches for the Vision Transformer.
Further explanation will be added later during development
"""
function patch_embed(model::ViTModel, img::ViTImage)
    hparams = model.hparams

    img_size = n_img_size(hparams)

    img.nx == img_size && img.ny == img_size || throw(ArgumentError("Image size does not match expected size"))

    data = image_to_input_loop(img)
    error("not implemented yet")
end