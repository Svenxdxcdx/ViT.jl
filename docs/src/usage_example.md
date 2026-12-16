```@meta
CurrentModule = VisionTransformer
```

# Usage Example

This walkthrough demonstrates the full pipeline currently implemented in `VisionTransformer.jl`: loading a pre-trained GGML model, loading and preprocessing an RGB image, and computing the Vision Transformer patch embeddings.

!!! note "Prerequisites"
    This guide assumes you have already installed/activated the package and downloaded `tiny-f16.bin` into `test/data/models/` and the sample images into `test/data/images/`. See [Getting Started](@ref) if you still need to set these up.

## 1. Import the Package and Define Paths

Start a Julia session from the repository root with the project environment active, load `VisionTransformer`, and point to the model binary and sample image:

```julia
using VisionTransformer

model_path = joinpath("test", "data", "models", "tiny-f16.bin")
image_path = joinpath("test", "data", "images", "apple.jpg")
```

## 2. Load the Model

Use [`load_model`](@ref) to parse the GGML binary file. This reads the model hyperparameters, class labels and all 152 weight tensors, converting `Float16` weights to `Float32` and assembling a `ViTModel{Float32}`:

```julia
model = load_model(model_path)

# Inspect the parsed configuration
hp = model.hparams
println("Image size:      ", hp.img_size, " × ", hp.img_size) # 224 × 224
println("Patch size:      ", hp.patch_size)                   # 16
println("Hidden size:     ", hp.hidden_size)                  # 192
println("Encoder layers:  ", hp.num_hidden_layers)            # 12
println("Attention heads: ", hp.num_attention_heads)          # 3
println("Tensors loaded:  ", length(model.tensors))           # 152
println("Example label 0: ", hp.labels[0])                    # "tench, Tinca tinca"
```

## 3. Load an Image

Use [`load_image`](@ref) to decode a JPEG/PNG image at its original resolution into a `ViTImage{UInt8}`:

```julia
image = load_image(image_path)

println("Original size: ", image.nx, " × ", image.ny)
println("Buffer length: ", length(image.data), " bytes")      # 3 * nx * ny
```

## 4. Preprocess the Image

Vision Transformers expect a fixed square input size and channel-normalized pixel values. Pass the decoded image and `model.hparams` to [`preprocess_image`](@ref), which resizes the image to `hp.img_size × hp.img_size` and applies ImageNet channel-wise normalization:

```julia
input = preprocess_image(image, model.hparams)

println("Preprocessed type: ", typeof(input))                 # ViTImage{Float32}
println("Preprocessed size: ", input.nx, " × ", input.ny)     # 224 × 224
println("Buffer length:     ", length(input.data))            # 3 * 224 * 224 = 150528
```

*(You can override the resizing method—for example, switching from `"bicubic"` to `"bilinear"`—by constructing a custom `ViTHyperparams` instance with `interpolation="bilinear"`.)*

## 5. Compute Patch Embeddings

Finally, pass the model and preprocessed image into [`patch_embed`](@ref). This splits the `224 × 224` image into a `14 × 14` grid of non-overlapping `16 × 16` patches, projects each patch into a `192`-dimensional vector, prepends the learned class token (`cls_token`), and adds the learned positional embeddings (`pe`):

```julia
tokens = patch_embed(model, input)

println("Token tensor size: ", size(tokens))                  # (192, 197, 1, 1)
println("Element type:      ", eltype(tokens))                # Float32
```

The resulting tensor holds `197` tokens (1 class token followed by `196` patch tokens), each of length `192`.

!!! tip "Trying the `small` model"
    To run the same pipeline with the larger `small` model, simply replace `"tiny-f16.bin"` with `"small-f16.bin"`. All steps remain identical, and the output token tensor changes from `(192, 197, 1, 1)` to `(384, 197, 1, 1)`.
