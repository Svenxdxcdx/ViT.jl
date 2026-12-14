#=
Model loader for GGML files.
File Layout:
magic (4 bytes) | hyperparams (28 bytes) | labels (variable size) | tensors (variable size)
=#
const GGML_FILE_MAGIC = 0x67676d6c             # "ggml" in ASCII, first 4 bytes of every model file
const GGML_QNT_VERSION_FACTOR = Int32(1000)    # ftype = qnt_version * 1000 + type || % 1000 removes quantization version (bsp 2007 -> 7)
const N_GLOBAL_TENSORS = 8                     # cls_token, pos_emb, patch_emb (weight, bias), norm (weight, bias), head (weight, bias)
const N_TENSORS_PER_BLOCK = 12                 # norm1, qkv, proj, norm2, mlp.fc1, mlp.fc2 weight and bias for each block 

#= ggml_type ids used in the model files (from ggml.h)
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
=#

"""
    check_magic(io::IO)

Read first 4 bytes of the file and check if it matches the GGML magic number "ggml".
Throws an error if it does not match.
"""
function check_magic(io::IO)
    magic = read(io, UInt32)
    if magic != GGML_FILE_MAGIC
        throw(ArgumentError("Invalid GGML file"))
    end
end

"""

    read_hyperparams(io::IO)

Read hyperparameters from the GGML file.
Returns:
    - hidden_size::Int32
    - num_hidden_layers::Int32
    - num_attention_heads::Int32
    - num_classes::Int32
    - patch_size::Int32
    - img_size::Int32
    - ftype::Int32 (quantization type)
"""
function read_hyperparams(io::IO)
    hidden_size = read(io, Int32)
    num_hidden_layers = read(io, Int32)
    num_attention_heads = read(io, Int32)
    num_classes = read(io, Int32)
    patch_size = read(io, Int32)
    img_size = read(io, Int32)
    ftype = read(io, Int32) % GGML_QNT_VERSION_FACTOR 

    return (hidden_size = hidden_size, num_hidden_layers = num_hidden_layers, num_attention_heads = num_attention_heads,
            num_classes = num_classes, patch_size = patch_size, img_size = img_size, ftype = ftype)
end

"""

    read_labels(io::IO)

Read class labels from the GGML file.
Returns a dictionary mapping class indices to class names.
Example: 0 => "tench, Tinca tinca"
"""
function read_labels(io::IO)
    num_labels = read(io, Int32) # bytes 32-35
    labels = Dict{Int, String}()
    for _ in 1:num_labels
        key = read(io, Int32)                   # class index
        value_length = read(io, Int32)          # length of the class name in bytes
        name = String(read(io, value_length))   # class name example: goldfish, Carassius auratus
        labels[Int(key)] = name                 # store name in dict: class index -> class name
    end
    return labels
end

"""

    read_next_tensor(io::IO)

Read the next tensor from the GGML file.
Returns:
    - name::String (tensor name)
    - data::Array (tensor data)

Only supports Float16, Float32
Other types will throw an error and will be added later.
"""
function read_next_tensor(io::IO)
    n_dims = read(io, Int32)  # number of dimensions
    name_length = read(io, Int32)  # length of the tensor name in bytes
    ttype = read(io, Int32)   # enum above, indicates the data type of the tensor (e.g., Float32, Float16, etc.)
    shape = [Int(read(io, Int32)) for _ in 1:n_dims]  # dimensions of the tensor
    name = String(read(io, name_length))  # tensor name
    
    # Read tensor data based on ttype
    if ttype == 0
        data = Array{Float32}(undef, shape...)  # create an uninitialized array of Float32
    elseif ttype == 1
        data = Array{Float16}(undef, shape...)  # create an uninitialized array of Float16
    else
        throw(ArgumentError("Unsupported ttype: $ttype"))
    end
    read!(io, data)  # read the tensor data into the array
    return name, data
end

"""

    read_all_tensors(io::IO)

Read all tensors until the end of the file.
"""
function read_all_tensors(io::IO)
    tensors = Dict{String, Array}()
    while !eof(io)
        name, data = read_next_tensor(io)
        tensors[name] = data
    end
    return tensors
end

"""

    load_model(path::AbstractString)

Load a GGML model from the specified file path.
load_model(path) -> ViTModel{Float32}
"""
function load_model(path::AbstractString)
    open(path, "r") do f
        check_magic(f)
        hp = read_hyperparams(f)
        labels = read_labels(f)
        raw_tensors = read_all_tensors(f)
        hyperparams = ViTHyperparams(hidden_size = hp.hidden_size, num_hidden_layers = hp.num_hidden_layers,
                                     num_attention_heads = hp.num_attention_heads,
                                     num_classes = hp.num_classes, patch_size = hp.patch_size, img_size = hp.img_size, ftype = hp.ftype, labels = labels)
        
        # Check Tensor Count: 8 global + 12 per block
        expected_tensors = N_GLOBAL_TENSORS + N_TENSORS_PER_BLOCK * hp.num_hidden_layers
        length(raw_tensors) == expected_tensors || error("Model file has $(length(raw_tensors)) tensors, but $expected_tensors were expected")

        # Convert Float16 tensors to Float32 for consistency 
        tensors_32 = Dict{String, Array}(name => convert(Array{Float32}, i) for (name, i) in raw_tensors)

        layers_32 = [ViTBlock{Float32}(
            tensors_32["blocks.$(i).norm1.weight"], tensors_32["blocks.$(i).norm1.bias"],
            tensors_32["blocks.$(i).attn.qkv.weight"], tensors_32["blocks.$(i).attn.qkv.bias"],
            tensors_32["blocks.$(i).attn.proj.weight"], tensors_32["blocks.$(i).attn.proj.bias"],
            tensors_32["blocks.$(i).norm2.weight"], tensors_32["blocks.$(i).norm2.bias"],
            tensors_32["blocks.$(i).mlp.fc1.weight"], tensors_32["blocks.$(i).mlp.fc1.bias"],
            tensors_32["blocks.$(i).mlp.fc2.weight"], tensors_32["blocks.$(i).mlp.fc2.bias"]
        ) for i in 0:hp.num_hidden_layers-1]
        
        # image encode
        enc_img = ViTImageEncoder{Float32}(
            tensors_32["pos_embed"],
            tensors_32["cls_token"],
            tensors_32["patch_embed.proj.weight"],
            reshape(tensors_32["patch_embed.proj.bias"], (1, 1, Int(hp.hidden_size))),  # reshape bias to match dimensions
            layers_32
        )

        # classifier
        classifier = ClassifierHead{Float32}(
            tensors_32["norm.weight"], tensors_32["norm.bias"],
            tensors_32["head.weight"], tensors_32["head.bias"]
        )
        
        return ViTModel(hyperparams, enc_img, classifier, tensors_32)
    end
end
