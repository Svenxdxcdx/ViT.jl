const GGML_FILE_MAGIC = 0x67676d6c # "ggml" in ASCII, first 4 bytes of every model file
const GGML_QNT_VERSION_FACTOR = 1000 # ftype % 1000 removes quantization version (bsp 2007 -> 7)

function check_magic(io::IO)
    magic = read(io, UInt32) # first 4 bytes of the file
    if magic != GGML_FILE_MAGIC
        throw(ArgumentError("Invalid GGML file"))
    end
end

function read_hyperparams(io::IO)
    # Read hyperparameters from the file
    # every 4 bytes
    # bytes 4-31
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

#= enum ggml_type {
        GGML_TYPE_F32  = 0,
        GGML_TYPE_F16  = 1,
        GGML_TYPE_Q4_0 = 2,
        GGML_TYPE_Q4_1 = 3,
        // GGML_TYPE_Q4_2 = 4, support has been removed
        // GGML_TYPE_Q4_3 (5) support has been removed
        GGML_TYPE_Q5_0 = 6,
        GGML_TYPE_Q5_1 = 7,
        GGML_TYPE_Q8_0 = 8,
        GGML_TYPE_Q8_1 = 9,
        // k-quantizations
        GGML_TYPE_Q2_K = 10,
        GGML_TYPE_Q3_K = 11,
        GGML_TYPE_Q4_K = 12,
        GGML_TYPE_Q5_K = 13,
        GGML_TYPE_Q6_K = 14,
        GGML_TYPE_Q8_K = 15,
        GGML_TYPE_I8,
        GGML_TYPE_I16,
        GGML_TYPE_I32,
        GGML_TYPE_COUNT,
    };
=#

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

function read_all_tensors(io::IO)
    tensors = Dict{String, Array}()
    while !eof(io)
        name, data = read_next_tensor(io)
        tensors[name] = data
    end
    return tensors
end

function load_model(path::AbstractString)
    open(path, "r") do f
        check_magic(f)
        hp = read_hyperparams(f)
        labels = read_labels(f)
        tensors = read_all_tensors(f)
        hyperparams = ViTHyperparams(hidden_size = hp.hidden_size, num_hidden_layers = hp.num_hidden_layers,
                                     num_attention_heads = hp.num_attention_heads,
                                     num_classes = hp.num_classes, patch_size = hp.patch_size, img_size = hp.img_size, ftype = hp.ftype, labels = labels)
        
        
        return hyperparams, tensors
    end
end



