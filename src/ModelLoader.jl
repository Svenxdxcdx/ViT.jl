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

function load_model(path::AbstractString)
    open(path, "r") do f
        check_magic(f)
        hp = read_hyperparams(f)
        labels = read_labels(f)

        hyperparams = ViTHyperparams(hidden_size = hp.hidden_size, num_hidden_layers = hp.num_hidden_layers,
                                     num_attention_heads = hp.num_attention_heads,
                                     num_classes = hp.num_classes, patch_size = hp.patch_size, img_size = hp.img_size, ftype = hp.ftype, labels = labels)
        
        
        return model_data
    end
end



