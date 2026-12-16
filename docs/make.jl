using VisionTransformer
using Documenter
using DocumenterMermaid

DocMeta.setdocmeta!(VisionTransformer, :DocTestSetup, :(using VisionTransformer); recursive=true)

makedocs(;
    modules=[VisionTransformer],
    authors="Sven Hoferichter <s.hoferichter@campus.tu-berlin.de>, Author 2 <email>, Author 3 <email>, Author 4 <email>",
    sitename="VisionTransformer.jl",
    format=Documenter.HTML(;
        canonical="https://Svenxdxcdx.github.io/ViT.jl",
        edit_link="master",
        assets=["assets/mermaid.js"],
    ),
    pages=[
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "Usage Example" => "usage_example.md",
        "Software Architecture" => "sw_architecture.md",
        "API Reference" => "api.md"
    ],
)

deploydocs(;
    repo="github.com/Svenxdxcdx/ViT.jl",
    devbranch="master",
)
