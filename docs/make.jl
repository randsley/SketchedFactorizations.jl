using SketchedFactorizations
using Documenter
using DocumenterCitations

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear)

DocMeta.setdocmeta!(SketchedFactorizations, :DocTestSetup, :(using SketchedFactorizations); recursive=true)

makedocs(;
    modules=[SketchedFactorizations],
    authors="Nigel Randsley",
    sitename="SketchedFactorizations.jl",
    plugins=[bib],
    format=Documenter.HTML(;
        canonical="https://randsley.github.io/SketchedFactorizations.jl",
        edit_link="main",
    ),
    pages=[
        "Home" => "index.md",
        "Algorithms" => "algorithms.md",
        "Benchmarks" => "benchmarks.md",
        "API" => "api.md",
        "References" => "references.md",
    ],
)

deploydocs(;
    repo="github.com/randsley/SketchedFactorizations.jl",
    devbranch="main",
)
