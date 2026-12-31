using SketchedFactorizations
using Test
using Aqua
using JET

@testset "SketchedFactorizations" begin
    @testset "Code quality (Aqua)" begin
        Aqua.test_all(SketchedFactorizations)
    end
    @testset "Static analysis (JET)" begin
        JET.test_package(SketchedFactorizations; target_modules = (SketchedFactorizations,))
    end
    include("utils.jl")
    include("cqrrpt.jl")
    include("rangefinder.jl")
end
