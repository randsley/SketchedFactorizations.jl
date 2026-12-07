using SketchedFactorizations
using Test
using Aqua
using JET

@testset "SketchedFactorizations" begin
    @testset "Code quality (Aqua)" begin
        # stale_deps is off while src/ is still stubs; re-enable once the declared deps are used.
        Aqua.test_all(SketchedFactorizations; stale_deps = false)
    end
    @testset "Static analysis (JET)" begin
        JET.test_package(SketchedFactorizations; target_modules = (SketchedFactorizations,))
    end
end
