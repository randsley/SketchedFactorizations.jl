# Benchmark suite for SketchedFactorizations (BenchmarkTools `SUITE` convention).
# Small sizes, for tracking regressions; `compare.jl` runs the full comparison with LAPACK.
using BenchmarkTools
using LinearAlgebra
using Random
using SketchedFactorizations

const SUITE = BenchmarkGroup()

let g = SUITE["cqrrpt"] = BenchmarkGroup()
    for (m, n) in ((10_000, 50), (100_000, 100))
        A = randn(Xoshiro(1), m, n)
        g["allocating $m×$n"] = @benchmarkable cqrrpt($A; seed = 1)
        ws = CQRRPTWorkspace(Float64, m, n)
        g["in place $m×$n"] = @benchmarkable cqrrpt!(B, $ws; seed = 1) setup = (B = copy($A))
    end
end
