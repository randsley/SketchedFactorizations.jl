# Randomised range finder against the truncated SVD and pivoted QR: time and error.
#
#     julia --project=benchmark benchmark/rangefinder.jl BACKEND THREADS [quick]
#
# BACKEND and THREADS as for compare.jl; for Accelerate set VECLIB_MAXIMUM_THREADS as well.
# Every method gives a basis of k + 10 columns, except the tolerance version. The error is
# ‖A − QQᵀA‖₂ / σ_{k+1}, whose best value for k + 10 columns is σ_{k+11} / σ_{k+1}. Results are
# appended to benchmark/results/rangefinder.csv, with their provenance; `quick` runs a small
# case without writing results.
const BACKEND = ARGS[1]
const THREADS = parse(Int, ARGS[2])
const QUICK = length(ARGS) >= 3 && ARGS[3] == "quick"
BACKEND in ("openblas", "accelerate") || error("backend must be openblas or accelerate")
BACKEND == "accelerate" && @eval using AppleAccelerate

using BenchmarkTools
using LinearAlgebra
using Random
using SketchedFactorizations
using SketchingOperators

BACKEND == "openblas" && BLAS.set_num_threads(THREADS)

const P = 10
fixed(q, sketch = GaussianSketch) = (A, k) -> rangefinder(A, k; oversample = P, power = q, sketch, seed = 1)
const METHODS = [
    "rangefinder, power 0" => fixed(0),
    "rangefinder, power 1" => fixed(1),
    "rangefinder, power 2" => fixed(2),
    "rangefinder, power 1, sparse sign sketch" => fixed(1, SparseSignSketch),
    "rangefinder, rtol = 1e-2" => (A, k) -> rangefinder(A; rtol = 1e-2, seed = 1),
    "truncated svd(A)" => (A, k) -> svd(A).U[:, 1:(k + P)],
    "GEQP3 qr(A, ColumnNorm())" => (A, k) -> qr(A, ColumnNorm()).Q * Matrix{Float64}(I, size(A, 1), k + P),
]

# A = U Σ Vᵀ with random orthogonal U, V.
function test_matrix(m, n, σ)
    U = Matrix(qr!(randn(Xoshiro(1), m, n)).Q)
    V = Matrix(qr!(randn(Xoshiro(2), n, n)).Q)
    return rmul!(U, Diagonal(σ)) * V'
end
spectra(n) = ["fast, 10^(-i/50)" => [10.0^(-(i - 1) / 50) for i in 1:n],
              "slow, i^(-1/2)" => [1 / sqrt(i) for i in 1:n]]

# From the Gram matrix of the residual: accurate relative to the residual's own norm.
function residual_norm(A, Q)
    R = mul!(copy(A), Q, Q' * A, -1, 1)
    return sqrt(eigmax(Symmetric(R' * R)))
end

grid = QUICK ? [(400, 200, 10)] : [(2_000, 1_000, 50), (20_000, 1_000, 50), (4_000, 2_000, 100)]
machine = Sys.cpu_info()[1].model
blasinfo = BACKEND == "accelerate" ? "Accelerate" : basename(BLAS.get_config().loaded_libs[1].libname)
# Provenance; the AppleAccelerate version is empty for OpenBLAS runs.
const PROVENANCE = (Libc.strftime("%Y-%m-%d", time()), pkgversion(SketchingOperators),
                    BACKEND == "accelerate" ? pkgversion(AppleAccelerate) : "")
println("$machine, Julia $VERSION, $blasinfo, $THREADS BLAS threads, ", join(PROVENANCE, ", "))

const FILE = joinpath(@__DIR__, "results", "rangefinder.csv")
out = QUICK ? devnull : open(FILE, "a")
if !QUICK && filesize(FILE) == 0
    println(out, "machine,julia,backend,threads,m,n,k,spectrum,method,columns,samples,min_s,median_s,max_s,relative_error,orthogonality,date,sketchingoperators,appleaccelerate")
end
for (m, n, k) in grid, (spectrum, σ) in spectra(n)
    A = test_matrix(m, n, σ)
    println("$m × $n, k = $k, $spectrum; best possible error: ", round(σ[k + P + 1] / σ[k + 1], sigdigits = 2))
    for (name, f) in METHODS
        f(randn(Xoshiro(0), 100, 50), 5)       # compile on a small matrix
        Q = f(A, k)
        err = residual_norm(A, Q) / σ[k + 1]
        orth = opnorm(Q' * Q - I)
        t = (@benchmark $f($A, $k) samples = 5 evals = 1 seconds = (QUICK ? 1 : 4)).times ./ 1e9
        println("  ", rpad(name, 42), rpad("$(size(Q, 2)) columns", 14), "median ",
                rpad(round(median(t), sigdigits = 3), 9), "s (", length(t), "), error ",
                round(err, sigdigits = 3), ", orth ", round(orth, sigdigits = 2))
        println(out, join((machine, VERSION, blasinfo, THREADS, m, n, k, "\"$spectrum\"",
                           "\"$name\"", size(Q, 2), length(t), minimum(t), median(t), maximum(t),
                           err, orth, PROVENANCE...), ","))
        flush(out)
    end
end
QUICK || close(out)
