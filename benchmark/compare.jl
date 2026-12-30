# CQRRPT against LAPACK and CholeskyQR2 (v0.1 plan, step 5).
#
#     julia --project=benchmark benchmark/compare.jl BACKEND THREADS [quick]
#
# BACKEND is `openblas` or `accelerate` (Apple's BLAS/LAPACK through AppleAccelerate.jl);
# THREADS the BLAS thread count. For Accelerate the thread count is set by the
# environment variable VECLIB_MAXIMUM_THREADS before Julia starts, so run, for example,
#     VECLIB_MAXIMUM_THREADS=1 julia --project=benchmark benchmark/compare.jl accelerate 1
# Results are appended to benchmark/results/compare.csv, each row with the run date and the
# SketchingOperators and AppleAccelerate versions; `quick` runs a small grid without
# writing results.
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

# CholeskyQR2 (CholeskyQR twice); `nothing` if the Gram matrix is not positive definite.
function cholqr2(A)
    C1 = cholesky!(Hermitian(A' * A); check = false)
    issuccess(C1) || return nothing
    Q = A / C1.U
    C2 = cholesky!(Hermitian(Q' * Q); check = false)
    issuccess(C2) || return nothing
    rdiv!(Q, C2.U)
    return Q, C2.U * C1.U
end

gaussian_cqrrpt(T, d, m; seed) = GaussianSketch(T, d, m; seed)

# Each method returns (Q, R, p) for the error measures; p = nothing when unpivoted.
const METHODS = [
    "CQRRPT (SASO k=4)" => A -> (F = cqrrpt(A; seed = 1); (F.Q, F.R, F.p)),
    "CQRRPT (Gaussian)" => A -> (F = cqrrpt(A; sketch = gaussian_cqrrpt, seed = 1); (F.Q, F.R, F.p)),
    "GEQP3 qr(A, ColumnNorm())" => A -> (F = qr(A, ColumnNorm()); (F.Q, F.R, F.p)),
    "Householder qr(A), implicit Q" => A -> (F = qr(A); (F.Q, F.R, nothing)),
    "Householder qr(A) + Matrix(Q)" => A -> (F = qr(A); (Matrix(F.Q), F.R, nothing)),
    "CholeskyQR2" => A -> (r = cholqr2(A); r === nothing ? nothing : (r[1], r[2], nothing)),
]

function errors(A, out)
    out === nothing && return (NaN, NaN)
    Q, R, p = out
    n = size(A, 2)
    Qm = Q isa AbstractMatrix ? Q : Q * Matrix{eltype(A)}(I, size(A, 1), n)
    Ap = p === nothing ? A : A[:, p]
    return norm(Ap - Qm * R) / norm(A), opnorm(Qm' * Qm - I)
end

grid = QUICK ? [(2_000, 20)] :
       [(m, n) for m in (10^4, 10^5, 10^6) for n in (50, 200, 1000) if m * n <= 2 * 10^8]

blasinfo = BACKEND == "accelerate" ? "Accelerate" : basename(BLAS.get_config().loaded_libs[1].libname)
machine = Sys.cpu_info()[1].model
# Provenance, written with every row; the AppleAccelerate version is empty for OpenBLAS runs.
const RUNDATE = Libc.strftime("%Y-%m-%d", time())
const SKETCHVERSION = pkgversion(SketchingOperators)
const AAVERSION = BACKEND == "accelerate" ? pkgversion(AppleAccelerate) : ""
println("$(machine), Julia $(VERSION), $(blasinfo), $(THREADS) BLAS threads, ",
        "SketchingOperators $(SKETCHVERSION)",
        BACKEND == "accelerate" ? ", AppleAccelerate $(AAVERSION)" : "")

out = QUICK ? devnull : open(joinpath(@__DIR__, "results", "compare.csv"), "a")
if !QUICK && filesize(joinpath(@__DIR__, "results", "compare.csv")) == 0
    println(out, "machine,julia,backend,threads,m,n,method,samples,min_s,median_s,max_s,canonical_gflops,reconstruction,orthogonality,date,sketchingoperators,appleaccelerate")
end
for (m, n) in grid
    A = randn(Xoshiro(m + n), m, n)
    flops = 2 * m * n^2 - 2 * n^3 / 3      # GEQRF flop count: the paper's "canonical" rate
    for (name, f) in METHODS
        f(randn(Xoshiro(0), 200, 10))      # compile on a small matrix
        rec, orth = errors(A, f(A))
        b = @benchmark $f($A) samples = 5 evals = 1 seconds = (QUICK ? 1 : 30)
        t = b.times ./ 1e9
        med = median(t)
        println(rpad("$m × $n", 14), rpad(name, 32), "median ", round(med, sigdigits = 3), " s (",
                length(t), " samples), ", round(flops / med / 1e9, sigdigits = 3), " GF/s, rec ",
                round(rec, sigdigits = 2), ", orth ", round(orth, sigdigits = 2))
        println(out, join((machine, VERSION, blasinfo, THREADS, m, n, "\"$name\"", length(t),
                           minimum(t), med, maximum(t), flops / med / 1e9, rec, orth,
                           RUNDATE, SKETCHVERSION, AAVERSION), ","))
        flush(out)
    end
end
QUICK || close(out)
