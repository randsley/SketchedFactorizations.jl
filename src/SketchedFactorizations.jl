"""
    SketchedFactorizations

Randomised matrix factorisations built on sketching. Implemented: CholeskyQR with randomisation and pivoting (CQRRPT), a rank-revealing QR factorisation for tall matrices; and randomised range finders, for a target rank or a tolerance, with an error bound. Randomised SVD, interpolative decompositions and QR for general matrices are planned.
"""
module SketchedFactorizations

using LinearAlgebra: LinearAlgebra, Factorization, ColumnNorm, Hermitian, I, LAPACK, NoPivot,
    UpperTriangular, cholesky!, issuccess, lmul!, mul!, norm, qr!, rdiv!, rmul!
using Random: Random, AbstractRNG, Xoshiro
using SketchingOperators: AbstractSketch, GaussianSketch, SparseSignSketch

export CQRRPT, CQRRPTWorkspace, cqrrpt, cqrrpt!, default_cqrrpt_sketch
export RangeFinderWorkspace, range_error, rangefinder, rangefinder!

include("factorizations.jl")
include("qr/cqrrpt.jl")
include("qr/bqrrp.jl")
include("svd/rangefinder.jl")
include("svd/blockkrylov.jl")
include("id/interpolative.jl")
include("estimation/errors.jl")

end # module
