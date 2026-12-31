"""
    SketchedFactorizations

Randomised matrix factorisations built on sketching. Implemented: CholeskyQR with randomisation and pivoting (CQRRPT), a rank-revealing QR factorisation for tall matrices. Randomised SVD, interpolative decompositions and QR for general matrices are planned.
"""
module SketchedFactorizations

using LinearAlgebra: LinearAlgebra, Factorization, ColumnNorm, Hermitian, NoPivot,
    UpperTriangular, cholesky!, issuccess, lmul!, mul!, qr!, rdiv!
using Random: Random, AbstractRNG
using SketchingOperators: AbstractSketch, SparseSignSketch

export CQRRPT, CQRRPTWorkspace, cqrrpt, cqrrpt!, default_cqrrpt_sketch

include("factorizations.jl")
include("qr/cqrrpt.jl")
include("qr/bqrrp.jl")
include("svd/rangefinder.jl")
include("svd/blockkrylov.jl")
include("id/interpolative.jl")
include("estimation/errors.jl")

end # module
