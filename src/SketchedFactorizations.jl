"""
    SketchedFactorizations

Randomized matrix factorizations built on sketching: CholeskyQR with randomization and pivoting (CQRRPT) for tall matrices, randomized block-Krylov SVD, and interpolative decompositions, with a posteriori error estimates.
"""
module SketchedFactorizations

include("factorizations.jl")
include("qr/cqrrpt.jl")
include("qr/bqrrp.jl")
include("svd/rangefinder.jl")
include("svd/blockkrylov.jl")
include("id/interpolative.jl")
include("estimation/errors.jl")

end # module
