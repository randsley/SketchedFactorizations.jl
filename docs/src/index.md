# SketchedFactorizations.jl

Randomised matrix factorisations built on sketching. Implemented: CholeskyQR with randomisation and pivoting (CQRRPT), a rank-revealing QR factorisation for tall matrices. Randomised SVD, interpolative decompositions and QR for general matrices are planned.

## Example

```julia
using LinearAlgebra, SketchedFactorizations

A = randn(100_000, 200)
F = cqrrpt(A)                          # A[:, F.p] ≈ F.Q * F.R
F.rank                                 # numerical rank
norm(A[:, F.p] - F.Q * F.R) / norm(A)  # relative error, near machine precision
```

See [Algorithms](algorithms.md) for how it works and how the rank is chosen, [Benchmarks](benchmarks.md)
for timings against LAPACK and CholeskyQR2, and the [API](api.md) page for the options and the
in-place version, [`cqrrpt!`](@ref).
