# SketchedFactorizations.jl

Randomised matrix factorisations built on sketching. Implemented: CholeskyQR with randomisation and pivoting (CQRRPT), a rank-revealing QR factorisation for tall matrices; and randomised range finders, for a target rank or a tolerance, with an error bound. Randomised SVD, interpolative decompositions and QR for general matrices are planned.

## Example

```julia
using LinearAlgebra, SketchedFactorizations

A = randn(100_000, 200)
F = cqrrpt(A)                          # A[:, F.p] ≈ F.Q * F.R
F.rank                                 # numerical rank
norm(A[:, F.p] - F.Q * F.R) / norm(A)  # relative error, near machine precision

B = [1 / (i + j) for i in 1:2000, j in 1:1000]
Q = rangefinder(B, 10)                 # orthonormal basis: Q * Q' * B ≈ B
range_error(B, Q)                      # upper bound on opnorm(B - Q * Q' * B)
Q = rangefinder(B; rtol = 1e-6)        # as many columns as the tolerance needs
```

See [Algorithms](algorithms.md) for how it works and how the rank is chosen, [Benchmarks](benchmarks.md)
for timings against LAPACK and CholeskyQR2, and the [API](api.md) page for the options and the
in-place version, [`cqrrpt!`](@ref).
