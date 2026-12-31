# SketchedFactorizations.jl

[![CI](https://github.com/randsley/SketchedFactorizations.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/randsley/SketchedFactorizations.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Dev docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://randsley.github.io/SketchedFactorizations.jl/dev/)

Randomised matrix factorisations built on sketching. Implemented: CholeskyQR with randomisation and pivoting (CQRRPT), a rank-revealing QR factorisation for tall matrices. Randomised SVD, interpolative decompositions and QR for general matrices are planned.

```julia
using LinearAlgebra, SketchedFactorizations

A = randn(100_000, 200)
F = cqrrpt(A)                          # A[:, F.p] ≈ F.Q * F.R
F.rank                                 # numerical rank
norm(A[:, F.p] - F.Q * F.R) / norm(A)  # relative error, near machine precision
```

`cqrrpt!` is the in-place version, with a reusable workspace. The algorithm is from [Melnichenko et al. (2023)](https://arxiv.org/abs/2311.08316). [Benchmarks](https://randsley.github.io/SketchedFactorizations.jl/dev/benchmarks/) compare it with LAPACK's pivoted and unpivoted QR and with CholeskyQR2.

Planned:

- Randomised range finder and block-Krylov SVD
- Interpolative decompositions
- BQRRP, pivoted QR for general matrices

Sketching is provided by [SketchingOperators.jl](https://github.com/randsley/SketchingOperators.jl). Requires Julia 1.11 or later.
