# SketchedFactorizations.jl

[![CI](https://github.com/randsley/SketchedFactorizations.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/randsley/SketchedFactorizations.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Dev docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://randsley.github.io/SketchedFactorizations.jl/dev/)

Randomized matrix factorizations built on sketching: CholeskyQR with randomization and pivoting (CQRRPT) for tall matrices, randomized block-Krylov SVD, and interpolative decompositions, with a posteriori error estimates.

Planned algorithms:

- CQRRPT for tall matrices, validated against the RandLAPACK reference implementation
- BQRRP for general matrices
- Randomized range finder and block-Krylov SVD
- Interpolative decompositions

Sketching is provided by [SketchingOperators.jl](https://github.com/randsley/SketchingOperators.jl).

Status: early development, not yet registered.
