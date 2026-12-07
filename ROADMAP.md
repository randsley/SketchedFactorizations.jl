# Roadmap

## v0.1: CQRRPT
- [ ] `CQRRPT` factorization type, subtype of `LinearAlgebra.Factorization`
- [ ] Sketch, pivoted QR of the sketch, preconditioning, CholeskyQR
- [ ] Validation against RandLAPACK outputs on shared test matrices
- [ ] Error measures: ‖AP − QR‖_F / ‖A‖_F and ‖I − QᵀQ‖₂
- [ ] Baselines: LAPACK GEQP3, unpivoted Householder QR, CholeskyQR2

## v0.2: low-rank
- [ ] Randomized range finder with power iteration
- [ ] Block-Krylov SVD with adaptive block size
- [ ] Interpolative decomposition from CQRRPT/BQRRP

## v0.3: general matrices and hardware
- [ ] BQRRP
- [ ] Apple Accelerate and Metal benchmarking
- [ ] Mixed-precision variants

## Before registration
- [ ] Register SketchingOperators.jl first and replace the local `[sources]` path entry
