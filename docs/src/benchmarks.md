# Benchmarks

CQRRPT against LAPACK's pivoted QR (GEQP3, `qr(A, ColumnNorm())`), unpivoted Householder QR
(GEQRF, `qr(A)`) and CholeskyQR2, on tall Gaussian matrices `randn(m, n)`.

**Setup.** Apple M1 (4 performance + 4 efficiency cores, 16 GB), macOS, Julia 1.13.3,
2026-12-08. BLAS/LAPACK: OpenBLAS 0.3.30 (Julia's default) and Apple Accelerate through
AppleAccelerate.jl 0.5. CQRRPT uses its defaults (sparse sign sketch, 4 nonzeros per column,
`γ = 1.25`); the time includes copying `A`, as for `qr`. Medians of up to 5 samples
(BenchmarkTools; fewer for runs over 30 s). Script: `benchmark/compare.jl`; raw results,
with minima, maxima, sample counts and error measures for every method:
`benchmark/results/compare.csv`. The 10⁶ × 1000 case (8 GB) did not fit in memory alongside
its copies and was skipped.

Each table gives CQRRPT's median time and, for every other method, **its time divided by
CQRRPT's**: above 1 means CQRRPT was faster.

- *Householder + Q* forms the explicit `m × n` factor `Matrix(F.Q)`, as CQRRPT does; it is the
  like-for-like comparison. *Implicit Q* leaves `Q` as Householder reflectors.
- *Gaussian sketch* is CQRRPT with a dense Gaussian sketch instead of the default.
- CholeskyQR2 is unpivoted and fails once `κ(A)` exceeds about 10⁸ (see the test suite);
  these Gaussian matrices are well conditioned, which is its best case.


### OpenBLAS 0.3.30, 1 thread

| m × n | CQRRPT (s) | GEQP3 | Householder + Q | Householder, implicit Q | CholeskyQR2 | Gaussian sketch | CQRRPT ‖QᴴQ − I‖₂ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 10000 × 50 | 0.0055 | 1.4× | 1.3× | 0.78× | 0.88× | 1.3× | 2.6e-15 |
| 10000 × 200 | 0.042 | 2.0× | 1.6× | 0.74× | 1.1× | 1.5× | 3.6e-15 |
| 10000 × 1000 | 0.86 | 1.7× | 1.7× | 0.62× | 1.1× | 1.6× | 5.6e-15 |
| 100000 × 50 | 0.059 | 1.4× | 1.3× | 0.79× | 0.88× | 1.3× | 4.6e-15 |
| 100000 × 200 | 0.41 | 2.1× | 1.8× | 0.8× | 1.1× | 1.6× | 7.7e-15 |
| 100000 × 1000 | 7.2 | 2.1× | 2.1× | 0.76× | 1.2× | 1.7× | 1.0e-14 |
| 1000000 × 50 | 0.59 | 1.6× | 1.3× | 0.82× | 0.89× | 1.3× | 1.4e-14 |
| 1000000 × 200 | 4.1 | 2.5× | 1.8× | 0.83× | 1.1× | 1.6× | 2.2e-14 |

### OpenBLAS 0.3.30, 8 threads

| m × n | CQRRPT (s) | GEQP3 | Householder + Q | Householder, implicit Q | CholeskyQR2 | Gaussian sketch | CQRRPT ‖QᴴQ − I‖₂ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 10000 × 50 | 0.0062 | 1.3× | 1.4× | 0.71× | 1.1× | 0.98× | 2.6e-15 |
| 10000 × 200 | 0.028 | 2.0× | 2.0× | 1.2× | 0.74× | 1.5× | 3.8e-15 |
| 10000 × 1000 | 0.36 | 3.0× | 2.5× | 0.98× | 0.88× | 1.6× | 6.2e-15 |
| 100000 × 50 | 0.056 | 1.5× | 1.8× | 1.2× | 0.76× | 1.3× | 4.6e-15 |
| 100000 × 200 | 0.21 | 3.9× | 2.6× | 1.6× | 0.83× | 1.6× | 8.9e-15 |
| 100000 × 1000 | 2.5 | 4.0× | 3.1× | 1.4× | 1.2× | 1.7× | 1.1e-14 |
| 1000000 × 50 | 0.47 | 2.0× | 1.7× | 1.2× | 0.77× | 1.1× | 1.4e-14 |
| 1000000 × 200 | 1.7 | 4.9× | 3.1× | 1.8× | 1.1× | 1.7× | 2.3e-14 |

### Accelerate, 1 thread

| m × n | CQRRPT (s) | GEQP3 | Householder + Q | Householder, implicit Q | CholeskyQR2 | Gaussian sketch | CQRRPT ‖QᴴQ − I‖₂ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 10000 × 50 | 0.0028 | 1.6× | 1.6× | 1.1× | 0.58× | 1.0× | 1.7e-14 |
| 10000 × 200 | 0.015 | 3.1× | 3.1× | 1.3× | 0.82× | 1.4× | 3.3e-14 |
| 10000 × 1000 | 0.26 | 4.4× | 3.4× | 1.2× | 0.85× | 1.4× | 4.1e-14 |
| 100000 × 50 | 0.033 | 2.1× | 2.0× | 1.3× | 0.66× | 1.1× | 6.8e-14 |
| 100000 × 200 | 0.18 | 4.2× | 2.6× | 1.4× | 0.86× | 1.4× | 9.2e-14 |
| 100000 × 1000 | 2.3 | 4.9× | 3.5× | 1.4× | 1.0× | 1.4× | 1.2e-13 |
| 1000000 × 50 | 0.33 | 2.4× | 2.1× | 1.4× | 0.64× | 1.1× | 1.6e-13 |
| 1000000 × 200 | 1.9 | 4.4× | 2.6× | 1.4× | 0.88× | 1.3× | 2.9e-13 |

The Accelerate runs with 8 threads (`VECLIB_MAXIMUM_THREADS=8`) matched the 1-thread runs to
within a few per cent for every method and size, so either the setting had no effect or
Accelerate's matrix coprocessor does not use more threads; the table shows the 1-thread run.

## Findings

- **Against pivoted QR (GEQP3)**, the factorisation CQRRPT replaces, CQRRPT was faster at every
  size: 1.4–2.5× with one OpenBLAS thread, 1.3–4.9× with eight, 1.6–4.9× with Accelerate. The
  gap grows with `n`, since GEQP3 performs a large share of its work as matrix–vector operations, which run far below peak speed.
- **Against Householder QR with explicit `Q`**, CQRRPT was 1.3–3.5× faster. Against
  Householder QR that leaves `Q` implicit, it was slower with one OpenBLAS thread (0.6–0.8×)
  and between 0.7× and 1.8× with eight threads or Accelerate (slower only at 10⁴ × 50 and 10⁴ × 1000 with eight OpenBLAS threads).
- **CholeskyQR2** was usually faster (CQRRPT took 0.8–1.7× its time), as expected: it does
  less work and no pivoting. It gives no rank information and breaks down on ill-conditioned
  matrices, which CQRRPT handles.
- **Sparse versus Gaussian sketch**: the default sparse sign sketch was as fast or faster at
  every size (up to 1.7×; equal within noise at 10⁴ × 50), with the same accuracy, so it stays the default.
- **Accuracy**: reconstruction errors were below 3·10⁻¹⁵ for every method. CQRRPT's
  orthogonality loss grows with `m` (as the paper's bound for the CholeskyQR step does,
  proportional to `mn·u`): up to 2.3·10⁻¹⁴ with OpenBLAS, and about ten times more with
  Accelerate, up to 2.9·10⁻¹³ at 10⁶ × 200. Householder QR and CholeskyQR2 stayed below
  10⁻¹³ on both. The test suite's bound of `10 n · eps` was calibrated at `m = 2000` with
  OpenBLAS and does not hold at these sizes with Accelerate.
