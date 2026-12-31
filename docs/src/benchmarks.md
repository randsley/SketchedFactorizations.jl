# Benchmarks

## CQRRPT

CQRRPT against LAPACK's pivoted QR (GEQP3, `qr(A, ColumnNorm())`), unpivoted Householder QR
(GEQRF, `qr(A)`) and CholeskyQR2, on tall Gaussian matrices `randn(m, n)`.

**Setup.** Apple M1 (4 performance + 4 efficiency cores, 16 GB), macOS, Julia 1.13.5,
2026-12-30. BLAS/LAPACK: OpenBLAS 0.3.30 (Julia's default) and Apple Accelerate through
AppleAccelerate.jl 0.9.0. Sketches: SketchingOperators.jl 0.2.0. CQRRPT uses its defaults (sparse sign sketch, 4 nonzeros per column,
`γ = 1.25`); the time includes copying `A`, as for `qr`. Medians of up to 5 samples
(BenchmarkTools; fewer for runs over 30 s). Script: `benchmark/compare.jl`; raw results,
with minima, maxima, sample counts and error measures for every method:
`benchmark/results/compare.csv`, which also keeps the run of 2026-12-08 (see
[Changes since the first run](@ref)). The 10⁶ × 1000 case (8 GB) did not fit in memory alongside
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
| 10000 × 50 | 0.0053 | 1.4× | 1.4× | 0.82× | 0.93× | 1.3× | 2.1e-15 |
| 10000 × 200 | 0.041 | 2.0× | 1.7× | 0.77× | 1.1× | 1.6× | 3.8e-15 |
| 10000 × 1000 | 0.85 | 1.7× | 1.7× | 0.63× | 1.1× | 1.6× | 5.9e-15 |
| 100000 × 50 | 0.051 | 1.7× | 1.5× | 0.92× | 1.0× | 1.3× | 5.6e-15 |
| 100000 × 200 | 0.39 | 2.3× | 1.9× | 0.86× | 1.2× | 1.6× | 8.0e-15 |
| 100000 × 1000 | 7.1 | 2.2× | 2.2× | 0.78× | 1.3× | 1.7× | 9.6e-15 |
| 1000000 × 50 | 0.51 | 1.9× | 1.5× | 0.94× | 1.0× | 1.3× | 1.3e-14 |
| 1000000 × 200 | 3.8 | 2.7× | 2.1× | 0.88× | 1.2× | 1.7× | 2.8e-14 |

### OpenBLAS 0.3.30, 8 threads

| m × n | CQRRPT (s) | GEQP3 | Householder + Q | Householder, implicit Q | CholeskyQR2 | Gaussian sketch | CQRRPT ‖QᴴQ − I‖₂ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 10000 × 50 | 0.0069 | 1.8× | 1.2× | 0.80× | 1.2× | 1.2× | 2.1e-15 |
| 10000 × 200 | 0.028 | 2.3× | 2.2× | 1.2× | 0.87× | 1.5× | 3.7e-15 |
| 10000 × 1000 | 0.35 | 3.2× | 2.4× | 1.1× | 0.92× | 1.7× | 6.4e-15 |
| 100000 × 50 | 0.057 | 1.4× | 1.7× | 1.1× | 0.81× | 1.0× | 5.6e-15 |
| 100000 × 200 | 0.17 | 4.4× | 3.0× | 2.0× | 1.1× | 1.7× | 8.2e-15 |
| 100000 × 1000 | 2.4 | 4.2× | 3.5× | 1.4× | 1.3× | 1.9× | 1.0e-14 |
| 1000000 × 50 | 0.35 | 2.7× | 2.3× | 1.6× | 0.99× | 1.2× | 1.3e-14 |
| 1000000 × 200 | 1.4 | 5.8× | 3.7× | 2.3× | 1.5× | 2.0× | 2.8e-14 |

### Accelerate, 1 thread

| m × n | CQRRPT (s) | GEQP3 | Householder + Q | Householder, implicit Q | CholeskyQR2 | Gaussian sketch | CQRRPT ‖QᴴQ − I‖₂ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 10000 × 50 | 0.0025 | 1.8× | 1.8× | 1.3× | 0.66× | 0.98× | 1.4e-14 |
| 10000 × 200 | 0.013 | 3.6× | 3.3× | 1.5× | 0.94× | 1.4× | 3.2e-14 |
| 10000 × 1000 | 0.24 | 4.8× | 3.7× | 1.3× | 0.91× | 1.4× | 4.1e-14 |
| 100000 × 50 | 0.025 | 2.8× | 2.7× | 1.8× | 0.85× | 1.2× | 5.7e-14 |
| 100000 × 200 | 0.16 | 4.9× | 3.0× | 1.6× | 1.0× | 1.4× | 1.0e-13 |
| 100000 × 1000 | 2.1 | 5.7× | 3.9× | 1.5× | 1.1× | 1.6× | 1.2e-13 |
| 1000000 × 50 | 0.25 | 3.3× | 2.8× | 1.9× | 0.85× | 1.2× | 1.3e-13 |
| 1000000 × 200 | 1.6 | 5.4× | 3.0× | 1.7× | 1.1× | 1.4× | 2.8e-13 |

The table shows the 1-thread Accelerate run. With 8 threads (`VECLIB_MAXIMUM_THREADS=8`)
CQRRPT's median times were within 6% of these at every size. GEQP3 gained most from the
setting, taking up to 23% less time (at 10⁶ × 50); its ratios with 8 threads were 1.7–5.1×.

### Findings

- **Against pivoted QR (GEQP3)**, the factorisation CQRRPT replaces, CQRRPT was faster at every
  size: 1.4–2.7× with one OpenBLAS thread, 1.4–5.8× with eight, 1.7–5.7× with Accelerate. The
  gap tends to grow with `n`, since GEQP3 performs a large share of its work as matrix–vector
  operations, which run far below peak speed.
- **Against Householder QR with explicit `Q`**, CQRRPT was 1.2–3.9× faster. Against
  Householder QR that leaves `Q` implicit, it was slower with one OpenBLAS thread (0.63–0.94×)
  and between 0.8× and 2.3× with eight threads or Accelerate (slower only at 10⁴ × 50 with
  eight OpenBLAS threads).
- **CholeskyQR2** and CQRRPT were close: CholeskyQR2 took 0.66–1.5× CQRRPT's time. It was
  faster on the 50-column matrices and at 10⁴ rows with Accelerate; CQRRPT was level or faster
  from 10⁵ × 200 upwards on both backends. CholeskyQR2 does no pivoting, gives no rank
  information and breaks down on ill-conditioned matrices, which CQRRPT handles.
- **Sparse versus Gaussian sketch**: the default sparse sign sketch was as fast or faster at
  every size (up to 2.0×; equal within noise at 10⁴ × 50 with Accelerate), with the same
  accuracy, so it stays the default.
- **Accuracy**: reconstruction errors were below 3·10⁻¹⁵ for every method. CQRRPT's
  orthogonality loss grows with `m` (as the paper's bound for the CholeskyQR step does,
  proportional to `mn·u`): up to 2.8·10⁻¹⁴ with OpenBLAS, and about ten times more with
  Accelerate, up to 2.8·10⁻¹³ at 10⁶ × 200 (3.0·10⁻¹³ with the Gaussian sketch). Householder
  QR and CholeskyQR2 stayed below 10⁻¹³ on both. The test suite's bound of `10 n · eps` was
  calibrated at `m = 2000` with OpenBLAS and does not hold at these sizes with Accelerate.
  These figures are for version 0.1.0. Later versions sum the Gram matrix over blocks of rows,
  which brought the loss at 10⁶ × 200 down to 9.0·10⁻¹⁵ with Accelerate and 7.2·10⁻¹⁵ with
  OpenBLAS, for at most about 6% more time (2026-12-31, same machine).
- **Noise**: with eight OpenBLAS threads the slowest sample often took 1.3–2 times as long as
  the fastest at the smaller sizes, and occasionally more, so small differences there mean little.

### Changes since the first run

The first run, on 2026-12-08, used the same machine and script with Julia 1.13.3,
AppleAccelerate 0.5 and SketchingOperators 0.1.0 (its development version, before
registration). Change in median time from that run to this one, as the geometric mean over the
eight sizes (negative is faster):

| Backend, threads | CQRRPT | Gaussian sketch | GEQP3 | Householder + Q | Householder, implicit Q | CholeskyQR2 |
|:--|--:|--:|--:|--:|--:|--:|
| OpenBLAS, 1 | −6% | −4% | +1% | +2% | +1% | +1% |
| OpenBLAS, 8 | −7% | −2% | +7% | +1% | +3% | +9% |
| Accelerate, 1 | −14% | −12% | +4% | +1% | +2% | +2% |
| Accelerate, 8 | −13% | −6% | +6% | +3% | +4% | +4% |

CQRRPT gained most on 50-column matrices with 10⁵ or 10⁶ rows (20–25% with Accelerate). The
faster sketching of SketchingOperators 0.2 is the likely cause, but Julia, AppleAccelerate and
SketchingOperators all changed between the runs and their effects were not measured separately.

## Range finder

[`rangefinder`](@ref) with `oversample = 10` against two ways to get a basis from a full
factorisation: the leading left singular vectors from `svd(A)`, and the leading columns of `Q` from
`qr(A, ColumnNorm())` (GEQP3).

**Setup.** Same machine and versions as above, 2026-12-31. `A = U Σ Vᵀ` with random orthogonal `U`
and `V`, and singular values `10^(-(i-1)/50)` (*fast* decay) or `i^(-1/2)` (*slow*). Medians of up to
5 samples, fewer for runs over about 1 s. Script: `benchmark/rangefinder.jl`; raw results, also with 8
threads: `benchmark/results/rangefinder.csv`.

**Error**, `‖A − QQᵀA‖₂ / σ_{k+1}`, with `k + 10` columns for every method. The SVD column is the best
possible. The errors are the same with both BLAS libraries.

| m × n, k, decay | power 0 | power 1 | power 2 | power 1, sparse sign | SVD | GEQP3 |
|:--|--:|--:|--:|--:|--:|--:|
| 2000 × 1000, 50, fast | 2.0 | 0.78 | 0.70 | 0.79 | 0.63 | 1.3 |
| 2000 × 1000, 50, slow | 2.3 | 1.2 | 1.1 | 1.1 | 0.91 | 1.7 |
| 20000 × 1000, 50, fast | 2.0 | 0.78 | 0.70 | 0.79 | 0.63 | 1.3 |
| 20000 × 1000, 50, slow | 2.3 | 1.2 | 1.1 | 1.1 | 0.91 | 1.7 |
| 4000 × 2000, 100, fast | 2.9 | 0.83 | 0.69 | 0.88 | 0.63 | 1.5 |
| 4000 × 2000, 100, slow | 2.4 | 1.2 | 1.1 | 1.2 | 0.95 | 2.0 |

**Time.** The median time of `rangefinder(A, k)` with its default, one power iteration, and every
other method's time divided by it. The last column is `rangefinder(A; rtol = 1e-2)`, with the number of
columns it returned.

#### Range finder: OpenBLAS 0.3.30, 1 thread

| m × n, k, decay | power 1 (s) | power 0 | power 2 | sparse sign | SVD | GEQP3 | rtol = 1e-2 (columns) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2000 × 1000, 50, fast | 0.024 | 0.36× | 1.6× | 0.84× | 26× | 11× | 4.2× (160) |
| 2000 × 1000, 50, slow | 0.024 | 0.36× | 1.6× | 0.85× | 28× | 10× | 46× (1000) |
| 20000 × 1000, 50, fast | 0.24 | 0.38× | 1.6× | 0.81× | 15× | 15× | 4.3× (160) |
| 20000 × 1000, 50, slow | 0.24 | 0.38× | 1.6× | 0.81× | 15× | 13× | 48× (1000) |
| 4000 × 2000, 100, fast | 0.17 | 0.35× | 1.6× | 0.80× | 28× | 14× | 1.9× (160) |
| 4000 × 2000, 100, slow | 0.17 | 0.35× | 1.6× | 0.80× | 29× | 12× | 49× (2000) |

#### Range finder: Accelerate, 1 thread

| m × n, k, decay | power 1 (s) | power 0 | power 2 | sparse sign | SVD | GEQP3 | rtol = 1e-2 (columns) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2000 × 1000, 50, fast | 0.0093 | 0.38× | 1.6× | 1.1× | 26× | 17× | 5.6× (160) |
| 2000 × 1000, 50, slow | 0.0092 | 0.38× | 1.6× | 1.1× | 28× | 13× | 48× (1000) |
| 20000 × 1000, 50, fast | 0.084 | 0.39× | 1.6× | 0.99× | 19× | 32× | 6.3× (160) |
| 20000 × 1000, 50, slow | 0.085 | 0.39× | 1.6× | 0.99× | 19× | 24× | 52× (1000) |
| 4000 × 2000, 100, fast | 0.050 | 0.37× | 1.6× | 1.0× | 55× | 46× | 3.2× (160) |
| 4000 × 2000, 100, slow | 0.050 | 0.37× | 1.6× | 1.0× | 58× | 40× | 59× (2000) |

- **Target rank.** One power iteration was 10–58× faster than either full factorisation in these
  tables, with an error between the SVD's and GEQP3's. The comparison favours the range finder: both
  baselines factorise the whole matrix, and a pivoted QR stopped after `k + 10` columns, which LAPACK
  does not offer here, would take a fraction of GEQP3's time.
- **Power iterations.** Without one, the error was 2.0–2.9 `σ_{k+1}`, worse than GEQP3's, for
  0.35–0.39× the time. A second one lowered the error a little (from 0.78–1.2 to 0.69–1.1) for 1.6×.
- **Sparse sign sketch.** As accurate as the Gaussian sketch, and 15–20% faster with one OpenBLAS
  thread, but not with Accelerate. The Gaussian sketch stays the default, since the error bounds are
  proved for it.
- **Tolerance.** With fast decay, `rtol = 1e-2` needs 101 columns; the range finder returned 160, in
  0.06–0.30× the time of the SVD. With slow decay every column is needed, and it took 1.0–3.2× the time
  of the SVD, which is the better tool there.
- With eight OpenBLAS threads the timings varied by up to 1.9× between samples (5.5× in one case).
