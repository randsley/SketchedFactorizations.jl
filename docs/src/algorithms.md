# Algorithms

## CQRRPT

[`cqrrpt`](@ref) computes a column-pivoted QR factorisation of a tall matrix,
`A[:, p] ≈ Q R`, by CholeskyQR with randomisation and pivoting [Melnichenko2023](@cite). For an
`m × n` matrix `A` with `m ≫ n` (Algorithm 2 of the paper):

1. **Sketch.** Draw a `d × m` sketching operator `S`, `d = ⌈γn⌉`, and form `Â = S A`
   (`d × n`). The default is a sparse sign sketch with 4 nonzeros per column and `γ = 1.25`,
   the paper's setting.
2. **Pivot on the sketch.** A column-pivoted QR of the small matrix `Â` (LAPACK GEQP3) gives
   the permutation `p` and a triangular factor `R̂`. This is where the pivots come from; the
   large matrix is never pivoted by norm.
3. **Rank.** Choose the numerical rank `k` (below).
4. **Precondition.** `M = A[:, p[1:k]] R̂₁₁⁻¹`. If `S` is a subspace embedding for the range of
   `A`, `M` is well conditioned whatever the conditioning of `A`.
5. **CholeskyQR.** Cholesky-factorise the Gram matrix `MᴴM = R̃ᴴR̃` and set `Q = M R̃⁻¹`. The
   Gram matrix is summed over blocks of 4096 rows (or `n`, if larger), each formed separately,
   which limits the growth of rounding errors with `m`.
6. **Undo the preconditioning.** `R = R̃ R̂[1:k, :]`.

The work on `A` itself is the sketch and BLAS-3 operations (a triangular solve, a Gram
matrix, another triangular solve), all of which run near peak speed; the only pivoted QR is on
the small sketch.

### Stability

The paper proves (Theorem 10) that, for a suitable rank `k` and a sketch that embeds the
range of `A` with distortion at most 1/2, the reconstruction error `‖A[:, p] − QR‖_F / ‖A‖_F`
and the orthogonality loss `‖QᴴQ − I‖₂` are both of the order of the unit roundoff, with no
dependence on the condition number of `A`. Plain CholeskyQR, and CholeskyQR2, break down
once `κ(A)` exceeds about `u^(-1/2)` (about 10⁸ in double precision). The test suite checks
the claim on `2000 × 40` matrices with condition numbers up to 10¹⁶ and on the paper's
test families: orthogonality loss stays below `10 n · eps` (measured worst: `2.9 n · eps`).
The loss comes mostly from rounding errors in the Gram matrix. Summing it over blocks of rows
kept the loss below `2.1·10⁻¹⁴` for Gaussian matrices from `10⁴ × 50` to `10⁶ × 200`, with
OpenBLAS and with Accelerate; with a single BLAS call it reached `2.8·10⁻¹³` with Accelerate.

### Numerical rank

The rank follows the paper's two-stage rule (§3.3):

1. An upper bound `k₀`: the smallest `ℓ` for which the trailing block `R̂[ℓ+1:n, ℓ+1:n]` has
   Frobenius norm at most `rtol` times the largest entry of `R̂` (eq. 18a).
2. Within `1:k₀`, the largest `ℓ` for which the leading `ℓ × ℓ` block of the Cholesky factor
   `R̃` has a diagonal condition estimate `max|R̃ᵢᵢ| / min|R̃ᵢᵢ|` of at most 10, so that the
   estimated orthogonality loss `u · cond²` stays below `100u` (eq. 18b). If the Cholesky
   factorisation breaks down at step `i`, `i − 1` is used instead (Remark 4).

With the paper's default `rtol = u` (unit roundoff, `eps / 2`), `k` is the *largest rank at
which the factorisation stays stable*, not the conventional numerical rank. A matrix that is
rank-deficient only up to rounding errors (a computed product of low-rank factors, say)
usually keeps its full rank, and the factorisation is still accurate to working precision. To
truncate at a larger relative level, pass `rtol`: with `rtol = n * eps()` the test suite
finds the exact rank of such matrices in every seed tried, and the reconstruction error is
then of the order of `rtol`.

```julia
F = cqrrpt(A)                       # paper's rule: largest stable rank
F = cqrrpt(A; rtol = n * eps())     # conventional numerical rank
```

### Choosing the sketch

`sketch` takes any function called as `sketch(T, d, m; seed)`, so every SketchingOperators
type works (`cqrrpt(A; sketch = GaussianSketch)`), as does a prebuilt sketch, which can be
reused across matrices of the same size. `γ` between 1.25 and 2 suits most matrices; the paper
recommends `γ > 1` and more than one nonzero per column for matrices with high coherence
(a few rows carrying much of the norm).

### In place

[`cqrrpt!`](@ref) works in a preallocated [`CQRRPTWorkspace`](@ref) and overwrites `A`, like
`qr!`: the columns are permuted in place and `Q` is returned as a view of `A`'s leading `k`
columns, so no second `m × n` array is allocated.

## Range finder

[`rangefinder`](@ref) computes a matrix `Q` with orthonormal columns whose range captures most
of the action of `A`: `Q Qᴴ A ≈ A`. It is the first stage of randomised low-rank
approximation [Halko2011](@cite).

**Target rank.** `rangefinder(A, k)` is randomised subspace iteration (Algorithm 4.4 of the
paper). It multiplies `A` by a sketch with `ℓ = k + oversample` rows, `Y = A Sᴴ`, and
orthonormalises `Y`. Each of the `power` power iterations then multiplies by `Aᴴ` and by `A`,
orthonormalising after each product so that directions with small singular values survive
rounding. For a Gaussian sketch and `q` power iterations, the expected error
`‖A − Q Qᴴ A‖₂` is at most (Corollary 10.10, real `A`, `k ≥ 2`, `p = oversample ≥ 2`)

```math
\left[\left(1 + \sqrt{\tfrac{k}{p-1}}\right)\sigma_{k+1}^{2q+1}
+ \frac{e\sqrt{k+p}}{p}\Big(\sum_{j>k}\sigma_j^{2(2q+1)}\Big)^{1/2}\right]^{1/(2q+1)},
```

which approaches `σ_{k+1}`, the best possible for rank `k`, as `q` grows.

**Tolerance.** `rangefinder(A; rtol)` adds blocks of columns until a bound on the error meets
the tolerance (a blocked form of Algorithm 4.2). The samples that extend the basis also serve to
bound the error of the basis built so far, before they join it.

**Error bound.** [`range_error`](@ref) bounds `‖A − Q Qᴴ A‖₂` from the norms of the residual
applied to a few Gaussian vectors (Lemma 4.1). It holds with a stated probability whatever `A`
is, but it is pessimistic, most of all when the residual has many singular values of similar
size.
