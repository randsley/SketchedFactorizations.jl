# CQRRPT: CholeskyQR with randomisation and pivoting for tall matrices
# (Melnichenko, Balabanov, Murray, Demmel, Mahoney & Luszczek, arXiv:2311.08316, v3).
# Algorithm and equation numbers below refer to that paper.

"""
    default_cqrrpt_sketch(T, d, m; seed)

The sketch [`cqrrpt`](@ref) uses by default: a sparse sign sketch with 4 nonzeros per column
(or `d`, if smaller), the setting used in the CQRRPT paper's experiments
[Melnichenko2023](@cite).
"""
default_cqrrpt_sketch(::Type{T}, d::Integer, m::Integer; seed::Integer) where {T} =
    SparseSignSketch(T, d, m; k = min(4, d), seed)

"""
    CQRRPTWorkspace(T, m, n; γ = 1.25, d = ⌈γn⌉)

Preallocated workspace for [`cqrrpt!`](@ref) on `m × n` matrices with element type `T` and
sketch size `d`. Holds the `d × n` sketch, the `n × n` Gram matrix, a second `n × n` matrix used
to accumulate it and an `m`-vector, so it is small next to `A` when `m ≫ n`. Requires `n ≤ d ≤ m`.
"""
struct CQRRPTWorkspace{T}
    m::Int
    n::Int
    d::Int
    Ask::Matrix{T}       # d × n: S * A, then the pivoted QR of it
    G::Matrix{T}         # n × n: Gram matrix, then its Cholesky factor
    H::Matrix{T}         # n × n: Gram matrix of one block of rows (see _gram!)
    col::Vector{T}       # m: scratch column for the in-place permutation
    seen::BitVector      # n: cycle marks for the in-place permutation
end

function CQRRPTWorkspace(::Type{T}, m::Integer, n::Integer; γ::Real = 1.25,
                         d::Integer = ceil(Int, γ * n)) where {T<:Number}
    n >= 1 || throw(ArgumentError("need at least one column; got n = $n"))
    d >= n || throw(ArgumentError("sketch size d = $d must be at least n = $n (γ ≥ 1)"))
    d <= m || throw(ArgumentError(
        "sketch size d = $d exceeds m = $m rows; CQRRPT needs a tall matrix " *
        "(m ≥ γn). Use qr(A, ColumnNorm()) instead"))
    return CQRRPTWorkspace{T}(Int(m), Int(n), Int(d), Matrix{T}(undef, d, n),
                              Matrix{T}(undef, n, n), Matrix{T}(undef, n, n),
                              Vector{T}(undef, m), falses(n))
end

"""
    cqrrpt(A; γ = 1.25, sketch = default_cqrrpt_sketch, seed, rng = Random.default_rng())
        -> CQRRPT

CholeskyQR with randomisation and pivoting (CQRRPT) [Melnichenko2023](@cite): a
column-pivoted QR factorisation `A[:, F.p] ≈ F.Q * F.R` of a tall `m × n` matrix `A`, with
the numerical rank detected along the way. `A` is not modified.

The pivots come from a pivoted QR of a small `d × n` sketch `S * A`, `d = ⌈γn⌉`; that
factor preconditions `A`, and CholeskyQR on the well-conditioned result gives `Q` with
orthonormal columns to working precision, even when `A` is ill-conditioned or rank-deficient.
The cost is dominated by the sketch and two passes of BLAS-3 work over `A`.

Keywords:

- `γ`: sampling factor, `d = ⌈γn⌉`; needs `n ≤ d ≤ m`. The paper's default is 1.25.
- `sketch`: a function called as `sketch(T, d, m; seed)` (any SketchingOperators sketch
  type works), or a prebuilt `d × m` `AbstractSketch` to reuse across calls (then `γ` and
  `seed` are ignored). The default is a sparse sign sketch with 4 nonzeros per column
  ([`default_cqrrpt_sketch`](@ref)).
- `rtol`: rank tolerance for stage 1, relative to the largest entry of the sketch's `R`
  factor; default `eps(real(T)) / 2` as in the paper (see below).
- `seed`: seed for the sketch; by default drawn from `rng` as `rand(rng, UInt64)`.

The rank `k` is chosen by the two-stage rule of the paper (§3.3): the trailing block of the
sketch's `R` factor must be at most `rtol` times its largest entry (Frobenius norm), and the
preconditioned Cholesky factor must have a diagonal condition estimate of at most `10` (so
that `u·κ² ≤ 100u`). With the paper's default `rtol = u` (unit roundoff, `eps/2`), `k` is
the largest rank at which the factorisation stays stable, not the conventional numerical
rank: a matrix that is rank-deficient only up to rounding errors usually keeps its full
rank, with reconstruction error still at the level of `u`. To truncate at a larger relative
level, e.g. `rtol = n * eps(T)`, pass `rtol`; the reconstruction error is then of order
`rtol`.

See [`cqrrpt!`](@ref) for the in-place version.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A = [(i / 1000)^j for i in 1:1000, j in 0:5];   # 1000 × 6, full rank

julia> B = [A A[:, 1:2] + A[:, 3:4]];                  # 1000 × 8, rank 6

julia> F = cqrrpt(B; seed = 1, rtol = 8 * eps());

julia> F.rank, size(F.Q), size(F.R)
(6, (1000, 6), (6, 8))

julia> norm(B[:, F.p] - F.Q * F.R) / norm(B) < 1e-13
true
```
"""
function cqrrpt(A::AbstractMatrix; γ::Real = 1.25, sketch = default_cqrrpt_sketch,
                rtol::Union{Real,Nothing} = nothing, seed::Union{Integer,Nothing} = nothing,
                rng::AbstractRNG = Random.default_rng())
    T = float(eltype(A))
    m, n = size(A)
    ws = sketch isa AbstractSketch ? CQRRPTWorkspace(T, m, n; d = size(sketch, 1)) :
         CQRRPTWorkspace(T, m, n; γ)
    B = similar(A, T)
    copyto!(B, A)
    return cqrrpt!(B, ws; sketch, rtol, seed, rng)
end

"""
    cqrrpt!(A, ws::CQRRPTWorkspace; sketch = default_cqrrpt_sketch, seed,
            rng = Random.default_rng()) -> CQRRPT

In-place [`cqrrpt`](@ref). Overwrites `A`: on return its columns are permuted and its
leading `F.rank` columns hold `F.Q`, which is a view of `A`. The sketch size is the
workspace's `ws.d`. Besides the result's `R` and `p`, the only allocations are the sketch
(when built from `sketch`; pass a prebuilt `AbstractSketch` to avoid it), LAPACK's small
workspace for the pivoted QR of the `d × n` sketch, and, with SketchingOperators 0.2, the
scratch some sketches allocate when applied with `mul!`: a `HadamardSketch` (one padded column
per task) and a `GaussianSketch` narrower than `A` (one block of the sketch).
"""
function cqrrpt!(A::AbstractMatrix{T}, ws::CQRRPTWorkspace{T}; sketch = default_cqrrpt_sketch,
                 rtol::Union{Real,Nothing} = nothing, seed::Union{Integer,Nothing} = nothing,
                 rng::AbstractRNG = Random.default_rng()) where {T<:Number}
    Base.require_one_based_indexing(A)
    m, n = size(A)
    (m, n) == (ws.m, ws.n) ||
        throw(DimensionMismatch("matrix is $m × $n but workspace is for $(ws.m) × $(ws.n)"))
    d = ws.d
    S = _cqrrpt_sketch(sketch, T, d, m, seed === nothing ? rand(rng, UInt64) : seed)

    # Alg. 2, lines 3–5: sketch, then pivoted QR of the sketch. J is kept in full.
    Ask = ws.Ask
    mul!(Ask, S, A)
    Fsk = qr!(Ask, ColumnNorm())
    J = convert(Vector{Int}, Fsk.p)
    Rsk = view(Ask, 1:n, 1:n)   # upper triangle holds R^sk; below it, Householder vectors

    # Stage 1 of the rank rule, eq. (18a), with the paper's tolerance u unless rtol is given.
    ko = _rank_stage1(Rsk, rtol === nothing ? _unit_roundoff(T) : real(T)(rtol))
    ko == 0 && return CQRRPT(view(A, :, 1:0), fill!(similar(A, 0, n), zero(T)), J, 0)

    # Line 7: precondition, M^pre = A[:, J[1:ko]] / R^sk[1:ko, 1:ko]. Permute A in place.
    _permute_columns!(A, J, ws.col, ws.seen)
    Mpre = view(A, :, 1:ko)
    rdiv!(Mpre, UpperTriangular(view(Rsk, 1:ko, 1:ko)))

    # Lines 9–10: Gram matrix and its Cholesky factor, of the leading kc columns (Remark 4).
    kc = _gram_cholesky!(ws, Mpre)
    Rpre = view(ws.G, 1:kc, 1:kc)

    # Stage 2 of the rank rule, eq. (18b).
    k = _rank_stage2(Rpre)
    k == 0 && return CQRRPT(view(A, :, 1:0), fill!(similar(A, 0, n), zero(T)), J, 0)
    Rk = UpperTriangular(view(Rpre, 1:k, 1:k))

    # Line 11: Q_k = M^pre_k / R^pre_k, in place in A's leading k columns.
    Q = view(A, :, 1:k)
    rdiv!(Q, Rk)

    # Line 12: R_k = R^pre_k * R^sk[1:k, :], upper trapezoidal k × n.
    R = fill!(similar(A, k, n), zero(T))
    for j in 1:n, i in 1:min(j, k)
        R[i, j] = Rsk[i, j]
    end
    lmul!(Rk, R)
    return CQRRPT(Q, R, J, k)
end

# The sketch for one call: built from a constructor, or a prebuilt sketch of the right size.
function _cqrrpt_sketch(S::AbstractSketch, ::Type{T}, d, m, seed) where {T}
    size(S) == (d, m) || throw(DimensionMismatch(
        "prebuilt sketch is $(size(S, 1)) × $(size(S, 2)); need $d × $m"))
    return S
end
_cqrrpt_sketch(sketch, ::Type{T}, d, m, seed) where {T} = sketch(T, d, m; seed)

_unit_roundoff(::Type{T}) where {T} = eps(real(float(T))) / 2

# Eq. (18a): k_o = min{ℓ : ‖C^sk_ℓ‖_F ≤ tol·s}, where C^sk_ℓ = R^sk[ℓ+1:n, ℓ+1:n] and s is the
# largest |entry| of R^sk; the paper takes tol = u. Norms are of R/s, to avoid overflow.
function _rank_stage1(Rsk::AbstractMatrix{T}, tol::Real) where {T}
    n = size(Rsk, 2)
    s = zero(real(T))
    for j in 1:n, i in 1:j
        s = max(s, abs(Rsk[i, j]))
    end
    iszero(s) && return 0
    # tail = ‖C^sk_ℓ‖_F² / s², accumulated over rows ℓ + 1 : n from the bottom up.
    tail = zero(real(T))
    ko = n
    for ℓ in (n - 1):-1:0
        row = ℓ + 1
        for j in row:n
            tail += abs2(Rsk[row, j] / s)
        end
        sqrt(tail) <= tol || break
        ko = ℓ
    end
    return ko
end

# Eq. (18b) with ε_tol = 100u: the largest ℓ with cond(A^pre_ℓ) ≤ √(ε_tol/u) = 10, where
# A^pre_ℓ is the leading ℓ × ℓ block of R^pre and cond is the paper's preferred diagonal
# estimate, max|diag| / min|diag|. That estimate cannot decrease with ℓ, so the largest valid
# ℓ is found by one forward scan (the paper's binary search finds the same ℓ).
function _rank_stage2(Rpre::AbstractMatrix{T}) where {T}
    limit = sqrt(real(T)(100))
    dmax, dmin = zero(real(T)), real(T)(Inf)
    k = 0
    for ℓ in axes(Rpre, 1)
        a = abs(Rpre[ℓ, ℓ])
        dmax, dmin = max(dmax, a), min(dmin, a)
        (dmin > 0 && dmax <= limit * dmin) || break
        k = ℓ
    end
    return k
end

# Cholesky factor of MᴴM in the upper triangle of ws.G. Remark 4: if Cholesky breaks down at
# step i, only the leading i − 1 columns are kept. Returns the number of columns kept. The
# leading block is factorised again: LAPACK does not promise a valid partial factor after a
# breakdown, and Accelerate's is wrong for larger real matrices (seen at n = 300).
function _gram_cholesky!(ws::CQRRPTWorkspace, M::AbstractMatrix)
    k = size(M, 2)
    while k > 0
        G = view(ws.G, 1:k, 1:k)
        _gram!(G, view(ws.H, 1:k, 1:k), view(M, :, 1:k))
        C = cholesky!(Hermitian(G, :U), NoPivot(); check = false)
        issuccess(C) && break
        k = C.info - 1
    end
    return k
end

# G ← MᴴM, as a sum of the Gram matrices of blocks of rows, each formed separately in H. The
# orthogonality loss of CholeskyQR is proportional to the error in G, and Accelerate's syrk
# makes errors in the off-diagonal entries that grow with the number of rows (OpenBLAS's grow
# too, but are about ten times smaller). Forming each block separately matters: accumulating
# with mul!(G, V', V, true, true) is no better than one call. Of the block sizes tried (256 to
# 65536 rows), smaller ones were slower and larger ones less accurate when m is near the block.
function _gram!(G::AbstractMatrix, H::AbstractMatrix, M::AbstractMatrix;
                blockrows::Int = max(4096, size(M, 2)))
    m = size(M, 1)
    V = view(M, 1:min(blockrows, m), :)
    mul!(G, V', V)
    for i in (blockrows + 1):blockrows:m
        V = view(M, i:min(i + blockrows - 1, m), :)
        mul!(H, V', V)
        G .+= H
    end
    return G
end

# A ← A[:, J], following the cycles of J with one scratch column.
function _permute_columns!(A::AbstractMatrix, J::AbstractVector{Int}, col::AbstractVector,
                           seen::BitVector)
    fill!(seen, false)
    for start in eachindex(J)
        (seen[start] || J[start] == start) && continue
        copyto!(col, view(A, :, start))
        j = start
        while true
            seen[j] = true
            next = J[j]
            if next == start
                copyto!(view(A, :, j), col)
                break
            end
            copyto!(view(A, :, j), view(A, :, next))
            j = next
        end
    end
    return A
end
