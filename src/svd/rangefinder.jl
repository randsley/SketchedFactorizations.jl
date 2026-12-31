# Randomised range finders (Halko, Martinsson & Tropp, SIAM Review 53, 2011). Algorithm, lemma
# and equation numbers below refer to that paper.

"""
    RangeFinderWorkspace(T, m, n, ℓ)

Preallocated workspace for [`rangefinder!`](@ref): `m × n` matrices with element type `T`, and
a basis of `ℓ ≤ min(m, n)` columns. Holds an `m × ℓ` and an `n × ℓ` matrix.
"""
struct RangeFinderWorkspace{T}
    Y::Matrix{T}         # m × ℓ: samples of the range of A, then Q
    Z::Matrix{T}         # n × ℓ: samples of the range of Aᴴ
    τ::Vector{T}         # ℓ: Householder scalars
end

function RangeFinderWorkspace(::Type{T}, m::Integer, n::Integer, ℓ::Integer) where {T<:Number}
    1 <= ℓ <= min(m, n) || throw(ArgumentError(
        "basis size ℓ = $ℓ must be between 1 and min(m, n) = $(min(m, n))"))
    return RangeFinderWorkspace{T}(Matrix{T}(undef, m, ℓ), Matrix{T}(undef, n, ℓ),
                                   Vector{T}(undef, ℓ))
end

"""
    rangefinder(A, k; oversample = 10, power = 1, sketch = GaussianSketch, seed,
                rng = Random.default_rng()) -> Q

Randomised range finder for a target rank `k`: a matrix `Q` with `ℓ = min(k + oversample, m, n)`
orthonormal columns such that `Q Qᴴ A ≈ A`, for an `m × n` matrix `A`, dense or sparse. This is
randomised subspace iteration, Algorithm 4.4 of [Halko2011](@citet). `A` is not modified.

`Q` spans the range of `(A Aᴴ)^power A Sᴴ` for an `ℓ × n` sketch `S`. The error
`‖A − Q Qᴴ A‖₂` is at least the singular value `σ_{ℓ+1}` of `A`, and usually close to
`σ_{k+1}`, the best possible for rank `k`; [`range_error`](@ref) bounds it.

Keywords:

- `oversample`: extra columns beyond `k`; the paper suggests 5 or 10.
- `power`: number of power iterations. Each costs two more products with `A` and brings the
  error closer to the best possible, which matters when the singular values decay slowly. With
  `power = 0`, `A` is used once.
- `sketch`: a function called as `sketch(T, ℓ, n; seed)` (any SketchingOperators sketch type
  works), or a prebuilt `ℓ × n` `AbstractSketch` (then `seed` is ignored). The paper's error
  bounds are for the default, Gaussian sketches.
- `seed`: seed for the sketch; by default drawn from `rng` as `rand(rng, UInt64)`.

See [`rangefinder!`](@ref) for the version with a workspace, and
[`rangefinder(A; atol, rtol)`](@ref rangefinder(::AbstractMatrix)) for a tolerance instead of a
rank.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A = [1 / (i + j - 1) for i in 1:200, j in 1:100];   # Hilbert matrix: fast decay

julia> Q = rangefinder(A, 8; seed = 1);

julia> size(Q), opnorm(A - Q * (Q' * A)) < 1e-9
((200, 18), true)
```
"""
function rangefinder(A::AbstractMatrix, k::Integer; oversample::Integer = 10,
                     power::Integer = 1, sketch = GaussianSketch,
                     seed::Union{Integer,Nothing} = nothing,
                     rng::AbstractRNG = Random.default_rng())
    m, n = size(A)
    1 <= k <= min(m, n) || throw(ArgumentError(
        "target rank k = $k must be between 1 and min(m, n) = $(min(m, n))"))
    oversample >= 0 || throw(ArgumentError("oversample must not be negative; got $oversample"))
    ws = RangeFinderWorkspace(float(eltype(A)), m, n, min(k + oversample, m, n))
    return rangefinder!(ws, _float_matrix(A); power, sketch, seed, rng)
end

"""
    rangefinder!(ws::RangeFinderWorkspace, A; power = 1, sketch = GaussianSketch, seed,
                 rng = Random.default_rng()) -> Q

[`rangefinder`](@ref) with a preallocated workspace, whose `ℓ` is the number of columns of `Q`.
`A` is not modified. The result is stored in `ws`, so the next call with `ws` overwrites it.
Besides the sketch (pass a prebuilt `AbstractSketch` to avoid it), only LAPACK's small
workspaces are allocated for dense `A`.
"""
function rangefinder!(ws::RangeFinderWorkspace{T}, A::AbstractMatrix{T}; power::Integer = 1,
                      sketch = GaussianSketch, seed::Union{Integer,Nothing} = nothing,
                      rng::AbstractRNG = Random.default_rng()) where {T<:Number}
    Base.require_one_based_indexing(A)
    m, n = size(A)
    ℓ = size(ws.Y, 2)
    (m, n) == (size(ws.Y, 1), size(ws.Z, 1)) || throw(DimensionMismatch(
        "matrix is $m × $n but workspace is for $(size(ws.Y, 1)) × $(size(ws.Z, 1))"))
    power >= 0 || throw(ArgumentError("power must not be negative; got $power"))
    S = _sketch_for(sketch, T, ℓ, n, seed === nothing ? rand(rng, UInt64) : seed)
    mul!(ws.Y, A, S')
    _orthonormalize!(ws.Y, ws.τ)
    # Orthonormalise after every product: otherwise directions with singular values below
    # u^(1/(2·power+1))·‖A‖ are lost to rounding (Remark 4.3).
    for _ in 1:power
        mul!(ws.Z, A', ws.Y)
        _orthonormalize!(ws.Z, ws.τ)
        mul!(ws.Y, A, ws.Z)
        _orthonormalize!(ws.Y, ws.τ)
    end
    return ws.Y
end

"""
    rangefinder(A; atol = 0, rtol = 0, blocksize = 32, power = 1, maxrank = min(size(A)...),
                failprob = 1e-10, seed, rng = Random.default_rng()) -> Q

Randomised range finder for a tolerance: a matrix `Q` with orthonormal columns such that
`‖A − Q Qᴴ A‖₂ ≤ max(atol, rtol · ‖A‖₂)`, except with probability at most `failprob`. At least
one of `atol` and `rtol` must be positive. Throws an error if `maxrank` columns are not enough.

`Q` grows by `blocksize` columns at a time. Each new block of samples `A Ω`, with `Ω` standard
Gaussian, first serves to bound the current error, as in [`range_error`](@ref), and joins the
basis only if the bound is above the tolerance. This is a blocked form of Algorithm 4.2 of
[Halko2011](@citet), with `power` power iterations on each block.

The bound is pessimistic, so the error is usually well below the tolerance and `Q` has more
columns than strictly needed: many more when the singular values decay slowly, since the bound
then follows the Frobenius norm of the residual rather than its 2-norm. `‖A‖₂` is replaced by a lower bound from a few steps of the
power method, which can only make the result more accurate. Tolerances near `eps · ‖A‖₂` cannot
be met.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A = [1 / (i + j - 1) for i in 1:200, j in 1:100];

julia> Q = rangefinder(A; rtol = 1e-6, blocksize = 8, seed = 1);

julia> opnorm(A - Q * (Q' * A)) <= 1e-6 * opnorm(A)
true
```
"""
function rangefinder(A::AbstractMatrix; atol::Real = 0, rtol::Real = 0,
                     blocksize::Integer = 32, power::Integer = 1,
                     maxrank::Integer = min(size(A)...), failprob::Real = 1e-10,
                     seed::Union{Integer,Nothing} = nothing,
                     rng::AbstractRNG = Random.default_rng())
    Base.require_one_based_indexing(A)
    m, n = size(A)
    (atol >= 0 && rtol >= 0 && atol + rtol > 0) || throw(ArgumentError(
        "need a tolerance: atol and rtol must not be negative, and one must be positive; " *
        "got atol = $atol, rtol = $rtol"))
    blocksize >= 1 || throw(ArgumentError("blocksize must be at least 1; got $blocksize"))
    power >= 0 || throw(ArgumentError("power must not be negative; got $power"))
    0 < failprob < 1 || throw(ArgumentError("failprob must be between 0 and 1; got $failprob"))
    1 <= maxrank <= min(m, n) || throw(ArgumentError(
        "maxrank = $maxrank must be between 1 and min(m, n) = $(min(m, n))"))
    return _adaptive_rangefinder(_float_matrix(A), atol, rtol, Int(blocksize), Int(power),
                                 Int(maxrank), failprob,
                                 Xoshiro(seed === nothing ? rand(rng, UInt64) : seed))
end

function _adaptive_rangefinder(A::AbstractMatrix{T}, atol, rtol, b::Int, power::Int,
                               maxrank::Int, failprob, rng) where {T}
    m = size(A, 1)
    # The bound is used up to `checks` times; share the failure probability among them.
    checks = cld(maxrank, b) + 1
    # With few probes the bound is loose (c = 8·10¹⁰ for one), so small blocks get extra ones.
    probes = max(b, 10)
    c = _probe_factor(T, probes, failprob / checks)
    basis = Matrix{T}(undef, m, min(maxrank, 4b))
    ℓ = 0
    tol = real(T)(atol)
    while true
        Q = view(basis, :, 1:ℓ)
        Y = _gaussian_samples(A, probes, rand(rng, UInt64))
        if ℓ == 0 && rtol > 0
            tol = max(tol, real(T)(rtol) * _norm_lower_bound(A, Y[:, 1]))
        end
        _project_out!(Y, Q)
        err = c * _max_column_norm(Y)
        err <= tol && return basis[:, 1:ℓ]
        ℓ == maxrank && error(
            "rangefinder: tolerance $tol not reached with maxrank = $maxrank columns; the " *
            "error bound is $err. Raise maxrank or the tolerance (rounding errors alone can " *
            "keep the bound above about eps·‖A‖₂)")
        bnew = min(b, maxrank - ℓ)
        W = _new_directions!(Y[:, 1:bnew], A, Q, power)
        if ℓ + bnew > size(basis, 2)
            larger = Matrix{T}(undef, m, min(maxrank, 2 * size(basis, 2)))
            copyto!(view(larger, :, 1:ℓ), Q)
            basis = larger
        end
        copyto!(view(basis, :, (ℓ + 1):(ℓ + bnew)), W)
        ℓ += bnew
    end
end

# Orthonormal columns, orthogonal to Q, spanning the samples Y of the range of (I − QQᴴ)A after
# `power` steps of subspace iteration. Y already has its components along Q removed.
function _new_directions!(Y::Matrix{T}, A, Q, power::Int) where {T}
    τ = Vector{T}(undef, size(Y, 2))
    _orthonormalize_against!(Y, Q, τ)
    for _ in 1:power
        Z = Matrix{T}(undef, size(A, 2), size(Y, 2))
        mul!(Z, A', Y)          # = ((I − QQᴴ)A)ᴴ Y, since QᴴY = 0
        _orthonormalize!(Z, τ)
        mul!(Y, A, Z)
        _project_out!(Y, Q)
        _orthonormalize_against!(Y, Q, τ)
    end
    return Y
end

# The columns of Y may be small and dominated by rounding errors, or linearly dependent, so
# they can point along Q again once normalised; project and orthonormalise again (Alg. 4.2,
# steps 7–8).
function _orthonormalize_against!(Y, Q, τ)
    _orthonormalize!(Y, τ)
    size(Q, 2) == 0 && return Y
    for _ in 1:2
        _project_out!(Y, Q)
        _orthonormalize!(Y, τ)
    end
    return Y
end

_project_out!(Y::AbstractMatrix{T}, Q::AbstractMatrix) where {T} =
    size(Q, 2) == 0 ? Y : mul!(Y, Q, Q' * Y, -one(T), one(T))

# Y ← the thin Q factor of its Householder QR.
function _orthonormalize!(Y::StridedMatrix{T}, τ::Vector{T}) where {T<:LinearAlgebra.BlasFloat}
    LAPACK.geqrf!(Y, τ)
    LAPACK.orgqr!(Y, τ)
    return Y
end
function _orthonormalize!(Y::AbstractMatrix{T}, τ) where {T}
    m, ℓ = size(Y)
    return copyto!(Y, lmul!(qr!(Y).Q, Matrix{T}(I, m, ℓ)))
end

# ‖Av‖ for a unit vector v from a few steps of the power method on AᴴA: at most ‖A‖₂, up to
# rounding, whatever the starting vector.
function _norm_lower_bound(A::AbstractMatrix{T}, y::AbstractVector; steps::Int = 10) where {T}
    bound = zero(real(T))
    for _ in 1:steps
        v = A' * y
        s = norm(v)
        iszero(s) && return bound
        y = A * rmul!(v, inv(s))
        bound = max(bound, norm(y))
    end
    return bound
end
