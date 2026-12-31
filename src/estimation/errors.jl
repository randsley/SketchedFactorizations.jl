# A posteriori error estimation and probabilistic bounds.

"""
    range_error(A, Q; probes = 10, failprob = 1e-10, seed, rng = Random.default_rng()) -> Real

An upper bound on `‖A − Q Qᴴ A‖₂`, for `Q` with orthonormal columns, that holds except with
probability at most `failprob`. It costs one product of `A` with `probes` random vectors, and
no factorisation of `A`.

The bound is `c · maxᵢ ‖(I − Q Qᴴ) A ωᵢ‖₂` over `r = probes` standard Gaussian vectors `ωᵢ`,
Lemma 4.1 of [Halko2011](@citet): `c = √(2/π) · α` with `α = failprob^(-1/r)`; the defaults
give the paper's `α = 10`. The lemma is for real matrices. For complex matrices and complex
Gaussian vectors, `P(|ω| ≤ t) ≤ t²` gives `c = √α` instead.

The bound is usually several times larger than the error itself; more probes make `c` smaller.
It says nothing if `Q` was computed from the same random vectors, so don't reuse in `seed` the
seed `Q` was made with. Rounding errors limit it to about `eps · ‖A‖₂` from below.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A = Matrix(Diagonal([2.0^-i for i in 0:29]));

julia> Q = rangefinder(A, 10; seed = 1);

julia> opnorm(A - Q * (Q' * A)) <= range_error(A, Q; seed = 2) < 1e-3
true
```
"""
function range_error(A::AbstractMatrix, Q::AbstractMatrix; probes::Integer = 10,
                     failprob::Real = 1e-10, seed::Union{Integer,Nothing} = nothing,
                     rng::AbstractRNG = Random.default_rng())
    size(A, 1) == size(Q, 1) || throw(DimensionMismatch(
        "A has $(size(A, 1)) rows but Q has $(size(Q, 1))"))
    T = float(eltype(A))
    c = _probe_factor(T, probes, failprob)
    B = _float_matrix(A)
    Y = _gaussian_samples(B, probes, seed === nothing ? rand(rng, UInt64) : seed)
    mul!(Y, Q, Q' * Y, -one(T), one(T))
    return c * _max_column_norm(Y)
end

# c such that ‖B‖₂ ≤ c·maxᵢ‖Bωᵢ‖₂ except with probability `failprob`, for r Gaussian probes.
function _probe_factor(::Type{T}, r::Integer, failprob::Real) where {T}
    r >= 1 || throw(ArgumentError("need at least one probe; got $r"))
    0 < failprob < 1 || throw(ArgumentError("failprob must be between 0 and 1; got $failprob"))
    α = failprob^(-1 / r)
    return real(T)(T <: Real ? sqrt(2 / π) * α : sqrt(α))
end

# A·Ω for an n × r standard Gaussian Ω. Sketch entries have variance 1/r, hence the factor √r.
function _gaussian_samples(A::AbstractMatrix{T}, r::Integer, seed::Integer) where {T}
    Y = Matrix{T}(undef, size(A, 1), r)
    mul!(Y, A, GaussianSketch(T, r, size(A, 2); seed)')
    return rmul!(Y, sqrt(real(T)(r)))
end

_max_column_norm(Y::AbstractMatrix) = maximum(norm, eachcol(Y); init = zero(real(eltype(Y))))

_float_matrix(A::AbstractMatrix{T}) where {T} =
    float(T) === T ? A : convert(AbstractMatrix{float(T)}, A)
