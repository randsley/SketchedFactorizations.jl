# Test utilities (not exported): matrix generators with controlled spectra, the CholeskyQR and
# CholeskyQR2 baselines, and error measures.

using LinearAlgebra, Random

# ---------------------------------------------------------------------------------------------
# Generators

"""
    haar(rng, T, m, n)

`m × n` matrix with orthonormal columns, Haar-distributed (QR of a Gaussian matrix with the
signs of R's diagonal moved into Q).
"""
function haar(rng::AbstractRNG, ::Type{T}, m::Integer, n::Integer) where {T}
    F = qr(randn(rng, T, m, n))
    Q = Matrix(F.Q)
    s = [iszero(r) ? one(T) : r / abs(r) for r in diag(F.R)]
    return Q .* transpose(s)
end

"""
    with_spectrum(rng, T, m, σ)

`m × n` matrix `U Σ Vᴴ` with Haar `U` (`m × n`), Haar `V` (`n × n`) and singular values `σ`.
"""
function with_spectrum(rng::AbstractRNG, ::Type{T}, m::Integer, σ::AbstractVector) where {T}
    n = length(σ)
    U = haar(rng, T, m, n)
    V = haar(rng, T, n, n)
    return U * Diagonal(T.(σ)) * V'
end

"Geometric decay from 1 to 1/κ."
geometric_spectrum(n, κ) = [float(κ)^(-(i - 1) / (n - 1)) for i in 1:n]

"Step: the first `r` singular values 1, the rest 1/κ."
step_spectrum(n, κ, r = n ÷ 2) = [i <= r ? 1.0 : 1 / float(κ) for i in 1:n]

"""
    polynomial_decay_spectrum(n, κ)

CQRRPT paper §4.1: the first 10 % of the singular values are 1, the rest decay polynomially
down to 1/κ (the paper uses κ = 10¹⁰; it does not give the exponent, so it is chosen here to
reach 1/κ at `i = n`).
"""
function polynomial_decay_spectrum(n, κ)
    i0 = max(1, n ÷ 10)
    p = log(float(κ)) / log(n - i0 + 1)
    return [i <= i0 ? 1.0 : float(i - i0 + 1)^(-p) for i in 1:n]
end

"CQRRPT paper §4.1: quarters of the spectrum at 1, 8·10⁻¹⁰, 4·10⁻¹⁰ and 10⁻¹⁰."
staircase_spectrum(n) = [(1.0, 8e-10, 4e-10, 1e-10)[min(4, 1 + 4 * (i - 1) ÷ n)] for i in 1:n]

"""
    high_coherence(rng, m, n)

CQRRPT paper §4.2: stacked copies of the `n × n` identity (plus a partial copy) to `m` rows,
`n` random rows scaled by 10¹⁰, then a random orthogonal right factor.
"""
function high_coherence(rng::AbstractRNG, m::Integer, n::Integer)
    A = zeros(m, n)
    for i in 1:m
        A[i, mod1(i, n)] = 1.0
    end
    for i in randperm(rng, m)[1:n]
        A[i, :] .*= 1e10
    end
    return A * haar(rng, Float64, n, n)
end

"Exact rank `r`: `U Σ Vᴴ` with Haar `U` (`m × r`), `V` (`n × r`) and σ geometric from 1 to 10⁻²."
function low_rank(rng::AbstractRNG, ::Type{T}, m, n, r) where {T}
    U = haar(rng, T, m, r)
    V = haar(rng, T, n, r)
    return U * Diagonal(T.(geometric_spectrum(r, 100))) * V'
end

# ---------------------------------------------------------------------------------------------
# Baselines

"""
    cholqr(A) -> (Q, R) or nothing

CholeskyQR: R from the Cholesky factor of AᴴA, Q = A R⁻¹. Returns `nothing` when the Gram
matrix is numerically not positive definite (κ(A) ≳ u^(-1/2)).
"""
function cholqr(A::AbstractMatrix)
    C = cholesky(Hermitian(A' * A), NoPivot(); check = false)
    issuccess(C) || return nothing
    R = C.U
    return A / R, Matrix(R)
end

"CholeskyQR2: CholeskyQR twice. Returns `nothing` if either pass fails."
function cholqr2(A::AbstractMatrix)
    F1 = cholqr(A)
    F1 === nothing && return nothing
    F2 = cholqr(F1[1])
    F2 === nothing && return nothing
    return F2[1], F2[2] * F1[2]
end

# ---------------------------------------------------------------------------------------------
# Error measures

"Reconstruction error ‖A[:, p] − QR‖_F / ‖A‖_F."
reconstruction(F, A) = norm(A[:, F.p] - F.Q * F.R) / norm(A)
reconstruction(Q, R, A) = norm(A - Q * R) / norm(A)

"Orthogonality loss ‖QᴴQ − I‖₂ (Frobenius, an upper bound, for types without a 2-norm)."
orthogonality(Q::AbstractMatrix{<:LinearAlgebra.BlasFloat}) = opnorm(Q' * Q - I)
orthogonality(Q::AbstractMatrix) = norm(Q' * Q - I)

"Trailing-block norms ‖C_ℓ‖_F = ‖R[ℓ+1:end, ℓ+1:end]‖_F for ℓ = 1, …, size(R, 1) − 1."
trailing_norms(R) = [norm(view(R, (ℓ + 1):size(R, 1), (ℓ + 1):size(R, 2))) for ℓ in 1:(size(R, 1) - 1)]

# An m × 5 matrix on which CQRRPT's Cholesky step breaks down with the sketch S, which must have
# one nonzero per column. Column 4 has norm 2 but S maps it to a vector of size ε, by cancelling
# pairs of rows that S sends to the same place; column 5 is small and correlated with it after
# sketching. Preconditioning then makes the two columns parallel to working precision.
function cancelled_by_sketch(S, ::Type{T}, ε) where {T}
    X = Matrix(S)
    target = [findfirst(!iszero, x) for x in eachcol(X)]
    groups = filter(g -> length(g) >= 2, [findall(==(r), target) for r in axes(X, 1)])
    A = zeros(T, size(X, 2), 5)
    for j in 1:3
        A[groups[j][1], j] = 2^(4 - j)
    end
    for (i, j) in (groups[4][1:2], groups[5][1:2])
        A[i, 4], A[j, 4] = X[target[i], i], -X[target[j], j]
    end
    A[groups[6][1], 4] = ε
    A[groups[6][1], 5] = A[groups[7][1], 5] = ε / 4
    return A
end
