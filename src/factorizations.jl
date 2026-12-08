# Factorization result types (subtypes of LinearAlgebra.Factorization) and their interface.

"""
    CQRRPT{T} <: LinearAlgebra.Factorization{T}

Column-pivoted QR factorisation of an `m × n` matrix `A` of numerical rank `k`, as returned
by [`cqrrpt`](@ref) and [`cqrrpt!`](@ref):

    A[:, F.p] ≈ F.Q * F.R

Properties, following `LinearAlgebra.QRPivoted`:

- `F.Q`: `m × k` with orthonormal columns. From [`cqrrpt!`](@ref) it is a view of the
  input's leading `k` columns.
- `F.R`: `k × n` upper trapezoidal.
- `F.p`: the column permutation, a length-`n` vector (all `n` columns, whatever `k`).
- `F.P`: the permutation as an `n × n` matrix, so `A * F.P ≈ F.Q * F.R`.
- `F.rank`: the numerical rank `k`, also `rank(F)`.

`Matrix(F)` reconstructs the `m × n` approximation `(F.Q * F.R)[:, invperm(F.p)]`.
"""
struct CQRRPT{T,QT<:AbstractMatrix{T},RT<:AbstractMatrix{T}} <: Factorization{T}
    Q::QT
    R::RT
    p::Vector{Int}
    rank::Int
end

function Base.getproperty(F::CQRRPT{T}, s::Symbol) where {T}
    if s === :P
        p = getfield(F, :p)
        n = length(p)
        P = zeros(T, n, n)
        for (i, j) in enumerate(p)
            P[j, i] = one(T)
        end
        return P
    end
    return getfield(F, s)
end

Base.propertynames(::CQRRPT, private::Bool = false) = (:Q, :R, :p, :P, :rank)

Base.size(F::CQRRPT) = (size(F.Q, 1), size(F.R, 2))
Base.size(F::CQRRPT, i::Integer) = i <= 2 ? size(F)[i] : 1
LinearAlgebra.rank(F::CQRRPT) = getfield(F, :rank)

function Base.Matrix(F::CQRRPT)
    QR = F.Q * F.R
    return QR[:, invperm(F.p)]
end

function Base.show(io::IO, ::MIME"text/plain", F::CQRRPT{T}) where {T}
    m, n = size(F)
    println(io, "CQRRPT{", T, "} factorisation of a ", m, "×", n, " matrix, rank ", F.rank)
    print(io, "Q factor: ")
    summary(io, F.Q)
    print(io, "\nR factor: ")
    summary(io, F.R)
    print(io, "\npermutation: ")
    summary(io, F.p)
end
