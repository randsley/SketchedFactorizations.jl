# CQRRPT: properties, accuracy and stability across matrix families, rank detection, element
# types, allocation, argument errors, internals.
#
# Tolerances are in units of n·eps(T) and were calibrated on 50 seeds per family at
# m = 2000, n = 40 (2026-12-07, Julia 1.13, Apple M1):
# - reconstruction ‖A[:, p] − QR‖_F / ‖A‖_F: worst 0.06 n·eps in every family below. Tested
#   against n·eps, the size of a backward-stable QR's error.
# - orthogonality ‖QᴴQ − I‖₂: worst 2.9 n·eps (step spectrum, κ = 10¹⁶). Tested against
#   10 n·eps. This is the paper's claim (Thm. 10: O(u), independent of κ(A)).
# - orthogonality at m = 10⁵, n = 50 (Gaussian, 20 seeds, 2026-12-31): worst 0.24 n·eps with
#   OpenBLAS and 0.35 n·eps with Accelerate. Tested against n·eps, which CQRRPT exceeded with
#   Accelerate (5 n·eps) when the Gram matrix came from a single syrk call.
# The tests use fixed seeds, so they are deterministic for a given Julia version.

using LinearAlgebra, Random, SketchingOperators

const M, N = 2000, 40
const SEEDS = 1:20

rec_tol(T, n) = n * eps(real(T))
orth_tol(T, n) = 10 * n * eps(real(T))

@testset "CQRRPT" begin
    @testset "properties" begin
        A = randn(Xoshiro(1), 500, 12)
        F = cqrrpt(A; seed = 1)
        @test F isa CQRRPT{Float64} && F isa Factorization{Float64}
        @test F.rank == rank(F) == 12
        @test size(F) == (500, 12) && size(F, 1) == 500 && size(F, 3) == 1
        @test size(F.Q) == (500, 12) && size(F.R) == (12, 12) && sort(F.p) == 1:12
        @test istriu(F.R)
        @test F.P isa Matrix{Float64} && A * F.P ≈ A[:, F.p]
        @test norm(Matrix(F) - A) <= rec_tol(Float64, 12) * norm(A)
        @test :P in propertynames(F)
        @test occursin("rank 12", sprint(show, MIME"text/plain"(), F))
        @test A == randn(Xoshiro(1), 500, 12)     # cqrrpt does not modify A
        # Integer input is converted to floating point.
        @test cqrrpt(rand(Xoshiro(2), 1:9, 300, 5); seed = 1) isa CQRRPT{Float64}
        # Same seed, same factorisation; the sketch is the only randomness.
        @test cqrrpt(A; seed = 7).R == cqrrpt(A; seed = 7).R
        @test cqrrpt(A; rng = Xoshiro(3)).R == cqrrpt(A; rng = Xoshiro(3)).R
    end

    families = [
        "geometric κ = 1e4" => rng -> with_spectrum(rng, Float64, M, geometric_spectrum(N, 1e4)),
        "geometric κ = 1e8" => rng -> with_spectrum(rng, Float64, M, geometric_spectrum(N, 1e8)),
        "geometric κ = 1e12" => rng -> with_spectrum(rng, Float64, M, geometric_spectrum(N, 1e12)),
        "geometric κ = 1e16" => rng -> with_spectrum(rng, Float64, M, geometric_spectrum(N, 1e16)),
        "step κ = 1e16" => rng -> with_spectrum(rng, Float64, M, step_spectrum(N, 1e16)),
        "polynomial decay κ = 1e10" => rng -> with_spectrum(rng, Float64, M, polynomial_decay_spectrum(N, 1e10)),
        "staircase" => rng -> with_spectrum(rng, Float64, M, staircase_spectrum(N)),
        "high coherence" => rng -> high_coherence(rng, M, N),
        "Gaussian" => rng -> randn(rng, M, N),
    ]

    @testset "accuracy and stability: $name" for (name, gen) in families
        worst_rec, worst_orth = 0.0, 0.0
        for s in SEEDS
            A = gen(Xoshiro(s))
            F = cqrrpt(A; seed = s)
            worst_rec = max(worst_rec, reconstruction(F, A))
            worst_orth = max(worst_orth, orthogonality(F.Q))
        end
        @test worst_rec <= rec_tol(Float64, N)
        @test worst_orth <= orth_tol(Float64, N)
    end

    # Pivot quality against LAPACK's GEQP3: ratio of trailing-block norms ‖C_ℓ‖_F (paper §4).
    # Calibrated range over 50 seeds: [0.42, 1.9]. Tested within [1/4, 4]. Only ℓ where both
    # norms are well above rounding level count; past a rank gap both are noise.
    @testset "pivot quality vs GEQP3: $name" for (name, gen) in families[[1, 2, 3, 6, 7, 8, 9]]
        lo, hi = Inf, 0.0
        for s in SEEDS
            A = gen(Xoshiro(s))
            F = cqrrpt(A; seed = s)
            Rqp3 = qr(A, ColumnNorm()).R
            a, b = trailing_norms(Rqp3), trailing_norms(F.R)
            keep = (a .> 1e3 * eps() * norm(A)) .& (b .> 1e3 * eps() * norm(A))
            r = a[keep] ./ b[keep]
            isempty(r) || ((lo, hi) = (min(lo, minimum(r)), max(hi, maximum(r))))
        end
        @test 1 / 4 <= lo && hi <= 4
    end

    @testset "CholeskyQR baselines" begin
        A = with_spectrum(Xoshiro(1), Float64, M, geometric_spectrum(N, 1e4))
        Q, R = cholqr2(A)
        @test reconstruction(Q, R, A) <= rec_tol(Float64, N)
        @test orthogonality(Q) <= orth_tol(Float64, N)
        # Past κ ≈ u^(-1/2) CholeskyQR breaks down; CQRRPT does not (tested above).
        @test cholqr(with_spectrum(Xoshiro(1), Float64, M, geometric_spectrum(N, 1e16))) === nothing
    end

    @testset "rank detection" begin
        # With rtol = n·eps the exact rank is found (calibration: 50/50 seeds for each r).
        @testset "rank $r" for r in (5, 20, 39)
            for s in SEEDS
                A = low_rank(Xoshiro(s), Float64, M, N, r)
                F = cqrrpt(A; seed = s, rtol = N * eps())
                @test F.rank == r
                @test size(F.Q) == (M, r) && size(F.R) == (r, N)
                @test reconstruction(F, A) <= rec_tol(Float64, N)
                @test orthogonality(F.Q) <= orth_tol(Float64, N)
            end
        end
        # With the paper's default rtol = u the rank is the largest stable one, which may exceed
        # the exact rank of a matrix that is rank-deficient only up to rounding; the
        # factorisation is accurate either way.
        A = low_rank(Xoshiro(1), Float64, M, N, 20)
        F = cqrrpt(A; seed = 1)
        @test 20 <= F.rank <= N
        @test reconstruction(F, A) <= rec_tol(Float64, N)
        @test orthogonality(F.Q) <= orth_tol(Float64, N)
        # Zero matrix: rank 0, empty factors.
        F = cqrrpt(zeros(100, 5); seed = 1)
        @test F.rank == 0 && size(F.Q) == (100, 0) && size(F.R) == (0, 5)
    end

    @testset "element type $T" for T in (Float32, ComplexF64, BigFloat)
        m, n, κ = T === BigFloat ? (200, 8, 1e30) : (M, N, T === Float32 ? 1e6 : 1e12)
        for s in (T === BigFloat ? (1:2) : SEEDS)
            A = with_spectrum(Xoshiro(s), T, m, geometric_spectrum(n, κ))
            F = cqrrpt(A; seed = s)
            @test F isa CQRRPT{T}
            @test F.rank == n
            @test reconstruction(F, A) <= rec_tol(T, n)
            @test orthogonality(F.Q) <= orth_tol(T, n)
        end
    end

    @testset "many rows" begin
        for s in 1:3
            F = cqrrpt(randn(Xoshiro(s), 100_000, 50); seed = s)
            @test orthogonality(F.Q) <= 50 * eps()
        end
    end

    @testset "Cholesky breakdown (Remark 4), $T" for (T, ε) in
            ((Float32, 2.0^-13), (Float64, 2.0^-30), (BigFloat, 2.0^-140))
        # A sketch that nearly cancels a column is not an embedding, so accuracy is lost for the
        # dropped columns; the kept ones must still be orthonormal and reconstruct exactly.
        m, d = 200, 20
        S = SparseSignSketch(T, d, m; k = 1, seed = 1)
        A = cancelled_by_sketch(S, T, ε)
        F = cqrrpt(A; sketch = S)
        @test F.rank == 3
        @test orthogonality(F.Q) <= orth_tol(T, 5)
        @test norm(A[:, F.p[1:3]] - F.Q * F.R[:, 1:3]) <= rec_tol(T, 5) * norm(A)
        # The default sketch handles the same matrix (Float32: ε / 4 is still above u).
        F = cqrrpt(A; seed = 1)
        @test F.rank == 5
        @test reconstruction(F, A) <= rec_tol(T, 5)
    end

    @testset "sketch choices" begin
        A = with_spectrum(Xoshiro(4), Float64, M, geometric_spectrum(N, 1e10))
        for sketch in (GaussianSketch, SparseSignSketch, default_cqrrpt_sketch,
                       (T, d, m; seed) -> SparseSignSketch(T, d, m; k = 1, seed))
            F = cqrrpt(A; sketch, seed = 1)
            @test reconstruction(F, A) <= rec_tol(Float64, N)
            @test orthogonality(F.Q) <= orth_tol(Float64, N)
        end
        for γ in (1, 2, 4)
            F = cqrrpt(A; γ, seed = 1)
            @test orthogonality(F.Q) <= orth_tol(Float64, N)
        end
        S = GaussianSketch(Float64, 60, M; seed = 2)       # prebuilt, reused
        @test cqrrpt(A; sketch = S).R == cqrrpt(A; sketch = S).R
    end

    @testset "in place and workspace reuse" begin
        alloc(B, ws, S) = @allocated cqrrpt!(B, ws; sketch = S)
        function run(m)
            A = randn(Xoshiro(5), m, 30)
            ws = CQRRPTWorkspace(Float64, m, 30)
            S = default_cqrrpt_sketch(Float64, ws.d, m; seed = 1)
            B = copy(A)
            F = cqrrpt!(B, ws; sketch = S)
            @test parent(F.Q) === B                         # Q is a view of the input
            @test reconstruction(F, A) <= rec_tol(Float64, 30)
            @test F.R == cqrrpt(A; sketch = S).R            # same result as the allocating call
            alloc(copy(A), ws, S)                           # warm up
            B .= A
            return alloc(B, ws, S), sizeof(A)
        end
        a_small, size_small = run(2000)
        a_big, _ = run(8000)
        # Allocations do not grow with m (only R, p and LAPACK's O(n·d) pivoted-QR workspace),
        # and are far below the size of A.
        @test a_big == a_small
        @test a_small < size_small / 10
    end

    @testset "argument errors" begin
        A = randn(Xoshiro(6), 100, 90)
        @test_throws ArgumentError cqrrpt(A)                       # d = 113 > m = 100
        @test_throws ArgumentError cqrrpt(randn(100, 10); γ = 0.5)
        @test_throws ArgumentError CQRRPTWorkspace(Float64, 100, 0)
        ws = CQRRPTWorkspace(Float64, 100, 10)
        @test_throws DimensionMismatch cqrrpt!(randn(100, 11), ws)
        @test_throws DimensionMismatch cqrrpt(randn(100, 10); sketch = GaussianSketch(13, 99; seed = 1))
    end

    @testset "internals" begin
        SF = SketchedFactorizations
        # Stage 1: trailing Frobenius norm relative to the largest entry.
        R = triu(ones(4, 4)); R[3:4, 3:4] .= [1e-17 1e-17; 0 1e-17]
        @test SF._rank_stage1(R, eps() / 2) == 2
        @test SF._rank_stage1(R, 1e-20) == 4
        @test SF._rank_stage1(zeros(3, 3), eps()) == 0
        # Stage 2: largest prefix with max|diag| / min|diag| ≤ 10.
        @test SF._rank_stage2(Diagonal([1.0, 0.5, 0.2, 0.09, 1.0])) == 3
        @test SF._rank_stage2(Diagonal([1.0, 0.0, 1.0])) == 1
        @test SF._rank_stage2(Diagonal([0.0])) == 0
        # Gram matrix by blocks of rows: one block, whole blocks, and a remainder.
        for T in (Float32, Float64, ComplexF64, BigFloat), (m, b) in ((7, 10), (12, 4), (13, 4))
            X = randn(Xoshiro(7), T, m, 3)
            G, H = fill(T(NaN), 3, 3), fill(T(NaN), 3, 3)
            @test SF._gram!(G, H, X; blockrows = b) === G
            @test norm(G - X' * X) <= m * eps(real(T)) * norm(X)^2
        end
        # Cholesky breakdown: 150 columns, then exact copies of them. The factor of the kept
        # columns must be that of their Gram matrix.
        for T in (Float32, Float64, ComplexF64)
            X = randn(Xoshiro(8), T, 1000, 150)
            X = [X X]
            ws = CQRRPTWorkspace(T, 1000, 300)
            k = SF._gram_cholesky!(ws, X)
            @test 150 <= k < 300
            U, Gk = UpperTriangular(ws.G[1:k, 1:k]), X[:, 1:k]' * X[:, 1:k]
            @test norm(U' * U - Gk) <= k * eps(real(T)) * norm(Gk)
        end
        # In-place column permutation follows A ← A[:, J], including fixed points and cycles.
        A = reshape(1.0:24.0, 4, 6) |> collect
        for J in ([2, 3, 1, 4, 6, 5], [1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1])
            B = copy(A)
            SF._permute_columns!(B, J, zeros(4), falses(6))
            @test B == A[:, J]
        end
    end
end
