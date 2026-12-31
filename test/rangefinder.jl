# Randomised range finder: accuracy against the best possible error and the theory, tolerance
# version, error bound, element and matrix types, workspace, argument errors.
#
# Orthogonality ‖QᴴQ − I‖_F was at most 0.8 ℓ·eps in calibration (2026-12-31, Julia 1.13, Apple
# M1, OpenBLAS; 20 seeds, powers 0 to 3, three spectra) and 1.7 ℓ·eps for blocks past the
# rank of the matrix. Tested against 10 ℓ·eps.

using LinearAlgebra, Random, SketchingOperators, SparseArrays

range_orth_ok(Q) = norm(Q' * Q - I) <= 10 * max(size(Q, 2), 1) * eps(real(eltype(Q)))
range_residual(A, Q) = opnorm(A - Q * (Q' * A))

# Corollary 10.10 of Halko, Martinsson & Tropp (2011): bound on E‖A − QQᵀA‖₂, q power steps.
function expected_error_bound(σ, k, p, q)
    e = 2q + 1
    tail = sqrt(sum(abs2, σ[(k + 1):end] .^ e))
    return ((1 + sqrt(k / (p - 1))) * σ[k + 1]^e + exp(1) * sqrt(k + p) / p * tail)^(1 / e)
end

@testset "Range finder" begin
    m, n, k, p = 200, 120, 15, 10
    spectra = ("geometric" => geometric_spectrum(n, 1e16),
               "slow" => [1 / sqrt(i) for i in 1:n],
               "step" => [i <= k ? 1.0 : 1e-6 for i in 1:n])

    @testset "fixed rank, $name spectrum" for (name, σ) in spectra
        A = with_spectrum(Xoshiro(1), Float64, m, σ)
        means = map(0:2) do q
            errs = map(SEEDS) do s
                Q = rangefinder(A, k; oversample = p, power = q, seed = s)
                @test size(Q) == (m, k + p) && range_orth_ok(Q)
                range_residual(A, Q)
            end
            mean_err = sum(errs) / length(errs)
            @test mean_err <= expected_error_bound(σ, k, p, q)
            # No basis of k + p columns does better than σ_{k+p+1}.
            @test minimum(errs) >= σ[k + p + 1] * (1 - 1e-6) - n * eps()
            mean_err
        end
        # A power iteration helps, most for slow decay; calibration: 1.0 σ_{k+1} with one.
        @test means[2] < means[1]
        @test means[2] <= 1.2 * σ[k + 1]
    end

    @testset "tolerance, $name spectrum" for (name, σ) in spectra
        A = with_spectrum(Xoshiro(1), Float64, m, σ)
        for rtol in (1e-1, 1e-3, 1e-7), blocksize in (1, 7, 32), power in (0, 1), s in 1:2
            Q = rangefinder(A; rtol, blocksize, power, seed = s)
            @test range_orth_ok(Q)
            @test range_residual(A, Q) <= rtol * σ[1] * (1 + 1e-10)
        end
    end

    @testset "tolerance: special cases" begin
        A = low_rank(Xoshiro(1), Float64, m, n, 10)
        for blocksize in (5, 8, 10)                      # a block straddles the rank or not
            Q = rangefinder(A; atol = 1e-10, blocksize, seed = 1)
            @test size(Q, 2) == cld(10, blocksize) * blocksize
            @test range_orth_ok(Q) && range_residual(A, Q) <= 1e-10
        end
        @test size(rangefinder(zeros(20, 10); rtol = 1e-3)) == (20, 0)
        @test size(rangefinder(A; atol = 1e3, seed = 1)) == (m, 0)       # Q = 0 is good enough
        # maxrank too small, or a tolerance below rounding: refuse.
        @test_throws "not reached with maxrank = 6 columns" rangefinder(A; rtol = 1e-3, maxrank = 6)
        @test_throws "rounding errors" rangefinder(A; rtol = 1e-20, blocksize = 50)
        # Blocks past the rank are only rounding errors; they must still be orthogonal to Q.
        Q = rangefinder(A, 10; oversample = 0, seed = 1)
        for q in 0:1
            W = SketchedFactorizations._new_directions!(randn(Xoshiro(q), m, 5), A, Q, q)
            @test range_orth_ok([Q W])
        end
    end

    @testset "error bound" begin
        A = with_spectrum(Xoshiro(2), Float64, m, geometric_spectrum(n, 1e8))
        for s in SEEDS
            Q = rangefinder(A, k; seed = s)
            @test range_residual(A, Q) <= range_error(A, Q; seed = 1000 + s)
        end
        # Failure rate against the promise, in the worst case for the bound: a residual of rank
        # one. 4000 trials; the margin is four standard deviations. With one probe the real
        # bound is sharp (observed 0.098 for 0.1).
        for T in (Float64, ComplexF64), (probes, failprob) in ((1, 0.1), (3, 0.1), (5, 0.5))
            B = zeros(T, 10, 10)
            B[1, 1] = 1
            Q = zeros(T, 10, 0)
            rate = count(range_error(B, Q; probes, failprob, seed = s) < 1 for s in 1:4000) / 4000
            @test rate <= failprob + 4 * sqrt(failprob * (1 - failprob) / 4000)
        end
    end

    @testset "element type $T" for T in (Float32, ComplexF64, BigFloat)
        A = low_rank(Xoshiro(3), T, 60, 40, 7)
        tol = 100 * eps(real(T))
        Q = rangefinder(A, 7; seed = 1)
        @test Q isa Matrix{T} && range_orth_ok(Q) && norm(A - Q * (Q' * A)) <= tol * norm(A)
        Q = rangefinder(A; rtol = 1e-3, blocksize = 5, seed = 1)
        @test Q isa Matrix{T} && size(Q) == (60, 10) && range_orth_ok(Q)
        @test norm(A - Q * (Q' * A)) <= 1e-3 * norm(A)
        @test range_error(A, Q; seed = 2) isa real(T)
    end

    @testset "sparse, wide and integer matrices" begin
        A = sprandn(Xoshiro(4), 300, 200, 0.03)
        D = Matrix(A)
        for sketch in (GaussianSketch, SparseSignSketch)
            Q = rangefinder(A, 20; sketch, seed = 1)
            @test range_residual(D, Q) ≈ range_residual(D, rangefinder(D, 20; sketch, seed = 1))
        end
        @test range_residual(D, rangefinder(A; rtol = 0.1, seed = 1)) <= 0.1 * opnorm(D)
        W = low_rank(Xoshiro(5), Float64, 30, 200, 6)
        Q = rangefinder(W, 6; seed = 1)
        @test size(Q) == (30, 16) && range_residual(W, Q) <= 100 * eps()
        @test size(rangefinder(W, 28; seed = 1)) == (30, 30)              # capped at min(m, n)
        @test rangefinder([1 2; 3 4; 5 6], 1; seed = 1) == rangefinder([1.0 2; 3 4; 5 6], 1; seed = 1)
    end

    @testset "workspace" begin
        A = randn(Xoshiro(6), 400, 300)
        A0 = copy(A)
        ws = RangeFinderWorkspace(Float64, 400, 300, 30)
        Q = rangefinder!(ws, A; seed = 1)
        @test Q === ws.Y && Q == rangefinder(A, 20; seed = 1) && A == A0
        S = GaussianSketch(Float64, 30, 300; seed = 1)
        alloc(ws, A, S) = @allocated rangefinder!(ws, A; sketch = S)
        alloc(ws, A, S)
        @test alloc(ws, A, S) < sizeof(A) / 5                              # LAPACK's workspaces
        @test ws.Y == rangefinder(A, 20; seed = 1)
    end

    @testset "argument errors" begin
        A = randn(Xoshiro(7), 30, 20)
        @test_throws ArgumentError rangefinder(A, 0)
        @test_throws ArgumentError rangefinder(A, 21)
        @test_throws ArgumentError rangefinder(A, 5; oversample = -1)
        @test_throws ArgumentError rangefinder(A, 5; power = -1)
        @test_throws ArgumentError rangefinder(A)                          # no tolerance
        @test_throws ArgumentError rangefinder(A; rtol = -1, atol = 2)
        @test_throws ArgumentError rangefinder(A; rtol = 0.1, blocksize = 0)
        @test_throws ArgumentError rangefinder(A; rtol = 0.1, maxrank = 21)
        @test_throws ArgumentError rangefinder(A; rtol = 0.1, failprob = 1)
        @test_throws ArgumentError RangeFinderWorkspace(Float64, 30, 20, 21)
        @test_throws ArgumentError range_error(A, zeros(30, 0); probes = 0)
        @test_throws DimensionMismatch range_error(A, zeros(29, 2))
        @test_throws DimensionMismatch rangefinder!(RangeFinderWorkspace(Float64, 30, 19, 5), A)
        @test_throws DimensionMismatch rangefinder(A, 5; sketch = GaussianSketch(5, 20; seed = 1))
    end
end
