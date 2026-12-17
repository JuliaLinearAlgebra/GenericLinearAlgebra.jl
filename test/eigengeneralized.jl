using Test, GenericLinearAlgebra, LinearAlgebra, Random, DoubleFloats

# Largest relative backward error `‖A v - λ B v‖ / ((‖A‖ + ‖B‖) ‖v‖)` over the computed
# eigenpairs, with `‖B v‖` for an infinite eigenvalue.
function gen_backward_error(A, B, F)
    nrm = opnorm(A) + opnorm(B)
    return maximum(eachindex(F.values); init = zero(real(eltype(A)))) do j
        v, λ = F.vectors[:, j], F.values[j]
        res = isfinite(λ) ? (A * v - λ * (B * v)) / max(1, abs(λ)) : B * v
        norm(res) / (nrm * norm(v))
    end
end

# Distance from each value in `a` to the nearest value in `b`
nearest_distance(a, b) = maximum(x -> minimum(y -> abs(x - y), b), a; init = 0.0)

@testset "Generalized eigenproblem for real pencils" begin
    Random.seed!(1234)
    intmat(m, k) = Float64.(rand(-5:5, m, k))

    @testset "$T, n = $n, $kind" for T in (BigFloat, Double64),
                                      n in (1, 2, 3, 6, 20),
                                      kind in (:general, :symmetric_indefinite, :singular_B, :zero_column_B)
        A, B = randn(n, n), randn(n, n)
        if kind === :symmetric_indefinite
            A, B = A + A', B + B'
        elseif kind === :singular_B
            # Integer factors make `B` exactly singular, in every precision.
            n == 1 ? (B = zeros(1, 1)) : (B = intmat(n, n - 1) * intmat(n - 1, n))
        elseif kind === :zero_column_B
            B[:, 1] .= 0
        end
        At, Bt = T.(A), T.(B)

        F = eigen(At, Bt)
        @test gen_backward_error(At, Bt, F) < 30 * eps(T)
        @test isequal(eigvals(At, Bt), F.values)

        # Complex eigenvalues come in exactly conjugate pairs
        λs = F.values
        @test sort(λs; by = λ -> (real(λ), imag(λ))) == sort(conj.(λs); by = λ -> (real(λ), imag(λ)))

        # Agreement with LAPACK on the finite eigenvalues of a nonsingular `B`
        if kind in (:general, :symmetric_indefinite)
            λL = eigvals(A, B)
            @test nearest_distance(ComplexF64.(λs), λL) < 1e-8 * max(1, maximum(abs, λL))
        end
        if kind in (:singular_B, :zero_column_B)
            @test count(isinf, λs) >= 1
        end

        S = schur(At, Bt)
        @test S.Q * S.S * S.Z' ≈ At
        @test S.Q * S.T * S.Z' ≈ Bt
        @test S.Q' * S.Q ≈ I
        @test S.Z' * S.Z ≈ I
        @test istriu(S.T)
        @test istriu(S.S, -1)
        @test all(k -> iszero(S.S[k+1, k]) || iszero(S.S[k+2, k+1]), 1:n-2)
        @test all(>=(0), diag(S.T))
    end

    @testset "eigenvectors match LAPACK" begin
        A, B = randn(5, 5), randn(5, 5)
        F, FL = eigen(big.(A), big.(B)), eigen(A, B)
        @test eltype(F.vectors) === eltype(F.values) === Complex{BigFloat} ||
              eltype(F.vectors) === eltype(F.values) === BigFloat
        for j in eachindex(F.values)
            jL = argmin(abs.(FL.values .- F.values[j]))
            v, vL = ComplexF64.(F.vectors[:, j]), FL.vectors[:, jL]
            # Both are normalized to a largest component of `|re| + |im| = 1`; they
            # may differ by a unimodular factor.
            @test abs(dot(v, vL)) ≈ norm(v) * norm(vL) rtol = 1e-8
        end
    end

    @testset "real spectrum gives real results" begin
        A = big.([2.0 1; 1 3])
        B = big.([1.0 0; 0 -1])
        F = eigen(A, B)
        @test eltype(F.values) === BigFloat
        @test eltype(F.vectors) === BigFloat
        @test F.values ≈ eigvals(Float64.(A), Float64.(B))
    end

    @testset "infinite and undetermined eigenvalues" begin
        λ = eigvals(big.([1.0 0; 0 2]), big.([0.0 0; 0 1]))
        @test λ == [2, Inf]
        @test all(isnan, eigvals(zeros(BigFloat, 3, 3), zeros(BigFloat, 3, 3)))
        F = eigen(big.([1.0 0; 0 2]), big.([0.0 0; 0 1]))
        @test F.values == [2, Inf]
        @test abs.(F.vectors) == [0 1; 1 0]
    end

    @testset "defective pencil" begin
        F = eigen(big.([1.0 1; 0 1]), Matrix{BigFloat}(I, 2, 2))
        @test F.values == [1, 1]
        @test all(isfinite, F.vectors)
        @test gen_backward_error(big.([1.0 1; 0 1]), Matrix{BigFloat}(I, 2, 2), F) < 10 * eps(BigFloat)
    end

    @testset "argument checks" begin
        @test_throws DimensionMismatch eigen(zeros(BigFloat, 2, 2), zeros(BigFloat, 3, 3))
        @test_throws DimensionMismatch eigen(zeros(BigFloat, 2, 3), zeros(BigFloat, 2, 3))
        Z = zeros(Complex{BigFloat}, 2, 2)
        @test_throws ArgumentError schur(Z, Z)
        err = try
            schur(Z, Z)
        catch e
            e
        end
        @test occursin("implemented only for real pencils", err.msg)
    end
end

@testset "Symmetric-definite generalized eigenproblem" begin
    Random.seed!(4321)
    @testset "$T, n = $n" for T in (BigFloat, Double64), n in (1, 4, 20)
        A = randn(n, n)
        A = A + A'
        C = randn(n, n)
        B = C'C + I
        At, Bt = T.(A), T.(B)
        F = eigen(Symmetric(At), Symmetric(Bt))
        @test eltype(F.values) === T
        @test issorted(F.values)
        @test F.values ≈ eigvals(Symmetric(A), Symmetric(B))
        @test F.vectors' * Bt * F.vectors ≈ I
        @test gen_backward_error(At, Bt, F) < 30 * n * eps(T)
        @test eigvals(Symmetric(At), Symmetric(Bt)) ≈ F.values
        @test eigvals(Symmetric(tril(At), :L), Hermitian(triu(Bt))) ≈ F.values
        # A symmetric `A` with a positive definite `B` takes the same path
        @test eigen(At, Bt).values == F.values
        @test eigvals(At, Bt) == eigvals(Symmetric(At), Symmetric(Bt))
    end

    @testset "complex Hermitian" begin
        A = randn(ComplexF64, 5, 5)
        A = A + A'
        C = randn(ComplexF64, 5, 5)
        B = C'C + I
        F = eigen(Hermitian(big.(A)), Hermitian(big.(B)))
        @test eltype(F.values) === BigFloat
        @test F.values ≈ eigvals(Hermitian(A), Hermitian(B))
        @test F.vectors' * big.(B) * F.vectors ≈ I
        @test eigvals(Hermitian(big.(A)), Hermitian(big.(B))) ≈ F.values
    end

    @testset "indefinite B" begin
        A, B = big.([1.0 0; 0 1]), big.([1.0 0; 0 -1])
        @test_throws PosDefException eigen(Symmetric(A), Symmetric(B))
        @test_throws PosDefException eigvals(Symmetric(A), Symmetric(B))
        @test eigvals(A, B) == [-1, 1]
        # A zero pivot is not positive: the pencil goes to the QZ algorithm
        Z1 = zeros(BigFloat, 1, 1)
        @test_throws PosDefException eigen(Symmetric(Z1), Symmetric(Z1))
        @test isnan(only(eigvals(Z1, Z1)))
        @test only(eigvals(ones(BigFloat, 1, 1), Z1)) == Inf
    end
end
