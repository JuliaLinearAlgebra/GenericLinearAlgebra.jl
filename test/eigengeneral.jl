using Test, GenericLinearAlgebra, LinearAlgebra, Random, DoubleFloats

@testset "The General eigenvalue problem" begin

    cplxord = t -> (real(t), imag(t))

    @testset "General eigen problem with n=$n and element type=$T" for n in (10, 23, 100),
        T in (Float64, Complex{Float64})

        A = randn(T, n, n)
        vGLA = GenericLinearAlgebra._eigvals!(copy(A))
        vLAPACK = eigvals(A)
        vBig = eigvals(big.(A)) # not defined in LinearAlgebra so will dispatch to the version in GenericLinearAlgebra
        @test sort(vGLA, by = cplxord) ≈ sort(vLAPACK, by = cplxord)
        @test sort(vGLA, by = cplxord) ≈ sort(complex(eltype(A)).(vBig), by = cplxord)
        @test issorted(vBig, by = cplxord)

        if T <: Complex
            @testset "Rayleigh shifts" begin
                @test sort(
                    GenericLinearAlgebra._eigvals!(
                        GenericLinearAlgebra._schur!(copy(A), shiftmethod = :Rayleigh),
                    ),
                    by = t -> (real(t), imag(t)),
                ) ≈ sort(eigvals(A), by = t -> (real(t), imag(t)))
            end
        end
    end

    @testset "make sure that solver doesn't hang" begin
        for i = 1:1000
            A = randn(8, 8)
            sort(abs.(GenericLinearAlgebra._eigvals!(copy(A)))) ≈ sort(abs.(eigvals(A)))
        end
    end

    @testset "Convergence in corner cases. Issue 29." begin
        function H(n::Int)
            H = zeros(2n, 2n)
            for i = 1:2:2n
                H[i, i+1] = 1
                H[i+1, i] = 1
            end
            H
        end

        function E(n::Int)
            E = zeros(2n, 2n)
            for i = 1:(n-1)
                E[2i+1, 2i] = 1
            end
            E[1, 2n] = 1
            E
        end

        my_matrix(n::Int, η::Float64 = 1e-9) = H(n) .+ η .* E(n)

        A = my_matrix(4, 1e-3)
        @test sort(
            GenericLinearAlgebra._eigvals!(GenericLinearAlgebra._schur!(copy(A))),
            by = t -> (real(t), imag(t)),
        ) ≈ sort(eigvals(A), by = t -> (real(t), imag(t)))
    end

    @testset "Convergence in with 0s Issue 58." begin
        A = [0.0 1.0 0.0; -1.0 0.0 0.0; 0.0 0.0 0.0]
        @test sort(
            GenericLinearAlgebra._eigvals!(GenericLinearAlgebra._schur!(copy(A))),
            by = t -> (real(t), imag(t)),
        ) ≈ sort(eigvals(A), by = t -> (real(t), imag(t)))
        B = [0.0 0.0 0.0; 0.0 0.0 1.0; 0.0 -1.0 0.0]
        @test sort(
            GenericLinearAlgebra._eigvals!(GenericLinearAlgebra._schur!(copy(B))),
            by = t -> (real(t), imag(t)),
        ) ≈ sort(eigvals(B), by = t -> (real(t), imag(t)))
    end

    @testset "Extract Schur factor" begin
        A = randn(5, 5)
        @test sum(eigvals(schur(A).T)) ≈ sum(eigvals(Float64.(schur(big.(A)).T)))
        @test sum(eigvals(schur(A).Schur)) ≈ sum(eigvals(Float64.(schur(big.(A)).Schur)))
    end

    @testset "Issue 63" begin
        A = [
            1 2 1 1 1 1
            0 1 0 1 0 1
            1 1 2 0 1 0
            0 1 0 2 1 1
            1 1 1 0 2 0
            0 1 1 1 0 2
        ]

        z1 = [complex(1, sqrt(big(3))), complex(1, -sqrt(big(3)))]
        z2 = [
            4 * 2^(big(2) / 3) / complex(5, 3 * sqrt(big(111)))^(big(1) / 3),
            complex(5, 3 * sqrt(big(111)))^(big(1) / 3) / 2^(big(2) / 3),
        ]

        truevals =
            real.([
                (7 - transpose(z1) * z2),
                3,
                3,
                3,
                (7 - adjoint(z1) * z2),
                (7 + [2, 2]' * z2),
            ]) / 3

        @test eigvals(big.(A)) ≈ truevals
    end

    Demmel(η) = [
        0 1 0 0
        1 0 η 0
        0 -η 0 1
        0 0 1 0
    ]

    @testset "Demmel matrix" for t in (1e-10, 1e-9, 1e-8)
        # See "Sandia technical report 96-0913J: How the QR algorithm fails to converge and how fix it"
        A = Demmel(t)
        vals = GenericLinearAlgebra._eigvals!(GenericLinearAlgebra._schur!(A, maxiter = 35))
        @test abs.(vals) ≈ ones(4)
    end

    function Hevil2(θ, κ, α, γ)
        # Eq (13) and (14)
        β = ω = 0.0
        ν = cos(θ) * cos(2γ) + cos(α + β + ω) * sin(2γ) * κ / 2
        σ = 1 + κ * sin(2γ) * cos(α + β + ω - θ) + κ^2 * sin(γ)^2
        μ = -sin(θ) * cos(2γ) - sin(α + β + ω) * sin(2γ) * κ / 2
        ρ = sqrt(σ - ν^2)

        return [
            ν (cos(2θ)-ν^2)/ρ μ/ρ*(cos(2θ)-ν^2+ρ^2)/sqrt(ρ^2 - μ^2) (-2*μ*ν-sin(2 * θ))/sqrt(ρ^2 - μ^2)
            ρ -ν-sin(2 * θ)*μ/ρ^2 -μ/ρ^2*(μ*sin(2 * θ)+2*ν*ρ^2)/sqrt(ρ^2 - μ^2) -μ/ρ*(cos(2 * θ)-ν^2+ρ^2)/sqrt(ρ^2 - μ^2)
            0 sin(2 * θ)*sqrt(ρ^2 - μ^2)/ρ^2 ν+sin(2 * θ)*μ/ρ^2 (cos(2 * θ)-ν^2)/ρ
            0 0 ρ -ν
        ]
    end

    @testset "Complicate matrix from Sandia technical report" begin
        H = Hevil2(
            0.111866322512629152,
            1.08867072154101741,
            0.338146383137297168,
            -0.313987810419091240,
        )

        @test Float64.(abs.(eigvals(big.(H)))) ≈ ones(4)
    end

    @testset "Issue 67" for (A, λs) in (
        (
            [
                1 -2 1 -1 -1 0
                0 1 0 1 0 1
                1 -1 2 0 -1 0
                0 1 0 2 1 1
                1 0 1 0 0 0
                0 -1 1 -1 -2 0
            ],
            [
                0.0,
                0.0,
                (3 - √big(3) * im) / 2,
                (3 + √big(3) * im) / 2,
                (3 - √big(3)im) / 2,
                (3 + √big(3)im) / 2,
            ],
        ),
        (
            [
                1 0 -1 0 0 0
                0 1 1 1 -1 0
                1 0 -1 0 0 0
                1 -1 0 -1 1 1
                0 0 1 0 0 0
                -1 0 1 0 0 0
            ],
            zeros(6),
        ),
        (
            [
                1 -2 -1 1 -1 0
                0 1 0 -1 0 1
                -1 1 2 0 1 0
                0 -1 -2 2 -1 -1
                1 0 -1 0 0 0
                0 -1 -1 1 0 0
            ],
            [
                (1 - √big(3) * im) / 2,
                (1 + √big(3) * im) / 2,
                (1 - √big(3)im) / 2,
                (1 + √big(3)im) / 2,
                2,
                2,
            ],
        ),
        (
            [
                2 0 -1 0 0 1
                0 2 0 -1 -1 0
                -1 0 1 0 0 -1
                0 -1 0 1 1 0
                0 1 0 -1 0 0
                -1 0 1 0 0 0
            ],
            ones(6),
        ),
        (
            [
                1 0 1 0 -1 0
                -2 1 2 -1 1 1
                -1 0 -1 0 1 0
                2 1 2 -1 -2 1
                1 0 1 0 -1 0
                1 -1 -2 1 0 -1
            ],
            [-1, -1, 0, 0, 0, 0],
        ),
    )

        @testset "shouldn't need excessive iterations (30*n) in the Float64 case" begin
            GenericLinearAlgebra._schur!(float(A))
        end

        # For BigFloats, many iterations are required for convergence
        # Improving this is probably a hard problem
        vals = eigvals(big.(A), maxiter = 1500)

        # It's hard to compare complex conjugate pairs so we compare the real and imaginary parts separately
        @test sort(real(vals)) ≈ sort(real(λs)) atol = 1e-25
        @test sort(imag(vals)) ≈ sort(imag(λs)) atol = 1e-25
    end

    @testset "_hessenberg! and Hessenberg" begin
        n = 10
        A = randn(n, n)
        HF = hessenberg(big.(A))
        LHF = hessenberg(A)
        @test Matrix(HF) ≈ Matrix(LHF)
        A = HF.Q' * A * HF.Q
        @test tril(A, -2) ≈ zeros(n, n) atol = 1e-14
        @test eigvals(HF.H) ≈ eigvals(LHF.H) ≈ eigvals(A)
        @test HF.H \ ones(n) ≈ Matrix(HF.H) \ ones(n)
    end

    # Largest relative backward error `‖A v - λ v‖ / (‖A‖ ‖v‖)` over the computed eigenpairs
    function backward_error(A, F)
        nrm = opnorm(A, 1)
        return maximum(eachindex(F.values); init = zero(real(eltype(A)))) do j
            v = F.vectors[:, j]
            norm(A * v - F.values[j] * v) / (nrm * norm(v))
        end
    end

    @testset "Eigenvectors" begin
        Random.seed!(1234)

        @testset "$T, n = $n, $(cplx ? "complex" : "real")" for T in (BigFloat, Double64),
                                                                 cplx in (false, true),
                                                                 n in (1, 2, 3, 6, 25)
            A = cplx ? randn(ComplexF64, n, n) : randn(n, n)
            AT = (cplx ? Complex{T} : T).(A)
            F = eigen(AT)
            @test backward_error(AT, F) < 10 * n * eps(T)
            @test all(v -> norm(v) ≈ 1, eachcol(F.vectors))
            FL = eigen(A)
            @test eltype(F.values) == (eltype(FL.values) <: Real ? T : Complex{T})
            @test F.values ≈ FL.values
            # Each vector matches LAPACK's up to a phase
            @test all(j -> isapprox(abs(dot(FL.vectors[:, j], F.vectors[:, j])), 1; rtol = 1e-10),
                      eachindex(F.values))
            if eltype(F.vectors) <: Complex
                for v in eachcol(F.vectors)
                    _, i = findmax(abs.(v))
                    @test iszero(imag(v[i])) && real(v[i]) > 0
                end
            end
            if !cplx
                # Complex pairs are adjacent (sorted by real, then imaginary part) and exact
                # conjugates.
                for j in findall(λ -> imag(λ) < 0, F.values)
                    @test F.values[j+1] == conj(F.values[j])
                    @test F.vectors[:, j+1] == conj(F.vectors[:, j])
                end
            end
            @test eigvecs(AT) == F.vectors
        end

        @testset "real eigenvalues" begin
            X = big.(randn(6, 6))
            A = X * Diagonal(big.(1:6)) / X
            F = eigen(A)
            @test F.values isa Vector{BigFloat}
            @test F.values ≈ 1:6
            @test backward_error(A, F) < 60 * eps(BigFloat)
        end

        @testset "symmetric and Hermitian input" for T in (BigFloat, Complex{BigFloat})
            A64 = randn(T <: Complex ? ComplexF64 : Float64, 6, 6)
            A64 = A64 + A64'
            A = T.(A64)
            F = eigen(A)
            # Whether the values of a complex Hermitian matrix come back as a complex
            # vector depends on the Julia version; match LinearAlgebra's choice.
            @test (eltype(F.values) <: Real) == (eltype(eigen(A64).values) <: Real)
            @test all(iszero ∘ imag, F.values)
            @test eigen!(copy(A)).values isa Vector{BigFloat}
            @test F.vectors' * F.vectors ≈ I
            @test backward_error(A, F) < 60 * eps(BigFloat)
        end

        @testset "defective matrices" begin
            J = big.([2.0 1 0; 0 2 1; 0 0 2])
            F = eigen(J)
            @test all(isfinite, F.vectors)
            @test F.values == [2, 2, 2]
            @test backward_error(J, F) < 10 * eps(BigFloat)
            # A matrix from the "Issue 67" testset, with two double eigenvalues
            A = BigFloat.([
                1 -2 1 -1 -1 0
                0 1 0 1 0 1
                1 -1 2 0 -1 0
                0 1 0 2 1 1
                1 0 1 0 0 0
                0 -1 1 -1 -2 0
            ])
            F = eigen!(copy(A); maxiter = 1500)
            @test all(isfinite, F.vectors)
            @test backward_error(A, F) < 60 * eps(BigFloat)
        end

        @testset "keywords" begin
            A = big.(randn(5, 5))
            F = eigen(A; sortby = nothing)
            @test backward_error(A, F) < 50 * eps(BigFloat)
            @test sort(F.values; by = LinearAlgebra.eigsortby) == eigen(A).values
            @test eigen(A; permute = false, scale = false).values == eigen(A).values
            A = big.(randn(ComplexF64, 8, 8))
            F = eigen!(copy(A); shiftmethod = :Rayleigh)
            @test backward_error(A, F) < 80 * eps(BigFloat)
        end

        @testset "UpperHessenberg, $T" for T in (Float64, BigFloat, Complex{BigFloat})
            H = UpperHessenberg(T.(randn(T <: Complex ? ComplexF64 : Float64, 7, 7)))
            F = eigen(H)
            @test backward_error(Matrix(H), F) < 70 * eps(real(T))
            @test F.values ≈ eigen(Matrix(H)).values
        end

        @testset "empty matrix" begin
            F = eigen(zeros(BigFloat, 0, 0))
            @test F.values == BigFloat[]
            @test size(F.vectors) == (0, 0)
        end
    end
end
