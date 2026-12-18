using Test, GenericLinearAlgebra, LinearAlgebra, Quaternions, DoubleFloats

# `f()` throws an `ArgumentError` whose message contains `msg`.
function throws_argumenterror(f, msg)
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa ArgumentError && occursin(msg, err.msg)
end

@testset "The selfadjoint eigen problem" begin
    n = 50
    @testset "SymTridiagonal" begin
        # Should automatically dispatch to method defined in this
        # package since a BigFloat methods isn't defined in
        # LinearAlgebra
        T = SymTridiagonal(big.(randn(n)), big.(randn(n - 1)))
        vals, vecs = eigen(T)
        @test issorted(vals)
        @testset "default" begin
            @test (vecs' * T) * vecs ≈ Diagonal(vals)
            @test eigvals(T) ≈ vals
            @test vecs'vecs ≈ Matrix(I, n, n)
        end

        @testset "eigen2" begin
            vals2, vecs2 = GenericLinearAlgebra.eigen2(T)
            @test issorted(vals2)
            @test vals ≈ vals2
            @test vecs[[1, n], :] == vecs2
            @test vecs2 * vecs2' ≈ Matrix(I, 2, 2)
        end

        @testset "QR version (QL is default)" begin
            vals, vecs =
                GenericLinearAlgebra.eigQR!(copy(T), vectors = Matrix{eltype(T)}(I, n, n))
            @test (vecs' * T) * vecs ≈ Diagonal(vals)
            @test eigvals(T) ≈ sort(vals)
            @test vecs'vecs ≈ Matrix(I, n, n)
        end
    end

    @testset "(full) Symmetric" for uplo in (:L, :U)
        A = Symmetric(big.(randn(n, n)), uplo)
        vals, vecs = @inferred(eigen(A))
        @testset "default" begin
            @test vecs' * A * vecs ≈ diagm(0 => vals)
            @test @inferred(eigvals(A)) ≈ vals
            @test vecs'vecs ≈ Matrix(I, n, n)
            @test issorted(vals)
        end

        @testset "eigen2" begin
            vals2, vecs2 = @inferred(GenericLinearAlgebra.eigen2(A))
            @test vals ≈ vals2
            @test vecs[[1, n], :] ≈ vecs2
            @test vecs2 * vecs2' ≈ Matrix(I, 2, 2)
            @test issorted(vals2)
        end
    end

    @testset "(full) Quaternion Hermitian using :$uplo" for uplo in (:L, :U)
        V = qr([Quaternion(randn(4)...) for i = 1:n, j = 1:n]).Q
        λ = 10 .^ range(-8, stop = 0, length = n)
        A = Hermitian(V * Diagonal(λ) * V' |> t -> (t + t') / 2, uplo)
        vals, vecs = eigen(A)
        @test issorted(vals)

        @testset "symtri!" begin
            T = GenericLinearAlgebra.symtri!(copy(A))
            Q = Array(T.reflectors)
            @test Q == lmul!(T.reflectors, Matrix{eltype(A)}(I, size(A)...))
            @test Q ≈ rmul!(Matrix{eltype(A)}(I, size(A)...), T.reflectors)
            @test Q'Q ≈ Q*Q' ≈ I
            @test Q' * A * Q ≈ T.diagonals
        end

        @testset "default" begin
            @test A * vecs ≈ vecs * Diagonal(vals)
            @test eigvals(A) ≈ vals
            @test vals ≈ λ rtol = 1e-13 * n
            @test vecs'vecs ≈ Matrix(I, n, n)
        end

        @testset "eigen2" begin
            vals2, vecs2 = GenericLinearAlgebra.eigen2(A)
            @test issorted(vals2)
            @test vals ≈ vals2
            @test vecs[[1, n], :] ≈ vecs2
            @test vecs2 * vecs2' ≈ Matrix(I, 2, 2)
        end
    end

    @testset "big Hermitian{<:Complex}" begin
        # This one used to cause an ambiguity error. See #35
        A = complex.(randn(4, 4), randn(4, 4))
        @test Float64.(eigen(Hermitian(big.(A))).values) ≈ eigen(Hermitian(copy(A))).values
        @test Float64.(eigvals(Hermitian(big.(A)))) ≈ eigvals(Hermitian(copy(A)))
    end

    @testset "generic Givens" begin
        x, y = randn(2)
        c, s, r = invoke(LinearAlgebra.givensAlgorithm, Tuple{Real,Real}, x, y)
        @test c * x + s * y ≈ r
        @test c * y ≈ s * x
    end

    @testset "out-of-bounds issue in 1x1 case" begin
        @test GenericLinearAlgebra._eigvals!(SymTridiagonal([1.0], Float64[])) == [1.0]
        @test GenericLinearAlgebra._eigen!(SymTridiagonal([1.0], Float64[])).values == [1.0]
        @test GenericLinearAlgebra._eigen!(SymTridiagonal([1.0], Float64[])).vectors ==
              fill(1.0, 1, 1)
    end

    # Issue #52
    @testset "convergence criterion when diagonal has zeros" begin
        M1 = Hermitian(zeros(3, 3))
        M1[1, 1] = 0.01
        M2 = Hermitian(zeros(3, 3))
        M2[3, 3] = 0.01
        @test eigvals(M1) == GenericLinearAlgebra._eigvals!(copy(M1))
        @test eigvals(M2) == GenericLinearAlgebra._eigvals!(copy(M2))
        @test eigen(M1).values == GenericLinearAlgebra._eigen!(copy(M1)).values
        @test eigen(M2).values == GenericLinearAlgebra._eigen!(copy(M2)).values
    end

    @testset "Sorting of `ishermitian(T)==true` matrices on pre-1.2" begin
        T = big.(randn(5, 5))
        T = T + T'
        @test issorted(eigvals(T))
    end

    @testset "issue 123" begin
        M = Hermitian([
            big"-0.4080898675832881399369478084264191594976530854542904557798567397269356887436951" big"-0.1032324294981949906363774065395184125237581835226155628209100984396171211818558" big"-1.0795157507124452910839896877334667387210301781514938067860918240771876343947" big"0.9172086645212876240254394768180975107502376572771647296150618931226550446699544";
            big"-0.1032324294981949906363774065395184125237581835226155628209100984396171211818558" big"-0.9819956883377066621250198846550622559246996804965712336465013506629992739010227" big"0.1882735697944729855991976669864503854920622386133987141371224931350749728226066" big"-0.1599663084136352437739757607131301560774255778371317602542426234968564801904052";
            big"-1.0795157507124452910839896877334667387210301781514938067860918240771876343947" big"0.1882735697944729855991976669864503854920622386133987141371224931350749728226066" big"0.9688026817149176598146701814747478080649943014810992426739997593840858865727305" big"-1.672789745967021000172452940954243617442140494364475046869527486458478435262502";
            big"0.9172086645212876240254394768180975107502376572771647296150618931226550446699544" big"-0.1599663084136352437739757607131301560774255778371317602542426234968564801904052" big"-1.672789745967021000172452940954243617442140494364475046869527486458478435262502" big"0.4212828742060771422472975116067336073573584644697624467523583310058490760719874"
        ])
        F = eigen(M)
        @test M * F.vectors ≈ F.vectors * Diagonal(F.values)

        @testset "2x2 cases, d: $d, e: $e" for (d, e) in (
            ([1.0, 1.0], [0.0]),
            ([0.0, 0.0], [1.0]),
            ([1.0, 1.0], [1e-20]),
            ([1e-20, 1e-30], [0.5]),
            ([1e-20, 1e-30], [1e-10]),
            ([1e-20, 1e-30], [1e-40]),
            ([1e20, 1e30], [0.5]),
            ([1e20, 1e30], [1e10]),
            ([1e20, 1e30], [1e40])
        )
            V = Matrix{Float64}(I, 2, 2)
            c, s = GenericLinearAlgebra.eig2x2!(d, e, 1, V)
            @test hypot(c, s) ≈ 1
        end
    end

    @testset "#133" begin
        A = SymTridiagonal{BigFloat}(randn(5), randn(4))
        T = Tridiagonal(A)
        if VERSION ≥ v"1.10"
            # The following depends on more recent behaviour of eigvals/eigen in stdlib
            @test eigvals(A) == eigvals(T) == eigvals(A; sortby=LinearAlgebra.eigsortby) == eigvals(T; sortby=LinearAlgebra.eigsortby) ==  eigvals!(deepcopy(A); sortby=LinearAlgebra.eigsortby)
            @test eigen(A).values == eigen(T).values == eigen(A; sortby=LinearAlgebra.eigsortby).values == eigen(T; sortby=LinearAlgebra.eigsortby).values
            # compare abs to avoid sign issues
            @test abs.(eigen(A).vectors) == abs.(eigen(T).vectors) == abs.(eigen(A; sortby=LinearAlgebra.eigsortby).vectors) == abs.(eigen(T; sortby=LinearAlgebra.eigsortby).vectors)
        end
    end

    if VERSION >= v"1.9"
        @testset "#139" begin
            A = Hermitian(Diagonal([1.0, 2.0]))
            @test eigvals(A) == diag(A)
            @test eigen(A).values == diag(A)
        end
    end

    @testset "eigenvalues selected by index or interval" begin
        m = 30
        @testset "$(typeof(A).name.name){$(eltype(A))}" for A in (
            Symmetric(big.(randn(m, m)), :U),
            Symmetric(big.(randn(m, m)), :L),
            Hermitian(big.(randn(ComplexF64, m, m)), :U),
            Hermitian(big.(randn(ComplexF64, m, m)), :L),
            Symmetric(Double64.(randn(m, m))),
            SymTridiagonal(big.(randn(m)), big.(randn(m - 1))),
        )
            T = real(eltype(A))
            λ = eigvals(A)
            tol = 20 * eps(T) * opnorm(Matrix(A))
            restol = m * eps(T) * opnorm(Matrix(A))
            @test eigmin(A) ≈ λ[1] atol = tol
            @test eigmax(A) ≈ λ[end] atol = tol
            @test @inferred(eigvals(A, 1:m)) ≈ λ atol = tol
            @test eigvals(A, 4:9) ≈ λ[4:9] atol = tol
            @test eigvals(A, -Inf, Inf) ≈ λ atol = tol
            # interval endpoints halfway between eigenvalues, so the count is unambiguous
            vl, vu = (λ[4] + λ[5]) / 2, (λ[9] + λ[10]) / 2
            @test eigvals(A, vl, vu) ≈ λ[5:9] atol = tol
            @test isempty(eigvals(A, λ[end] + 1, λ[end] + 2))

            M = Matrix(A)
            for (E, idx) in ((eigen(A, 4:9), 4:9), (eigen(A, vl, vu), 5:9))
                @test E.values ≈ λ[idx] atol = tol
                @test norm(M * E.vectors - E.vectors * Diagonal(E.values)) < restol
                @test E.vectors' * E.vectors ≈ I
            end
            E = eigen(A, λ[end] + 1, λ[end] + 2)
            @test size(E.vectors) == (m, 0)
        end

        @testset "repeated eigenvalues" begin
            Q = Matrix(qr(big.(randn(m, m))).Q)
            λ = BigFloat[fill(1, 10); fill(2, 15); fill(5, 5)]
            A = Symmetric(Q * Diagonal(λ) * Q')
            tol = 20 * eps(BigFloat) * 5
            @test eigvals(A, 8:28) ≈ λ[8:28] atol = tol
            @test eigvals(A, 3//2, 3) ≈ fill(2, 15) atol = tol
            E = eigen(A, 3//2, 3)
            @test size(E.vectors) == (m, 15)
            @test E.vectors' * E.vectors ≈ I
            # Both endpoints are eigenvalues of D; the interval is (vl, vu].
            D = SymTridiagonal(BigFloat[1, 2, 1, 2, 1, 3], zeros(BigFloat, 5))
            @test eigvals(D, 1:6) ≈ [1, 1, 1, 2, 2, 3]
            @test eigvals(D, 1, 2) ≈ [2, 2]
            @test eigvals(D, 0, 1) ≈ [1, 1, 1]
            @test isempty(eigvals(D, 3, 4))
        end

        @testset "SymTridiagonal with sortby" begin
            S = SymTridiagonal(big.(randn(8)), big.(randn(7)))
            λ = eigvals(S)
            vl, vu = (λ[2] + λ[3]) / 2, (λ[6] + λ[7]) / 2
            @test eigvals!(copy(S), 3:6; sortby = LinearAlgebra.eigsortby) == eigvals(S, 3:6)
            @test eigvals!(copy(S), 3:6; sortby = -) == reverse(eigvals(S, 3:6))
            @test eigvals!(copy(S), vl, vu; sortby = -) == reverse(eigvals(S, vl, vu))
            for E in (eigen!(copy(S), 3:6; sortby = -), eigen!(copy(S), vl, vu; sortby = -))
                @test issorted(E.values; rev = true)
                @test norm(Matrix(S) * E.vectors - E.vectors * Diagonal(E.values)) <
                      100 * eps(BigFloat) * opnorm(Matrix(S))
            end
        end

        @testset "Quaternion Hermitian" begin
            V = qr([Quaternion(randn(4)...) for i = 1:m, j = 1:m]).Q
            A = Hermitian(V * Diagonal(1.0:m) * V' |> t -> (t + t') / 2)
            @test eigvals!(copy(A), 1:3) ≈ 1:3
            @test eigvals!(copy(A), 9.5, 12.5) ≈ 10:12
        end

        @testset "BLAS types still use LAPACK" begin
            A = Symmetric(randn(5, 5))
            @test which(eigvals!, (typeof(A), UnitRange{Int})).module === LinearAlgebra
            @test eigmin(A) ≈ eigmin(Symmetric(big.(A)))
        end

        @testset "argument checks" begin
            A = Symmetric(big.([2.0 1; 1 3]))
            S = SymTridiagonal(big.([2.0, 3]), big.([1.0]))
            for B in (A, S)
                @test throws_argumenterror(() -> eigvals(B, 0:1),
                    "illegal choice of eigenvalue indices (il = 0, iu = 1), which must be between 1 and n = 2")
                @test throws_argumenterror(() -> eigen(B, 2:3), "illegal choice of eigenvalue indices (il = 2, iu = 3)")
                @test throws_argumenterror(() -> eigvals(B, 2:1), "illegal choice of eigenvalue indices (il = 2, iu = 1)")
                @test throws_argumenterror(() -> eigvals(B, 3, 1), "lower boundary, 3, must be less than upper boundary, 1")
                @test throws_argumenterror(() -> eigen(B, 1, 1), "lower boundary, 1, must be less than upper boundary, 1")
            end
            Z = Symmetric(zeros(BigFloat, 0, 0))
            @test eigvals(Z, 0, 1) == BigFloat[]
            @test size(eigen(Z, 0, 1).vectors) == (0, 0)
            @test throws_argumenterror(() -> eigmin(Z),
                "illegal choice of eigenvalue indices (il = 1, iu = 1), which must be between 1 and n = 0")
        end
    end

    if VERSION >= v"1.11"
        @testset "Method ambiguity in eigen with Julia 1.11 #141" begin
            M = Hermitian(Tridiagonal(ones(ComplexF64, 2), ones(ComplexF64, 3), ones(ComplexF64, 2)))
            @test eigen(M).values ≈ Float64.(eigen(big.(M)).values)
        end
    end
end
