using Printf
using LinearAlgebra
using LinearAlgebra: Givens, Rotation, givens

if VERSION < v"1.10"
    # ensure tests pass on Julia v1.6
    copy_similar(A::AbstractArray, ::Type{T}) where {T} = copyto!(similar(A, T, size(A)), A)
    eigtype(T) = promote_type(Float32, typeof(zero(T)/sqrt(abs2(one(T)))))
    eigencopy_oftype(A, S) = copy_similar(A, S)
    LinearAlgebra.eigvals(A::UpperHessenberg{T}; kws...) where T = LinearAlgebra.eigvals!(eigencopy_oftype(A, eigtype(T)); kws...)
    Base.:\(H::UpperHessenberg, B::AbstractVecOrMat) = ldiv!(copy(H), copy(B))
end
if v"1.10" ≤ VERSION < v"1.13.0-rc2"
    #otherwise the Hessenberg shortcut is not used
    LinearAlgebra.eigencopy_oftype(H::UpperHessenberg, S) = UpperHessenberg(LinearAlgebra.eigencopy_oftype(H.data, S))
end

function _hessenberg!(A::StridedMatrix{T}) where {T}
    n = LinearAlgebra.checksquare(A)
    τ = Vector{T}(undef, n - 1)
    for i = 1:n-1
        xi = view(A, i+1:n, i)
        t = LinearAlgebra.reflector!(xi)
        τ[i] = t
        H = Householder{T,typeof(xi)}(view(xi, 2:n-i), t)
        lmul!(H', view(A, i+1:n, i+1:n))
        rmul!(view(A, :, i+1:n), H)
    end
    return Hessenberg(A, τ)
end
LinearAlgebra.hessenberg!(A::StridedMatrix) = _hessenberg!(A)

# Schur
struct Schur{T,S<:StridedMatrix} <: Factorization{T}
    data::S
    R::Rotation{T}
end

function Base.getproperty(F::Schur, s::Symbol)
    if s === :T || s === :Schur
        return triu(F.data, -1)
    else
        return getfield(F, s)
    end
end

# The Schur form `T = Wᴴ H W` of `H` overwrites `H.data` on and above the subdiagonal
# (the entries below it are not part of `T`); `W` is the product of the rotations `G'`.
# Unless it is `nothing`, `Z` is replaced by `Z W`.
function _schur!(
    H::UpperHessenberg{T},
    Z = nothing;
    tol = eps(real(T)),
    shiftmethod = :Francis,
    maxiter = 30 * size(H, 1),
) where {T}
    n = size(H, 1)
    istart = 1
    iend = n
    HH = H.data
    τ = Rotation(Givens{T}[])

    # iteration count
    i = 0

    @inbounds while true
        i += 1
        # @debug "iteration" i
        if i > maxiter
            throw(ArgumentError("iteration limit $maxiter reached"))
        end

        # Determine if the matrix splits. Find lowest positioned subdiagonal "zero"
        for _istart = iend-1:-1:1
            if abs(HH[_istart+1, _istart]) <=
               tol * (abs(HH[_istart, _istart]) + abs(HH[_istart+1, _istart+1]))
                # Check if subdiagonal element H[i+1,i] is "zero" such that we can split the matrix

                # Set istart to the beginning of the second block
                istart = _istart + 1

                # @debug "Split!" HH[istart, istart-1] istart

                # Set the subdiagonal element to zero to signal that a split has taken place
                HH[istart, istart-1] = 0
                break
            end

            # If no splits have taken place then we start from the top
            istart = 1
        end

        # if block size is one we deflate
        if istart >= iend
            # @debug "Bottom deflation! Block size is one. New iend is" iend - 1
            iend -= 1

            # and the same for a 2x2 block
        elseif istart + 1 == iend
            # @debug "Bottom deflation! Block size is two. New iend is" iend - 2
            iend -= 2

            # run a QR iteration
            # shift method is specified with shiftmethod kw argument
        else
            Hmm = HH[iend, iend]
            Hm1m1 = HH[iend-1, iend-1]
            if iszero(i % 10)
                # Use Eispack exceptional shift
                β = abs(HH[iend, iend-1]) + abs(HH[iend-1, iend-2])
                d = (Hmm + β)^2 - Hmm * β / 2
                t = 2 * Hmm + 3 * β / 2
            else
                d = Hm1m1 * Hmm - HH[iend, iend-1] * HH[iend-1, iend]
                t = Hm1m1 + Hmm
            end
            # @debug "block start is, block end, d, and t" istart iend d t

            if shiftmethod == :Francis
                # @debug "Francis double shift!" HH[iend, iend-1] HH[iend-1, iend-2]

                doubleShiftQR!(HH, τ, Z, t, d, istart, iend)
            elseif shiftmethod == :Rayleigh
                # @debug "Single shift with Rayleigh shift!" HH[iend, iend-1]

                # Run a bulge chase
                singleShiftQR!(HH, τ, Z, Hmm, istart, iend)
            else
                throw(
                    ArgumentError(
                        "only support supported shift methods are :Francis (default) and :Rayleigh. You supplied $shiftmethod",
                    ),
                )
            end
        end
        if iend <= 2
            break
        end
    end

    return Schur{T,typeof(HH)}(HH, τ)
end
_schur!(A::StridedMatrix; kwargs...) = _schur!(_hessenberg!(A).H; kwargs...)

# FIXME! Move this method to piracy extension
LinearAlgebra.schur!(A::StridedMatrix; kwargs...) = _schur!(A; kwargs...)

function singleShiftQR!(
    HH::StridedMatrix,
    τ::Rotation,
    Z,
    shift::Number,
    istart::Integer,
    iend::Integer,
)
    m = size(HH, 1)
    H11 = HH[istart, istart]
    H21 = HH[istart+1, istart]
    if m > istart + 1
        Htmp = HH[istart+2, istart]
        HH[istart+2, istart] = 0
    end
    G, _ = givens(H11 - shift, H21, istart, istart + 1)
    lmul!(G, view(HH, :, istart:m))
    rmul!(view(HH, 1:min(istart + 2, iend), :), G')
    lmul!(G, τ)
    Z === nothing || rmul!(Z, G')
    for i = istart:iend-2
        G, _ = givens(HH[i+1, i], HH[i+2, i], i + 1, i + 2)
        lmul!(G, view(HH, :, i:m))
        HH[i+2, i] = Htmp
        if i < iend - 2
            Htmp = HH[i+3, i+1]
            HH[i+3, i+1] = 0
        end
        rmul!(view(HH, 1:min(i + 3, iend), :), G')
        Z === nothing || rmul!(Z, G')
    end
    return HH
end

function doubleShiftQR!(
    HH::StridedMatrix,
    τ::Rotation,
    Z,
    shiftTrace::Number,
    shiftDeterminant::Number,
    istart::Integer,
    iend::Integer,
)
    m = size(HH, 1)
    H11 = HH[istart, istart]
    H21 = HH[istart+1, istart]
    Htmp11 = HH[istart+2, istart]
    HH[istart+2, istart] = 0
    if istart + 3 <= m
        Htmp21 = HH[istart+3, istart]
        HH[istart+3, istart] = 0
        Htmp22 = HH[istart+3, istart+1]
        HH[istart+3, istart+1] = 0
    else
        # values don't matter in this case but variables should be initialized
        Htmp21 = Htmp22 = Htmp11
    end
    G1, r = givens(
        H11 * H11 + HH[istart, istart+1] * H21 - shiftTrace * H11 + shiftDeterminant,
        H21 * (H11 + HH[istart+1, istart+1] - shiftTrace),
        istart,
        istart + 1,
    )
    G2, _ = givens(r, H21 * HH[istart+2, istart+1], istart, istart + 2)
    vHH = view(HH, :, istart:m)
    lmul!(G1, vHH)
    lmul!(G2, vHH)
    vHH = view(HH, 1:min(istart + 3, m), :)
    rmul!(vHH, G1')
    rmul!(vHH, G2')
    lmul!(G1, τ)
    lmul!(G2, τ)
    Z === nothing || (rmul!(Z, G1'); rmul!(Z, G2'))
    for i = istart:iend-2
        for j = 1:2
            if i + j + 1 > iend
                break
            end
            # G, _ = givens(H.H,i+1,i+j+1,i)
            G, _ = givens(HH[i+1, i], HH[i+j+1, i], i + 1, i + j + 1)
            lmul!(G, view(HH, :, i:m))
            HH[i+j+1, i] = Htmp11
            Htmp11 = Htmp21
            # if i + j + 2 <= iend
            # Htmp21 = HH[i + j + 2, i + 1]
            # HH[i + j + 2, i + 1] = 0
            # end
            if i + 4 <= iend
                Htmp22 = HH[i+4, i+j]
                HH[i+4, i+j] = 0
            end
            rmul!(view(HH, 1:min(i + j + 2, iend), :), G')
            Z === nothing || rmul!(Z, G')
        end
    end
    return HH
end

_eigvals!(A::StridedMatrix; kwargs...) = _eigvals!(_schur!(A; kwargs...))
_eigvals!(H::UpperHessenberg; kwargs...) = _eigvals!(_schur!(H; kwargs...))

function LinearAlgebra.eigvals!(
    A::StridedMatrix;
    sortby::Union{Function,Nothing} = LinearAlgebra.eigsortby,
    kwargs...,
)
    if ishermitian(A)
        return LinearAlgebra.sorteig!(eigvals!(Hermitian(A)), sortby)
    end
    LinearAlgebra.sorteig!(_eigvals!(A; kwargs...), sortby)
end

LinearAlgebra.eigvals!(
    H::UpperHessenberg;
    sortby::Union{Function,Nothing} = LinearAlgebra.eigsortby,
    kwargs...,
) = LinearAlgebra.sorteig!(_eigvals!(H; kwargs...), sortby)

# To compute the eigenvalue of the pseudo triangular Schur matrix we just return
# the values of the 1x1 diagonal blocks and compute the eigenvalues of the 2x2
# blocks on the fly. We can check for exact zeros in the subdiagonal because
# the QR algorithm sets the elements to zero when a split happens
function _eigvals!(S::Schur{T}; tol = eps(real(T))) where {T}
    HH = S.data
    n = size(HH, 1)
    vals = Vector{complex(T)}(undef, n)
    i = 1
    while i < n
        Hii = HH[i, i]
        if iszero(HH[i+1, i])
            # 1x1 block
            vals[i] = Hii
            i += 1
        else
            # 2x2 block
            Hi1i1 = HH[i+1, i+1]
            d = Hii * Hi1i1 - HH[i, i+1] * HH[i+1, i]
            t = Hii + Hi1i1
            x = 0.5 * t
            y = sqrt(complex(x * x - d))
            vals[i] = x + y
            vals[i+1] = x - y
            i += 2
        end
    end
    if i == n
        vals[i] = HH[n, n]
    end
    return vals
end

# Rotate to upper triangular form each 2×2 diagonal block of the Schur form `T` that has
# real eigenvalues (every 2×2 block, if `T` is complex), updating the Schur vectors `Z`.
# Afterwards a nonzero `T[k+1, k]` marks a real 2×2 block with a complex conjugate pair
# of eigenvalues. The blocks of `T` must be separated by exact zeros on the subdiagonal.
function _split_schur_blocks!(T::AbstractMatrix, Z::AbstractMatrix)
    n = size(T, 1)
    for k in 1:n-1
        iszero(T[k+1, k]) && continue
        k + 2 <= n && !iszero(T[k+2, k+1]) &&
            error("the Schur form has a diagonal block larger than 2×2 at index $k")
        sc = max(abs(T[k, k]), abs(T[k, k+1]), abs(T[k+1, k]), abs(T[k+1, k+1]))
        a, b, c, d = T[k, k] / sc, T[k, k+1] / sc, T[k+1, k] / sc, T[k+1, k+1] / sc
        p = (a - d) / 2
        disc = p * p + b * c
        if eltype(T) <: Real
            disc < 0 && continue
            z = p + copysign(sqrt(disc), p)
        else
            sq = sqrt(disc)
            z = real(conj(p) * sq) >= 0 ? p + sq : p - sq
        end
        # `(z, c)` is an eigenvector of the scaled block, with eigenvalue `d + z`; the
        # choice of sign above avoids cancellation in `z`.
        r = hypot(abs(z), abs(c))
        cs, sn = z / r, c / r
        _rotrows!(T, cs, sn, k, k + 1, k:n)
        _rotcols!(T, cs, sn, k, k + 1, 1:k+1)
        _rotcols!(Z, cs, sn, k, k + 1, axes(Z, 1))
        T[k+1, k] = zero(eltype(T))
    end
    return T
end

# Eigenvalues of a Schur form `T` whose 2×2 blocks have been split where possible by
# `_split_schur_blocks!`. The two members of a complex pair are exact conjugates. The
# result is real if every eigenvalue is.
_schur_values(T::AbstractMatrix{<:Complex}) = diag(T)
function _schur_values(T::AbstractMatrix{R}) where {R<:Real}
    n = size(T, 1)
    any(k -> !iszero(T[k+1, k]), 1:n-1) || return diag(T)
    vals = Vector{Complex{R}}(undef, n)
    k = 1
    while k <= n
        if k < n && !iszero(T[k+1, k])
            re, im, _ = _eig2x2(T[k, k], T[k+1, k], T[k, k+1], T[k+1, k+1],
                                one(R), zero(R), one(R))
            vals[k] = complex(re, im)
            vals[k+1] = complex(re, -im)
            k += 2
        else
            vals[k] = T[k, k]
            k += 1
        end
    end
    return vals
end

# Scale each column of `V` to unit 2-norm. A complex column is also multiplied by a
# phase that makes its component of largest modulus real and positive.
function _normalize_geev!(V::AbstractMatrix)
    for v in eachcol(V)
        v ./= norm(v)
        if eltype(V) <: Complex
            _, i = findmax(abs2.(v))
            v .*= conj(v[i]) / abs(v[i])
            v[i] = real(v[i])
        end
    end
    return V
end

# Eigenvalues and eigenvectors of `Z H Zᴴ`, given the upper Hessenberg `H` and unitary
# `Z`. `H` and `Z` are overwritten.
function _eigen_hessenberg!(H::UpperHessenberg, Z::AbstractMatrix, sortby; kwargs...)
    _schur!(H, Z; kwargs...)
    S = triu!(H.data, -1)
    _split_schur_blocks!(S, Z)
    vals = _schur_values(S)
    vecs = _normalize_geev!(_gschur_vectors(S, I, Z, vals))
    return Eigen(LinearAlgebra.sorteig!(vals, vecs, sortby)...)
end

# The Schur form is computed without balancing; `permute` and `scale` are accepted for
# compatibility with `LinearAlgebra.eigen` and have no effect. The eigenvectors are those
# of the Schur form, found by back-substitution, multiplied by the Schur vectors.
function LinearAlgebra.eigen!(
    A::StridedMatrix;
    permute::Bool = true,
    scale::Bool = true,
    sortby::Union{Function,Nothing} = LinearAlgebra.eigsortby,
    kwargs...,
)
    n = LinearAlgebra.checksquare(A)
    T = eltype(A)
    n == 0 && return Eigen(zeros(T, 0), zeros(T, 0, 0))
    if T <: Real
        issymmetric(A) && return eigen!(Symmetric(A); sortby)
    else
        ishermitian(A) && return eigen!(Hermitian(A); sortby)
    end
    F = _hessenberg!(A)
    Z = lmul!(F.Q, Matrix{T}(I, n, n))
    return _eigen_hessenberg!(F.H, Z, sortby; kwargs...)
end

function LinearAlgebra.eigen!(
    H::UpperHessenberg{<:Any,<:StridedMatrix};
    permute::Bool = true,
    scale::Bool = true,
    sortby::Union{Function,Nothing} = LinearAlgebra.eigsortby,
    kwargs...,
)
    n = LinearAlgebra.checksquare(H)
    T = eltype(H)
    n == 0 && return Eigen(zeros(T, 0), zeros(T, 0, 0))
    return _eigen_hessenberg!(H, Matrix{T}(I, n, n), sortby; kwargs...)
end
