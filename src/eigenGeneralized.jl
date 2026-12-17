# The generalized eigenproblem `A x = λ B x` for a real pencil `(A, B)`, by the QZ
# algorithm of Moler and Stewart: orthogonal `Q`, `Z` reduce `(A, B)` to the generalized
# real Schur form `(S, T) = (Qᵀ A Z, Qᵀ B Z)`, with `S` upper quasi-triangular and `T`
# upper triangular. Neither `A` nor `B` needs to be nonsingular or definite; an
# eigenvalue is the ratio `α / β` of a pair that may have `β = 0` (an infinite
# eigenvalue) or, for a singular pencil, `α = β = 0`.
#
# The deflation logic, including the treatment of zero diagonal entries of `T`, follows
# LAPACK's `xHGEQZ`.

using LinearAlgebra: GeneralizedSchur, GeneralizedEigen

# `c`, `s`, `r` with `c * f + s * g = r` and `-s * f + c * g = 0`.
function _givens(f::R, g::R) where {R<:Real}
    iszero(g) && return one(R), zero(R), f
    iszero(f) && return zero(R), one(R), g
    r = hypot(f, g)
    return f / r, g / r, r
end

# Replace rows `i1`, `i2` of `M[:, cols]` by `[c̄ s̄; -s c]` times them.
function _rotrows!(M::AbstractMatrix, c, s, i1::Integer, i2::Integer, cols)
    for j in cols
        x, y = M[i1, j], M[i2, j]
        M[i1, j] = conj(c) * x + conj(s) * y
        M[i2, j] = -s * x + c * y
    end
    return M
end
_rotrows!(::Nothing, c, s, i1, i2, cols) = nothing

# Replace columns `j1`, `j2` of `M[rows, :]` by them times `[c -s̄; s c̄]`.
function _rotcols!(M::AbstractMatrix, c, s, j1::Integer, j2::Integer, rows)
    for i in rows
        x, y = M[i, j1], M[i, j2]
        M[i, j1] = c * x + s * y
        M[i, j2] = -conj(s) * x + conj(c) * y
    end
    return M
end
_rotcols!(::Nothing, c, s, j1, j2, rows) = nothing

# Reduce `(A, B)` in place to Hessenberg-triangular form: `A` upper Hessenberg, `B` upper
# triangular. The transformations accumulate into `Q` (from the left, as `Q ← Q Gᵀ`) and
# `Z` (from the right, as `Z ← Z G`) unless they are `nothing`.
function _hessenberg_triangular!(A::AbstractMatrix{R}, B::AbstractMatrix{R}, Q, Z) where {R<:Real}
    n = size(A, 1)
    # B = Q₀ R by Householder reflections; A ← Q₀ᵀ A
    for k in 1:n-1
        x = view(B, k:n, k)
        τ = LinearAlgebra.reflector!(x)
        LinearAlgebra.reflectorApply!(x, τ, view(B, k:n, k+1:n))
        LinearAlgebra.reflectorApply!(x, τ, view(A, k:n, 1:n))
        if Q !== nothing
            # Q[:, k:n] ← Q[:, k:n] (I - τ v vᵀ), with v = [1; x[2:end]]
            for i in axes(Q, 1)
                w = Q[i, k]
                for l in k+1:n
                    w += Q[i, l] * x[l-k+1]
                end
                w *= τ
                Q[i, k] -= w
                for l in k+1:n
                    Q[i, l] -= w * x[l-k+1]
                end
            end
        end
        fill!(view(B, k+1:n, k), zero(R))
    end
    # Givens rotations reduce A to Hessenberg form; each fill-in that a row rotation
    # creates below the diagonal of B is removed by a column rotation.
    for j in 1:n-2
        for i in n:-1:j+2
            c, s, r = _givens(A[i-1, j], A[i, j])
            A[i-1, j], A[i, j] = r, zero(R)
            _rotrows!(A, c, s, i - 1, i, j+1:n)
            _rotrows!(B, c, s, i - 1, i, i-1:n)
            _rotcols!(Q, c, s, i - 1, i, 1:n)
            c, s, r = _givens(B[i, i], B[i, i-1])
            B[i, i], B[i, i-1] = r, zero(R)
            _rotcols!(B, c, s, i, i - 1, 1:i-1)
            _rotcols!(A, c, s, i, i - 1, 1:n)
            _rotcols!(Z, c, s, i, i - 1, 1:n)
        end
    end
    return A, B
end

# Eigenvalues of the 2×2 pencil `([a11 a12; a21 a22], [b11 b12; 0 b22])`, with
# `b11 * b22 ≠ 0`. A real pair is returned as `(λ1, λ2, false)`, with `|λ1| ≥ |λ2|`; a
# complex pair `re ± im * i` as `(re, im, true)`, with `im > 0`.
function _eig2x2(a11::R, a21::R, a12::R, a22::R, b11::R, b12::R, b22::R) where {R<:Real}
    # M = B⁻¹ A
    m21 = a21 / b22
    m22 = a22 / b22
    m11 = (a11 - b12 * m21) / b11
    m12 = (a12 - b12 * m22) / b11
    center = (m11 + m22) / 2
    p = (m11 - m22) / 2
    disc = p * p + m12 * m21
    if disc >= 0
        sq = sqrt(disc)
        λ1 = center + copysign(sq, center)
        λ2 = iszero(λ1) ? zero(R) : (m11 * m22 - m12 * m21) / λ1
        return λ1, λ2, false
    end
    return center, sqrt(-disc), true
end

# Whether the subdiagonal entry `H[j, j-1]` is negligible relative to its neighbors on
# the diagonal; if it is, it is set to zero.
function _qz_negligible!(H::AbstractMatrix{R}, j::Integer, safmin::R, ulp::R) where {R}
    if abs(H[j, j-1]) <= max(safmin, ulp * (abs(H[j, j]) + abs(H[j-1, j-1])))
        H[j, j-1] = zero(R)
        return true
    end
    return false
end

# The QZ iteration on a Hessenberg-triangular pencil `(H, T)`, reducing it in place to
# generalized real Schur form. Returns `(α, β)`.
function _qz!(H::AbstractMatrix{R}, T::AbstractMatrix{R}, Q, Z;
              maxiter::Integer = 30 * size(H, 1)) where {R<:Real}
    n = size(H, 1)
    α = Vector{Complex{R}}(undef, n)
    β = Vector{R}(undef, n)
    safmin, ulp = floatmin(R), eps(R)
    atol = max(safmin, ulp * norm(H))
    btol = max(safmin, ulp * norm(T))

    # Standardize the 1×1 block at `k` so that `T[k, k] ≥ 0`, and record it.
    function deflate1!(k)
        if T[k, k] < 0
            for i in 1:k
                H[i, k], T[i, k] = -H[i, k], -T[i, k]
            end
            Z === nothing || (Z[:, k] .= .-view(Z, :, k))
        end
        α[k], β[k] = H[k, k], T[k, k]
        return nothing
    end

    # With `T[k, k] = 0`, rotate columns `k-1`, `k` to zero `H[k, k-1]`, splitting off an
    # infinite eigenvalue at `k`.
    function clear_subdiagonal!(k)
        c, s, r = _givens(H[k, k], H[k, k-1])
        H[k, k], H[k, k-1] = r, zero(R)
        _rotcols!(H, c, s, k, k - 1, 1:k-1)
        _rotcols!(T, c, s, k, k - 1, 1:k-1)
        _rotcols!(Z, c, s, k, k - 1, 1:n)
        return nothing
    end

    ilast = n
    iiter = 0   # iterations since the last deflation
    niter = 0
    while ilast >= 1
        if ilast == 1
            deflate1!(1)
            break
        end
        if _qz_negligible!(H, ilast, safmin, ulp)
            deflate1!(ilast)
            ilast -= 1
            iiter = 0
            continue
        end
        if abs(T[ilast, ilast]) < btol
            T[ilast, ilast] = zero(R)
            clear_subdiagonal!(ilast)
            deflate1!(ilast)
            ilast -= 1
            iiter = 0
            continue
        end

        # Find the active block `ifirst:ilast`, removing zeros from the diagonal of `T`
        # within it. `action` is `:step` for a QZ step on the block, `:deflate` when
        # `H[ilast, ilast-1]` has become zero, and `:clear` when `T[ilast, ilast]` has.
        action, ifirst = :none, 0
        for j in ilast-1:-1:1
            ilazro = j == 1 || _qz_negligible!(H, j, safmin, ulp)
            if abs(T[j, j]) < btol
                T[j, j] = zero(R)
                # Two consecutive small subdiagonal entries of H
                ilazr2 = false
                if !ilazro
                    t1, t2 = abs(H[j, j-1]), abs(H[j, j])
                    tr = max(t1, t2)
                    if tr < 1 && !iszero(tr)
                        t1, t2 = t1 / tr, t2 / tr
                    end
                    ilazr2 = t1 * abs(H[j+1, j]) <= t2 * atol
                end
                if ilazro || ilazr2
                    # The leading diagonal entry of T in the block is zero: chase the
                    # zero subdiagonal of H downward, splitting off a 1×1 block at `j`.
                    action = :clear
                    for jch in j:ilast-1
                        c, s, r = _givens(H[jch, jch], H[jch+1, jch])
                        H[jch, jch], H[jch+1, jch] = r, zero(R)
                        _rotrows!(H, c, s, jch, jch + 1, jch+1:n)
                        _rotrows!(T, c, s, jch, jch + 1, jch+1:n)
                        _rotcols!(Q, c, s, jch, jch + 1, 1:n)
                        ilazr2 && (H[jch, jch-1] *= c)
                        ilazr2 = false
                        if abs(T[jch+1, jch+1]) >= btol
                            if jch + 1 >= ilast
                                action = :deflate
                            else
                                action, ifirst = :step, jch + 1
                            end
                            break
                        end
                        T[jch+1, jch+1] = zero(R)
                    end
                else
                    # Chase the zero diagonal entry of T down to `T[ilast, ilast]`.
                    for jch in j:ilast-1
                        c, s, r = _givens(T[jch, jch+1], T[jch+1, jch+1])
                        T[jch, jch+1], T[jch+1, jch+1] = r, zero(R)
                        _rotrows!(T, c, s, jch, jch + 1, jch+2:n)
                        _rotrows!(H, c, s, jch, jch + 1, jch-1:n)
                        _rotcols!(Q, c, s, jch, jch + 1, 1:n)
                        c, s, r = _givens(H[jch+1, jch], H[jch+1, jch-1])
                        H[jch+1, jch], H[jch+1, jch-1] = r, zero(R)
                        _rotcols!(H, c, s, jch, jch - 1, 1:jch)
                        _rotcols!(T, c, s, jch, jch - 1, 1:jch-1)
                        _rotcols!(Z, c, s, jch, jch - 1, 1:n)
                    end
                    action = :clear
                end
                break
            elseif ilazro
                action, ifirst = :step, j
                break
            end
        end
        action === :none && error("QZ iteration failed to find an active block")
        if action === :clear
            clear_subdiagonal!(ilast)
            deflate1!(ilast)
            ilast -= 1
            iiter = 0
            continue
        elseif action === :deflate
            deflate1!(ilast)
            ilast -= 1
            iiter = 0
            continue
        end

        # QZ step on `ifirst:ilast`; the diagonal of T there has no entry below `btol`.
        iiter += 1
        niter += 1
        niter > maxiter && error("QZ iteration did not converge in $maxiter iterations")
        k = ilast - 1
        λ1, λ2, iscomplex = _eig2x2(H[k, k], H[ilast, k], H[k, ilast], H[ilast, ilast],
                                     T[k, k], T[k, ilast], T[ilast, ilast])
        if ifirst == k
            if iscomplex
                # A 2×2 block with a complex conjugate pair of eigenvalues
                for kk in (k, ilast)
                    if T[kk, kk] < 0
                        for i in 1:min(kk + 1, n)
                            H[i, kk] = -H[i, kk]
                        end
                        for i in 1:kk
                            T[i, kk] = -T[i, kk]
                        end
                        Z === nothing || (Z[:, kk] .= .-view(Z, :, kk))
                    end
                end
                λ = complex(λ1, λ2)
                α[k], β[k] = λ * T[k, k], T[k, k]
                α[ilast], β[ilast] = conj(λ) * T[ilast, ilast], T[ilast, ilast]
                ilast -= 2
                iiter = 0
                continue
            end
            # A 2×2 block with real eigenvalues: a single-shift step, with the
            # eigenvalue closer to `H[ilast, ilast] / T[ilast, ilast]` as the shift.
            # It is a backward-stable step, so the block splits by the usual
            # negligibility test.
            σ = H[ilast, ilast] / T[ilast, ilast]
            shift = abs(λ1 - σ) <= abs(λ2 - σ) ? λ1 : λ2
            if iszero(iiter % 10)
                shift = σ + abs(H[ilast, k]) / abs(T[k, k])
            end
            c, s, _ = _givens(H[k, k] - shift * T[k, k], H[ilast, k])
            _rotrows!(H, c, s, k, ilast, k:n)
            _rotrows!(T, c, s, k, ilast, k:n)
            _rotcols!(Q, c, s, k, ilast, 1:n)
            c, s, r = _givens(T[ilast, ilast], T[ilast, k])
            T[ilast, ilast], T[ilast, k] = r, zero(R)
            _rotcols!(H, c, s, ilast, k, 1:ilast)
            _rotcols!(T, c, s, ilast, k, 1:k)
            _rotcols!(Z, c, s, ilast, k, 1:n)
            continue
        end

        # Francis double-shift step. The shifts are the roots of `λ² - st λ + sd`: the
        # eigenvalues of the trailing 2×2 block, or an exceptional pair every tenth
        # iteration.
        if iszero(iiter % 10)
            σ = H[ilast, ilast] / T[ilast, ilast] +
                3 * (abs(H[ilast, k]) / abs(T[k, k]) + abs(H[k, k-1]) / abs(T[k-1, k-1])) / 2
            st, sd = 2σ, σ * σ
        elseif iscomplex
            st, sd = 2λ1, λ1 * λ1 + λ2 * λ2
        else
            st, sd = λ1 + λ2, λ1 * λ2
        end
        # First column of `(H T⁻¹)² - st H T⁻¹ + sd I`, in rows `i:i+2`
        i = ifirst
        y1, y2 = H[i, i] / T[i, i], H[i+1, i] / T[i, i]
        x2 = y2 / T[i+1, i+1]
        x1 = (y1 - T[i, i+1] * x2) / T[i, i]
        v1 = H[i, i] * x1 + H[i, i+1] * x2 - st * y1 + sd
        v2 = H[i+1, i] * x1 + H[i+1, i+1] * x2 - st * y2
        v3 = H[i+2, i+1] * x2
        c, s, r = _givens(v2, v3)
        _rotrows!(H, c, s, i + 1, i + 2, i:n)
        _rotrows!(T, c, s, i + 1, i + 2, i:n)
        _rotcols!(Q, c, s, i + 1, i + 2, 1:n)
        c, s, _ = _givens(v1, r)
        _rotrows!(H, c, s, i, i + 1, i:n)
        _rotrows!(T, c, s, i, i + 1, i:n)
        _rotcols!(Q, c, s, i, i + 1, 1:n)
        for j in i:ilast-2
            if j > i
                # Chase the bulge in column `j-1` of H
                c, s, r = _givens(H[j+1, j-1], H[j+2, j-1])
                H[j+1, j-1], H[j+2, j-1] = r, zero(R)
                _rotrows!(H, c, s, j + 1, j + 2, j:n)
                _rotrows!(T, c, s, j + 1, j + 2, j:n)
                _rotcols!(Q, c, s, j + 1, j + 2, 1:n)
                c, s, r = _givens(H[j, j-1], H[j+1, j-1])
                H[j, j-1], H[j+1, j-1] = r, zero(R)
                _rotrows!(H, c, s, j, j + 1, j:n)
                _rotrows!(T, c, s, j, j + 1, j:n)
                _rotcols!(Q, c, s, j, j + 1, 1:n)
            end
            # Restore T to triangular form in columns `j:j+2`
            hrows = 1:min(j + 3, ilast)
            for (p, q) in ((j + 2, j + 1), (j + 2, j), (j + 1, j))
                c, s, r = _givens(T[p, p], T[p, q])
                T[p, p], T[p, q] = r, zero(R)
                _rotcols!(T, c, s, p, q, 1:p-1)
                _rotcols!(H, c, s, p, q, hrows)
                _rotcols!(Z, c, s, p, q, 1:n)
            end
        end
        j = ilast - 1
        c, s, r = _givens(H[j, j-1], H[j+1, j-1])
        H[j, j-1], H[j+1, j-1] = r, zero(R)
        _rotrows!(H, c, s, j, j + 1, j:n)
        _rotrows!(T, c, s, j, j + 1, j:n)
        _rotcols!(Q, c, s, j, j + 1, 1:n)
        c, s, r = _givens(T[j+1, j+1], T[j+1, j])
        T[j+1, j+1], T[j+1, j] = r, zero(R)
        _rotcols!(T, c, s, j + 1, j, 1:j)
        _rotcols!(H, c, s, j + 1, j, 1:ilast)
        _rotcols!(Z, c, s, j + 1, j, 1:n)
    end
    return α, β
end

function _check_pencil(A::AbstractMatrix, B::AbstractMatrix)
    Base.require_one_based_indexing(A, B)
    n = LinearAlgebra.checksquare(A)
    size(B) == size(A) ||
        throw(DimensionMismatch("A and B must have the same size, got $(size(A)) and $(size(B))"))
    return n
end

_gschur!(A::StridedMatrix{<:Complex}, B::StridedMatrix{<:Complex}) =
    throw(ArgumentError("the generalized Schur factorization is implemented only for real pencils, got element type $(eltype(A))"))

function _gschur!(A::StridedMatrix{R}, B::StridedMatrix{R}) where {R<:Real}
    n = _check_pencil(A, B)
    Q = Matrix{R}(I, n, n)
    Z = Matrix{R}(I, n, n)
    _hessenberg_triangular!(A, B, Q, Z)
    α, β = _qz!(A, B, Q, Z)
    return GeneralizedSchur(A, B, α, β, Q, Z)
end

LinearAlgebra.schur!(A::StridedMatrix{T}, B::StridedMatrix{T}) where {T} = _gschur!(A, B)

# Eigenvalues `α / β` of a pencil in generalized real Schur form. The two members of a
# complex pair are exact conjugates, and an infinite eigenvalue (`β = 0`) is `±Inf`
# (`NaN` if `α = 0` too). The result is real if every eigenvalue is.
function _gschur_values(S::AbstractMatrix{R}, T::AbstractMatrix{R}) where {R<:Real}
    n = size(S, 1)
    hascomplex = any(k -> !iszero(S[k+1, k]), 1:n-1)
    vals = Vector{hascomplex ? Complex{R} : R}(undef, n)
    k = 1
    while k <= n
        if k < n && !iszero(S[k+1, k])
            re, im, _ = _eig2x2(S[k, k], S[k+1, k], S[k, k+1], S[k+1, k+1],
                                T[k, k], T[k, k+1], T[k+1, k+1])
            vals[k] = complex(re, im)
            vals[k+1] = complex(re, -im)
            k += 2
        else
            vals[k] = S[k, k] / T[k, k]
            k += 1
        end
    end
    return vals
end

# Solve `(b S - a T) x = 0` in rows `1:k0-1`, given `x[k0:end]`, by back-substitution
# over the 1×1 and 2×2 diagonal blocks of `S`. Pivots smaller than `dmin` are replaced
# by `dmin`, so that an eigenvalue repeated above gives a finite solution. `T` is upper
# triangular, or `I` for the standard eigenproblem.
function _gschur_backsubstitute!(x::AbstractVector, S::AbstractMatrix, T,
                                 a, b, k0::Integer, kend::Integer, dmin::Real)
    xbig = sqrt(floatmax(real(eltype(x))))
    m(r, c) = b * S[r, c] - a * T[r, c]
    rhs(r, jlo) = -sum(c -> m(r, c) * x[c], jlo:kend)
    j = k0 - 1
    while j >= 1
        if j > 1 && !iszero(S[j, j-1])
            # 2×2 block in rows and columns `j-1:j`, by elimination with partial pivoting
            r1, r2 = rhs(j - 1, j + 1), rhs(j, j + 1)
            m11, m12, m21, m22 = m(j - 1, j - 1), m(j - 1, j), m(j, j - 1), m(j, j)
            swap = abs(m21) > abs(m11)
            if swap
                m11, m12, m21, m22, r1, r2 = m21, m22, m11, m12, r2, r1
            end
            abs(m11) < dmin && (m11 = oftype(m11, dmin))
            l = m21 / m11
            u22 = m22 - l * m12
            abs(u22) < dmin && (u22 = oftype(u22, dmin))
            x2 = (r2 - l * r1) / u22
            x1 = (r1 - m12 * x2) / m11
            x[j-1], x[j] = x1, x2
            j -= 2
        else
            piv = m(j, j)
            abs(piv) < dmin && (piv = oftype(piv, dmin))
            x[j] = rhs(j, j + 1) / piv
            j -= 1
        end
        xmax = maximum(abs, x)
        if xmax > xbig
            x ./= xmax
        end
    end
    return x
end

# Right eigenvectors `Z X` of a pencil `(S, T)` in generalized Schur form with right Schur
# vectors `Z`, unnormalized. `S` is upper triangular, or real upper quasi-triangular with
# a 2×2 diagonal block for each complex conjugate pair of eigenvalues; `T` is upper
# triangular, or `I` for the standard eigenproblem.
function _gschur_vectors(S::AbstractMatrix, T, Z::AbstractMatrix, vals::AbstractVector)
    R = real(eltype(S))
    n = size(S, 1)
    safmin, ulp = floatmin(R), eps(R)
    anorm = maximum(c -> sum(r -> abs(S[r, c]), 1:min(c + 1, n)), 1:n; init = zero(R))
    bnorm = maximum(c -> sum(r -> abs(T[r, c]), 1:c), 1:n; init = zero(R))
    anorm, bnorm = max(anorm, safmin), max(bnorm, safmin)
    X = zeros(eltype(vals), n, n)
    k = 1
    while k <= n
        x = view(X, :, k)
        if k < n && !iszero(S[k+1, k])
            # Complex pair: `(S - λ T) x = 0`, scaled
            λ = vals[k]
            sc = max(abs(λ) * bnorm, anorm, safmin)
            a, b = λ / sc, one(R) / sc
            dmin = max(ulp * abs(b) * anorm, ulp * abs(a) * bnorm, safmin)
            # The 2×2 block is singular; take `x[k:k+1]` from its larger row.
            m11, m12 = b * S[k, k] - a * T[k, k], b * S[k, k+1] - a * T[k, k+1]
            m21, m22 = b * S[k+1, k], b * S[k+1, k+1] - a * T[k+1, k+1]
            if abs(m11) + abs(m12) >= abs(m21) + abs(m22)
                x[k], x[k+1] = m12, -m11
            else
                x[k], x[k+1] = m22, -m21
            end
            _gschur_backsubstitute!(x, S, T, a, b, k, k + 1, dmin)
            view(X, :, k + 1) .= conj.(x)
            k += 2
        else
            # 1×1 block, eigenvalue `S[k, k] / T[k, k]`, possibly infinite: `(b S - a T) x = 0`
            a, b = S[k, k], T[k, k]
            sc = max(abs(a) * bnorm, abs(b) * anorm, safmin)
            a, b = a / sc, b / sc
            dmin = max(ulp * abs(b) * anorm, ulp * abs(a) * bnorm, safmin)
            x[k] = one(R)
            _gschur_backsubstitute!(x, S, T, a, b, k, k, dmin)
            k += 1
        end
    end
    return Z * X
end

# Scale each column of `V` so that its largest component has `|re| + |im| = 1`.
function _normalize_ggev!(V::AbstractMatrix)
    safmin = floatmin(real(eltype(V)))
    for v in eachcol(V)
        vmax = maximum(z -> abs(real(z)) + abs(imag(z)), v)
        vmax >= safmin && (v ./= vmax)
    end
    return V
end

function LinearAlgebra.eigen!(A::StridedMatrix{T}, B::StridedMatrix{T};
                              sortby::Union{Function,Nothing} = LinearAlgebra.eigsortby) where {T<:Real}
    n = _check_pencil(A, B)
    issymmetric(A) && _isposdef(B) && return eigen!(Symmetric(A), Symmetric(B); sortby)
    Z = Matrix{T}(I, n, n)
    _hessenberg_triangular!(A, B, nothing, Z)
    _qz!(A, B, nothing, Z)
    vals = _gschur_values(A, B)
    vecs = _normalize_ggev!(_gschur_vectors(A, B, Z, vals))
    return GeneralizedEigen(LinearAlgebra.sorteig!(vals, vecs, sortby)...)
end

function LinearAlgebra.eigvals!(A::StridedMatrix{T}, B::StridedMatrix{T};
                                sortby::Union{Function,Nothing} = LinearAlgebra.eigsortby) where {T<:Real}
    _check_pencil(A, B)
    issymmetric(A) && _isposdef(B) &&
        return LinearAlgebra.sorteig!(eigvals!(Symmetric(A), Symmetric(B)), sortby)
    _hessenberg_triangular!(A, B, nothing, nothing)
    _qz!(A, B, nothing, nothing)
    return LinearAlgebra.sorteig!(_gschur_values(A, B), sortby)
end

# Symmetric-definite pencils: with `B = UᴴU`, the eigenvalues are those of the Hermitian
# `M = U⁻ᴴ A U⁻¹`, and its eigenvectors `W` give `V = U⁻¹ W` with `Vᴴ B V = I`. `B` must be
# positive definite.

# The Cholesky factor `U` of `B` and `0`, or `j > 0` if `B` is not positive definite,
# with `j` the first failed pivot. A pivot must be positive: the generic `cholesky!` of
# some Julia versions accepts a zero one.
function _cholesky_definite!(B)
    C = cholesky!(B; check = false)
    U = C.U
    issuccess(C) || return U, C.info
    j = findfirst(j -> !(real(U[j, j]) > 0), axes(U, 1))
    return U, j === nothing ? 0 : j
end

_isposdef(B) = ishermitian(B) && iszero(_cholesky_definite!(Hermitian(copy(B)))[2])

function _definite_reduce!(A, B)
    U, info = _cholesky_definite!(B)
    iszero(info) || throw(PosDefException(info))
    M = rdiv!(ldiv!(U', Matrix(A)), U)
    return Hermitian(M), U
end

function _definite_eigen!(A, B, sortby)
    M, U = _definite_reduce!(A, B)
    vals, W = eigen!(M)
    return GeneralizedEigen(LinearAlgebra.sorteig!(vals, ldiv!(U, W), sortby)...)
end

function _definite_eigvals!(A, B, sortby)
    M, _ = _definite_reduce!(A, B)
    return LinearAlgebra.sorteig!(eigvals!(M), sortby)
end

const _RealHermSym{T<:Real,S} = Union{Symmetric{T,S},Hermitian{T,S}}

LinearAlgebra.eigen!(A::_RealHermSym{T,<:StridedMatrix}, B::_RealHermSym{T,<:StridedMatrix};
                     sortby::Union{Function,Nothing} = nothing) where {T<:Real} =
    _definite_eigen!(A, B, sortby)
LinearAlgebra.eigen!(A::Hermitian{T,<:StridedMatrix}, B::Hermitian{T,<:StridedMatrix};
                     sortby::Union{Function,Nothing} = nothing) where {T<:Complex} =
    _definite_eigen!(A, B, sortby)
LinearAlgebra.eigvals!(A::_RealHermSym{T,<:StridedMatrix}, B::_RealHermSym{T,<:StridedMatrix};
                       sortby::Union{Function,Nothing} = nothing) where {T<:Real} =
    _definite_eigvals!(A, B, sortby)
LinearAlgebra.eigvals!(A::Hermitian{T,<:StridedMatrix}, B::Hermitian{T,<:StridedMatrix};
                       sortby::Union{Function,Nothing} = nothing) where {T<:Complex} =
    _definite_eigvals!(A, B, sortby)
