# Exact checks of the learning rate at the test system.
#
# fisher_info: Fisher information of the 3-window law about a target (the value of "always action 1" and its
#   gap to "always action 0"), computed in high precision. Information that grows like λ² means N ≍ λ⁻² steps
#   are enough; λ⁴ (no steering, π_0 = π_1) means N ≍ λ⁻⁴.
# rank_certificate: the same statement as an exact rank test in rational arithmetic. Expand the Jacobian of
#   the window law in λ, J(λ) = J0 + λ J1 + λ² J2 + …; order 2 holds at this point when
#   rank [J0 0; J1 J0] = P + rank J0 (P parameters including λ).

# Parameter vector: π_0(1), π_1(1) (only with steering), first three entries of each row of F. λ is separate.
function exact_params(pis, F, steer::Bool)
    θ = [pis[1, 1]]
    steer && push!(θ, pis[2, 1])
    for k in 1:size(F, 1)
        append!(θ, F[k, 1:3])
    end
    return θ
end

function exact_unpack(θ::AbstractVector{T}, steer::Bool, K::Int) where {T}
    o = 1
    p0 = [θ[1], 1 - θ[1]]
    if steer
        p1 = [θ[2], 1 - θ[2]]; o = 2
    else
        p1 = p0
    end
    pis = permutedims(hcat(p0, p1))
    F = Matrix{T}(undef, K, 4)
    for k in 1:K
        v = θ[o+1:o+3]; o += 3
        F[k, :] = vcat(v, 1 - sum(v))
    end
    return pis, F
end

function exact_point(sys::SteerSystem, T::Type, steer::Bool; conv = T)
    pis = conv.(sys.pis)
    pis[:, 2] = 1 .- pis[:, 1]
    F = emissions(conv.(sys.b1), conv.(sys.mu))
    if !steer
        ν = hidden_stationary(pis, F)
        pis = permutedims(hcat(ν, ν))
    end
    return pis, F
end

# value of "always action 1" and of "always action 0": their state laws are π_1 and π_0 for every λ
function value_targets(pis, F)
    mu = mean_outcome(F)
    V1 = sum(pis[2, k] * mu[k, 2] for k in axes(mu, 1))
    V0 = sum(pis[1, k] * mu[k, 1] for k in axes(mu, 1))
    return [V1, V1 - V0]
end

"""
    fisher_info(sys, λ; steer = true, L = 3, precision = 512)

Per-step Fisher information about V(always 1) and V(always 1) − V(always 0) carried by the law of L-windows,
1 / (g' I⁻¹ g). `λ` is given as a decimal string, e.g. "0.001". With steer = false the system is replaced by
its non-steering version (π_0 = π_1 = the stationary state law).
"""
function fisher_info(sys::SteerSystem, λ::AbstractString; steer::Bool = true, L::Int = 3, precision::Int = 512)
    setprecision(BigFloat, precision) do
        K = size(sys.F, 1)
        pis, F = exact_point(sys, BigFloat, steer)
        θ = vcat(exact_params(pis, F, steer), parse(BigFloat, λ))
        probs = t -> window_probs(exact_unpack(t[1:end-1], steer, K)..., t[end], L)
        p = probs(θ)
        J = ForwardDiff.jacobian(probs, θ)
        Info = J' * (J ./ p)
        G = ForwardDiff.jacobian(t -> value_targets(exact_unpack(t[1:end-1], steer, K)...), θ)
        return [1 / dot(G[i, :], Info \ G[i, :]) for i in 1:2]
    end
end

"Best rational approximation with denominator ≤ maxden (same rule as Python's Fraction.limit_denominator)."
function limit_denominator(x::Real, maxden::Integer = 10^6)
    r = Rational{BigInt}(x)
    n, d = numerator(r), denominator(r)
    d <= maxden && return r
    p0, q0, p1, q1 = big(0), big(1), big(1), big(0)
    while true
        a = fld(n, d)
        q2 = q0 + a * q1
        q2 > maxden && break
        p0, q0, p1, q1 = p1, q1, p0 + a * p1, q2
        n, d = d, n - a * d
    end
    k = fld(maxden - q0, q1)
    b1 = (p0 + k * p1) // (q0 + k * q1)
    b2 = p1 // q1
    return abs(b2 - r) <= abs(b1 - r) ? b2 : b1
end

"Rank of a rational matrix by exact Gaussian elimination."
function exact_rank(M::AbstractMatrix{Rational{BigInt}})
    A = Matrix(M)
    m, n = size(A)
    r = 0
    for c in 1:n
        r == m && break
        piv = findfirst(i -> !iszero(A[i, c]), r+1:m)
        piv === nothing && continue
        piv += r
        r += 1
        if piv != r
            A[r, :], A[piv, :] = A[piv, :], A[r, :]
        end
        for i in r+1:m
            iszero(A[i, c]) && continue
            f = A[i, c] / A[r, c]
            for j in c:n
                A[i, j] -= f * A[r, j]
            end
        end
    end
    return r
end

"""
    rank_certificate(sys; steer = true, L = 3)

Exact rank test at the test system (parameters rounded to rationals with denominator ≤ 10⁶). Returns a named
tuple with the ranks, whether order 2 is certified, and whether the two value targets are already identified
at λ = 0 (they should not be).
"""
function rank_certificate(sys::SteerSystem; steer::Bool = true, L::Int = 3)
    Q = Rational{BigInt}
    K = size(sys.F, 1)
    pis, F = exact_point(sys, Q, steer; conv = x -> limit_denominator(x))
    θ = exact_params(pis, F, steer)
    P = length(θ)
    Pf = P + 1
    probs_at(λ) = t -> window_probs(exact_unpack(t, steer, K)..., λ, L)
    # the window law is a polynomial of degree L - 1 in λ: recover its coefficients exactly
    pts = Q.(0:L-1)
    vals = [probs_at(l)(θ) for l in pts]
    jacs = [ForwardDiff.jacobian(probs_at(l), θ) for l in pts]
    Vdm = Q[l^j for l in pts, j in 0:L-1]
    Vinv = inv(Vdm)
    coef = [sum(Vinv[j+1, i] * vals[i] for i in 1:L) for j in 0:L-1]        # c_j(w)
    dcoef = [sum(Vinv[j+1, i] * jacs[i] for i in 1:L) for j in 0:L-1]       # ∂c_j/∂θ
    check = probs_at(Q(L))(θ)
    @assert check == sum(coef[j+1] .* Q(L)^j for j in 0:L-1) "window law is not a polynomial of degree L-1 in λ"
    c(j) = j <= L - 1 ? coef[j+1] : zeros(Q, length(vals[1]))
    Jblk = [hcat(dcoef[j+1], (j + 1) .* c(j + 1)) for j in 0:L-1]           # J_j = [∂c_j/∂θ  (j+1)c_{j+1}]
    Z = zeros(Q, size(Jblk[1]))
    T2 = [Jblk[1] Z; Jblk[2] Jblk[1]]
    T3 = [Jblk[1] Z Z; Jblk[2] Jblk[1] Z; Jblk[3] Jblk[2] Jblk[1]]
    r0 = exact_rank(Jblk[1]); r2 = exact_rank(T2); r3 = exact_rank(T3)
    G = ForwardDiff.jacobian(t -> value_targets(exact_unpack(t, steer, K)...), θ)
    ident(i) = exact_rank(vcat(Jblk[1], hcat(G[i:i, :], zeros(Q, 1, 1)))) == r0
    V = value_targets(exact_unpack(θ, steer, K)...)
    return (steer = steer, P = Pf, rank_J0 = r0, rank_T2 = r2, needed_T2 = Pf + r0, rank_T3 = r3,
            needed_T3 = Pf + r2, order2 = r2 == Pf + r0, V1_identified_at_0 = ident(1),
            gap_identified_at_0 = ident(2), V1 = Float64(V[1]), V0 = Float64(V[1] - V[2]))
end
