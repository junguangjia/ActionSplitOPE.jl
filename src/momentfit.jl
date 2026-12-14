# Step 1–2 of the method: count 3-letter windows and fit θ by minimum distance,
#   θ̂ = argmin Σ_w (p_θ(w) - p̂(w))² / p̂(w).
# Splitting the log by action is what makes the 3-window law informative: after action a the next two letters
# follow λ N^(a)(x, y) + (1 - λ) m_a(x) m_{a(x)}(y) with N^(a) = F' Π_a F, and the two actions give two
# different mixtures of the same rows of F.

"Empirical frequencies of the 64 windows (x_t, x_{t+1}, x_{t+2}), same index order as `window_probs`."
function window_counts(x::Vector{Int})
    c = zeros(64)
    for t in 1:length(x)-2
        c[(x[t]-1)*16+(x[t+1]-1)*4+x[t+2]] += 1
    end
    return c ./ sum(c)
end

function softmax0(v::AbstractVector{T}) where {T}
    z = vcat(zero(T), v)
    m = maximum(z)
    e = exp.(z .- m)
    return e ./ sum(e)
end

"Unconstrained vector z ↦ (pis, F, λ): softmax rows with the first logit fixed at 0, logistic λ."
function unpack(z::AbstractVector{T}, K::Int) where {T}
    o = 0
    pis = Matrix{T}(undef, 2, K)
    F = Matrix{T}(undef, K, 4)
    for a in 1:2
        pis[a, :] = softmax0(z[o+1:o+K-1]); o += K - 1
    end
    for k in 1:K
        F[k, :] = softmax0(z[o+1:o+3]); o += 3
    end
    λ = logistic(z[o+1])
    return pis, F, λ
end
nparams(K) = 2(K - 1) + 3K + 1

"Logistic function that stays finite (and has a finite derivative) for large |z|."
logistic(z) = z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z))

# One Levenberg–Marquardt step inside a trust region: find par ≥ 0 with ‖D p‖ ≈ Δ, where
# (J'J + par D²) p = -J'r. Solved through the eigendecomposition of D⁻¹ J'J D⁻¹ (only 9 parameters here).
function lm_step(A::AbstractMatrix, g::AbstractVector, D::AbstractVector, Δ::Real)
    Dinv = 1 ./ D
    E = eigen(Symmetric(Dinv .* A .* Dinv'))
    ev = max.(E.values, 0.0)
    c = E.vectors' * (Dinv .* g)
    tol = maximum(ev) * length(ev) * eps()
    y0 = -(E.vectors * [ev[i] > tol ? c[i] / ev[i] : 0.0 for i in eachindex(c)])     # Gauss–Newton step
    norm(y0) <= 1.1Δ && return Dinv .* y0, 0.0
    ynorm(par) = sqrt(sum(abs2, c ./ (ev .+ par)))
    lo, hi = 0.0, norm(c) / Δ
    par = hi
    for _ in 1:200
        par = (lo + hi) / 2
        yn = ynorm(par)
        abs(yn - Δ) <= 0.1Δ && break
        yn > Δ ? (lo = par) : (hi = par)
    end
    return Dinv .* (-(E.vectors * (c ./ (ev .+ par)))), par
end

"""
    levenberg_marquardt(res, z0; maxfev = 3000)

Minimizes ½‖res(z)‖² with the trust-region Levenberg–Marquardt scheme of MINPACK (Moré 1978): column scaling
D = running max of the Jacobian column norms, trust radius updated from the ratio of actual to predicted
reduction. The Jacobian is exact (forward-mode automatic differentiation) and counts as n evaluations
toward `maxfev`. Returns (z, cost).
"""
function levenberg_marquardt(res, z0::Vector{Float64}; maxfev::Int = 3000, ftol = 1e-8, xtol = 1e-8, gtol = 1e-8, factor = 100.0)
    n = length(z0)
    x = copy(z0)
    r = res(x)
    fnorm = norm(r)
    isfinite(fnorm) || return x, Inf
    nfev = 1
    D = zeros(n); Δ = 0.0; xnorm = 0.0
    iter = 1
    while nfev < maxfev
        J = ForwardDiff.jacobian(res, x)
        nfev += n
        all(isfinite, J) || break
        cn = [norm(view(J, :, j)) for j in 1:n]
        if iter == 1
            D .= ifelse.(cn .== 0, 1.0, cn)
            xnorm = norm(D .* x)
            Δ = factor * xnorm
            Δ == 0 && (Δ = factor)
        end
        g = J' * r
        fnorm == 0 && break
        maximum(cn[j] == 0 ? 0.0 : abs(g[j]) / (fnorm * cn[j]) for j in 1:n) <= gtol && break
        D .= max.(D, cn)
        A = J' * J
        while true
            p, par = lm_step(A, g, D, Δ)
            pnorm = norm(D .* p)
            iter == 1 && (Δ = min(Δ, pnorm))
            x1 = x + p
            r1 = res(x1); nfev += 1
            fnorm1 = norm(r1)
            isfinite(fnorm1) || (fnorm1 = Inf)
            actred = 0.1 * fnorm1 < fnorm ? 1 - (fnorm1 / fnorm)^2 : -1.0
            t1 = norm(J * p) / fnorm
            t2 = sqrt(par) * pnorm / fnorm
            prered = t1^2 + t2^2 / 0.5
            dirder = -(t1^2 + t2^2)
            ratio = prered != 0 ? actred / prered : 0.0
            if ratio <= 0.25
                temp = actred >= 0 ? 0.5 : 0.5 * dirder / (dirder + 0.5 * actred)
                (0.1 * fnorm1 >= fnorm || temp < 0.1) && (temp = 0.1)
                Δ = temp * min(Δ, pnorm / 0.1)
            elseif par == 0 || ratio >= 0.75
                Δ = pnorm / 0.5
            end
            if ratio >= 1e-4
                x, r, fnorm = x1, r1, fnorm1
                xnorm = norm(D .* x)
                iter += 1
            end
            ((abs(actred) <= ftol && prered <= ftol && ratio <= 2) || Δ <= xtol * xnorm) && return x, fnorm^2 / 2
            nfev >= maxfev && return x, fnorm^2 / 2
            ratio >= 1e-4 && break
        end
    end
    return x, fnorm^2 / 2
end

"""
    moment_fit(rng, x, K; starts = 15)

Minimum-distance fit to the 3-window frequencies from `starts` random points z ~ N(0, I).
Returns ((pis, F, λ), cost) for the start with the smallest cost.
"""
function moment_fit(rng::AbstractRNG, x::Vector{Int}, K::Int; starts::Int = 15)
    ph = window_counts(x)
    w = 1 ./ sqrt.(ph .+ 1e-6)
    res = z -> begin
        pis, F, λ = unpack(z, K)
        (window_probs(pis, F, λ, 3) .- ph) .* w
    end
    best_z = nothing; best_cost = Inf
    for _ in 1:starts
        z0 = randn(rng, nparams(K))
        z, cost = try
            levenberg_marquardt(res, z0)
        catch
            continue
        end
        if cost < best_cost
            best_z, best_cost = z, cost
        end
    end
    return unpack(best_z, K), best_cost
end
