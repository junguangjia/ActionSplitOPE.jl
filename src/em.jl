# EM (Baum–Welch) for the action-steered HMM.
#
# The transition after letter x is λ δ_S + (1 - λ) π_{a(x)}. In the E-step the expected number of redraws into
# state k after action a, and the expected number of stays, give closed-form M-steps for π_a and λ.

"""
    em(x, pis, F, λ; iters = 400, tol = 1e-9)

Runs EM from (pis, F, λ). Stops when the log-likelihood gain per step is below tol·N (after at least 6
steps). Returns (pis, F, λ, ll, iters), where ll is the log-likelihood at the last E-step.
"""
function em(x::Vector{Int}, pis0::AbstractMatrix, F0::AbstractMatrix, λ0::Real; iters::Int = 400, tol::Float64 = 1e-9)
    N = length(x)
    K = size(F0, 1)
    pis = Matrix{Float64}(pis0)
    F = Matrix{Float64}(F0)
    λ = Float64(λ0)
    α = Matrix{Float64}(undef, K, N)
    c = Vector{Float64}(undef, N)
    β = ones(K); βn = zeros(K)
    R = zeros(2, K); Fc = zeros(K, 4)
    ll = 0.0; ll_old = -Inf
    it = 0
    for outer it in 0:iters-1
        # forward pass, normalized
        s = 0.0
        for k in 1:K
            α[k, 1] = 0.5 * (pis[1, k] + pis[2, k]) * F[k, x[1]]
            s += α[k, 1]
        end
        c[1] = s
        for k in 1:K
            α[k, 1] /= s
        end
        for t in 2:N
            a = action(x[t-1]) + 1
            xt = x[t]
            s = 0.0
            for k in 1:K
                v = F[k, xt] * ((1 - λ) * pis[a, k] + λ * α[k, t-1])
                α[k, t] = v
                s += v
            end
            c[t] = s
            for k in 1:K
                α[k, t] /= s
            end
        end
        ll = 0.0
        for t in 1:N
            ll += log(c[t])
        end
        # backward pass with expected counts
        fill!(R, 0.0); fill!(Fc, 0.0); fill!(β, 1.0)
        stay = 0.0
        for k in 1:K
            Fc[k, x[N]] += α[k, N]
        end
        for t in N:-1:2
            a = action(x[t-1]) + 1
            xt = x[t]
            for k in 1:K
                w = F[k, xt] * β[k] / c[t]
                R[a, k] += (1 - λ) * pis[a, k] * w
                stay += α[k, t-1] * λ * w
            end
            sm = 0.0
            for k in 1:K
                sm += pis[a, k] * F[k, xt] * β[k]
            end
            for j in 1:K
                βn[j] = ((1 - λ) * sm + λ * F[j, xt] * β[j]) / c[t]
            end
            copyto!(β, βn)
            for k in 1:K
                Fc[k, x[t-1]] += α[k, t-1] * β[k]
            end
        end
        # M-step
        for a in 1:2
            s = sum(@view R[a, :])
            for k in 1:K
                pis[a, k] = max(R[a, k] / s, 1e-10)
            end
        end
        λ = clamp(stay / (N - 1), 1e-8, 1 - 1e-8)
        for k in 1:K
            s = sum(@view Fc[k, :])
            for j in 1:4
                F[k, j] = max(Fc[k, j] / s, 1e-10)
            end
        end
        if ll - ll_old < tol * N && it > 5
            break
        end
        ll_old = ll
    end
    return (pis = pis, F = F, λ = λ, ll = ll, iters = it)
end

"Random starting point used by the random-start EM baseline."
function random_start(rng::AbstractRNG, K::Int)
    pis = permutedims(hcat(randdirichlet(rng, ones(K)), randdirichlet(rng, ones(K))))
    F = permutedims(reduce(hcat, [randdirichlet(rng, fill(2.0, 4)) for _ in 1:K]))
    λ = 0.05 + 0.45 * rand(rng)
    return pis, F, λ
end

"EM from `starts` random points; keeps the fit with the highest log-likelihood."
function em_random_starts(rng::AbstractRNG, x::Vector{Int}, K::Int; starts::Int = 5, kw...)
    best = nothing
    for _ in 1:starts
        pis, F, λ = random_start(rng, K)
        e = em(x, pis, F, λ; kw...)
        if best === nothing || e.ll > best.ll
            best = e
        end
    end
    return best
end
