# Bayesian inference for the action-steered HMM with flat priors: π_a ~ Dir(1), F_k ~ Dir(1), λ ~ Beta(1, 1).
#   gibbs:  full posterior. Forward-filtering backward-sampling of S_{1:N}, then a stay/redraw indicator for
#           every step with S_t = S_{t+1}, then conjugate draws of λ, π, F.
#   vi_fit: mean-field VI, q(θ) q(S_{1:N}), by coordinate ascent (CAVI).

# --- small samplers (Marsaglia–Tsang gamma) ---
function randgamma(rng::AbstractRNG, α::Float64)
    α < 1 && return randgamma(rng, α + 1) * rand(rng)^(1 / α)
    d = α - 1 / 3
    c = 1 / sqrt(9d)
    while true
        z = randn(rng)
        v = 1 + c * z
        v <= 0 && continue
        v = v^3
        u = rand(rng)
        (u < 1 - 0.0331 * z^4 || log(u) < z^2 / 2 + d * (1 - v + log(v))) && return d * v
    end
end
randbeta(rng::AbstractRNG, a::Real, b::Real) = (g = randgamma(rng, Float64(a)); g / (g + randgamma(rng, Float64(b))))
function randdirichlet(rng::AbstractRNG, α::AbstractVector)
    g = [randgamma(rng, Float64(a)) for a in α]
    return g ./ sum(g)
end

"""
    gibbs(rng, x, pis, F, λ; sweeps = 40_000, burn = 5_000, thin = 35)

Returns the kept draws (Λ, Π, Fs): Λ[j], Π[j, a, k], Fs[j, k, x].
"""
function gibbs(rng::AbstractRNG, x::Vector{Int}, pis0::AbstractMatrix, F0::AbstractMatrix, λ0::Real;
               sweeps::Int = 40_000, burn::Int = 5_000, thin::Int = 35)
    N = length(x)
    K = size(F0, 1)
    pis = Matrix{Float64}(pis0); F = Matrix{Float64}(F0); λ = Float64(λ0)
    α = Matrix{Float64}(undef, K, N)
    S = Vector{Int}(undef, N)
    w = zeros(K)
    ns = (sweeps - burn) ÷ thin
    Λ = zeros(ns); Π = zeros(ns, 2, K); Fs = zeros(ns, K, 4)
    C = ones(2, K); E = ones(K, 4)
    j = 0
    for it in 0:sweeps-1
        # forward filter, uniform start
        s = 0.0
        for k in 1:K
            α[k, 1] = F[k, x[1]] / K
            s += α[k, 1]
        end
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
            for k in 1:K
                α[k, t] /= s
            end
        end
        # backward sample
        S[N] = draw(rng, view(α, :, N))
        for t in N-1:-1:1
            a = action(x[t]) + 1
            kn = S[t+1]
            for i in 1:K
                w[i] = α[i, t] * ((1 - λ) * pis[a, kn] + (i == kn ? λ : 0.0))
            end
            S[t] = draw(rng, w)
        end
        # stay / redraw indicators and counts
        fill!(C, 1.0); fill!(E, 1.0)
        nst = 1.0; nrd = 1.0
        for t in 1:N
            E[S[t], x[t]] += 1
        end
        for t in 1:N-1
            a = action(x[t]) + 1
            k = S[t]; kn = S[t+1]
            if k == kn && rand(rng) < λ / (λ + (1 - λ) * pis[a, k])
                nst += 1
            else
                nrd += 1
                C[a, kn] += 1
            end
        end
        λ = randbeta(rng, nst, nrd)
        for a in 1:2
            pis[a, :] = randdirichlet(rng, view(C, a, :))
        end
        for k in 1:K
            F[k, :] = randdirichlet(rng, view(E, k, :))
        end
        if it >= burn && (it - burn) % thin == 0 && j < ns
            j += 1
            Λ[j] = λ; Π[j, :, :] = pis; Fs[j, :, :] = F
        end
    end
    return Λ, Π, Fs
end

"Values of all 15 policies for each parameter draw: a (draws × 15) matrix."
function values_of_draws(Λ::AbstractVector, Π::AbstractArray, Fs::AbstractArray)
    V = zeros(length(Λ), length(MEM1))
    for d in eachindex(Λ)
        pis = Π[d, :, :]
        mu = mean_outcome(Fs[d, :, :])
        for (p, σ) in enumerate(MEM1)
            V[d, p] = policy_value(pis, mu, Λ[d], σ)
        end
    end
    return V
end

"Split R-hat for chains stored as rows of `ch` (chains × draws)."
function split_rhat(ch::AbstractMatrix)
    h = size(ch, 2) ÷ 2
    c = vcat(ch[:, 1:h], ch[:, h+1:2h])
    n = size(c, 2)
    W = mean(var(c[i, :]) for i in 1:size(c, 1))
    B = n * var([mean(c[i, :]) for i in 1:size(c, 1)])
    return W > 0 ? sqrt(((n - 1) / n * W + B / n) / W) : NaN
end

# --- mean-field VI ---

# Forward–backward with the sub-normalized geometric-mean parameters of q(θ).
function fb_vb(x::Vector{Int}, pt::Matrix{Float64}, ft::Matrix{Float64}, ls::Float64, lr::Float64)
    N = length(x); K = size(ft, 1)
    α = Matrix{Float64}(undef, K, N); c = Vector{Float64}(undef, N)
    β = ones(K); βn = zeros(K)
    s = 0.0
    for k in 1:K
        α[k, 1] = ft[k, x[1]] / K
        s += α[k, 1]
    end
    c[1] = s
    for k in 1:K
        α[k, 1] /= s
    end
    for t in 2:N
        a = action(x[t-1]) + 1
        s = 0.0
        for k in 1:K
            v = ft[k, x[t]] * (lr * pt[a, k] + ls * α[k, t-1])
            α[k, t] = v
            s += v
        end
        c[t] = s
        for k in 1:K
            α[k, t] /= s
        end
    end
    logZ = sum(log, c)
    R = zeros(2, K); stay = 0.0; Fc = zeros(K, 4)
    for k in 1:K
        Fc[k, x[N]] += α[k, N]
    end
    for t in N:-1:2
        a = action(x[t-1]) + 1
        xt = x[t]
        for k in 1:K
            wk = ft[k, xt] * β[k] / c[t]
            R[a, k] += lr * pt[a, k] * wk
            stay += α[k, t-1] * ls * wk
        end
        sm = 0.0
        for k in 1:K
            sm += pt[a, k] * ft[k, xt] * β[k]
        end
        for j in 1:K
            βn[j] = (lr * sm + ls * ft[j, xt] * β[j]) / c[t]
        end
        copyto!(β, βn)
        for k in 1:K
            Fc[k, x[t-1]] += α[k, t-1] * β[k]
        end
    end
    return logZ, R, stay, Fc
end

"KL(Dir(a) ‖ Dir(b))."
kl_dir(a::AbstractVector, b::AbstractVector) =
    loggamma(sum(a)) - sum(loggamma, a) - loggamma(sum(b)) + sum(loggamma, b) +
    sum((a .- b) .* (digamma.(a) .- digamma(sum(a))))

function geomean_dir(A::AbstractMatrix)
    return exp.(digamma.(A) .- digamma.(sum(A; dims = 2)))
end

"""
    vi_fit(rng, x, K; init = nothing, iters = 3000, tol = 1e-4, a0 = 1.0)

CAVI for q(π) q(F) q(λ) q(S). Without `init` it starts from a random point. Returns the Dirichlet and Beta
parameters (Ap, Af, al, bl) and the ELBO.
"""
function vi_fit(rng::AbstractRNG, x::Vector{Int}, K::Int; init = nothing, iters::Int = 3000, tol::Float64 = 1e-4, a0::Float64 = 1.0)
    if init === nothing
        pis = permutedims(hcat(randdirichlet(rng, ones(K)), randdirichlet(rng, ones(K))))
        F = permutedims(reduce(hcat, [randdirichlet(rng, ones(4)) for _ in 1:K]))
        λ = 0.01 + 0.59 * rand(rng)
    else
        pis, F, λ = init
    end
    pt = Matrix{Float64}(pis); ft = Matrix{Float64}(F); ls = Float64(λ); lr = 1 - ls
    old = -Inf
    Ap = zeros(2, K); Af = zeros(K, 4); al = 1.0; bl = 1.0
    for it in 0:iters-1
        logZ, R, stay, Fc = fb_vb(x, pt, ft, ls, lr)
        Ap = a0 .+ R; Af = a0 .+ Fc
        al = 1 + stay; bl = 1 + sum(R)
        if it > 0
            elbo = logZ - sum(kl_dir(Ap[a, :], fill(a0, K)) for a in 1:2) -
                   sum(kl_dir(Af[k, :], fill(a0, 4)) for k in 1:K) - kl_dir([al, bl], [1.0, 1.0])
            elbo - old < tol && break
            old = elbo
        end
        pt = geomean_dir(Ap); ft = geomean_dir(Af)
        ls = exp(digamma(al) - digamma(al + bl)); lr = exp(digamma(bl) - digamma(al + bl))
    end
    return (Ap = Ap, Af = Af, al = al, bl = bl, elbo = old)
end

"Draws (Λ, Π, Fs) from the fitted mean-field q(θ)."
function vi_draws(rng::AbstractRNG, q, n::Int)
    K = size(q.Af, 1)
    Λ = [randbeta(rng, q.al, q.bl) for _ in 1:n]
    Π = zeros(n, 2, K); Fs = zeros(n, K, 4)
    for d in 1:n
        for a in 1:2
            Π[d, a, :] = randdirichlet(rng, q.Ap[a, :])
        end
        for k in 1:K
            Fs[d, k, :] = randdirichlet(rng, q.Af[k, :])
        end
    end
    return Λ, Π, Fs
end
