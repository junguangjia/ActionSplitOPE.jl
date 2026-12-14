# Baseline: three-view spectral method of moments (eigen form of Anandkumar, Hsu & Kakade 2012), with
# action-conditioned views as in Azizzadenesheli, Lazaric & Anandkumar (2016), for K = 2 states.
#
# For each action l, at steps t with a_t = l take the views v1 = x_{t-1}, v2 = r_t, v3 = x_{t+1}. Given
# (S_t, a_t) they are independent, so M13 = E[v1 v3'] and M13r = E[v1 v3' 1{r_t = 1}] = Σ_k w_k μ(k, l) A1_k A3_k'.
# The eigenvalues of the whitened pair give μ(·, l) and the eigenvectors give A3_k = P(x_{t+1} | S_t = k, a_t = l)
# = (1 - λ) F' π_l + λ f_k. States are matched across the two actions by outcome order (higher first).

function action_moments(x::Vector{Int})
    N = length(x)
    out = Dict{Int,Tuple{Matrix{Float64},Matrix{Float64}}}()
    for l in 0:1
        M13 = zeros(4, 4); M13r = zeros(4, 4); n = 0
        for t in 2:N-1
            action(x[t]) == l || continue
            n += 1
            M13[x[t-1], x[t+1]] += 1
            outcome(x[t]) == 1 && (M13r[x[t-1], x[t+1]] += 1)
        end
        out[l] = (M13 ./ n, M13r ./ n)
    end
    q1 = mean(action(xt) == 1 for xt in x)
    return out, q1
end

function spectral_recover(mom, q1; eps = 1e-6)
    K = 2
    mu = zeros(K, 2); W = zeros(2, K); A3 = [zeros(4, K), zeros(4, K)]
    for l in 0:1
        M13, M13r = mom[l]
        S = svd(M13)
        U = S.U[:, 1:K]; V = S.V[:, 1:K]
        B = U' * M13 * V; Br = U' * M13r * V
        E = eigen(B \ Br)
        ev = real.(E.values); vecs = real.(E.vectors)
        o = sortperm(ev; rev = true)
        ev = ev[o]; vecs = vecs[:, o]
        C = inv(vecs)
        A = V * C'
        A = A ./ sum(A; dims = 1)
        A = max.(A, eps); A = A ./ sum(A; dims = 1)
        w = A \ vec(sum(M13; dims = 1))
        w = max.(w, eps); w ./= sum(w)
        mu[:, l+1] = clamp.(ev, eps, 1 - eps)
        W[l+1, :] = w
        A3[l+1] = A
    end
    q = [1 - q1, q1]
    joint = q .* W
    ν = vec(sum(joint; dims = 1))
    b1 = joint[2, :] ./ ν
    F = emissions(b1, mu)
    df = F[1, :] - F[2, :]
    λ = sum(dot(A3[l][:, 1] - A3[l][:, 2], df) for l in 1:2) / (2 * dot(df, df))
    λ = clamp(λ, 1e-4, 0.999)
    pis = zeros(2, K)
    for l in 1:2
        tgt = ((A3[l][:, 1] - λ * F[1, :]) + (A3[l][:, 2] - λ * F[2, :])) / (2 * (1 - λ))
        p0 = clamp(dot(tgt - F[2, :], df) / dot(df, df), eps, 1 - eps)
        pis[l, :] = [p0, 1 - p0]
    end
    return pis, F, λ
end

"Spectral estimate (pis, F, λ) from one log; throws if the moment matrices are singular or the result is not finite."
function spectral_fit(x::Vector{Int})
    mom, q1 = action_moments(x)
    pis, F, λ = spectral_recover(mom, q1)
    all(isfinite, pis) && all(isfinite, F) && isfinite(λ) || error("non-finite spectral estimate")
    return pis, F, λ
end

"Population version of `action_moments` from the exact window law `window_probs(pis, F, λ, 3)`."
function moments_from_windows(p::AbstractVector)
    P = permutedims(reshape(p, 4, 4, 4), (3, 2, 1))     # P[x1, x2, x3]
    out = Dict{Int,Tuple{Matrix{Float64},Matrix{Float64}}}()
    q1 = 0.0
    for l in 0:1
        M13 = P[:, letter(l, 0), :] + P[:, letter(l, 1), :]
        n = sum(M13)
        out[l] = (M13 ./ n, P[:, letter(l, 1), :] ./ n)
        l == 1 && (q1 = n)
    end
    return out, q1
end
