# The model: letters, parameters, simulation, and the exact law of short windows.
#
# Letters are numbered x = 2a + r + 1 in 1:4, with action a ∈ {0, 1} and outcome r ∈ {0, 1}.
# Parameters θ = (π, F, λ):
#   pis[a+1, k]  probability that a redrawn state is k after action a
#   F[k, x]      probability that state k emits letter x, F[k, x] = b(a | k) μ(r | k, a)
#   λ            probability that the state stays for one more step

letter(a, r) = 2a + r + 1
action(x) = (x - 1) >> 1
outcome(x) = (x - 1) & 1

"""
    SteerSystem

A test system read from a TOML file: the true parameters (without λ, which is varied in the experiments).
"""
struct SteerSystem
    states::Vector{String}
    pis::Matrix{Float64}      # 2 × K
    mu::Matrix{Float64}       # K × 2, μ(r = 1 | k, a)
    b1::Vector{Float64}       # P(a = 1 | k)
    F::Matrix{Float64}        # K × 4
    witness::Matrix{Float64}  # K × K, used for the λ = 0 non-identification check
end

"Letter distribution F[k, x] = b(a | k) μ(r | k, a) from P(a = 1 | k) and μ(1 | k, a)."
function emissions(b1::AbstractVector, mu::AbstractMatrix)
    K = length(b1)
    T = promote_type(eltype(b1), eltype(mu))
    F = zeros(T, K, 4)
    for k in 1:K, a in 0:1
        ba = a == 1 ? b1[k] : 1 - b1[k]
        F[k, letter(a, 1)] = ba * mu[k, a+1]
        F[k, letter(a, 0)] = ba * (1 - mu[k, a+1])
    end
    return F
end

"Mean outcome μ(1 | k, a) read off the letter distribution: column a + 1."
mean_outcome(F::AbstractMatrix) =
    hcat(F[:, 2] ./ (F[:, 1] .+ F[:, 2]), F[:, 4] ./ (F[:, 3] .+ F[:, 4]))

function load_system(path::AbstractString)
    d = TOML.parsefile(path)
    pis = permutedims(hcat(Float64.(d["pi_after_action0"]), Float64.(d["pi_after_action1"])))
    mu = permutedims(reduce(hcat, [Float64.(r) for r in d["mu"]]))
    b1 = Float64.(d["b_action1"])
    G = permutedims(reduce(hcat, [Float64.(r) for r in d["witness_G"]]))
    return SteerSystem(String.(d["states"]), pis, mu, b1, emissions(b1, mu), G)
end

"Deterministic seed for one log, from a tag and the cell (stable across Julia versions)."
logseed(tag, λ, N, rep) = Int(crc32c("$tag|$λ|$N|$rep") % UInt32(2^31))

function draw(rng::AbstractRNG, p::AbstractVector)
    u = rand(rng) * sum(p)
    c = 0.0
    for i in eachindex(p)
        c += p[i]
        u < c && return i
    end
    return lastindex(p)
end

"""
    simulate(rng, pis, F, λ, N)

One log of length N. The first state is drawn from π_0. At each step the state emits a letter; then with
probability 1 - λ it is redrawn from π_a, where a is the action in that letter.
"""
function simulate(rng::AbstractRNG, pis::AbstractMatrix, F::AbstractMatrix, λ::Real, N::Integer)
    x = Vector{Int}(undef, N)
    s = draw(rng, view(pis, 1, :))
    for t in 1:N
        x[t] = draw(rng, view(F, s, :))
        if rand(rng) >= λ
            s = draw(rng, view(pis, action(x[t]) + 1, :))
        end
    end
    return x
end

"""
    hidden_stationary(pis, F)

Stationary law ν of the hidden state under the logging policy. It does not depend on λ, because the
kernel is λI + (1 - λ)Q with Q[k, j] = Σ_a b(a | k) π_a(j).
"""
function hidden_stationary(pis::AbstractMatrix, F::AbstractMatrix)
    K = size(F, 1)
    T = promote_type(eltype(pis), eltype(F))
    Q = zeros(T, K, K)
    for k in 1:K, a in 0:1
        ba = F[k, letter(a, 0)] + F[k, letter(a, 1)]
        for j in 1:K
            Q[k, j] += ba * pis[a+1, j]
        end
    end
    if K == 2
        ν1 = Q[2, 1] / (1 - Q[1, 1] + Q[2, 1])
        return [ν1, 1 - ν1]
    end
    A = permutedims(Q) - I
    A[K, :] .= one(T)
    rhs = zeros(T, K); rhs[K] = one(T)
    return A \ rhs
end

"""
    window_probs(pis, F, λ, L = 3)

Exact probabilities of all 4^L windows (x_1, ..., x_L) of the stationary log. Index
w = 1 + Σ_i (x_i - 1) 4^(L - i), so the first letter varies slowest. Generic in the number type, so it
works with dual numbers (gradients), BigFloat and exact rationals.
"""
function window_probs(pis::AbstractMatrix, F::AbstractMatrix, λ, L::Integer = 3)
    T = promote_type(eltype(pis), eltype(F), typeof(λ))
    K = size(F, 1)
    ν = hidden_stationary(pis, F)
    p = Vector{T}(undef, 4^L)
    for x1 in 1:4
        u = T[ν[k] * F[k, x1] for k in 1:K]
        _window!(p, u, x1, 1, L, (x1 - 1) * 4^(L - 1), pis, F, λ)
    end
    return p
end

# u[k] = P(window so far, S at the last letter = k); move one step, then emit the next letter.
function _window!(p, u, xprev, depth, L, idx, pis, F, λ)
    if depth == L
        p[idx+1] = sum(u)
        return
    end
    K = length(u)
    s = sum(u)
    a = action(xprev) + 1
    moved = [λ * u[k] + (1 - λ) * s * pis[a, k] for k in 1:K]
    for x in 1:4
        v = [moved[k] * F[k, x] for k in 1:K]
        _window!(p, v, x, depth + 1, L, idx + (x - 1) * 4^(L - depth - 1), pis, F, λ)
    end
end
