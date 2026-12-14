# Policies and their exact long-run values.
#
# A memory-1 policy σ maps the previous letter x_{t-1} = (a', r') to the next action: σ[x'] ∈ {0, 1}.
# Under σ the pair (S_t, x_{t-1}) is a Markov chain with kernel P_σ(θ). Its average reward V(σ) solves the
# Bellman equation V 1 + h = r_σ + P_σ h, i.e. V(σ) = ν_σ' r_σ with ν_σ the stationary law of P_σ.
#
# The class has the 16 maps minus "repeat the last action" (it splits the chain into two closed classes,
# so it has no single value): 15 policies, in lexicographic order of (σ[1], σ[2], σ[3], σ[4]).

const MEM1 = [(s1, s2, s3, s4) for s1 in 0:1 for s2 in 0:1 for s3 in 0:1 for s4 in 0:1
              if (s1, s2, s3, s4) != (0, 0, 1, 1)]
const ALWAYS_CREDIT = findfirst(==((1, 1, 1, 1)), MEM1)
const NEVER_CREDIT = findfirst(==((0, 0, 0, 0)), MEM1)

function stationary_lsq(P::AbstractMatrix)
    n = size(P, 1)
    A = vcat(permutedims(P) - I, ones(1, n))
    b = zeros(n + 1); b[end] = 1
    return A \ b
end

"""
    policy_value(pis, mu, λ, σ)

Exact average reward of the memory-1 policy σ when the state dynamics are (π, λ) and the outcome
probabilities are μ[k, a + 1].
"""
function policy_value(pis::AbstractMatrix, mu::AbstractMatrix, λ::Real, σ)
    K = size(mu, 1)
    n = 4K
    P = zeros(n, n)
    R = zeros(n)
    for k in 1:K, h in 1:4
        a = σ[h]
        i = (k - 1) * 4 + h
        R[i] = mu[k, a+1]
        for r in 0:1
            pr = r == 1 ? mu[k, a+1] : 1 - mu[k, a+1]
            for k2 in 1:K
                P[i, (k2-1)*4+letter(a, r)] += pr * ((1 - λ) * pis[a+1, k2] + (k2 == k ? λ : 0.0))
            end
        end
    end
    return dot(stationary_lsq(P), R)
end

"Values of all 15 policies in MEM1."
policy_values(pis, mu, λ) = [policy_value(pis, mu, λ, σ) for σ in MEM1]

"Average reward of the logging policy itself."
function behavior_value(pis::AbstractMatrix, mu::AbstractMatrix, λ::Real, b1::AbstractVector)
    K = size(mu, 1)
    P = zeros(K, K)
    for k in 1:K
        P[k, :] = (1 - λ) .* ((1 - b1[k]) .* pis[1, :] .+ b1[k] .* pis[2, :])
        P[k, k] += λ
    end
    ν = stationary_lsq(P)
    return sum(ν[k] * ((1 - b1[k]) * mu[k, 1] + b1[k] * mu[k, 2]) for k in 1:K)
end
