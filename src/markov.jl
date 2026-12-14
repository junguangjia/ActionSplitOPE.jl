# What happens if the hidden state is ignored: read the log as a first-order Markov chain on letters.

"Transition counts n[x, y] of consecutive letters."
function letter_transitions(x::Vector{Int})
    n = zeros(4, 4)
    for t in 1:length(x)-1
        n[x[t], x[t+1]] += 1
    end
    return n
end

"""
    markov_planner_pick(x)

Fits a Markov chain on letters (counts + 1/2), scores every policy in MEM1 by its average reward under that
chain, and returns the index of the best one.
"""
function markov_planner_pick(x::Vector{Int})
    n = letter_transitions(x)
    P = (n .+ 0.5) ./ sum(n .+ 0.5; dims = 2)
    best = 0; bestv = -Inf
    for (i, σ) in enumerate(MEM1)
        T = zeros(4, 4); R = zeros(4)
        for xp in 1:4
            a = σ[xp]
            p1 = P[xp, letter(a, 1)] / (P[xp, letter(a, 0)] + P[xp, letter(a, 1)])
            R[xp] = p1
            T[xp, letter(a, 1)] = p1
            T[xp, letter(a, 0)] = 1 - p1
        end
        v = dot(stationary_lsq(T), R)
        if v > bestv
            best, bestv = i, v
        end
    end
    return best
end

"Lag-2 G statistic: does x_{t-2} still predict x_t once x_{t-1} is known?"
function lag2_G(x::Vector{Int})
    m = zeros(4, 4, 4)
    for t in 3:length(x)
        m[x[t-2], x[t-1], x[t]] += 1
    end
    G = 0.0
    for j in 1:4
        tot = sum(@view m[:, j, :])
        for i in 1:4
            ri = sum(@view m[i, j, :])
            for k in 1:4
                ck = sum(@view m[:, j, k])
                m[i, j, k] > 0 && (G += 2 * m[i, j, k] * log(m[i, j, k] * tot / (ri * ck)))
            end
        end
    end
    return G
end

function simulate_markov(rng::AbstractRNG, P::AbstractMatrix, x1::Int, N::Int)
    x = Vector{Int}(undef, N)
    x[1] = x1
    for t in 2:N
        x[t] = draw(rng, view(P, x[t-1], :))
    end
    return x
end

"""
    lag2_ppc(rng, x; reps = 100)

Posterior predictive check of the Markov-chain reading of the log (Dirichlet(1 + counts) rows), with the
lag-2 G statistic. Returns the p-value (hits + 1) / (reps + 1).
"""
function lag2_ppc(rng::AbstractRNG, x::Vector{Int}; reps::Int = 100)
    n = letter_transitions(x)
    Gobs = lag2_G(x)
    hits = 0
    for _ in 1:reps
        P = permutedims(reduce(hcat, [randdirichlet(rng, 1 .+ n[i, :]) for i in 1:4]))
        lag2_G(simulate_markov(rng, P, x[1], length(x))) >= Gobs && (hits += 1)
    end
    return (hits + 1) / (reps + 1)
end

"""
    hmm_ppc(rng, x, pis, F, λ; reps = 100)

The same lag-2 check for a fitted hidden-state model: each replicate log is simulated from the plug-in fit
(π_0, π_1, F, λ), so the behavior is part of the replicate. Returns (hits + 1) / (reps + 1).
"""
function hmm_ppc(rng::AbstractRNG, x::Vector{Int}, pis::AbstractMatrix, F::AbstractMatrix, λ::Real; reps::Int = 100)
    Gobs = lag2_G(x)
    hits = 0
    for _ in 1:reps
        lag2_G(simulate(rng, pis, F, λ, length(x))) >= Gobs && (hits += 1)
    end
    return (hits + 1) / (reps + 1)
end
