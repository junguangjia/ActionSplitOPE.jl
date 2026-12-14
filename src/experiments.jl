# One log of each experiment. The scripts in scripts/ loop over these in parallel and write results/.

const COMPARE_METHODS = ("spectral", "spectral_em", "moment", "moment_em", "em_random")

function compare_columns()
    cols = ["lam", "N", "rep", "seed", "v1_true", "best_true"]
    for m in COMPARE_METHODS, f in ("pick", "value", "near", "v1", "lam", "ll")
        push!(cols, "$(m)_$(f)")
    end
    append!(cols, ["moment_cost", "markov_pick", "markov_value", "markov_near", "markov_worst", "markov_ppc_p", "hmm_ppc_p"])
    return cols
end

"""
    compare_log(sys, λ, N, rep)

Simulates one log and runs every method on it:
  spectral     three-view spectral estimate          spectral_em  EM started there
  moment       minimum distance on 3-windows (ours)  moment_em    EM started there (ours, final)
  em_random    EM from 5 random starts                markov       Markov-chain planner (ignores the state)
Each method deploys the policy in MEM1 with the highest estimated value. "near" = true value within .01 of the best.
Also runs the lag-2 predictive check on the Markov-chain reading (markov_ppc_p) and on the moment_em fit (hmm_ppc_p).
"""
function compare_log(sys::SteerSystem, λ::Float64, N::Int, rep::Int)
    K = size(sys.F, 1)
    seed = logseed("cmp", λ, N, rep)
    x = simulate(Xoshiro(seed), sys.pis, sys.F, λ, N)
    rng = Xoshiro(seed + 1)
    tv = policy_values(sys.pis, sys.mu, λ)
    best = maximum(tv)
    row = Dict{String,Any}("lam" => λ, "N" => N, "rep" => rep, "seed" => seed,
                           "v1_true" => tv[ALWAYS_CREDIT], "best_true" => best)
    function summarize!(tag, pis, F, λh, ll)
        v = policy_values(pis, mean_outcome(F), λh)
        p = argmax(v)
        row["$(tag)_pick"] = p; row["$(tag)_value"] = tv[p]; row["$(tag)_near"] = tv[p] >= best - 0.01
        row["$(tag)_v1"] = v[ALWAYS_CREDIT]; row["$(tag)_lam"] = λh; row["$(tag)_ll"] = ll
    end
    function fail!(tag)
        row["$(tag)_pick"] = 0; row["$(tag)_near"] = false
        for f in ("value", "v1", "lam", "ll")
            row["$(tag)_$f"] = missing
        end
    end
    try
        ps, Fs, ls = spectral_fit(x)
        summarize!("spectral", ps, Fs, ls, missing)
        e = em(x, ps, Fs, ls)
        summarize!("spectral_em", e.pis, e.F, e.λ, e.ll)
    catch
        fail!("spectral"); fail!("spectral_em")
    end
    (pm, Fm, lm), cost = moment_fit(rng, x, K; starts = 15)
    summarize!("moment", pm, Fm, lm, missing)
    row["moment_cost"] = cost
    fit = em(x, pm, Fm, lm)
    summarize!("moment_em", fit.pis, fit.F, fit.λ, fit.ll)
    e = em_random_starts(rng, x, K; starts = 5)
    summarize!("em_random", e.pis, e.F, e.λ, e.ll)
    p = markov_planner_pick(x)
    row["markov_pick"] = p; row["markov_value"] = tv[p]; row["markov_near"] = tv[p] >= best - 0.01
    row["markov_worst"] = tv[p] <= minimum(tv) + 1e-9
    # Box's loop: criticize the Markov-chain reading of the log, then the fitted hidden-state model, with the
    # same lag-2 statistic (own random stream, so the estimates above do not change)
    crng = Xoshiro(seed + 2)
    row["markov_ppc_p"] = lag2_ppc(crng, x)
    row["hmm_ppc_p"] = hmm_ppc(crng, x, fit.pis, fit.F, fit.λ)
    return row
end

# ---------------- Bayesian comparison (full posterior vs mean-field VI) ----------------

bayes_log(sys::SteerSystem, λ, N, rep) = (s = logseed("bayes", λ, N, rep); (simulate(Xoshiro(s), sys.pis, sys.F, λ, N), s))

"""
    bayes_chain(sys, λ, N, rep, c; sweeps = 40_000, burn = 5_000, thin = 35)

Gibbs chain c for one log, started from a prior draw. Returns the λ draws and the (draws × 15) policy values.
"""
function bayes_chain(sys::SteerSystem, λ::Float64, N::Int, rep::Int, c::Int; sweeps = 40_000, burn = 5_000, thin = 35)
    K = size(sys.F, 1)
    x, seed = bayes_log(sys, λ, N, rep)
    rng = Xoshiro(seed + 70 + c)
    pis0 = permutedims(hcat(randdirichlet(rng, ones(K)), randdirichlet(rng, ones(K))))
    F0 = permutedims(reduce(hcat, [randdirichlet(rng, ones(4)) for _ in 1:K]))
    Λ, Π, Fs = gibbs(rng, x, pis0, F0, rand(rng); sweeps = sweeps, burn = burn, thin = thin)
    return Λ, values_of_draws(Λ, Π, Fs)
end

"""
    bayes_aux(sys, λ, N, rep)

Everything except the Gibbs chains for one log: EM plug-in (moment start + 2 random starts), mean-field VI
(moment start + 2 random starts, best ELBO, 1000 draws), the Markov-chain planner and the lag-2 check.
Deployment rule for the Bayesian methods: deploy the best posterior-mean policy only if
P(V > logged mean) ≥ .95, else keep the logging policy.
"""
function bayes_aux(sys::SteerSystem, λ::Float64, N::Int, rep::Int)
    K = size(sys.F, 1)
    x, seed = bayes_log(sys, λ, N, rep)
    rng = Xoshiro(seed + 1)
    vb = mean(outcome.(x))
    (pm, Fm, lm), _ = moment_fit(rng, x, K; starts = 15)
    fits = [em(x, pm, Fm, lm)]
    for _ in 1:2
        p0, F0, l0 = random_start(rng, K)
        push!(fits, em(x, p0, F0, l0))
    end
    b = fits[argmax([f.ll for f in fits])]
    Ve = policy_values(b.pis, mean_outcome(b.F), b.λ)
    qs = [vi_fit(rng, x, K; init = (pm, Fm, lm)), vi_fit(rng, x, K), vi_fit(rng, x, K)]
    q = qs[argmax([q.elbo for q in qs])]
    Vv = values_of_draws(vi_draws(rng, q, 1000)...)
    iv = argmax(vec(mean(Vv; dims = 1)))
    pv = mean(Vv[:, iv] .> vb)
    v1 = Vv[:, ALWAYS_CREDIT]
    return Dict{String,Any}("lam" => λ, "N" => N, "rep" => rep, "seed" => seed, "logged_mean" => vb,
        "em_pick" => argmax(Ve), "em_deploy" => (maximum(Ve) > vb ? argmax(Ve) : 0), "em_v1" => Ve[ALWAYS_CREDIT],
        "vi_pick" => iv, "vi_p" => pv, "vi_deploy" => (pv >= 0.95 ? iv : 0), "vi_mean" => mean(v1),
        "vi_lo" => quantile(v1, 0.05), "vi_hi" => quantile(v1, 0.95),
        "markov_pick" => markov_planner_pick(x), "ppc_p" => lag2_ppc(rng, x))
end

"""
    bayes_summary(sys, aux, chains)

Combines the 4 Gibbs chains of one log with its aux results into one row of results/bayes.csv.
"""
function bayes_summary(sys::SteerSystem, aux::Dict, chains::Vector)
    λ = aux["lam"]
    tv = policy_values(sys.pis, sys.mu, λ)
    opt = tv[ALWAYS_CREDIT]
    vbeh = behavior_value(sys.pis, sys.mu, λ, sys.b1)
    V = reduce(vcat, [c[2] for c in chains])
    v1 = V[:, ALWAYS_CREDIT]
    i = argmax(vec(mean(V; dims = 1)))
    p = mean(V[:, i] .> aux["logged_mean"])
    dep = p >= 0.95 ? i : 0
    lo, hi = quantile(v1, 0.05), quantile(v1, 0.95)
    bad(d) = d > 0 && tv[d] < vbeh
    row = copy(aux)
    merge!(row, Dict{String,Any}(
        "rhat_lam" => split_rhat(reduce(vcat, [permutedims(c[1]) for c in chains])),
        "rhat_v1" => split_rhat(reduce(vcat, [permutedims(c[2][:, ALWAYS_CREDIT]) for c in chains])),
        "gibbs_mean" => mean(v1), "gibbs_lo" => lo, "gibbs_hi" => hi, "gibbs_width" => hi - lo,
        "gibbs_cover" => lo <= opt <= hi, "gibbs_pick" => i, "gibbs_p" => p, "gibbs_deploy" => dep,
        "gibbs_bad" => bad(dep), "gibbs_near" => dep > 0 && tv[dep] >= opt - 0.01,
        "em_bad" => bad(aux["em_deploy"]), "vi_bad" => bad(aux["vi_deploy"]),
        "vi_cover" => aux["vi_lo"] <= opt <= aux["vi_hi"], "vi_width" => aux["vi_hi"] - aux["vi_lo"],
        "ppc_reject" => aux["ppc_p"] < 0.05, "markov_bad" => tv[aux["markov_pick"]] < vbeh,
        "true_v1" => opt, "behavior_value" => vbeh))
    return row
end

const BAYES_COLUMNS = ["lam", "N", "rep", "seed", "logged_mean", "true_v1", "behavior_value",
    "rhat_lam", "rhat_v1", "gibbs_mean", "gibbs_lo", "gibbs_hi", "gibbs_width", "gibbs_cover",
    "gibbs_pick", "gibbs_p", "gibbs_deploy", "gibbs_bad", "gibbs_near",
    "em_pick", "em_deploy", "em_v1", "em_bad",
    "vi_mean", "vi_lo", "vi_hi", "vi_width", "vi_cover", "vi_pick", "vi_p", "vi_deploy", "vi_bad",
    "markov_pick", "markov_bad", "ppc_p", "ppc_reject"]
