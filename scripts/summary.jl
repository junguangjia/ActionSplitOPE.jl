# Prints every number used on the poster from results/ and writes results/summary.md.
#   julia --project=. scripts/summary.jl
using ActionSplitOPE, Printf, Statistics

const ROOT = dirname(@__DIR__)
sys = load_system(joinpath(ROOT, "data", "desk.toml"))
num(s) = isempty(s) ? missing : parse(Float64, s)
istrue(s) = s == "true"
io = IOBuffer()
out(args...) = (println(args...); println(io, args...))

out("# Results\n")

# --- policy values on the test system (they do not depend on λ here) ---
tv = policy_values(sys.pis, sys.mu, 0.0)
out(@sprintf("Policy values: always credit %.4f, the agent itself %.4f, never credit %.4f (best of %d policies: %.4f).\n",
             tv[ALWAYS_CREDIT], behavior_value(sys.pis, sys.mu, 0.0, sys.b1), tv[NEVER_CREDIT], length(tv), maximum(tv)))

# --- method comparison ---
cmp = joinpath(ROOT, "results", "compare.csv")
if isfile(cmp)
    rows = read_table(cmp)
    lams = sort(unique(num(r["lam"]) for r in rows)); Ns = sort(unique(parse(Int, r["N"]) for r in rows))
    cell(l, N) = [r for r in rows if num(r["lam"]) == l && parse(Int, r["N"]) == N]
    err(r, m) = ismissing(num(r["$(m)_v1"])) ? 1.0 : abs(num(r["$(m)_v1"]) - num(r["v1_true"]))
    meths = ["moment_em", "spectral_em", "em_random", "markov"]
    names = Dict("moment_em" => "Ours (moment fit + EM)", "spectral_em" => "Spectral + EM",
                 "em_random" => "EM, 5 random starts", "markov" => "Markov-chain planner")
    big = maximum(Ns)
    out("## Logs out of $(length(cell(lams[end], big))) (N = $big) where the chosen policy is within .01 of the best\n")
    pos = filter(>(0), lams)
    out("| method | " * join(["λ = $l" for l in pos], " | ") * " |")
    out("|---" ^ (length(pos) + 1) * "|")
    for m in meths
        out("| $(names[m]) | " * join([string(count(r -> istrue(r["$(m)_near"]), cell(l, big))) for l in pos], " | ") * " |")
    end
    nw = count(r -> istrue(r["markov_worst"]), rows)
    out("\nThe Markov-chain planner picks the worst policy (never credit) in $nw/$(length(rows)) logs.\n")

    out("## All cells: median |V̂(always credit) − V| and % near-best\n")
    ms = ["spectral", "spectral_em", "moment", "moment_em", "em_random"]
    out("| λ | N | " * join(ms, " | ") * " | " * join(ms .* " %", " | ") * " | spectral fails | median λ̂ |")
    out("|---" ^ (2 + 2length(ms) + 2) * "|")
    for l in lams, N in Ns
        c = cell(l, N)
        med = [@sprintf("%.3f", median(err(r, m) for r in c)) for m in ms]
        near = [@sprintf("%.0f", 100 * mean(istrue(r["$(m)_near"]) for r in c)) for m in ms]
        fails = count(r -> r["spectral_pick"] == "0", c)
        out("| $l | $N | " * join(med, " | ") * " | " * join(near, " | ") * " | $fails | " *
            @sprintf("%.3f", median(num(r["moment_em_lam"]) for r in c)) * " |")
    end
    out("\n## Moment fit vs spectral, median error in V(always credit) at N = $big\n")
    for l in pos
        a = median(err(r, "moment") for r in cell(l, big)); b = median(err(r, "spectral") for r in cell(l, big))
        out(@sprintf("λ = %.2f: moment fit %.3f, spectral %.3f, ratio %.2f", l, a, b, b / a))
    end
    if haskey(rows[1], "hmm_ppc_p")
        out("\n## Box's loop: lag-2 predictive check, logs out of $(length(cell(lams[1], big))) with p < .05\n")
        out("| λ | N | Markov-chain reading rejected | fitted hidden-state model rejected |")
        out("|---|---|---|---|")
        for l in lams, N in Ns
            c = cell(l, N)
            out("| $l | $N | $(count(r -> num(r["markov_ppc_p"]) < 0.05, c)) | $(count(r -> num(r["hmm_ppc_p"]) < 0.05, c)) |")
        end
    end
    ll = [num(r["moment_em_ll"]) - num(r["em_random_ll"]) for r in rows if num(r["lam"]) > 0]
    out(@sprintf("\nLog-likelihood, ours minus random-start EM (λ > 0): ≥ −1 nat in %d/%d logs, median %.2f.\n",
                 count(>=(-1), ll), length(ll), median(ll)))
end

# --- Gibbs vs VI ---
bay = joinpath(ROOT, "results", "bayes.csv")
if isfile(bay)
    rows = read_table(bay)
    n = length(rows)
    gc = count(r -> istrue(r["gibbs_cover"]), rows); vc = count(r -> istrue(r["vi_cover"]), rows)
    gw = median(num(r["gibbs_width"]) for r in rows); vw = median(num(r["vi_width"]) for r in rows)
    out("## λ = 0: 90% interval for V(always credit)\n")
    out(@sprintf("Gibbs covers the truth in %d/%d (median width %.2f), VI in %d/%d (%.2f).\n", gc, n, gw, vc, n, vw))
    out("| N | logs | R-hat < 1.1 | Gibbs width | Gibbs covers | Gibbs bad / near | EM bad | VI P ≥ .95 | VI bad | VI covers | VI width | check rejects | Markov bad |")
    out("|---" ^ 13 * "|")
    for N in sort(unique(parse(Int, r["N"]) for r in rows))
        c = [r for r in rows if parse(Int, r["N"]) == N]
        f(k) = @sprintf("%.2f", mean(istrue(r[k]) for r in c))
        rh = @sprintf("%.2f", mean(num(r["rhat_lam"]) < 1.1 && num(r["rhat_v1"]) < 1.1 for r in c))
        out("| $N | $(length(c)) | $rh | " * @sprintf("%.3f", median(num(r["gibbs_width"]) for r in c)) * " | $(f("gibbs_cover")) | " *
            "$(f("gibbs_bad")) / $(f("gibbs_near")) | $(f("em_bad")) | " *
            @sprintf("%.2f", mean(num(r["vi_p"]) >= 0.95 for r in c)) * " | $(f("vi_bad")) | $(f("vi_cover")) | " *
            @sprintf("%.3f", median(num(r["vi_width"]) for r in c)) * " | $(f("ppc_reject")) | $(f("markov_bad")) |")
    end
    out("")
end

# --- exact checks ---
cert = joinpath(ROOT, "results", "certificate.txt")
isfile(cert) && out("## Exact checks\n\n```\n" * strip(read(cert, String)) * "\n```")

write(joinpath(ROOT, "results", "summary.md"), take!(io))
