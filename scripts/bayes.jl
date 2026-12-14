# Full posterior (Gibbs) vs mean-field VI when λ = 0, where the value of a new policy is not identified.
# 10 logs at N = 20k and 10 at N = 80k; 4 Gibbs chains of 40,000 sweeps per log.
# Writes results/bayes.csv (one row per log). Takes ~30 min on 4 cores:
#   julia --project=. -t 4 scripts/bayes.jl
# Other cells: julia --project=. -t 4 scripts/bayes.jl 0.32   (λ values as arguments)
using ActionSplitOPE

const ROOT = dirname(@__DIR__)
sys = load_system(joinpath(ROOT, "data", "desk.toml"))
lams = isempty(ARGS) ? [0.0] : parse.(Float64, ARGS)
Ns = [20_000, 80_000]
reps = 10
nchains = 4

cells = [(λ, N, rep) for λ in lams for N in Ns for rep in 0:reps-1]
jobs = vcat([(cell, c) for cell in cells for c in 1:nchains], [(cell, 0) for cell in cells])
sort!(jobs; by = j -> (-j[1][2], j[2] == 0))   # long logs and chains first
chains = Dict{Tuple{Tuple{Float64,Int,Int},Int},Any}()
aux = Dict{Tuple{Float64,Int,Int},Any}()
lk = ReentrantLock()
done = Threads.Atomic{Int}(0)
t0 = time()
Threads.@threads :greedy for j in jobs
    (cell, c) = j
    res = c == 0 ? bayes_aux(sys, cell...) : bayes_chain(sys, cell..., c)
    lock(lk) do
        c == 0 ? (aux[cell] = res) : (chains[j] = res)
    end
    n = Threads.atomic_add!(done, 1) + 1
    println("$n / $(length(jobs)) jobs, $(round(Int, time() - t0)) s"); flush(stdout)
end
rows = [bayes_summary(sys, aux[cell], [chains[(cell, c)] for c in 1:nchains]) for cell in cells]
tag = lams == [0.0] ? "bayes.csv" : "bayes_" * join(lams, "_") * ".csv"
write_table(joinpath(ROOT, "results", tag), rows, BAYES_COLUMNS)
println("wrote results/$tag in $(round(Int, time() - t0)) s")
