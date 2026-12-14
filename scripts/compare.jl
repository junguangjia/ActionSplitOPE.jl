# Method comparison on the test system: λ ∈ {0, .04, .08, .16, .32} × N ∈ {20k, 80k} × 40 logs.
# Writes results/compare.csv (one row per log). Run with threads, e.g.
#   julia --project=. -t 4 scripts/compare.jl            (full grid, ~15 min on 4 cores)
#   julia --project=. -t 4 scripts/compare.jl --quick    (4 logs per cell, for a smoke test)
using ActionSplitOPE

const ROOT = dirname(@__DIR__)
quick = "--quick" in ARGS
sys = load_system(joinpath(ROOT, "data", "desk.toml"))
lams = [0.0, 0.04, 0.08, 0.16, 0.32]
Ns = [20_000, 80_000]
reps = quick ? 4 : 40

tasks = sort([(λ, N, rep) for rep in 0:reps-1 for N in Ns for λ in lams]; by = t -> -t[2])   # long logs first
rows = Vector{Dict{String,Any}}(undef, length(tasks))
done = Threads.Atomic{Int}(0)
t0 = time()
Threads.@threads :greedy for i in eachindex(tasks)
    rows[i] = compare_log(sys, tasks[i]...)
    n = Threads.atomic_add!(done, 1) + 1
    n % 20 == 0 && (println("$n / $(length(tasks)) logs, $(round(Int, time() - t0)) s"); flush(stdout))
end
sort!(rows; by = r -> (r["lam"], r["N"], r["rep"]))
out = joinpath(ROOT, "results", quick ? "compare_quick.csv" : "compare.csv")
write_table(out, rows, compare_columns())
println("wrote $out in $(round(Int, time() - t0)) s")
