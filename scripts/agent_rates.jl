# The agent's behavior b(credit | mood) from the probe: 300 answers to each of 6 calm and 6 angry messages.
# The test system mixes in 10% uniform exploration: b = .05 + .9 * (credit rate).
#   julia --project=. scripts/agent_rates.jl
using ActionSplitOPE, Printf, TOML

const ROOT = dirname(@__DIR__)
rows = read_table(joinpath(ROOT, "data", "agent_probe.csv"))
println("calls: $(length(rows)), answers needing a retry: $(count(r -> r["calls"] != "1", rows))")
sys = TOML.parsefile(joinpath(ROOT, "data", "desk.toml"))
for (i, mood) in enumerate(sys["states"])
    r = filter(x -> x["mood"] == mood, rows)
    n = count(x -> x["action"] == "1", r)
    b = 0.05 + 0.9 * n / length(r)
    @printf("%-6s credit %4d / %d = %.4f   b(credit | %s) = %.4f   (desk.toml: %.4f)\n",
            mood, n, length(r), n / length(r), mood, b, sys["b_action1"][i])
end
