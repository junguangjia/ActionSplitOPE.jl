# Exact checks at the test system: Fisher information slopes in λ (high precision) and the rational rank
# certificate for order 2. Writes results/fisher.csv and results/certificate.txt (~1 min).
#   julia --project=. scripts/exact.jl
using ActionSplitOPE, Printf

const ROOT = dirname(@__DIR__)
sys = load_system(joinpath(ROOT, "data", "desk.toml"))
small = ["0.001", "0.0005", "0.00025", "0.000125"]
mid = ["0.32", "0.16", "0.08", "0.04", "0.02"]

rows = Dict{String,Any}[]
for steer in (true, false), λ in vcat(mid, small)
    info = fisher_info(sys, λ; steer = steer)
    push!(rows, Dict{String,Any}("system" => steer ? "steering" : "no steering", "lam" => λ,
                                 "info_V1" => Float64(info[1]), "info_gap" => Float64(info[2])))
end
write_table(joinpath(ROOT, "results", "fisher.csv"), rows, ["system", "lam", "info_V1", "info_gap"])

slope(xs, ys) = (lx = log.(xs); ly = log.(ys); mx = sum(lx) / length(lx); my = sum(ly) / length(ly);
                 sum((lx .- mx) .* (ly .- my)) / sum((lx .- mx) .^ 2))
open(joinpath(ROOT, "results", "certificate.txt"), "w") do io
    for sys_name in ("steering", "no steering")
        r = [x for x in rows if x["system"] == sys_name && x["lam"] in small]
        s = slope(parse.(Float64, [x["lam"] for x in r]), [x["info_V1"] for x in r])
        @printf(io, "Fisher information about V(always credit), %-11s: slope in λ near 0 = %.3f\n", sys_name, s)
    end
    for steer in (true, false)
        c = rank_certificate(sys; steer = steer)
        println(io, "\nRank certificate, ", steer ? "steering" : "no steering", " (3-windows, exact rationals):")
        println(io, "  parameters incl. λ: $(c.P)   rank J0 = $(c.rank_J0)")
        println(io, "  rank [J0 0; J1 J0] = $(c.rank_T2)   (order 2 needs $(c.needed_T2))  -> order 2 ", c.order2 ? "CERTIFIED" : "not certified")
        println(io, "  rank of the 3-block matrix = $(c.rank_T3)   (order ≤ 3 needs $(c.needed_T3))")
        println(io, "  V(always credit) identified at λ = 0? ", c.V1_identified_at_0 ? "yes" : "no",
                "   V(always credit) - V(never credit) identified at λ = 0? ", c.gap_identified_at_0 ? "yes" : "no")
        @printf(io, "  V(always credit) = %.4f   V(never credit) = %.4f\n", c.V1, c.V0)
    end
end
print(read(joinpath(ROOT, "results", "certificate.txt"), String))
