using ActionSplitOPE, Test, Random, Statistics
import ActionSplitOPE: spectral_recover, moments_from_windows, limit_denominator, randgamma

sys = load_system(joinpath(@__DIR__, "..", "data", "desk.toml"))

@testset "model" begin
    @test sum(sys.F) ≈ 2
    for λ in (0.0, 0.04, 0.32)
        @test sum(window_probs(sys.pis, sys.F, λ)) ≈ 1
    end
    x = simulate(Xoshiro(1), sys.pis, sys.F, 0.16, 200_000)
    @test maximum(abs.(window_counts(x) .- window_probs(sys.pis, sys.F, 0.16))) < 3e-3
end

@testset "policy values" begin
    tv = policy_values(sys.pis, sys.mu, 0.08)
    @test length(MEM1) == 15
    @test tv[ALWAYS_CREDIT] ≈ 0.69536 atol = 1e-4
    @test tv[NEVER_CREDIT] ≈ 0.27351 atol = 1e-4
    @test maximum(tv) ≈ tv[ALWAYS_CREDIT]
    @test behavior_value(sys.pis, sys.mu, 0.08, sys.b1) ≈ 0.50738 atol = 1e-4
end

@testset "spectral is exact on population moments" begin
    for λ in (0.32, 0.04)
        pis, F, l = spectral_recover(moments_from_windows(window_probs(sys.pis, sys.F, λ))...)
        @test maximum(abs.(pis .- sys.pis)) < 1e-8
        @test maximum(abs.(F .- sys.F)) < 1e-8
        @test abs(l - λ) < 1e-8
    end
end

@testset "estimation on one log" begin
    x = simulate(Xoshiro(2), sys.pis, sys.F, 0.32, 80_000)
    (pm, Fm, lm), cost = moment_fit(Xoshiro(3), x, 2; starts = 5)
    @test abs(lm - 0.32) < 0.06
    e1 = em(x, pm, Fm, lm; iters = 3)
    e2 = em(x, pm, Fm, lm; iters = 30)
    @test e2.ll >= e1.ll - 1e-6
    @test MEM1[markov_planner_pick(x)][1:2] == (0, 0)          # the Markov reading never credits
end

@testset "Bayes pieces" begin
    rng = Xoshiro(4)
    g = [randgamma(rng, 2.5) for _ in 1:20_000]
    @test abs(mean(g) - 2.5) < 0.05
    x = simulate(Xoshiro(5), sys.pis, sys.F, 0.0, 2_000)
    Λ, Π, Fs = gibbs(rng, x, sys.pis, sys.F, 0.1; sweeps = 300, burn = 100, thin = 2)
    @test length(Λ) == 100 && all(0 .<= Λ .<= 1)
    V = values_of_draws(Λ, Π, Fs)
    @test size(V) == (100, 15) && all(0 .<= V .<= 1)
    @test abs(split_rhat(randn(Xoshiro(6), 4, 1000)) - 1) < 0.02
end

@testset "predictive checks" begin
    # a true first-order chain has no lag-2 dependence; a long log with a persistent hidden state has
    P = [0.7 0.1 0.1 0.1; 0.2 0.5 0.2 0.1; 0.1 0.1 0.6 0.2; 0.25 0.25 0.25 0.25]
    xm = ActionSplitOPE.simulate_markov(Xoshiro(7), P, 1, 20_000)
    @test lag2_ppc(Xoshiro(8), xm; reps = 50) > 0.05
    x = simulate(Xoshiro(9), sys.pis, sys.F, 0.16, 80_000)
    @test lag2_ppc(Xoshiro(10), x; reps = 50) < 0.05
    @test hmm_ppc(Xoshiro(11), x, sys.pis, sys.F, 0.16; reps = 50) > 0.05
end

@testset "exact checks" begin
    @test Float64(limit_denominator(0.11898661014248642)) ≈ 0.11898661013306402 atol = 1e-17
    c = rank_certificate(sys; steer = true)
    @test c.order2 && c.rank_J0 == 7 && c.rank_T2 == 16
    @test !c.V1_identified_at_0
    a, b = fisher_info(sys, "0.001")[1], fisher_info(sys, "0.0005")[1]
    @test 3.9 < a / b < 4.1                                      # information ∝ λ²
    a, b = fisher_info(sys, "0.001"; steer = false)[1], fisher_info(sys, "0.0005"; steer = false)[1]
    @test 15.5 < a / b < 16.5                                    # ∝ λ⁴ without steering
end
