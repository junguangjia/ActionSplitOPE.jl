"""
    ActionSplitOPE

Off-policy evaluation from a single log of an action-steered hidden Markov model.

The log is a sequence of letters x_t = (a_t, r_t): the action and the outcome. A hidden state S_t drives
both the behavior policy b(a | S) and the outcome μ(r | S, a). After each step the state stays with
probability λ, otherwise it is redrawn from π_a, where a is the action just taken.
"""
module ActionSplitOPE

using LinearAlgebra, Random, Statistics, Printf, TOML, CRC32c
using ForwardDiff
using SpecialFunctions: digamma, loggamma

include("model.jl")
include("policies.jl")
include("em.jl")
include("momentfit.jl")
include("spectral.jl")
include("markov.jl")
include("bayes.jl")
include("exact.jl")
include("experiments.jl")
include("tables.jl")

export SteerSystem, load_system, emissions, mean_outcome, simulate, hidden_stationary, window_probs,
       letter, action, outcome, logseed,
       MEM1, ALWAYS_CREDIT, NEVER_CREDIT, policy_value, policy_values, behavior_value,
       em, em_random_starts, window_counts, moment_fit, spectral_fit,
       markov_planner_pick, lag2_ppc, hmm_ppc,
       gibbs, vi_fit, vi_draws, values_of_draws, split_rhat,
       fisher_info, rank_certificate,
       compare_log, compare_columns, bayes_chain, bayes_aux, bayes_summary, BAYES_COLUMNS,
       random_start, randdirichlet,
       write_table, read_table

end
