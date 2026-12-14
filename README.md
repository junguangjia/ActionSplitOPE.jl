# ActionSplitOPE.jl

Code for my final project, **Action-Split Moment Matching for Off-Policy Evaluation in Confounded POMDPs**.

An agent's log records what it did and what happened, but not the hidden state behind each choice
(here: whether a customer is calm or angry). The agent's actions also move that state. I want the
long-run value of a *new* policy from one such log.

The idea is to split the log by the last action. After action `a` the hidden state is redrawn from
`π_a`, so the next few letters are two different mixtures of the same emission rows `F`. That is enough
to identify `(π_0, π_1, F, λ)` when the state persists a little (`λ > 0`). The method:

1. count 3-letter windows of the log,
2. fit the model to them by minimum distance (`src/momentfit.jl`),
3. refine with EM (`src/em.jl`),
4. solve the Bellman equation for every candidate policy and deploy the best (`src/policies.jl`).

For uncertainty I run Gibbs sampling on the full posterior and compare it with mean-field VI (`src/bayes.jl`).

## Running it

Julia 1.11 or newer (I used 1.13.5). Everything is plain Julia; the only packages are ForwardDiff and SpecialFunctions
(plus PGFPlotsX for the poster figures).

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -t 4 scripts/compare.jl    # method comparison, 400 logs (~15 min on 4 cores)
julia --project=. -t 4 scripts/bayes.jl      # Gibbs vs VI at λ = 0, 20 logs (~30 min)
julia --project=. scripts/exact.jl           # Fisher slopes and the exact rank check (~1 min)
julia --project=. scripts/summary.jl         # prints all numbers, writes results/summary.md
julia --project=. -e 'using Pkg; Pkg.test()'

julia --project=poster -e 'using Pkg; Pkg.instantiate()'
julia --project=poster poster/figures.jl     # poster figures as pgfplots code in poster/figs/
```

Every log has its own seed, so the results do not depend on the number of threads.

## Files

- `src/model.jl`: the model, simulation, exact law of short windows
- `src/policies.jl`: the 15 memory-1 policies and their exact values (Bellman / stationary law)
- `src/momentfit.jl`: window counts and the minimum-distance fit (Levenberg–Marquardt)
- `src/spectral.jl`: three-view spectral baseline (Anandkumar et al. 2012; Azizzadenesheli et al. 2016)
- `src/em.jl`: EM, and EM from random starts (baseline)
- `src/markov.jl`: the planner that reads the log as a Markov chain, and the lag-2 predictive check
  (for that reading and for the fitted hidden-state model)
- `src/bayes.jl`: Gibbs sampler (forward filtering, backward sampling) and mean-field VI
- `src/exact.jl`: Fisher information in high precision and the rank certificate in exact rationals
- `data/desk.toml`: the test system
- `data/agent_probe.csv`, `data/agent_prompt.toml`: the LLM agent's answers (3,600 calls)

The test system is a support desk. A local LLM agent (Qwen3.6-35B) sees only the customer's message
and picks a standard reply or a credit. I asked it each of 6 calm and 6 angry messages 300 times
(the prompt is in `data/agent_prompt.toml`); it credits 13/1800 calm and 1753/1800 angry customers.
That gives the behavior `b` (`scripts/agent_rates.jl`). The outcome and mood dynamics are designed.

## Results

Logs out of 40 (N = 80,000) where the chosen policy is within .01 of the best:

| method | λ = .04 | .08 | .16 | .32 |
|---|---|---|---|---|
| Ours (moment fit + EM) | **34** | **40** | **40** | **40** |
| Spectral + EM | 21 | 26 | 34 | 39 |
| EM, 5 random starts | 27 | 33 | 36 | 36 |
| Markov-chain planner | 0 | 0 | 0 | 0 |

- The best policy is always credit (.695); the agent itself earns .507. The Markov-chain planner picks the
  worst policy (never credit, .274) in 400/400 logs.
- The moment fit alone has 1.4–2× smaller error than spectral in V(always credit)
  (median .107 vs .160 at λ = .08).
- At λ = 0 the value is not identified. The Gibbs 90% interval for V(always credit) covers the truth in 19/20 logs
  (median width .40); mean-field VI covers it in 0/20 (median width .04), so VI looks sure when it should not.
- Model criticism (Box's loop): a lag-2 posterior predictive check rejects the Markov-chain reading of the log
  (p < .05) in 15/37/40/40 of 40 logs at N = 80,000 and λ = .04/.08/.16/.32, but only 2/40 at λ = 0, where the log
  really is a Markov chain in the letters. The same check on the fitted hidden-state model (moment fit + EM) rejects
  0–2 of 40 logs in every setting.
- Exact Fisher information about V grows like λ² with steering and λ⁴ without (slopes 1.994 and 4.000).

The full tables are in `results/summary.md`.
