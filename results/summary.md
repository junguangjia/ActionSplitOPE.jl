# Results

Policy values: always credit 0.6954, the agent itself 0.5074, never credit 0.2735 (best of 15 policies: 0.6954).

## Logs out of 40 (N = 80000) where the chosen policy is within .01 of the best

| method | λ = 0.04 | λ = 0.08 | λ = 0.16 | λ = 0.32 |
|---|---|---|---|---|
| Ours (moment fit + EM) | 34 | 40 | 40 | 40 |
| Spectral + EM | 21 | 26 | 34 | 39 |
| EM, 5 random starts | 27 | 33 | 36 | 36 |
| Markov-chain planner | 0 | 0 | 0 | 0 |

The Markov-chain planner picks the worst policy (never credit) in 400/400 logs.

## All cells: median |V̂(always credit) − V| and % near-best

| λ | N | spectral | spectral_em | moment | moment_em | em_random | spectral % | spectral_em % | moment % | moment_em % | em_random % | spectral fails | median λ̂ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 20000 | 0.433 | 0.228 | 0.221 | 0.220 | 0.172 | 10 | 55 | 60 | 60 | 60 | 6 | 0.006 |
| 0.0 | 80000 | 0.461 | 0.238 | 0.229 | 0.229 | 0.213 | 10 | 50 | 48 | 48 | 45 | 8 | 0.003 |
| 0.04 | 20000 | 0.377 | 0.207 | 0.194 | 0.191 | 0.138 | 12 | 60 | 80 | 82 | 75 | 8 | 0.041 |
| 0.04 | 80000 | 0.322 | 0.218 | 0.164 | 0.164 | 0.163 | 28 | 52 | 85 | 85 | 68 | 2 | 0.041 |
| 0.08 | 20000 | 0.288 | 0.214 | 0.166 | 0.156 | 0.169 | 22 | 50 | 80 | 80 | 68 | 3 | 0.077 |
| 0.08 | 80000 | 0.160 | 0.132 | 0.107 | 0.097 | 0.098 | 52 | 65 | 100 | 100 | 82 | 0 | 0.081 |
| 0.16 | 20000 | 0.227 | 0.134 | 0.100 | 0.098 | 0.127 | 42 | 68 | 98 | 98 | 85 | 2 | 0.153 |
| 0.16 | 80000 | 0.096 | 0.096 | 0.069 | 0.071 | 0.122 | 80 | 85 | 100 | 100 | 90 | 0 | 0.160 |
| 0.32 | 20000 | 0.234 | 0.133 | 0.142 | 0.143 | 0.171 | 32 | 72 | 85 | 82 | 62 | 0 | 0.338 |
| 0.32 | 80000 | 0.123 | 0.073 | 0.085 | 0.082 | 0.121 | 95 | 98 | 100 | 100 | 90 | 0 | 0.325 |

## Moment fit vs spectral, median error in V(always credit) at N = 80000

λ = 0.04: moment fit 0.164, spectral 0.322, ratio 1.96
λ = 0.08: moment fit 0.107, spectral 0.160, ratio 1.49
λ = 0.16: moment fit 0.069, spectral 0.096, ratio 1.38
λ = 0.32: moment fit 0.085, spectral 0.123, ratio 1.43

## Box's loop: lag-2 predictive check, logs out of 40 with p < .05

| λ | N | Markov-chain reading rejected | fitted hidden-state model rejected |
|---|---|---|---|
| 0.0 | 20000 | 2 | 2 |
| 0.0 | 80000 | 2 | 1 |
| 0.04 | 20000 | 5 | 0 |
| 0.04 | 80000 | 15 | 1 |
| 0.08 | 20000 | 10 | 2 |
| 0.08 | 80000 | 37 | 0 |
| 0.16 | 20000 | 17 | 0 |
| 0.16 | 80000 | 40 | 1 |
| 0.32 | 20000 | 14 | 1 |
| 0.32 | 80000 | 40 | 2 |

Log-likelihood, ours minus random-start EM (λ > 0): ≥ −1 nat in 320/320 logs, median 0.90.

## λ = 0: 90% interval for V(always credit)

Gibbs covers the truth in 19/20 (median width 0.40), VI in 0/20 (0.04).

| N | logs | R-hat < 1.1 | Gibbs width | Gibbs covers | Gibbs bad / near | EM bad | VI P ≥ .95 | VI bad | VI covers | VI width | check rejects | Markov bad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20000 | 10 | 1.00 | 0.390 | 1.00 | 0.00 / 0.00 | 0.20 | 0.60 | 0.00 | 0.00 | 0.051 | 0.00 | 1.00 |
| 80000 | 10 | 0.60 | 0.413 | 0.90 | 0.00 / 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.025 | 0.00 | 1.00 |

## Exact checks

```
Fisher information about V(always credit), steering   : slope in λ near 0 = 1.994
Fisher information about V(always credit), no steering: slope in λ near 0 = 4.000

Rank certificate, steering (3-windows, exact rationals):
  parameters incl. λ: 9   rank J0 = 7
  rank [J0 0; J1 J0] = 16   (order 2 needs 16)  -> order 2 CERTIFIED
  rank of the 3-block matrix = 25   (order ≤ 3 needs 25)
  V(always credit) identified at λ = 0? no   V(always credit) - V(never credit) identified at λ = 0? no
  V(always credit) = 0.6954   V(never credit) = 0.2735

Rank certificate, no steering (3-windows, exact rationals):
  parameters incl. λ: 8   rank J0 = 4
  rank [J0 0; J1 J0] = 10   (order 2 needs 12)  -> order 2 not certified
  rank of the 3-block matrix = 18   (order ≤ 3 needs 18)
  V(always credit) identified at λ = 0? no   V(always credit) - V(never credit) identified at λ = 0? no
  V(always credit) = 0.5044   V(never credit) = 0.4822
```
