# Findings: core stage (InvertedPendulum-v4, 30k steps, 3 seeds per agent)

Full tables: [RESULTS.md](RESULTS.md). Dreamer runs on a Kaggle T4, SAC on CPU.

## 1. Compression: a 4× smaller world model still solves the task

| Model | Params | Seeds reaching ≥950 | Mean steps to ≥950 | Share of evals ≥950 after 15k steps | Policy step (1 CPU thread) |
|---|---|---|---|---|---|
| tiny | 15k | 2/3 | 25,000 | 28% | 0.24 ms |
| small | 63k | 2/3 | 20,000 | 17% | 0.26 ms |
| medium | 250k | 3/3 | 15,800 | 28% | 0.30 ms |
| base (paper sizes) | 988k | 3/3 | 16,700 | 67% | 0.53 ms |
| SAC | 338k | 3/3 | 14,200 | 89% | 0.30 ms |

- **Every size learned to balance the pole at least once**, even the 15k-parameter model (65× smaller than base).
- **Medium (4× smaller) learns as fast as base** (15.8k vs 16.7k steps, all seeds), but holds the solution less often. Size mainly buys *stability*, not learning speed.
- **Training time barely depends on size** (0.26 s per update for tiny vs 0.32 s for base on GPU). The sequential RSSM loop, not the parameter count, is the bottleneck. Inference does get cheaper: 0.53 → 0.24 ms per action on one CPU thread.

## 2. Robustness: Dreamer degrades more gracefully than SAC under noise and pushes

Mean return (3 seeds × 10 episodes), conditions never seen in training:

| Condition | Dreamer-medium | Dreamer-base | SAC |
|---|---|---|---|
| Observation noise σ=0.05 | 861 | 947 | 513 |
| Observation noise σ=0.1 | 407 | 377 | 70 |
| Push 15 N | 673 | 583 | 304 |
| Push 20 N | 425 | 213 | 125 |
| Pole mass ×8 | 1000 | 730 | 1000 |
| Pole mass ×16 | 1000 | 726 | 755 |
| Action delay 1 step | 13 | 7 | 17 |

- Under sensor noise Dreamer keeps **5–6× more return than SAC** at σ=0.1. A plausible reason is that the recurrent latent state filters noisy observations over time, while SAC acts on each raw observation.
- Under pushes, Dreamer-medium keeps **2–3× more return** at 15–20 N.
- **Every agent fails with even one step of action delay.** This is a shared weakness and an honest limitation to report.
- Mean over all perturbed settings: medium 595, base 540, SAC 510, small 480, tiny 464.
- Caveat: Dreamer is tested at its best checkpoint, because its evaluation return oscillates. SAC is tested at its final one, which is stable at 1000.

## 3. Imagination diagnostics: the model is accurate for about 5–10 steps

| Model | MSE k=1 | k=5 | k=15 (training horizon) | k=50 |
|---|---|---|---|---|
| tiny | 0.008 | 0.209 | 0.646 | 1.23 |
| small | 0.014 | 0.126 | 0.633 | 1.07 |
| medium | 0.003 | 0.011 | 0.328 | 1.34 |
| base | 0.004 | 0.010 | 0.427 | 1.47 |

- Medium/base are **about 15–20× more accurate than tiny/small over the first 5 steps**, and their reward predictions are 2–3× more accurate.
- Every model drifts badly by the training horizon H=15 (example: `fig_imagination_example.png`, where the imagined pole falls while the real one stays up). This is a likely cause of Dreamer's oscillating returns, and it suggests that a shorter horizon or model ensembles would be worth trying next.

## Caveats
- 3 seeds. Dreamer's evaluation return is bimodal (either about 1000 or under 300), so "final return" is noisy. The share of evaluations ≥950 is a fairer stability measure.
- Pending: pixels and Pendulum-v1 (extra stage).
