# Findings (InvertedPendulum-v4 30k steps, Pendulum-v1 20k steps, pixels 50k steps; 3 seeds per agent)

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
| tiny | 0.009 | 0.220 | 0.753 | 1.14 |
| small | 0.019 | 0.126 | 0.660 | 1.12 |
| medium | 0.004 | 0.012 | 0.319 | 1.31 |
| base | 0.004 | 0.014 | 0.436 | 1.50 |

- Medium/base are **about 15–20× more accurate than tiny/small over the first 5 steps**, and their reward predictions are 2–3× more accurate.
- Every model drifts badly by the training horizon H=15 (example: `fig_imagination_example.png`, where the imagined pole falls while the real one stays up). This is a likely cause of Dreamer's oscillating returns, and it suggests that a shorter horizon or model ensembles would be worth trying next.

## 4. Pixels: works, but only on 1 of 3 seeds

- From 64×64 camera frames (5.5M parameters, CNN as in the paper), seed 2 balanced the pole for the full 1000 steps at 15k steps and ended at 557. Seeds 0 and 1 never got past about 30.
- The difference is visible in the world model. On the failing seeds the image reconstruction loss plateaued at about 2 and never modelled the thin pole well. On the successful seed it fell to 0.2. **Pixel success depends on whether the representation captures the pole.** That is a known failure mode of reconstruction-based world models when the task-relevant object is small.
- When it works, imagination in pixel space stays visually accurate for about 20 steps before the imagined pole starts to tilt (`fig_imagination_pixels.png`).
- Cost: about 8.5 h per pixel run on a T4, against about 1 h for state-based runs.

## 5. Second task, Pendulum-v1 swing-up: SAC is far ahead

| Agent | Seeds reaching ≥ −250 | Mean steps to ≥ −250 | Final return |
|---|---|---|---|
| SAC | 3/3 | 4,300 | −175 ± 23 |
| Dreamer-base | 3/3 | 13,000 | −572 ± 78 |
| Dreamer-small | 0/3 | n/a | −936 ± 328 |

- Dreamer-base does reach the swing-up solution (about −200) on every seed, but it needs 3× more data than SAC and does not hold it. The small model never solves it. This harder task shows the limit of compression more clearly than InvertedPendulum does.

## Caveats
- 3 seeds. Dreamer's evaluation return is bimodal (either about 1000 or under 300), so "final return" is noisy. The share of evaluations ≥950 is a fairer stability measure.
- Robustness tests cover state-based InvertedPendulum agents only.
