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

## 2. Robustness: working Dreamer policies degrade more gracefully, but SAC is more reliable

Per-seed mean return over 10 episodes, under conditions never seen in training (`robustness.csv` = Dreamer best checkpoint, `robustness_final.csv` = final checkpoint):

| Condition | Dreamer best ckpt (medium+base, 6 seeds) | Dreamer final ckpt, seeds at 1000 nominally (3 of 6) | SAC final (3 seeds) |
|---|---|---|---|
| Obs noise σ=0.05 | 658–1000 (median 924) | 882, 1000, 1000 | 161, 686, 691 |
| Obs noise σ=0.1 | 109–970 | 112, 132, 862 | 40, 60, 110 |
| Push 20 N | 92–682 (median 274) | 258, 271, 362 | 96, 100, 180 |
| Action delay 1 step | 4–16 | 8, 9, 18 | 9–33 |
| Mean over all perturbed settings | medium 595, base 540 | medium 227, base 444 (all seeds) | 510 |

- Working Dreamer policies tend to degrade more gracefully under noise and pushes than SAC.
- But only half of Dreamer's final policies still work at nominal conditions, so over all seeds SAC is the more reliable agent.
- Every agent fails with one step of action delay.
- With 3 seeds, bootstrap 95% intervals overlap for most conditions: these are trends, not established effects.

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
