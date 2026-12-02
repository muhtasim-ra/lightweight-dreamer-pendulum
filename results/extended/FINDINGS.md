# Findings

60 training runs: InvertedPendulum-v4 (30k steps), Pendulum-v1 swing-up (20k steps), pixels (50k steps). Dreamer medium/base and SAC have 5 seeds; tiny/small (InvertedPendulum), small SAC and pixels have 3. Full tables are in [RESULTS.md](RESULTS.md).

## 1. Capacity threshold: swing-up breaks between 63k and 250k parameters (`fig_threshold.png`)

| Agent | Params | InvertedPendulum: seeds ever ≥ 950 | Swing-up: seeds ever ≥ −250 |
|---|---|---|---|
| Dreamer-tiny | 15k | 2/3 | 0/5 (best −1011) |
| Dreamer-small | 63k | 2/3 | 0/5 (best −340) |
| Dreamer-medium | 250k | 5/5 | 5/5 |
| Dreamer-base | 988k | 5/5 | 5/5 |
| SAC-32 | 6.4k | 3/3 | – |
| SAC-64 | 23k | 3/3 | – |
| SAC | 338k | 5/5 | 5/5 |

- Swing-up: 0 of 10 seeds at ≤ 63k parameters solve it; 10 of 10 at ≥ 250k do. This is the clearest result.
- InvertedPendulum has no sharp break, and a **6.4k-parameter SAC solves it on every seed**, so compression there is not Dreamer-specific.

## 2. Stability and sample efficiency: SAC wins
- Share of evaluations ≥ 950 after 15k steps (InvertedPendulum): SAC 93%, Dreamer-base 53%, medium 37%.
- Swing-up: SAC reaches −250 in 4.4k steps vs 14.8k (base) and 15.6k (medium).

## 3. Horizon test: H=5 is worse, not better
- Dreamer-base with H=5: 5/5 seeds reach ≥ 950 but later (26k vs 19k steps) and hold it less (27% vs 53%).
- So the simple idea "shorter imagination → less model drift → more stable" is **not supported**. The drift is real (prediction error grows ~70–100× from k=1 to k=15), but a longer horizon still helps.

## 4. Robustness: working Dreamer policies degrade more gracefully, but SAC is more reliable
Final checkpoints, policies at ≥ 950 at nominal: Dreamer 5 (of 10 medium+base), SAC 5/5, SAC-64 3/3.

| Condition | Dreamer (working, 5) | SAC (5) | SAC-64 (3) |
|---|---|---|---|
| Noise σ=0.05 | 776–1000 | 161–691 | 885–1000 |
| Noise σ=0.1 | 112–862 | 17–110 | 62–147 |
| Push 20 N | 118–814 | 96–180 | 104–146 |
| Delay 1 step | 8–18 | 4–33 | 7–12 |

- Under strong noise and pushes, working Dreamer policies scored above every SAC seed in most cases.
- But only half of Dreamer's final policies still work, so over all seeds SAC (510) ≈ Dreamer-base (512) > Dreamer-medium (250).
- Every agent fails with one step of action delay.

## 5. Pixels: 1 of 3 seeds solved under a 50k-step budget
Failing seeds never reconstructed the thin pole (loss plateau ~2 vs 0.2 on the working seed).
