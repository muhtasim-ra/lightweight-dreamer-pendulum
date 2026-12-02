# Lightweight Dreamer on InvertedPendulum

A compact PyTorch implementation of **Dreamer V1** ([Hafner et al., *Dream to Control: Learning Behaviors by Latent Imagination*, ICLR 2020](https://arxiv.org/abs/1912.01603)) that learns to balance a pendulum by planning inside a learned latent world model, compared against a SAC baseline.

**What makes it lightweight:** the paper's CNN image encoder/decoder is replaced with small MLPs over the 4-dimensional state vector, so the whole agent (replay buffer, RSSM world model, actor, critic, training loop) fits in one ~300-line file.

![Pipeline](pipeline.png)

## Results

![Dreamer vs SAC](results/main.png)

On MuJoCo `InvertedPendulum-v4` (30k environment steps, 3 seeds), Dreamer reaches the maximum return of 1000 within 10k to 22.5k steps, about as fast as SAC. Dreamer is less stable afterwards (final returns 1000 / 1000 / 63, versus 1000 on every SAC seed) and takes about 6x longer in wall-clock time. On this easy, low-dimensional task the world model gives no sample-efficiency edge, which matches the paper's focus on harder, image-based control.

**Ablation (1 seed, preliminary):** the default imagination horizon H=15 with a value function performed best; H=3 never solved the task. See [`results/ablation.png`](results/ablation.png) and [`results/ablation_summary.png`](results/ablation_summary.png).

## How to run

```bash
pip install -r requirements.txt

# Dreamer (default: InvertedPendulum-v4, 30k steps)
python dreamer.py --seed 0

# SAC baseline
python sac_baseline.py --steps 30000 --eval_every 2500 --seed 0

# Ablations
python dreamer.py --horizon 7 --seed 0
python dreamer.py --horizon 7 --no_value --seed 0

# Plot learning curves from runs/*.csv
python plot.py --match H15 sac --out main.png
```

Use `--env Pendulum-v1` for the classic swing-up task. A GPU is recommended (about 1 hour per Dreamer run at batch 50 x 50; on CPU, `--batch 16 --seq_len 32` is faster).

## Extended experiments

Four follow-up studies, all run by one notebook ([`kaggle_run_all.ipynb`](kaggle_run_all.ipynb)) or one command:

| Study | Question | How |
|---|---|---|
| **Compression** | How small can the world model get before control breaks? | `--size tiny/small/medium/base` (15k to 990k parameters, 65x range); return, training cost and CPU inference latency vs size |
| **Sample efficiency** | How much environment data does each agent need? | Steps to first reach return ≥ 950, area under the learning curve; InvertedPendulum and Pendulum-v1 swing-up, vs SAC |
| **Robustness** | Does a policy trained in imagination survive conditions it never saw? | `robustness.py`: pole mass ×0.25 to ×8, observation noise, action delay, random pushes; Dreamer sizes vs SAC |
| **Imagination diagnostics** | How far ahead is the learned model accurate? | `imagination.py`: open-loop prediction error vs horizon k, real vs imagined trajectories |
| **Pixels** | Does the same agent learn from images, as in the paper? | `--pixels`: 64×64 rendered frames with the paper's CNN encoder/decoder |

```bash
python experiments.py --stage core     # size sweep x 3 seeds + SAC        (~5-6 h on Kaggle 2xT4)
python experiments.py --stage extra    # pixels + Pendulum-v1               (~10 h)
python experiments.py --stage fixes    # swing-up size sweep, 5 seeds, H=5  (~7 h)
python experiments.py --stage eval     # robustness, imagination, figures   (~30 min)
```

Runs go in parallel (`--parallel 4`, spread over all GPUs) and are resumable: finished runs are skipped.
`analyze.py` writes every figure plus `RESULTS.md` (tables) to `results/extended/`.
Set `MUJOCO_GL=egl` (or `osmesa`) for the pixel runs.

**Headline result:** on Pendulum-v1 swing-up, no Dreamer with ≤ 63k parameters solved the task (0/10 seeds), every Dreamer with ≥ 250k did (10/10). See [`results/extended/FINDINGS.md`](results/extended/FINDINGS.md).

## Differences from the paper

- Vector observations with MLP encoder/decoder, no action repeat.
- A "continue" head, because InvertedPendulum episodes end when the pole falls.
- Actor initial std 1.0 (paper: 5) and training every 250 env steps (paper: 1000). With the paper's values the agent did not learn this task.

## Files

| File | What it does |
|---|---|
| `dreamer.py` | The full Dreamer agent; logs to `runs/*.csv` |
| `sac_baseline.py` | SAC baseline (Stable-Baselines3), same CSV format |
| `plot.py` | Learning curves, mean ± std over seeds |
| `experiments.py` | Runs all extended experiments in parallel, resumable |
| `robustness.py` | Tests trained agents under changed mass, noise, delay and pushes |
| `imagination.py` | Measures world-model prediction error vs imagination horizon |
| `analyze.py` | All extended figures and `RESULTS.md` tables |
| `kaggle_run_all.ipynb` | One-click Kaggle notebook for everything |
| `results/` | Plots from our runs |

## Credits

Course project for **CSE465** by Arittro. Based on the Dreamer paper by Danijar Hafner, Timothy Lillicrap, Jimmy Ba and Mohammad Norouzi.

## License

MIT
