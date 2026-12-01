"""SAC baseline (Stable-Baselines3) logging the same CSV format as dreamer.py.
  python sac_baseline.py --env InvertedPendulum-v4 --steps 100000 --seed 0
"""
import argparse, csv, json, os, time
import numpy as np, gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback


class EvalCSV(BaseCallback):
    def __init__(self, env_id, every, episodes, path, seed):
        super().__init__(); self.env = gym.make(env_id); self.every, self.episodes, self.seed = every, episodes, seed
        self.f = open(path, "w", newline=""); self.w = csv.writer(self.f); self.t0 = time.time()
        self.w.writerow(["step", "eval_return", "train_return", "wall_time_s"])

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            total = 0.0
            for ep in range(self.episodes):
                obs, _ = self.env.reset(seed=self.seed + 1000 + ep); done = False
                while not done:
                    a, _ = self.model.predict(obs, deterministic=True)
                    obs, r, term, trunc, _ = self.env.step(a); total += r; done = term or trunc
            ev = total / self.episodes
            buf = [e["r"] for e in self.model.ep_info_buffer]
            self.w.writerow([self.num_timesteps, ev, np.mean(buf[-10:]) if buf else 0.0, round(time.time() - self.t0, 1)])
            self.f.flush(); print(f"step {self.num_timesteps:>7} | eval {ev:8.1f}", flush=True)
        return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="InvertedPendulum-v4")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--eval_every", type=int, default=5_000)
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", default="runs")
    p.add_argument("--net", type=int, default=None, help="hidden width of SAC's 2-layer nets (default 256)")
    a = p.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    kw = dict(policy_kwargs=dict(net_arch=[a.net, a.net])) if a.net else {}
    model = SAC("MlpPolicy", a.env, seed=a.seed, verbose=0, **kw)
    name = f"sac_{a.env}{f'_net{a.net}' if a.net else ''}_s{a.seed}"
    t0 = time.time()
    model.learn(a.steps, callback=EvalCSV(a.env, a.eval_every, a.eval_episodes,
                                          os.path.join(a.logdir, name + ".csv"), a.seed))
    model.save(os.path.join(a.logdir, name + "_final.zip"))   # used by robustness.py
    n_params = sum(p.numel() for p in model.policy.parameters())
    with open(os.path.join(a.logdir, name + ".json"), "w") as f:   # written last: marks a finished run
        json.dump(dict(name=name, env=a.env, size=f"sac-{a.net}" if a.net else "sac", seed=a.seed, steps=a.steps, pixels=False,
                       params=dict(total=n_params, actor=sum(p.numel() for p in model.actor.parameters())),
                       wall_time_s=round(time.time() - t0, 1)), f, indent=1)
