"""Robustness test: evaluate trained agents under conditions they never saw in training.

  python robustness.py --logdir runs            # all Dreamer (state-based) and SAC checkpoints in runs/

Perturbations (each applied alone, the rest at nominal):
  mass   - pole mass scaled by k          (dynamics shift)
  noise  - Gaussian noise on observations  (sensor noise)
  delay  - actions applied d steps late     (actuation latency)
  push   - random force kicks on the pole   (external disturbance)

Writes runs/robustness.csv with one row per (agent, seed, perturbation, level).
"""
import argparse, collections, csv, glob, json, os, re
import numpy as np, gymnasium as gym, torch

LEVELS = dict(mass=[0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
              noise=[0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3],
              delay=[0, 1, 2, 3],
              push=[0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0])


class ObsNoise(gym.ObservationWrapper):
    def __init__(self, env, std, seed):
        super().__init__(env); self.std, self.rng = std, np.random.default_rng(seed)

    def observation(self, obs):
        return obs + self.std * self.rng.standard_normal(obs.shape)


class ActionDelay(gym.Wrapper):
    """The action chosen at step t is executed at step t + d (zeros until then)."""
    def __init__(self, env, d):
        super().__init__(env); self.d = d

    def reset(self, **kw):
        self.q = collections.deque([np.zeros(self.env.action_space.shape)] * self.d)
        return self.env.reset(**kw)

    def step(self, a):
        if self.d == 0:
            return self.env.step(a)
        self.q.append(np.asarray(a)); return self.env.step(self.q.popleft())


class Push(gym.Wrapper):
    """Every 50 steps, apply a random horizontal force of magnitude f to the pole for 5 steps."""
    def __init__(self, env, force, seed):
        super().__init__(env); self.force, self.rng = force, np.random.default_rng(seed)
        self.pole = env.unwrapped.model.body("pole").id

    def reset(self, **kw):
        self.t = 0; self.env.unwrapped.data.xfrc_applied[:] = 0; return self.env.reset(**kw)

    def step(self, a):
        data = self.env.unwrapped.data
        if self.force and self.t % 50 == 25:
            data.xfrc_applied[self.pole, 0] = self.force * self.rng.choice([-1, 1])
        if self.t % 50 == 30:
            data.xfrc_applied[self.pole, 0] = 0
        self.t += 1
        return self.env.step(a)


def make_env(env_id, kind, level, seed):
    env = gym.make(env_id)
    if kind == "mass":
        m = env.unwrapped.model; m.body_mass[m.body("pole").id] *= level
    elif kind == "noise" and level > 0:
        env = ObsNoise(env, level, seed)
    elif kind == "delay":
        env = ActionDelay(env, level)
    elif kind == "push":
        env = Push(env, level, seed)
    return env


def rollout(policy, reset, env, episodes, seed):
    rets = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 5000 + ep); reset(); first, done, total = True, False, 0.0
        while not done:
            a = policy(obs, first); first = False
            obs, r, term, trunc, _ = env.step(a); total += r; done = term or trunc
        rets.append(total)
    return float(np.mean(rets))


def agents(logdir, which):
    """Yield (label, size, seed, env_id, policy, reset) for every finished run with a checkpoint."""
    from dreamer import load_agent
    for meta_path in sorted(glob.glob(os.path.join(logdir, "*.json"))):
        meta = json.load(open(meta_path))
        if meta.get("pixels") or "InvertedPendulum" not in meta.get("env", ""):
            continue
        base = meta_path[:-5]
        if meta["size"].startswith("sac"):
            from stable_baselines3 import SAC
            if not os.path.exists(base + "_final.zip"): continue
            model = SAC.load(base + "_final.zip", device="cpu")
            yield ("SAC" if meta["size"] == "sac" else f"SAC-{meta['size'][4:]}"), meta["size"], meta["seed"], meta["env"], (lambda o, f, m=model: m.predict(o, deterministic=True)[0]), (lambda: None)
        elif os.path.exists(f"{base}_{which}.pt") and re.search(r"_H15_", meta["name"]) and "novalue" not in meta["name"]:
            agent, cfg = load_agent(f"{base}_{which}.pt", "cpu")
            yield (f"Dreamer-{meta['size']}", meta["size"], meta["seed"], meta["env"],
                   (lambda o, f, a=agent: a.act(o, f, explore=False)[0]), agent.reset)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", default="runs")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--checkpoint", default="best", choices=["best", "final"],
                   help="Dreamer checkpoint to test (best = latest highest-eval policy; Dreamer oscillates)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.set_num_threads(1)
    out = a.out or os.path.join(a.logdir, "robustness.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["agent", "size", "seed", "perturbation", "level", "return"])
        for label, size, seed, env_id, policy, reset in agents(a.logdir, a.checkpoint):
            for kind, levels in LEVELS.items():
                for lv in levels:
                    ret = rollout(policy, reset, make_env(env_id, kind, lv, seed), a.episodes, seed)
                    w.writerow([label, size, seed, kind, lv, ret]); f.flush()
                    print(f"{label:16s} s{seed} {kind:6s} {lv:>6}: {ret:7.1f}")
    print("saved", out)
