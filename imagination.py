"""Imagination diagnostics: how far into the future does the learned world model stay accurate?

For each trained Dreamer checkpoint we record a real episode with its own policy. From many start points we
filter the first C real observations (posterior), then let the model imagine K steps open-loop, feeding the
real actions but no further observations, and compare decoded observations and rewards with what really happened.

  python imagination.py --logdir runs

Writes runs/imagination.csv (agent, size, pixels, seed, k, obs_mse, reward_abs_err) and, per run,
runs/imagination_<name>.npz with one example rollout (real vs imagined) used by analyze.py for figures.
"""
import argparse, csv, glob, json, os
import numpy as np, torch
from dreamer import RSSM, image_target, load_agent, make_env


@torch.no_grad()
def record_episode(agent, env, seed, max_len=1000):
    obs, _ = env.reset(seed=seed); agent.reset(); first, done = True, False
    O, A, R = [obs], [np.zeros(agent.act_dim, np.float32)], [0.0]
    while not done and len(O) < max_len:
        a_env, a_norm = agent.act(obs, first, explore=False); first = False
        obs, r, term, trunc, _ = env.step(a_env); done = term or trunc
        O.append(obs); A.append(a_norm); R.append(r)
    return np.stack(O), np.stack(A).astype(np.float32), np.array(R, np.float32)


@torch.no_grad()
def open_loop(agent, O, A, start, context, horizon):
    """Filter O[start:start+context], then imagine `horizon` steps with real actions. Returns decoded obs and rewards."""
    dev, px = agent.device, agent.cfg.pixels
    o = torch.as_tensor(O[start:start + context], device=dev)[None]
    a = torch.as_tensor(A[start:start + context], device=dev)[None]
    first = torch.zeros(1, context, device=dev); first[:, 0] = 1
    post, _ = agent.rssm.observe(agent.encoder(o if px else o.float()), a, first)
    state = {k: v[:, -1] for k, v in post.items()}
    preds_o, preds_r = [], []
    for k in range(1, horizon + 1):
        act = torch.as_tensor(A[start + context - 1 + k], device=dev)[None]
        state = agent.rssm.img_step(state, act, sample=False)
        f = RSSM.feat(state)
        preds_o.append(agent.decoder(f)[0].cpu().numpy()); preds_r.append(agent.reward(f)[0, 0].item())
    return np.stack(preds_o), np.array(preds_r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", default="runs")
    p.add_argument("--checkpoint", default="best", choices=["best", "final"])
    p.add_argument("--context", type=int, default=10)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--starts", type=int, default=20, help="number of start points per episode")
    a = p.parse_args()
    torch.set_num_threads(1)
    out = open(os.path.join(a.logdir, "imagination.csv"), "w", newline=""); w = csv.writer(out)
    w.writerow(["agent", "env", "size", "pixels", "seed", "k", "obs_mse", "reward_abs_err", "n"])
    for meta_path in sorted(glob.glob(os.path.join(a.logdir, "dreamer_*.json"))):
        meta = json.load(open(meta_path)); base = meta_path[:-5]
        ck = f"{base}_{a.checkpoint}.pt"
        if not os.path.exists(ck) or "novalue" in meta["name"] or "_H15_" not in meta["name"]:
            continue
        agent, cfg = load_agent(ck, "cpu")
        env = make_env(cfg.env, cfg.pixels)
        # longest of 5 episodes, so a policy that sometimes drops the pole still gives a long rollout
        O, A, R = max((record_episode(agent, env, seed=cfg.seed + 7000 + i) for i in range(5)), key=lambda e: len(e[0]))
        if cfg.pixels:  # compare in the decoder's normalised space [-0.5, 0.5]
            target = image_target(torch.as_tensor(O)).numpy()
        else:
            target = O.astype(np.float32)
        last = len(O) - a.context - a.horizon
        if last < 1:
            print(f"skip {meta['name']}: episode too short ({len(O)} steps)"); continue
        starts = np.linspace(0, last - 1, a.starts).astype(int)
        se, re_ = np.zeros(a.horizon), np.zeros(a.horizon)
        for i, s in enumerate(starts):
            po, pr = open_loop(agent, O, A, s, a.context, a.horizon)
            real = target[s + a.context: s + a.context + a.horizon]
            se += ((po - real) ** 2).reshape(a.horizon, -1).mean(-1)
            re_ += np.abs(pr - R[s + a.context: s + a.context + a.horizon])
            if i == len(starts) // 2:   # keep one example for the figures
                ex = dict(real=real, imagined=po, real_r=R[s + a.context: s + a.context + a.horizon], imagined_r=pr)
        for k in range(a.horizon):
            w.writerow([f"Dreamer-{meta['size']}", cfg.env, meta["size"], cfg.pixels, cfg.seed, k + 1,
                        se[k] / len(starts), re_[k] / len(starts), len(starts)])
        out.flush()
        np.savez_compressed(os.path.join(a.logdir, f"imagination_{meta['name']}.npz"), **ex)
        print(f"{meta['name']}: obs MSE k=1 {se[0] / len(starts):.4f}, k={a.horizon} {se[-1] / len(starts):.4f}")
    out.close()
