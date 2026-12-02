"""Turn runs/ into all figures and a results table (results/extended/RESULTS.md).

  python analyze.py --logdir runs --out results/extended

Every section is skipped quietly if its runs are missing, so this can be run after any stage.
"""
import argparse, glob, json, os, re, time
from collections import defaultdict
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZE_ORDER = ["tiny", "small", "medium", "base"]
# sizes are ordered magnitudes -> one hue, light to dark; baselines get distinct categorical hues
COLOR = {"tiny": "#9cc5f2", "small": "#5c9fe8", "medium": "#257de0", "base": "#0b4a94", "sac": "#f47230",
         "pixels": "#00a888", "sac-64": "#f2a600", "sac-32": "#e24d8b", "H5": "#6a4ce2"}
LABEL = {"tiny": "Dreamer-tiny", "small": "Dreamer-small", "medium": "Dreamer-medium", "base": "Dreamer-base",
         "sac": "SAC", "pixels": "Dreamer-pixels", "sac-64": "SAC-64 (small nets)", "sac-32": "SAC-32 (tiny nets)",
         "H5": "Dreamer-base, H=5"}
THRESH = {"InvertedPendulum-v4": 950, "Pendulum-v1": -250}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 2})


def load_runs(logdir):
    runs = []
    for mp in sorted(glob.glob(os.path.join(logdir, "*.json"))):
        meta = json.load(open(mp)); csv = mp[:-5] + ".csv"
        if "params" not in meta or not os.path.exists(csv) or "novalue" in meta["name"]:
            continue
        key = "pixels" if meta.get("pixels") else meta["size"]
        if "_custom-" in meta["name"] or "_ts" in meta["name"]:
            continue
        if meta["name"].startswith("dreamer") and "_H15_" not in meta["name"]:
            continue  # other horizons are handled by horizon()
        runs.append(dict(meta=meta, df=pd.read_csv(csv), key=key, env=meta["env"], seed=meta["seed"]))
    return runs


def group(runs, env):
    g = defaultdict(list)
    for r in runs:
        if r["env"] == env: g[r["key"]].append(r)
    return g


def final_return(df, last=4):
    return float(df["eval_return"].values[-last:].mean())


def steps_to(df, thr):
    hit = df[df["eval_return"] >= thr]
    return float(hit["step"].iloc[0]) if len(hit) else np.nan


def curve(ax, rs, key):
    n = min(len(r["df"]) for r in rs)
    x = rs[0]["df"]["step"].values[:n]; y = np.stack([r["df"]["eval_return"].values[:n] for r in rs])
    m, s = y.mean(0), y.std(0)
    ax.plot(x, m, color=COLOR[key], label=f"{LABEL[key]} (n={len(rs)})")
    ax.fill_between(x, m - s, m + s, color=COLOR[key], alpha=0.15, linewidth=0)


def order(keys):
    return [k for k in SIZE_ORDER + ["pixels", "sac-32", "sac-64", "sac"] if k in keys]


@__import__("functools").lru_cache(None)
def latency_ms(path, kind):
    """Mean wall time of one policy step on 1 CPU thread (what a small robot computer would see)."""
    import torch; torch.set_num_threads(1)
    if kind == "sac":
        from stable_baselines3 import SAC
        m = SAC.load(path, device="cpu"); o = np.zeros(m.observation_space.shape, np.float32)
        f = lambda: m.predict(o, deterministic=True)
    else:
        from dreamer import load_agent
        agent, cfg = load_agent(path, "cpu"); agent.reset()
        o = np.zeros((3, 64, 64), np.uint8) if cfg.pixels else np.zeros(agent.obs_dim, np.float32)
        f = lambda: agent.act(o, False, explore=False)
    for _ in range(50): f()
    t = time.perf_counter()
    for _ in range(500): f()
    return (time.perf_counter() - t) / 500 * 1000


def ckpt(r):
    base = os.path.join(LOGDIR, r["meta"]["name"])
    for suffix in ["_final.pt", "_final.zip"]:
        if os.path.exists(base + suffix): return base + suffix
    return None


def fmt(m, s=None, d=0):
    if m is None or (isinstance(m, float) and np.isnan(m)): return "n/a"
    return f"{m:,.{d}f}" if s is None else f"{m:,.{d}f} ± {s:,.{d}f}"


# --------------------------------------------------------------------------- sections
def compression_and_efficiency(runs, env, out, md):
    g = group(runs, env)
    keys = [k for k in order(g) if k != "pixels"]
    if not any(k in SIZE_ORDER for k in keys):
        return
    thr = THRESH.get(env, np.inf)
    tag = env.split("-")[0]
    rows = []
    for k in keys:
        rs = g[k]
        fin = [final_return(r["df"]) for r in rs]; st = [steps_to(r["df"], thr) for r in rs]
        auc = [r["df"]["eval_return"].mean() for r in rs]
        p = rs[0]["meta"]["params"]
        lat = latency_ms(ckpt(rs[0]), "sac" if k.startswith("sac") else "dreamer") if ckpt(rs[0]) else np.nan
        rows.append(dict(key=k, n=len(rs), params=p["total"], world=p.get("world", np.nan),
                         actor=p.get("actor", np.nan), fin_m=np.mean(fin), fin_s=np.std(fin), fin=fin,
                         st=st, st_m=np.nanmean(st) if not np.all(np.isnan(st)) else np.nan,
                         reached=int(np.sum(~np.isnan(st))), auc_m=np.mean(auc), auc_s=np.std(auc),
                         wall=np.mean([r["meta"]["wall_time_s"] for r in rs]) / 60,
                         spu=np.mean([r["meta"].get("sec_per_update", np.nan) for r in rs]) * 1000, lat=lat))

    # Figure: learning curves | final return vs size | cost vs size
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for k in keys: curve(ax[0], g[k], k)
    ax[0].set(xlabel="Environment steps", ylabel="Eval return", title=f"Learning curves ({env})")
    ax[0].legend(fontsize=8)
    dr = [r for r in rows if not r["key"].startswith("sac")]
    x = [r["params"] for r in dr]
    ax[1].plot(x, [r["fin_m"] for r in dr], color=COLOR["base"], marker="o", markersize=8)
    for r in dr:
        ax[1].scatter([r["params"]] * len(r["fin"]), r["fin"], color=COLOR[r["key"]], s=18, alpha=0.7, zorder=3)
        ax[1].annotate(r["key"], (r["params"], r["fin_m"]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    sac = [r for r in rows if r["key"] == "sac"]
    if sac:
        ax[1].axhline(sac[0]["fin_m"], color=COLOR["sac"], linestyle="--", linewidth=1.5, label="SAC (mean)")
        ax[1].legend(fontsize=8)
    ax[1].set(xscale="log", xlabel="Dreamer parameters (log scale)", ylabel="Final return (last 4 evals)",
              title="Return vs model size (dots = seeds)")
    ax[2].plot(x, [r["spu"] for r in dr], color=COLOR["base"], marker="o", markersize=8, label="Train time per update (ms, training device)")
    if not all(np.isnan(r["lat"]) for r in dr):
        ax[2].plot(x, [r["lat"] for r in dr], color=COLOR["pixels"], marker="s", markersize=8,
                   label="Policy step on 1 CPU thread (ms)")
    ax[2].set(xscale="log", yscale="log", xlabel="Dreamer parameters (log scale)", ylabel="Milliseconds (log scale)",
              title="Compute cost vs model size"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"fig_compression_{tag}.png"), dpi=200); plt.close(fig)

    # Figure: sample efficiency
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, r in enumerate(rows):
        vals = np.array(r["st"], float); budget = g[r["key"]][0]["df"]["step"].max()
        shown = np.where(np.isnan(vals), budget * 1.05, vals)
        ax[0].bar(i, np.nanmean(vals) if r["reached"] else 0, color=COLOR[r["key"]], width=0.6)
        ax[0].scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), shown, color="#191919", s=14, zorder=3)
        ax[1].bar(i, r["auc_m"], yerr=r["auc_s"], color=COLOR[r["key"]], width=0.6, capsize=3)
    for a in ax:
        a.set_xticks(range(len(rows))); a.set_xticklabels([LABEL[r["key"]] for r in rows], rotation=20, fontsize=8)
    ax[0].set(ylabel="Env steps", title=f"Steps to first reach return ≥ {thr}\n(dots = seeds; dots above budget = never)")
    ax[1].set(ylabel="Mean eval return over training", title="Area under the learning curve (higher = more sample-efficient)")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"fig_sample_efficiency_{tag}.png"), dpi=200); plt.close(fig)

    md.append(f"\n## Compression and sample efficiency: {env}\n")
    md.append("| Agent | Seeds | Params (total / world model) | Final return | Seeds reaching ≥{} | Mean steps to ≥{} | AUC (mean return) | ms per update | Policy ms (1 CPU thread) | Wall min per run |".format(thr, thr))
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        world = f"{r['params']:,} / {r['world']:,.0f}" if not np.isnan(r["world"]) else f"{r['params']:,}"
        md.append(f"| {LABEL[r['key']]} | {r['n']} | {world} | {fmt(r['fin_m'], r['fin_s'])} | {r['reached']}/{r['n']} | "
                  f"{fmt(r['st_m'])} | {fmt(r['auc_m'], r['auc_s'])} | {fmt(r['spu'], d=1)} | {fmt(r['lat'], d=2)} | {fmt(r['wall'])} |")
    md.append(f"\nFigures: `fig_compression_{tag}.png`, `fig_sample_efficiency_{tag}.png`. "
              "Final return = mean of the last 4 evaluations; ± is the std over seeds.")


def robustness(logdir, out, md):
    path = os.path.join(logdir, "robustness.csv")
    if not os.path.exists(path): return
    df = pd.read_csv(path)
    kinds = [("mass", "Pole mass (× nominal)", "log"), ("noise", "Observation noise std", "symlog"),
             ("delay", "Action delay (steps)", "linear"), ("push", "Push force (N)", "linear")]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, (kind, xl, sc) in zip(ax, kinds):
        d = df[df.perturbation == kind]
        for key in order(set(d["size"])):
            s = d[d["size"] == key].groupby("level")["return"]; m, sd = s.mean(), s.std().fillna(0)
            a.plot(m.index, m.values, marker="o", markersize=5, color=COLOR[key], label=LABEL[key])
        a.set(xlabel=xl, ylabel="Mean return (seeds × 10 episodes)", title=kind.capitalize())
        if sc == "log": a.set_xscale("log", base=2)
        if sc == "symlog": a.set_xscale("symlog", linthresh=0.01)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_robustness.png"), dpi=200); plt.close(fig)
    md.append("\n## Robustness (InvertedPendulum-v4, mean return over seeds × 10 episodes)\n")
    piv = df.groupby(["perturbation", "level", "size"])["return"].mean().unstack("size")
    cols = order(piv.columns)
    md.append("| Perturbation | Level | " + " | ".join(LABEL[c] for c in cols) + " |")
    md.append("|---|---|" + "---|" * len(cols))
    for (kind, lv), row in piv.iterrows():
        md.append(f"| {kind} | {lv:g} | " + " | ".join(fmt(row[c]) for c in cols) + " |")
    # one-number summary: mean return across all perturbed settings
    pert = df[~(((df.perturbation == "mass") & (df.level == 1)) | ((df.perturbation != "mass") & (df.level == 0)))]
    summ = pert.groupby("size")["return"].mean()
    md.append("\nMean return over all perturbed settings: " +
              ", ".join(f"{LABEL[k]} {summ[k]:.0f}" for k in order(summ.index)) + ". Figure: `fig_robustness.png`.")


def imagination(logdir, out, md):
    path = os.path.join(logdir, "imagination.csv")
    if not os.path.exists(path): return
    df = pd.read_csv(path)
    if "env" in df.columns:
        df = df[df.env == "InvertedPendulum-v4"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for pix in [False, True]:
        d = df[df.pixels == pix]
        if d.empty: continue
        for key in order(set(d["size"])):
            k = "pixels" if pix else key
            s = d[d["size"] == key].groupby("k")["obs_mse"]; m = s.mean()
            ax[0 if not pix else 0].plot(m.index, m.values, color=COLOR[k], label=LABEL[k] + (" (image MSE)" if pix else ""))
    ax[0].set(yscale="log", xlabel="Imagination steps k (open loop, real actions)", ylabel="Prediction MSE (log scale)",
              title="World-model error vs imagination horizon"); ax[0].axvline(15, color="#666666", linestyle=":", linewidth=1)
    ax[0].text(15.5, ax[0].get_ylim()[0] * 1.3, "H=15 used for training", fontsize=7, color="#666666")
    ax[0].legend(fontsize=7)
    for key in order(set(df["size"])):
        s = df[(df["size"] == key) & (~df.pixels)].groupby("k")["reward_abs_err"].mean()
        if len(s): ax[1].plot(s.index, s.values, color=COLOR[key], label=LABEL[key])
    ax[1].set(xlabel="Imagination steps k", ylabel="|predicted − real reward|", title="Reward prediction error")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_imagination_error.png"), dpi=200); plt.close(fig)

    # example rollout of the base state model: real vs imagined state
    ex = sorted(glob.glob(os.path.join(logdir, "imagination_dreamer_InvertedPendulum-v4_H15_s*.npz")))
    if ex:
        z = np.load(ex[0]); names = ["cart position", "pole angle", "cart velocity", "pole angular velocity"]
        fig, ax = plt.subplots(1, 4, figsize=(15, 3))
        for i, a in enumerate(ax):
            a.plot(z["real"][:, i], color="#191919", label="real"); a.plot(z["imagined"][:, i], color=COLOR["base"], linestyle="--", label="imagined")
            a.set(title=names[i], xlabel="Imagination step")
        ax[0].legend(fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_imagination_example.png"), dpi=200); plt.close(fig)
    exp = sorted(glob.glob(os.path.join(logdir, "imagination_*pixels*.npz")))
    if exp:
        z = np.load(exp[0]); ks = [0, 4, 9, 19, 29, 49]
        ks = [k for k in ks if k < len(z["real"])]
        fig, ax = plt.subplots(2, len(ks), figsize=(1.6 * len(ks), 3.4), squeeze=False)
        for j, k in enumerate(ks):
            for i, key in enumerate(["real", "imagined"]):
                img = np.clip(z[key][k].transpose(1, 2, 0) + 0.5, 0, 1)
                ax[i, j].imshow(img); ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
            ax[0, j].set_title(f"k={k + 1}", fontsize=8)
        ax[0, 0].set_ylabel("real"); ax[1, 0].set_ylabel("imagined")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_imagination_pixels.png"), dpi=200); plt.close(fig)

    md.append("\n## Imagination diagnostics (open-loop prediction error, mean over seeds and 20 start points)\n")
    ks = [k for k in [1, 5, 15, 30, 50] if k in set(df.k)]
    md.append("| Model | " + " | ".join(f"obs MSE k={k}" for k in ks) + " | reward err k=15 |")
    md.append("|---|" + "---|" * (len(ks) + 1))
    for pix in [False, True]:
        for key in order(set(df[df.pixels == pix]["size"])):
            d = df[(df["size"] == key) & (df.pixels == pix)].groupby("k").mean(numeric_only=True)
            name = "Dreamer-pixels (image)" if pix else LABEL[key]
            md.append(f"| {name} | " + " | ".join(f"{d.loc[k, 'obs_mse']:.4f}" for k in ks) +
                      f" | {d.loc[15, 'reward_abs_err'] if 15 in d.index else float('nan'):.3f} |")
    md.append("\nFigures: `fig_imagination_error.png`, `fig_imagination_example.png`, `fig_imagination_pixels.png`.")


def pixels(runs, out, md):
    g = group(runs, "InvertedPendulum-v4")
    if "pixels" not in g: return
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for k in ["pixels", "base", "sac"]:
        if k in g: curve(ax, g[k], k)
    ax.set(xlabel="Environment steps", ylabel="Eval return", title="Learning from 64×64 pixels vs state vector")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_pixels.png"), dpi=200); plt.close(fig)
    rs = g["pixels"]; fin = [final_return(r["df"]) for r in rs]; st = [steps_to(r["df"], 950) for r in rs]
    md.append("\n## Learning from pixels (InvertedPendulum-v4, 64×64 RGB, CNN encoder/decoder)\n")
    md.append(f"- Seeds: {len(rs)}, params: {rs[0]['meta']['params']['total']:,}, steps: {rs[0]['meta']['steps']:,}")
    md.append(f"- Final return: {fmt(np.mean(fin), np.std(fin))} (per seed: {', '.join(f'{v:.0f}' for v in fin)})")
    md.append(f"- Steps to first reach ≥950: {', '.join('never' if np.isnan(v) else f'{v:,.0f}' for v in st)}")
    md.append(f"- Wall time per run: {np.mean([r['meta']['wall_time_s'] for r in rs]) / 60:.0f} min. Figure: `fig_pixels.png`.")


def threshold(runs, out, md):
    """Headline figure: does each model size solve each task? Share of seeds reaching the threshold, and best return per seed."""
    envs = [e for e in ["InvertedPendulum-v4", "Pendulum-v1"] if any(r["env"] == e for r in runs)]
    if not envs: return
    fig, ax = plt.subplots(1, len(envs), figsize=(6 * len(envs), 3.8), squeeze=False)
    md.append("\n## Capacity threshold: share of seeds that ever reach the task threshold\n")
    md.append("| Agent | Params | " + " | ".join(f"{e} (≥{THRESH[e]})" for e in envs) + " |")
    md.append("|---|---|" + "---|" * len(envs))
    table = defaultdict(dict)
    for a_, env in zip(ax[0], envs):
        g = group(runs, env)
        for k in order(g):
            if k == "pixels": continue
            rs = g[k]; best = [r["df"]["eval_return"].max() for r in rs]
            hit = np.mean([b >= THRESH[env] for b in best]); p = rs[0]["meta"]["params"]["total"]
            table[k]["params"] = p; table[k][env] = f"{int(round(hit * len(rs)))}/{len(rs)}"
            mk = "s" if k.startswith("sac") else "o"
            a_.scatter([p] * len(best), best, color=COLOR[k], marker=mk, s=28, alpha=0.8, label=LABEL[k], zorder=3)
        a_.axhline(THRESH[env], color="#666666", linestyle=":", linewidth=1)
        a_.set(xscale="log", xlabel="Parameters (log scale)", ylabel="Best eval return per seed",
               title=f"{env}: threshold {THRESH[env]} (dotted)")
        a_.legend(fontsize=7, loc="lower right")
    for k in order(table):
        md.append(f"| {LABEL[k]} | {table[k]['params']:,} | " + " | ".join(table[k].get(e, "n/a") for e in envs) + " |")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_threshold.png"), dpi=200); plt.close(fig)
    md.append("\nFigure: `fig_threshold.png` (one marker per seed: circles = Dreamer, squares = SAC).")


def horizon(logdir, out, md):
    """H=5 vs H=15 (base, InvertedPendulum): does a shorter imagination horizon make Dreamer more stable?"""
    rows = {}
    for h in [5, 15]:
        fs = sorted(f for f in glob.glob(os.path.join(logdir, f"dreamer_InvertedPendulum-v4_H{h}_s*.csv"))
                    if re.search(rf"_H{h}_s\d+\.csv$", f))
        fs = [f for f in fs if os.path.exists(f[:-4] + ".json")]
        if fs: rows[h] = [pd.read_csv(f) for f in fs]
    if 5 not in rows or 15 not in rows: return
    fig, ax = plt.subplots(figsize=(6, 3.8))
    md.append("\n## Imagination horizon: H=5 vs H=15 (Dreamer-base, InvertedPendulum-v4)\n")
    md.append("| Horizon | Seeds | Seeds reaching ≥950 | Mean steps to ≥950 | Share of evals ≥950 after 15k (per seed) | Final return |")
    md.append("|---|---|---|---|---|---|")
    for h, dfs in rows.items():
        key = "H5" if h == 5 else "base"
        n = min(len(d) for d in dfs); x = dfs[0]["step"].values[:n]; y = np.stack([d["eval_return"].values[:n] for d in dfs])
        ax.plot(x, y.mean(0), color=COLOR[key], label=f"H={h} (n={len(dfs)})")
        ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=COLOR[key], alpha=0.15, linewidth=0)
        st = [steps_to(d, 950) for d in dfs]; share = [(d[d.step > 15000].eval_return >= 950).mean() for d in dfs]
        fin = [final_return(d) for d in dfs]
        md.append(f"| H={h} | {len(dfs)} | {int(np.sum(~np.isnan(st)))}/{len(dfs)} | {fmt(np.nanmean(st)) if not np.all(np.isnan(st)) else 'n/a'} | "
                  f"{np.mean(share):.0%} ({', '.join(f'{v:.0%}' for v in share)}) | {fmt(np.mean(fin), np.std(fin))} |")
    ax.set(xlabel="Environment steps", ylabel="Eval return", title="Imagination horizon")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_horizon.png"), dpi=200); plt.close(fig)
    md.append("\nFigure: `fig_horizon.png`.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", default="runs"); p.add_argument("--out", default="results/extended")
    a = p.parse_args(); LOGDIR = a.logdir
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.logdir)
    md = ["# Extended results", "", "Generated by `analyze.py` from `runs/`. ± = standard deviation over seeds."]
    for env in sorted({r["env"] for r in runs}, key=lambda e: e != "InvertedPendulum-v4"):
        compression_and_efficiency(runs, env, a.out, md)
    threshold(runs, a.out, md)
    pixels(runs, a.out, md)
    horizon(a.logdir, a.out, md)
    robustness(a.logdir, a.out, md)
    imagination(a.logdir, a.out, md)
    open(os.path.join(a.out, "RESULTS.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md)); print("\nsaved figures and RESULTS.md to", a.out)
