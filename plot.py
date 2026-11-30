"""Plot learning curves (mean +/- std over seeds) from runs/*.csv.
  python plot.py                         # all runs
  python plot.py --match H15 sac         # only files whose names contain these tags
"""
import argparse, glob, os, re
from collections import defaultdict
import numpy as np, pandas as pd, matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="runs"); p.add_argument("--match", nargs="*", default=[])
p.add_argument("--out", default="learning_curves.png")
a = p.parse_args()
groups = defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.logdir, "*.csv"))):
    name = re.sub(r"_s\d+\.csv$", "", os.path.basename(f))     # group seeds together
    if a.match and not any(m in name for m in a.match): continue
    groups[name].append(pd.read_csv(f))
plt.figure(figsize=(7, 4.5))
for name, dfs in groups.items():
    n = min(len(d) for d in dfs)
    steps = dfs[0]["step"].values[:n]; ys = np.stack([d["eval_return"].values[:n] for d in dfs])
    m, s = ys.mean(0), ys.std(0)
    plt.plot(steps, m, label=f"{name} (n={len(dfs)})"); plt.fill_between(steps, m - s, m + s, alpha=0.2)
plt.xlabel("Environment steps"); plt.ylabel("Eval episode return"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(a.out, dpi=150); print("saved", a.out)
