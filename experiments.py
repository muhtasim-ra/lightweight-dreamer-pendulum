"""Run every experiment of the study with one command, several runs in parallel, resumable.

  python experiments.py --stage core      # compression sweep (4 sizes x 3 seeds) + SAC (3 seeds)   ~4-5 h on Kaggle 2xT4
  python experiments.py --stage extra     # pixels (3 seeds) + Pendulum-v1 swing-up (Dreamer, SAC)  ~4-5 h
  python experiments.py --stage eval      # robustness + imagination diagnostics + all figures       ~20-40 min
  python experiments.py --stage all       # everything above in order
  python experiments.py --stage core --dry   # just print the job list

A run is skipped if runs/<name>.json exists (written when the run finishes), so re-running after a
timeout or crash continues where it stopped. Logs go to runs/logs/<name>.txt.
"""
import argparse, os, subprocess, sys, time

SEEDS = [0, 1, 2]


def jobs(stage):
    J = []
    if stage in ("core", "all"):
        for size in ["base", "medium", "small", "tiny"]:
            for s in SEEDS:
                J.append(f"dreamer.py --size {size} --seed {s}")
        for s in SEEDS:
            J.append(f"sac_baseline.py --steps 30000 --eval_every 2500 --seed {s}")
    if stage in ("extra", "all"):
        for s in SEEDS:
            J.append(f"dreamer.py --pixels --steps 50000 --seed {s}")
        for s in SEEDS:
            J.append(f"dreamer.py --env Pendulum-v1 --steps 20000 --prefill 2000 --eval_every 1000 --seed {s}")
            J.append(f"sac_baseline.py --env Pendulum-v1 --steps 20000 --eval_every 1000 --seed {s}")
            J.append(f"dreamer.py --env Pendulum-v1 --size small --steps 20000 --prefill 2000 --eval_every 1000 --seed {s}")
    if stage == "fixes":
        P = "--env Pendulum-v1 --steps 20000 --prefill 2000 --eval_every 1000"
        # 1) swing-up size sweep to 5 seeds (small/base seeds 0-2 already exist from the extra stage)
        for size, seeds in [("tiny", range(5)), ("medium", range(5)), ("small", [3, 4]), ("base", [3, 4])]:
            for s in seeds:
                J.append(f"dreamer.py {P} --size {size} --seed {s}")
        # 2) InvertedPendulum medium and base to 5 seeds
        for size in ["medium", "base"]:
            for s in [3, 4]:
                J.append(f"dreamer.py --size {size} --seed {s}")
        # 3) horizon test: H=5 vs the default H=15 (base, 5 seeds)
        for s in range(5):
            J.append(f"dreamer.py --horizon 5 --seed {s}")
        for s in [3, 4]:
            J.append(f"sac_baseline.py --steps 30000 --eval_every 2500 --seed {s}")
            J.append(f"sac_baseline.py --env Pendulum-v1 --steps 20000 --eval_every 1000 --seed {s}")
    return J


def run_name(cmd):
    """The run name the script will use (sac_baseline.py names are mirrored here)."""
    args = cmd.split()
    if args[0] == "sac_baseline.py":
        env = args[args.index("--env") + 1] if "--env" in args else "InvertedPendulum-v4"
        net = f"_net{args[args.index('--net') + 1]}" if "--net" in args else ""
        return f"sac_{env}{net}_s{args[args.index('--seed') + 1]}"
    import dreamer
    cfg = dreamer.parse_cfg(args[1:])
    return dreamer.run_name(cfg)


def run_parallel(todo, parallel, logdir, gpus, max_hours):
    """Stop starting new runs after max_hours; stop unfinished runs at max_hours + 1 (Kaggle's 12 h limit)."""
    os.makedirs(os.path.join(logdir, "logs"), exist_ok=True)
    running, i, t_start = [], 0, time.time()
    while todo or running:
        hours = (time.time() - t_start) / 3600
        if todo and hours > max_hours:
            print(f"time budget reached: not starting {len(todo)} queued runs (re-run to continue)", flush=True); todo.clear()
        if running and hours > max_hours + 1:
            for proc, name, _ in running:
                proc.terminate(); print(f"stopped unfinished run {name} (its CSV is kept, no checkpoint)", flush=True)
            break
        while todo and len(running) < parallel:
            cmd, name = todo.pop(0)
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            if gpus:  # spread runs over the available GPUs
                env["CUDA_VISIBLE_DEVICES"] = str(gpus[i % len(gpus)]); i += 1
            log = open(os.path.join(logdir, "logs", name + ".txt"), "w")
            proc = subprocess.Popen([sys.executable, "-W", "ignore"] + cmd.split() + ["--logdir", logdir],
                                    stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((proc, name, time.time()))
            print(f"[{time.strftime('%H:%M:%S')}] start {name}", flush=True)
        time.sleep(10)
        for item in list(running):
            proc, name, t = item
            if proc.poll() is not None:
                running.remove(item)
                ok = "done" if proc.returncode == 0 else f"FAILED (code {proc.returncode}, see logs/{name}.txt)"
                print(f"[{time.strftime('%H:%M:%S')}] {ok} {name} after {(time.time() - t) / 60:.0f} min "
                      f"({len(todo)} queued, {len(running)} running)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["core", "extra", "fixes", "eval", "all"])
    p.add_argument("--parallel", type=int, default=4, help="runs at the same time")
    p.add_argument("--logdir", default="runs")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--max_hours", type=float, default=10.0, help="stop starting new runs after this many hours")
    a = p.parse_args()
    try:
        import torch; gpus = list(range(torch.cuda.device_count()))
    except ImportError:
        gpus = []
    todo = []
    for cmd in jobs(a.stage):
        name = run_name(cmd)
        if os.path.exists(os.path.join(a.logdir, name + ".json")):
            print("skip (finished)", name)
        else:
            todo.append((cmd, name))
    # longest jobs first so the parallel slots stay busy
    if a.stage != "fixes":  # the fixes stage keeps its priority order, so a time cut drops the least important runs
        todo.sort(key=lambda j: (0 if "--pixels" in j[0] else 1 if "dreamer" in j[0] and "Pendulum-v1" not in j[0] else 2))
    print(f"{len(todo)} runs to do on {len(gpus)} GPU(s), {a.parallel} at a time")
    for cmd, name in todo:
        print("  python", cmd)
    if a.dry:
        sys.exit()
    run_parallel(todo, a.parallel, a.logdir, gpus, a.max_hours)
    if a.stage in ("eval", "all"):
        for script in ["robustness.py", "imagination.py", "analyze.py"]:
            print(f"[{time.strftime('%H:%M:%S')}] {script}", flush=True)
            subprocess.run([sys.executable, "-W", "ignore", script, "--logdir", a.logdir], check=False)
