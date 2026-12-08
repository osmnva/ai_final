"""
Main experiment: cross-domain fault diagnosis on all transfer tasks.

    python run_experiments.py                       # simulator, all tasks, seeds 0 1 2
    python run_experiments.py --data pu --root /path/to/Paderborn   # real data
    python run_experiments.py --tasks A-B B-A --seeds 0 --methods source_only ddc

Each result line is appended to results/<out>.jsonl so the run can be resumed.
Models of seed 0 are saved to results/models/ for figures and edge export.
"""
import argparse
import json
import os
import time
import torch

from src.dataset import get_domain
from src.train import train, evaluate

p = argparse.ArgumentParser()
p.add_argument("--data", default="sim", choices=["sim", "pu"])
p.add_argument("--root", default=None, help="folder with the real Paderborn data")
p.add_argument("--tasks", nargs="+", default=["A-B", "B-A", "A-C", "C-A", "A-D", "D-A"])
p.add_argument("--methods", nargs="+", default=["source_only", "ddc", "lmmd", "dann", "oracle"])
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--lam", type=float, default=1.0)
p.add_argument("--kernel", default="rbf", choices=["rbf", "linear"])
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default="main")
args = p.parse_args()
torch.set_num_threads(args.threads)

os.makedirs("results/models", exist_ok=True)
out = f"results/{args.out}.jsonl"
done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l)
        done.add((r["task"], r["method"], r["seed"], r["lam"], r["kernel"]))

for seed in args.seeds:
    for task in args.tasks:
        s, t = task.split("-")
        src_tr, src_te = get_domain(s, args.data, args.root, seed=seed)
        tgt_tr, tgt_te = get_domain(t, args.data, args.root, seed=seed)
        for m in args.methods:
            if (task, m, seed, args.lam, args.kernel) in done:
                continue
            t0 = time.time()
            model, hist = train(m, src_tr, tgt_tr, src_te, tgt_te, epochs=args.epochs,
                                lam=args.lam, kernel=args.kernel, seed=seed, log=False)
            ev_t, ev_s = evaluate(model, tgt_te), evaluate(model, src_te)
            rec = dict(task=task, method=m, seed=seed, lam=args.lam, kernel=args.kernel,
                       tgt_acc=ev_t["acc"], tgt_f1=ev_t["f1"], tgt_cm=ev_t["cm"],
                       src_acc=ev_s["acc"], final_mmd=hist[-1]["mmd"], hist=hist,
                       time_s=round(time.time() - t0, 1))
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if seed == 0 and args.out.startswith("main"):
                torch.save(model.state_dict(), f"results/models/{task}_{m}.pt")
            print(f"seed={seed} {task} {m:12s} target={ev_t['acc']:.4f} source={ev_s['acc']:.4f} "
                  f"({rec['time_s']}s)", flush=True)
