"""
Builds all figures and summary tables from results/*.jsonl.

    python make_figures.py
"""
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.signal import hilbert
from sklearn.manifold import TSNE

from src.simulator import DOMAINS, CLASSES, make_domain, char_freqs, FS
from src.dataset import get_domain
from src.models import Net
from src.train import predict

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})
TXT2 = "#666666"
COL = {"source_only": "#8c8c8c", "ddc": "#257de0", "lmmd": "#00b894", "dann": "#f47230", "oracle": "#6a4ce2"}
NAME = {"source_only": "Source-only (CNN)", "ddc": "DDC (MMD)", "lmmd": "DDC + class-cond. MMD (LMMD)",
        "dann": "DANN", "oracle": "Target oracle"}
CLS_COL = ["#257de0", "#f47230", "#00b894"]
METHODS = ["source_only", "ddc", "lmmd", "dann", "oracle"]
TASKS = ["A-B", "B-A", "A-C", "C-A", "A-D", "D-A"]


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += [json.loads(l) for l in open(f)]
    return rows


def agg(rows, task, method, key="tgt_acc", **flt):
    v = [r[key] for r in rows if r["task"] == task and r["method"] == method
         and all(r.get(k) == val for k, val in flt.items())]
    return (np.mean(v), np.std(v), len(v)) if v else (np.nan, np.nan, 0)


main = load("results/main_s*.jsonl")

# --------------------------------------------------------------- 1. signals
rng = np.random.default_rng(7)
fig, ax = plt.subplots(3, 2, figsize=(10, 6), sharex=True, sharey=True)
for j, d in enumerate("AB"):
    X, y = make_domain(d, n_per_class=5, seed=3)
    for c in range(3):
        x = X[y == c][0]
        t = np.arange(len(x)) / FS * 1000
        ax[c, j].plot(t, x, lw=0.6, color=CLS_COL[c])
        ax[c, j].set_title(f"{CLASSES[c]} - domain {d} ({DOMAINS[d]['rpm']} rpm)", fontsize=9, loc="left")
    ax[2, j].set_xlabel("time, ms")
for c in range(3):
    ax[c, 0].set_ylabel("acc., a.u.")
fig.suptitle("Simulated vibration segments (64 kHz, 4096 samples = 64 ms)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig("figures/fig1_signals.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for j, c in enumerate([1, 2]):
    for d, ls in zip("AB", ["-", "--"]):
        X, y = make_domain(d, n_per_class=12, seg_len=32768, seed=5)   # 0.5 s -> 2 Hz resolution
        env = np.abs(hilbert(X[y == c], axis=1))
        env -= env.mean(1, keepdims=True)
        spec = np.abs(np.fft.rfft(env, axis=1)).mean(0)
        f = np.fft.rfftfreq(X.shape[1], 1 / FS)
        m = f < 400
        ax[j].plot(f[m], spec[m] / spec[m].max(), ls, lw=1.2, color=COL["ddc"] if d == "A" else COL["dann"],
                   label=f"domain {d}, {DOMAINS[d]['rpm']} rpm")
        cf = char_freqs(DOMAINS[d]["rpm"] / 60)["BPFO" if c == 1 else "BPFI"]
        ax[j].axvline(cf, color=TXT2, lw=0.8, ls=":")
        ax[j].text(cf + 4, 0.95 if d == "A" else 0.85, f"{'BPFO' if c == 1 else 'BPFI'} ({d}) = {cf:.0f} Hz",
                   fontsize=8, color=TXT2, ha="left")
    ax[j].set_title(f"Envelope spectrum - {CLASSES[c]} (0.5 s records)", loc="left", fontsize=10)
    ax[j].set_xlabel("frequency, Hz")
    ax[j].legend(frameon=False, fontsize=8, loc="upper right")
ax[0].set_ylabel("normalized amplitude")
fig.tight_layout(); fig.savefig("figures/fig2_envelope_shift.png"); plt.close(fig)

# --------------------------------------------------------------- 2. main bars
fig, ax = plt.subplots(figsize=(11, 4))
w = 0.16
for k, m in enumerate(METHODS):
    mu = [agg(main, t, m)[0] * 100 for t in TASKS]
    sd = [agg(main, t, m)[1] * 100 for t in TASKS]
    x = np.arange(len(TASKS)) + (k - 2) * (w + 0.012)
    ax.bar(x, mu, w, yerr=sd, color=COL[m], label=NAME[m], error_kw=dict(lw=0.8, capsize=2, ecolor="#444"))
ax.set_xticks(np.arange(len(TASKS)))
ax.set_xticklabels([f"{t.replace('-', '→')}\n{DOMAINS[t[0]]['code']}→{DOMAINS[t[2]]['code']}" for t in TASKS], fontsize=8)
ax.set_ylabel("target-domain accuracy, %"); ax.set_ylim(0, 105)
ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout(); fig.savefig("figures/fig3_main_accuracy.png"); plt.close(fig)

# --------------------------------------------------------------- 3. learning curves
fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for j, task in enumerate(["A-B", "B-A"]):
    for m in ["source_only", "ddc", "lmmd", "dann"]:
        H = [r["hist"] for r in main if r["task"] == task and r["method"] == m]
        if not H: continue
        acc = np.mean([[h["tgt_acc"] for h in hh] for hh in H], 0) * 100
        mm = np.mean([[h["mmd"] for h in hh] for hh in H], 0)
        ep = np.arange(1, len(acc) + 1)
        ax[0, j].plot(ep, acc, lw=2, color=COL[m], label=NAME[m])
        ax[1, j].plot(ep, mm, lw=2, color=COL[m], label=NAME[m])
    ax[0, j].set_title(f"Task {task.replace('-', '→')}: target accuracy (mean of seeds)", loc="left", fontsize=10)
    ax[1, j].set_title(f"Task {task.replace('-', '→')}: MMD between source and target features", loc="left", fontsize=10)
    ax[1, j].set_xlabel("epoch")
ax[0, 0].set_ylabel("accuracy, %"); ax[1, 0].set_ylabel("MMD² (Gaussian)")
ax[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig4_learning_curves.png"); plt.close(fig)

# --------------------------------------------------------------- 4. confusion matrices
fig, ax = plt.subplots(2, 3, figsize=(10, 6.2))
short = ["H", "OR", "IR"]
for i, task in enumerate(["A-B", "B-A"]):
    for j, m in enumerate(["source_only", "ddc", "lmmd"]):
        r = [r for r in main if r["task"] == task and r["method"] == m and r["seed"] == 0]
        if not r: continue
        cm = np.array(r[0]["tgt_cm"]); cmn = cm / cm.sum(1, keepdims=True)
        ax[i, j].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for a in range(3):
            for b in range(3):
                ax[i, j].text(b, a, f"{cmn[a, b] * 100:.0f}%", ha="center", va="center",
                              color="white" if cmn[a, b] > 0.6 else "#191919", fontsize=9)
        ax[i, j].set_xticks(range(3)); ax[i, j].set_xticklabels(short)
        ax[i, j].set_yticks(range(3)); ax[i, j].set_yticklabels(short)
        ax[i, j].grid(False)
        ax[i, j].set_title(f"{task.replace('-', '→')} | {NAME[m]}\nacc = {r[0]['tgt_acc'] * 100:.1f}%", fontsize=9)
        if j == 0: ax[i, j].set_ylabel("true class")
        if i == 1: ax[i, j].set_xlabel("predicted class")
fig.tight_layout(); fig.savefig("figures/fig5_confusion.png"); plt.close(fig)

# --------------------------------------------------------------- 5. t-SNE
torch.set_num_threads(2)
for task in ["A-B", "B-A"]:
    s, t = task.split("-")
    _, src_te = get_domain(s); _, tgt_te = get_domain(t)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for j, m in enumerate(["source_only", "ddc", "lmmd"]):
        f = f"results/models/{task}_{m}.pt"
        if not os.path.exists(f): continue
        net = Net(); net.load_state_dict(torch.load(f))
        ys, _, zs = predict(net, src_te); yt, _, zt = predict(net, tgt_te)
        idx_s = np.random.default_rng(0).choice(len(ys), 450, replace=False)
        idx_t = np.random.default_rng(1).choice(len(yt), 450, replace=False)
        Z = np.vstack([zs[idx_s].numpy(), zt[idx_t].numpy()])
        E = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
        n = len(idx_s)
        for c in range(3):
            a = ys[idx_s] == c; b = yt[idx_t] == c
            ax[j].scatter(E[:n][a, 0], E[:n][a, 1], s=10, marker="o", color=CLS_COL[c], alpha=0.7,
                          edgecolors="white", linewidths=0.3, label=f"{CLASSES[c]} - source {s}")
            ax[j].scatter(E[n:][b, 0], E[n:][b, 1], s=16, marker="x", color=CLS_COL[c], alpha=0.8,
                          linewidths=0.9, label=f"{CLASSES[c]} - target {t}")
        ax[j].set_title(NAME[m], fontsize=10, loc="left"); ax[j].set_xticks([]); ax[j].set_yticks([])
    ax[0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(f"t-SNE of adaptation-layer features, task {task.replace('-', '→')} (o = source, x = target)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"figures/fig6_tsne_{task}.png"); plt.close(fig)

# --------------------------------------------------------------- 6. ablation
abl = load("results/ablation_lambda.jsonl") + [r for r in main if r["method"] in ("ddc", "lmmd")]
if os.path.exists("results/ablation_lambda.jsonl"):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    lams = [0.1, 0.3, 1.0, 3.0, 10.0]
    for j, task in enumerate(["A-B", "B-A"]):
        so = agg(main, task, "source_only")[0] * 100
        ax[j].axhline(so, color=COL["source_only"], ls="--", lw=1.2, label="Source-only")
        for m in ["ddc", "lmmd"]:
            mu = np.array([agg(abl, task, m, lam=l)[0] * 100 for l in lams])
            sd = np.array([agg(abl, task, m, lam=l)[1] * 100 for l in lams])
            ax[j].plot(lams, mu, "-o", lw=2, ms=6, color=COL[m], label=NAME[m])
            ax[j].fill_between(lams, mu - sd, mu + sd, color=COL[m], alpha=0.15, lw=0)
        ax[j].set_xscale("log"); ax[j].set_xlabel("λ (weight of the MMD loss)")
        ax[j].set_title(f"Task {task.replace('-', '→')}", loc="left", fontsize=10)
    ax[0].set_ylabel("target accuracy, %"); ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figures/fig7_lambda_ablation.png"); plt.close(fig)

# --------------------------------------------------------------- tables
lines = ["| Task | " + " | ".join(NAME[m] for m in METHODS) + " | TE DDC | TE LMMD | TE DANN |",
         "|" + "---|" * (len(METHODS) + 4)]
summary = {}
for t in TASKS:
    a = {m: agg(main, t, m) for m in METHODS}
    so, orc = a["source_only"][0], a["oracle"][0]
    te = {m: (a[m][0] - so) / (orc - so) * 100 if orc - so > 0.02 else np.nan for m in ["ddc", "lmmd", "dann"]}
    summary[t] = dict({m: dict(mean=a[m][0], std=a[m][1], n=a[m][2]) for m in METHODS},
                      TE={k: v for k, v in te.items()},
                      src_acc={m: agg(main, t, m, key="src_acc")[0] for m in METHODS})
    cell = lambda m: f"{a[m][0] * 100:.1f} ± {a[m][1] * 100:.1f}"
    fte = lambda v: "n/a" if np.isnan(v) else f"{v:.0f}%"
    lines.append(f"| {t.replace('-', '→')} | " + " | ".join(cell(m) for m in METHODS) +
                 f" | {fte(te['ddc'])} | {fte(te['lmmd'])} | {fte(te['dann'])} |")
avg = {m: np.mean([summary[t][m]["mean"] for t in TASKS]) for m in METHODS}
lines.append("| **Average** | " + " | ".join(f"**{avg[m] * 100:.1f}**" for m in METHODS) + " | | | |")
summary["average"] = avg
if os.path.exists("results/ablation_kernel.jsonl"):
    kr = load("results/ablation_kernel.jsonl")
    lines += ["", "Kernel ablation (DDC, λ = 1):", "", "| Task | linear MMD (orig. DDC) | multi-kernel Gaussian MMD |", "|---|---|---|"]
    summary["kernel"] = {}
    for t in ["A-B", "B-A"]:
        l, g = agg(kr, t, "ddc"), agg(main, t, "ddc")
        summary["kernel"][t] = dict(linear=l[:2], rbf=g[:2])
        lines.append(f"| {t.replace('-', '→')} | {l[0] * 100:.1f} ± {l[1] * 100:.1f} | {g[0] * 100:.1f} ± {g[1] * 100:.1f} |")
if os.path.exists("results/ablation_lambda.jsonl"):
    lines += ["", "λ ablation (target accuracy, %, mean of 3 seeds):", "", "| Task | Method | " +
              " | ".join(f"λ={l}" for l in [0.1, 0.3, 1.0, 3.0, 10.0]) + " |", "|---|---|" + "---|" * 5]
    for t in ["A-B", "B-A"]:
        for m in ["ddc", "lmmd"]:
            lines.append(f"| {t.replace('-', '→')} | {m.upper()} | " +
                         " | ".join(f"{agg(abl, t, m, lam=l)[0] * 100:.1f}" for l in [0.1, 0.3, 1.0, 3.0, 10.0]) + " |")
open("results/summary.md", "w").write("\n".join(lines) + "\n")
json.dump(summary, open("results/summary.json", "w"), indent=2, default=float)
print("\n".join(lines))
