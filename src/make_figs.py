"""Figure 1 (memory and time vs sequence length) and summary tables."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 10})
mem = json.load(open("results_memory.json"))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
for attn, mk, ls, lab in [("full", "o", "-", "Full attention"), ("sparse", "s", "--", "Sparse attention")]:
    r = sorted([m for m in mem if m["attn"] == attn], key=lambda m: m["L"])
    L = [m["L"] for m in r]
    ax[0].plot(L, [m["mem_mb"] for m in r], ls, marker=mk, color="black", mfc="white", label=lab)
    ax[1].plot(L, [m["time_s"] * 1000 for m in r], ls, marker=mk, color="black", mfc="white", label=lab)
for a, yl, t in [(ax[0], "Additional memory, MB", "a"), (ax[1], "Time per step, ms", "b")]:
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("Sequence length, steps")
    a.set_ylabel(yl); a.set_xticks([256, 512, 1024, 2048, 4096]); a.set_xticklabels(["256", "512", "1024", "2048", "4096"])
    a.grid(True, which="major", lw=0.3, color="0.7"); a.set_title(f"({t})", fontsize=10)
ax[0].legend(frameon=False, fontsize=8, loc="upper left")
ax[0].annotate("full attention:\nout of memory\n(8 GB) at 4096", xy=(4096, 600), xytext=(2900, 48),
               fontsize=7, ha="center")
fig.tight_layout(); fig.savefig("fig1.jpg", dpi=600, pil_kwargs={"quality": 95}); fig.savefig("fig1.png", dpi=200)

summ = {}
for v in ["full", "sparse16", "sparse32", "sparse64"]:
    try:
        rs = [json.loads(l) for l in open(f"results_{v}.jsonl")]
    except FileNotFoundError:
        continue
    if not rs:
        continue
    summ[v] = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0)
               for k in ["auc", "f1", "acc", "sec_per_epoch", "epochs"]}
    summ[v]["n"] = len(rs); summ[v]["params"] = rs[0]["params"]
b = json.loads(open("results_baselines.jsonl").readline())
for k in ["logreg_tab", "logreg_tab_weekly", "gboost_tab_weekly"]:
    summ[k] = {m: (b[k][m], 0.0) for m in ["auc", "f1", "acc"]}
json.dump(summ, open("summary.json", "w"), indent=1)
for k, v in summ.items():
    print(k, {m: (round(x[0], 4), round(x[1], 4)) if isinstance(x, tuple) else x for m, x in v.items()})
