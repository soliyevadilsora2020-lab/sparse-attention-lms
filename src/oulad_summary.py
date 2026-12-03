import json, numpy as np
from scipy import stats
out = {}
for prot in ["cv", "temporal"]:
    rows = {}
    for v in ["full", "sparse7"]:
        rs = [json.loads(l) for l in open(f"oulad_{v}_{prot}.jsonl")]
        rows[v] = rs
    b = [json.loads(l) for l in open(f"oulad_baselines_{prot}.jsonl")]
    for k in ["logreg_tab", "logreg_tab_weekly", "gboost_tab_weekly"]:
        rows[k] = [r[k] for r in b]
    s = {}
    for k, rs in rows.items():
        s[k] = {m: [float(np.mean([r[m] for r in rs])), float(np.std([r[m] for r in rs], ddof=1))] for m in ["auc", "f1", "acc"]}
        if "epochs" in rs[0]:
            s[k]["epochs"] = float(np.mean([r["epochs"] for r in rs])); s[k]["train_sec"] = float(np.mean([r["train_sec"] for r in rs]))
    a = [r["auc"] for r in rows["sparse7"]]; f = [r["auc"] for r in rows["full"]]
    s["paired_sparse_minus_full"] = {"mean": float(np.mean(np.array(a) - np.array(f))), "p_paired_t": float(stats.ttest_rel(a, f).pvalue)}
    g = [r["auc"] for r in rows["gboost_tab_weekly"]]; l = [r["auc"] for r in rows["logreg_tab_weekly"]]
    s["paired_sparse_minus_gboost"] = {"mean": float(np.mean(np.array(a) - np.array(g))), "p_paired_t": float(stats.ttest_rel(a, g).pvalue)}
    s["paired_sparse_minus_logreg_weekly"] = {"mean": float(np.mean(np.array(a) - np.array(l))), "p_paired_t": float(stats.ttest_rel(a, l).pvalue)}
    s["per_run_auc"] = {k: [round(r["auc"], 4) for r in rs] for k, rs in rows.items()}
    out[prot] = s
json.dump(out, open("oulad_summary.json", "w"), indent=1)
for prot, s in out.items():
    print("==", prot)
    for k, v in s.items(): print(k, v)
