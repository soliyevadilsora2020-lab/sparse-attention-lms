"""Welch and paired t-tests for full vs sparse (block 32) on synthetic data."""
import json
from scipy import stats
a = [json.loads(l)["auc"] for l in open("../results/results_full.jsonl")]
b = [json.loads(l)["auc"] for l in open("../results/results_sparse32.jsonl")]
w = stats.ttest_ind(b, a, equal_var=False); p = stats.ttest_rel(b, a)
out = {"auc_full": a, "auc_sparse32": b, "welch_p": w.pvalue, "paired_p": p.pvalue}
json.dump(out, open("../results/synthetic_stats.json", "w"), indent=1); print(out)
