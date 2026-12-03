"""Train/evaluate full vs sparse attention and classical baselines.

Usage: python train_eval.py <variant> ; variant in
  full | sparse16 | sparse32 | sparse64 | baselines
Data: synthetic, n = 3000, generated once (seed 0); stratified split
60/20/20.  Model seeds 1..5.  Early stopping on validation ROC-AUC
(patience 5, max 20 epochs).  Decision threshold chosen on validation to
maximise F1 and then applied to the test set.
"""
import json, sys, time
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from data import generate, weekly_aggregates
from models import HeteroTransformer

torch.set_num_threads(1)
tab, seq, y = generate(3000, seed=0)
idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=0)
tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=0)
sc = StandardScaler().fit(tab[tr])
tab_s = sc.transform(tab).astype(np.float32)
seq_s = np.log1p(seq).astype(np.float32)


def best_thr(p, t):
    grid = np.linspace(0.05, 0.95, 91)
    return grid[int(np.argmax([f1_score(t, p >= g) for g in grid]))]


def metrics(p_va, p_te):
    thr = best_thr(p_va, y[va])
    return {"auc": roc_auc_score(y[te], p_te), "f1": f1_score(y[te], p_te >= thr),
            "acc": accuracy_score(y[te], p_te >= thr)}


def run_transformer(attn, block, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = HeteroTransformer(6, 3, seq.shape[1], d=32, h=4, layers=2, attn=attn, block=block, drop=0.1)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    T, S, Y = map(torch.tensor, (tab_s, seq_s, y))

    def predict(ix):
        m.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ix), 128):
                j = ix[i:i + 128]; out.append(torch.sigmoid(m(T[j], S[j])))
        return torch.cat(out).numpy()

    best, best_state, wait, ep_times = -1, None, 0, []
    for ep in range(20):
        m.train(); perm = np.random.permutation(tr); t0 = time.perf_counter()
        for i in range(0, len(perm), 32):
            j = perm[i:i + 32]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(T[j], S[j]), Y[j])
            opt.zero_grad(); loss.backward(); opt.step()
        ep_times.append(time.perf_counter() - t0)
        auc = roc_auc_score(y[va], predict(va))
        if auc > best:
            best, wait = auc, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 5: break
    m.load_state_dict(best_state)
    r = metrics(predict(va), predict(te))
    r.update({"epochs": ep + 1, "sec_per_epoch": float(np.mean(ep_times)),
              "params": sum(p.numel() for p in m.parameters())})
    return r


def run_baselines(seed):
    agg = np.log1p(weekly_aggregates(seq))
    Xa = StandardScaler().fit(np.c_[tab, agg][tr]).transform(np.c_[tab, agg])
    out = {}
    lr = LogisticRegression(max_iter=2000).fit(tab_s[tr], y[tr])
    out["logreg_tab"] = metrics(lr.predict_proba(tab_s[va])[:, 1], lr.predict_proba(tab_s[te])[:, 1])
    lr2 = LogisticRegression(max_iter=2000).fit(Xa[tr], y[tr])
    out["logreg_tab_weekly"] = metrics(lr2.predict_proba(Xa[va])[:, 1], lr2.predict_proba(Xa[te])[:, 1])
    gb = HistGradientBoostingClassifier(random_state=seed).fit(Xa[tr], y[tr])
    out["gboost_tab_weekly"] = metrics(gb.predict_proba(Xa[va])[:, 1], gb.predict_proba(Xa[te])[:, 1])
    return out


if __name__ == "__main__":
    v = sys.argv[1]
    f = open(f"results_{v}.jsonl", "w")
    for seed in range(1, 6):
        if v == "baselines":
            r = run_baselines(seed)
        else:
            attn = "full" if v == "full" else "sparse"
            block = 32 if v == "full" else int(v.replace("sparse", ""))
            r = run_transformer(attn, block, seed)
        r["seed"] = seed; r["variant"] = v
        f.write(json.dumps(r) + "\n"); f.flush(); print(r, flush=True)
