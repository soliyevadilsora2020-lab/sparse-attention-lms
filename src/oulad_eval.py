"""Quality on OULAD BBB: 5-fold stratified cross-validation and a temporal
check (train on 2013J, test on 2014J).

Usage: python oulad_eval.py <variant> <protocol>
  variant  : full | sparse7 | baselines
  protocol : cv | temporal
Within every training part 20 % (stratified) is held out for early stopping
and for choosing the decision threshold (maximum F1); the test part is used
only once.  Transformer settings are identical to the synthetic experiment.
"""
import json, sys, time
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from models import HeteroTransformer

torch.set_num_threads(2)
Z = np.load("oulad_bbb.npz", allow_pickle=True)
TAB, SEQ, Y, PRES = Z["tab"], Z["seq"], Z["y"], Z["pres"]
N, L, C = SEQ.shape
# weekly sums (weeks starting at day -28) for the classical baselines
week = (np.arange(-23, 56) + 28) // 7
WEEKLY = np.log1p(np.stack([np.expm1(SEQ[:, week == w]).sum(1) for w in np.unique(week)], 1).reshape(N, -1))


def best_thr(p, t):
    g = np.linspace(0.05, 0.95, 91)
    return g[int(np.argmax([f1_score(t, p >= x) for x in g]))]


def scores(p_va, y_va, p_te, y_te):
    thr = best_thr(p_va, y_va)
    return {"auc": roc_auc_score(y_te, p_te), "f1": f1_score(y_te, p_te >= thr),
            "acc": accuracy_score(y_te, p_te >= thr)}


def transformer(attn, block, tr, va, te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    sc = StandardScaler().fit(TAB[tr])
    T = torch.tensor(sc.transform(TAB).astype(np.float32)); S = torch.tensor(SEQ); Yt = torch.tensor(Y)
    m = HeteroTransformer(TAB.shape[1], C, L, d=32, h=4, layers=2, attn=attn, block=block, drop=0.1)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)

    def pred(ix):
        m.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ix), 256):
                j = ix[i:i + 256]; out.append(torch.sigmoid(m(T[j], S[j])))
        return torch.cat(out).numpy()

    best, state, wait, t0 = -1, None, 0, time.perf_counter()
    for ep in range(20):
        m.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), 32):
            j = perm[i:i + 32]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(T[j], S[j]), Yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
        auc = roc_auc_score(Y[va], pred(va))
        if auc > best:
            best, wait, state = auc, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 5: break
    m.load_state_dict(state)
    r = scores(pred(va), Y[va], pred(te), Y[te])
    r.update({"epochs": ep + 1, "train_sec": time.perf_counter() - t0})
    return r


def baselines(tr, va, te, seed):
    out = {}
    for name, X in [("logreg_tab", TAB), ("logreg_tab_weekly", np.c_[TAB, WEEKLY]),
                    ("gboost_tab_weekly", np.c_[TAB, WEEKLY])]:
        Xs = StandardScaler().fit(X[tr]).transform(X)
        mdl = (HistGradientBoostingClassifier(random_state=seed) if name.startswith("gboost")
               else LogisticRegression(max_iter=3000))
        mdl.fit(Xs[tr], Y[tr])
        out[name] = scores(mdl.predict_proba(Xs[va])[:, 1], Y[va], mdl.predict_proba(Xs[te])[:, 1], Y[te])
    return out


def splits(protocol):
    if protocol == "cv":
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        for k, (trv, te) in enumerate(skf.split(np.zeros(N), Y)):
            tr, va = train_test_split(trv, test_size=0.2, stratify=Y[trv], random_state=k)
            yield k + 1, tr, va, te
    else:
        trv, te = np.where(PRES == "2013J")[0], np.where(PRES == "2014J")[0]
        tr, va = train_test_split(trv, test_size=0.2, stratify=Y[trv], random_state=0)
        for s in range(1, 6):
            yield s, tr, va, te


if __name__ == "__main__":
    v, protocol = sys.argv[1], sys.argv[2]
    f = open(f"oulad_{v}_{protocol}.jsonl", "w")
    for k, tr, va, te in splits(protocol):
        if v == "baselines":
            r = baselines(tr, va, te, k)
        else:
            r = transformer("full" if v == "full" else "sparse", 7, tr, va, te, k)
        r.update({"run": k, "variant": v, "protocol": protocol})
        f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r)[:260], flush=True)
