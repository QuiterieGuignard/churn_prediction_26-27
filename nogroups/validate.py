"""Validation temporelle (walk-forward) du modele final (etape 10) : 6 coupures notees, entrainement sur les seules
coupures anterieures, StratifiedGroupKFold(5) par utilisateur dans la coupure, BA sur les lignes actives a 7 jours,
seuil = probabilite moyenne. usage (depuis la racine du repo) : python nogroups/validate.py MODE SPLIT_SEED [N_SEEDS] ; ecrit results/val_<mode>_<split>.csv"""
import sys, time, pickle, json
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

MODE, RS = sys.argv[1], int(sys.argv[2]); NSEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
d = pickle.load(open(f"data_{MODE}.pkl", "rb"))
X, y, YS, T, users, cut, A7 = d["X10"].to_numpy(np.float32), d["y10"], d["YS10"], d["T10"].to_numpy(), d["users10"], d["cut10"], d["A7"]
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

REG = LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, min_child_samples=50, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, random_state=0, n_jobs=-1, verbose=-1)
def lgbm_ref(s): return LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.03, min_child_samples=50, subsample=0.9,
                                       subsample_freq=1, colsample_bytree=0.9, random_state=s, n_jobs=-1, verbose=-1)
def lgbm_lent(s): return LGBMClassifier(n_estimators=700, num_leaves=15, learning_rate=0.01, min_child_samples=100, subsample=0.8,
                                        subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, random_state=s, n_jobs=-1, verbose=-1)
def logreg(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
def douce(m): return LGBMRegressor(**dict(m.get_params(), objective="cross_entropy"))

def stage1(Xtr, Ttr, gtr, Xva):
    S, Sv = np.zeros((len(Xtr), Ttr.shape[1])), np.zeros((len(Xva), Ttr.shape[1]))
    for j in range(Ttr.shape[1]):
        for a, b in GroupKFold(3).split(Xtr, groups=gtr):
            S[b, j] = clone(REG).fit(Xtr[a], Ttr[a, j]).predict(Xtr[b])
        Sv[:, j] = clone(REG).fit(Xtr, Ttr[:, j]).predict(Xva)
    return S, Sv

def fit_predict(tr, va):
    S, Sv = stage1(X[tr], T[tr], users[tr], X[va])
    XS, XSv, Xt, Xv = np.hstack([X[tr], S]), np.hstack([X[va], Sv]), X[tr], X[va]
    yt, ys, a = y[tr], YS[tr], A7[tr]
    P = {}
    P["actifs_lgbm_ref"] = np.mean([lgbm_ref(s).fit(XS[a], yt[a]).predict_proba(XSv)[:, 1] for s in range(NSEED)], 0)
    P["actifs_logreg"] = logreg().fit(XS[a], yt[a]).predict_proba(XSv)[:, 1]
    P["actifs_lgbm_lent"] = np.mean([lgbm_lent(s).fit(Xt[a], yt[a]).predict_proba(Xv)[:, 1] for s in range(NSEED)], 0)
    P["douce_lgbm_ref"] = np.mean([douce(lgbm_ref(s)).fit(XS, ys).predict(XSv) for s in range(NSEED)], 0)
    XX = np.vstack([XS, XS]); yy = np.r_[np.ones(len(ys)), np.zeros(len(ys))]; ww = np.r_[ys, 1 - ys]
    P["douce_logreg"] = logreg().fit(XX, yy, logisticregression__sample_weight=ww).predict_proba(XSv)[:, 1]
    del XX
    P["douce_lgbm_lent"] = np.mean([douce(lgbm_lent(s)).fit(Xt, ys).predict(Xv) for s in range(NSEED)], 0)
    return P

SCORED = pd.to_datetime(["2018-10-30", "2018-10-31", "2018-11-02", "2018-11-05", "2018-11-08", "2018-11-10"]).to_numpy()
rows = []
for c in SCORED:
    vmask = cut == c
    vidx = np.where(vmask)[0]
    P = {}
    for _, f in StratifiedGroupKFold(5, shuffle=True, random_state=RS).split(vidx, y[vidx], groups=users[vidx]):
        va = vidx[f]
        tr = np.where((cut < c) & ~np.isin(users, users[va]))[0]
        p = fit_predict(tr, va)
        for k, v in p.items():
            P.setdefault(k, np.zeros(len(y)))[va] = v
    ev = vidx[A7[vidx]]
    fam1 = np.mean([P[k] for k in P if k.startswith("actifs")], 0); fam2 = np.mean([P[k] for k in P if k.startswith("douce")], 0)
    res = {"cutoff": str(pd.Timestamp(c).date()), "split": RS, "n": len(ev), "n_pos": int(y[ev].sum())}
    for name, p in [("famille1", fam1), ("famille2", fam2), ("melange", (fam1 + fam2) / 2)]:
        pe = p[ev]
        res[f"ba_{name}"] = balanced_accuracy_score(y[ev], pe >= pe.mean())
        res[f"auc_{name}"] = roc_auc_score(y[ev], pe)
    rows.append(res); log(res)
    pd.DataFrame(rows).to_csv(f"results/val_{MODE}_{RS}.csv", index=False)
log("fini")
