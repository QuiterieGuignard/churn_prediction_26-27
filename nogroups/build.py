"""Construit la population complete (section 18-19) avec ou sans groupes de simulation.
usage (depuis la racine du repo) : python nogroups/build.py groups|nogroups"""
import sys, os, time, pickle, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du repo, pour importer src/
MODE = sys.argv[1]
import src.mech_features as MF, src.intensity_features as IF, src.stacking as ST, src.population as PO

if MODE == "nogroups":
    # tout le monde dans le meme groupe : P(Cancel | page, niveau) seulement, aucune info tiree du compteur sessionId
    def const_group(df, cutoff):
        u = pd.Index(df["userId"].unique())
        return pd.DataFrame({"grp": 3, "grp_gap": np.nan}, index=u)
    def const_run(df, cutoff):
        return pd.Series(1, index=pd.Index(df["userId"].unique()), name="run_rapide")
    for mod in (MF, IF, ST, PO):
        if hasattr(mod, "assign_group"): mod.assign_group = const_group
        if hasattr(mod, "assign_run"): mod.assign_run = const_run

from src.mech_features import prepare
from src.intensity_features import build_train_set_full, build_test_set_full
from src.stacking import stage1_targets, future_intensity
from src.population import test_history_rows

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
D = "data/"
COLS_M = ["userId", "time", "registration", "page", "level", "gender", "sessionId", "length", "artist", "ts", "itemInSession"]
train_m = pd.concat([pd.read_parquet(f, columns=COLS_M) for f in [D + "train.parquet"]], ignore_index=True)
for col in ["page", "level", "gender", "artist"]:
    train_m[col] = train_m[col].astype("category")
train_m = prepare(train_m)
test_m = pd.read_parquet(D + "test.parquet", columns=COLS_M + ["auth"])
log("donnees", train_m.shape, test_m.shape, train_m.dtypes.to_dict())

CUTOFFS_M = sorted(set(pd.date_range("2018-10-21", "2018-11-10", freq="3D")) | {pd.Timestamp("2018-11-10")})
CUTOFFS_S = sorted(set(CUTOFFS_M) | {pd.Timestamp("2018-10-31")})
MECH_KW = dict(grouping="line", windows=(50, 20, 7, 3), smooth=True)

X6, y6, cut6 = build_train_set_full(train_m, CUTOFFS_S, **MECH_KW); log("X6", X6.shape)
X8_test = build_test_set_full(train_m, test_m, X6.columns, probs="train", **MECH_KW); log("X8_test", X8_test.shape)
T7 = stage1_targets(train_m, X6, cut6); log("T7")
XT, TT, usersT = test_history_rows(train_m, test_m, CUTOFFS_S, X6.columns, **MECH_KW); log("XT", XT.shape)

def actifs(events, users, cutoffs, jours=7):
    out = np.zeros(len(users), dtype=bool)
    for c in pd.unique(cutoffs):
        m = cutoffs == c
        vus = events.loc[(events["time"] >= c) & (events["time"] < c + pd.Timedelta(days=jours)), "userId"].astype(str).unique()
        out[m] = np.isin(users[m], vus)
    return out

users6 = X6.index.to_numpy()
cutT = pd.to_datetime("2018" + XT.index.str.split("_t").str[1], format="%Y%m%d").to_numpy()
A7 = np.r_[actifs(train_m, users6.astype(str), cut6.to_numpy()), actifs(test_m, usersT.astype(str), cutT)]
H6 = pd.concat([future_intensity(train_m, c).reindex(X6.index[(cut6 == c).to_numpy()])["haz"].fillna(0) for c in pd.unique(cut6)])
assert (H6.index == X6.index).all()
H10 = np.r_[H6.to_numpy(), np.expm1(TT["fut_haz"].to_numpy()) / 1000 * 10]
X10 = pd.concat([X6, XT]); y10 = np.r_[y6.to_numpy(), np.zeros(len(XT), int)]
YS10 = np.where(y10 == 1, 1.0, 1 - np.exp(-H10))
T10 = pd.concat([T7, TT]); users10 = np.r_[users6.astype(str), usersT.astype(str)]
cut10 = np.r_[cut6.to_numpy(), cutT]
drop = [c for c in X10.columns if c.startswith("grp") or c.startswith("run_")]
log("colonnes groupe :", drop)
if MODE == "nogroups":
    X10, X8_test = X10.drop(columns=drop), X8_test.drop(columns=drop)
log("final", X10.shape, f"churn {y10.mean():.4f} actifs7 {A7.mean():.3f} cible douce nc {YS10[y10==0].mean():.4f}")
pickle.dump(dict(X10=X10, y10=y10, YS10=YS10, T10=T10, users10=users10, cut10=cut10, A7=A7, X8_test=X8_test,
                 all_ids=test_m["userId"].unique()), open(f"data_{MODE}.pkl", "wb"))
log("ok")
