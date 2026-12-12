"""Modele final du rapport (sans groupes de simulation) : lgbm_ref (3 graines) et regression logistique avec les
2 features de stacking, lgbm_lent (3 graines) sans stacking, appris sur les lignes actives a 7 jours ; moyenne des
probabilites, seuil = probabilite moyenne sur le test.
usage (depuis la racine du repo, apres python nogroups/build.py nogroups) : python nogroups/final_model.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du repo, pour importer src/
import pickle, numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from src.stacking import stage1_features

d = pickle.load(open("data_nogroups.pkl", "rb"))
X10, y10, T10, users10, A7, X8 = d["X10"], d["y10"], d["T10"], d["users10"], d["A7"], d["X8_test"]

def lgbm_ref(s): return LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.03, min_child_samples=50, subsample=0.9, subsample_freq=1, colsample_bytree=0.9, random_state=s, n_jobs=-1, verbose=-1)
def lgbm_lent(s): return LGBMClassifier(n_estimators=700, num_leaves=15, learning_rate=0.01, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, random_state=s, n_jobs=-1, verbose=-1)
def logreg(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))

S10, S8 = stage1_features(X10, T10, X8, groups=users10)
XS10, XS8 = np.hstack([X10.to_numpy(), S10]), np.hstack([X8.to_numpy(), S8])
Xn10, Xn8 = X10.to_numpy(), X8.to_numpy()

p = np.mean([
    np.mean([lgbm_ref(s).fit(XS10[A7], y10[A7]).predict_proba(XS8)[:, 1] for s in range(3)], 0),
    logreg().fit(XS10[A7], y10[A7]).predict_proba(XS8)[:, 1],
    np.mean([lgbm_lent(s).fit(Xn10[A7], y10[A7]).predict_proba(Xn8)[:, 1] for s in range(3)], 0),
], axis=0)

seuil = p.mean()
pred = pd.Series((p >= seuil).astype(int), index=X8.index)
ids = d["all_ids"]
sub = pd.DataFrame({"id": ids, "target": pred.reindex(ids.astype(str) if pred.index.dtype == object else ids, fill_value=0).values})
sub.to_csv("results/predictions_test_famille1.csv", index=False)
print(f"seuil {seuil:.4f} | {(p >= seuil).mean():.1%} des utilisateurs du test signalés")
