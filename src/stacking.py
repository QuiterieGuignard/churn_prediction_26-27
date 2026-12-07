"""Stacking "activite future" : deux regresseurs predisent l'intensite FUTURE de chaque utilisateur sur les
10 jours qui suivent la coupure, et leurs predictions deviennent des features des classifieurs.

Cibles (connues pour les coupures d'entrainement, pas pour le test) :
  - fut_haz = log1p( somme des P(Cancel | page, niveau, simulation) des visites futures / jours d'exposition x 1000 )
  - fut_act = log1p( nombre d'evenements futurs / jours d'exposition )
  exposition = jusqu'au churn (ou 10 jours), au moins 1 jour ; pages Cancel / Cancellation Confirmation exclues.
Les predictions des lignes d'entrainement sont faites hors echantillon (GroupKFold par utilisateur), comme
celles du test.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from src.mech_features import assign_group, transition_probs, PRED_PAGES

REG = LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, min_child_samples=50, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, random_state=0, n_jobs=-1, verbose=-1)


def future_intensity(df, cutoff, horizon_days=10):
    """df : train passe par prepare(). Renvoie, par utilisateur actif apres la coupure : haz, act, expo."""
    h = cutoff + pd.Timedelta(days=horizon_days)
    g = assign_group(df, cutoff)["grp"]
    probs = transition_probs(df, cutoff, g, use_run=True)
    fut = df[(df["time"] >= cutoff) & (df["time"] < h)]
    fut = fut[~fut["page"].isin(["Cancel", "Cancellation Confirmation"])]
    canc = df[(df["page"] == "Cancellation Confirmation") & (df["time"] >= cutoff) & (df["time"] < h)].groupby("userId")["time"].min()
    expo = ((canc - cutoff).dt.total_seconds() / 86400).clip(lower=1)
    is_pred = fut["page"].isin(PRED_PAGES).to_numpy()
    p = np.zeros(len(fut))
    k = pd.MultiIndex.from_arrays([fut["page"].astype(str).to_numpy()[is_pred], fut["level"].astype(str).to_numpy()[is_pred],
                                   fut["userId"].map(g).fillna(3).astype(int).to_numpy()[is_pred]])
    p[is_pred] = probs.reindex(k).fillna(0).to_numpy()
    out = pd.DataFrame({"haz": pd.Series(p).groupby(fut["userId"].to_numpy()).sum(), "act": fut.groupby("userId").size()})
    out["expo"] = expo
    return out


def stage1_targets(df, X, cut, horizon_days=10):
    """Cibles fut_haz / fut_act alignees sur les lignes de X (cut = coupure de chaque ligne)."""
    T = []
    for c in pd.unique(cut):
        idx = X.index[(cut == c).to_numpy()]
        t = future_intensity(df, c, horizon_days).reindex(idx)
        expo = t["expo"].fillna(float(horizon_days))
        T.append(pd.DataFrame({"fut_haz": np.log1p(t["haz"].fillna(0) / expo * 1000),
                               "fut_act": np.log1p(t["act"].fillna(0) / expo)}, index=idx))
    return pd.concat(T)


def stage1_features(X, T, X_new, groups, reg=REG):
    """Predictions des regresseurs : hors echantillon pour X (GroupKFold(3) par utilisateur), modele complet
    pour X_new (un DataFrame ou une liste de DataFrames). Renvoie (S, S_new) en tableaux numpy."""
    news = X_new if isinstance(X_new, list) else [X_new]
    S = np.zeros((len(X), T.shape[1]))
    S_new = [np.zeros((len(n), T.shape[1])) for n in news]
    for j, col in enumerate(T.columns):
        for a, b in GroupKFold(3).split(X, groups=groups):
            S[b, j] = clone(reg).fit(X.iloc[a], T[col].iloc[a]).predict(X.iloc[b])
        full = clone(reg).fit(X, T[col])
        for s, n in zip(S_new, news):
            s[:, j] = full.predict(n)
    return S, (S_new if isinstance(X_new, list) else S_new[0])


def stage1_predict(X, T, X_new, reg=REG):
    """Seulement les predictions pour X_new (modeles complets), sans recalculer le hors-echantillon."""
    return np.column_stack([clone(reg).fit(X, T[col]).predict(X_new) for col in T.columns])
