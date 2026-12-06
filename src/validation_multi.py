"""Validation temporelle repetee sur plusieurs coupures (pas seulement la derniere),
pour reduire le bruit d'une seule petite evaluation. Ne modifie pas src/validation.py :
reutilise best_threshold telle quelle.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from src.validation import best_threshold


def multi_cutoff_cv(model, X, y, cutoff, val_cutoffs=None, n_splits=5, random_state=0):
    """Repete la logique de temporal_cv (entrainement sur les coupures ANTERIEURES + les
    AUTRES utilisateurs) pour chaque coupure de `val_cutoffs`, au lieu de seulement la derniere.

    Renvoie un DataFrame avec une ligne par coupure de validation (ba, seuil, n_val).
    """
    all_cutoffs = sorted(cutoff.unique())
    if val_cutoffs is None:
        val_cutoffs = all_cutoffs[1:]  # il faut au moins une coupure anterieure pour entrainer

    users = X.index.to_numpy()
    rows = []
    for c in val_cutoffs:
        is_val = (cutoff == c).to_numpy()
        is_past = (cutoff < c).to_numpy()
        if not is_past.any() or not is_val.any():
            continue
        X_val, y_val = X[is_val], y[is_val]
        proba = np.zeros(len(X_val))

        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for _, idx in sgkf.split(X_val, y_val, groups=X_val.index):
            val_users = X_val.index[idx]
            train_mask = is_past & ~np.isin(users, val_users)
            y_train = y[train_mask]
            if y_train.nunique() < 2:
                # coupure trop proche du debut : trop peu de churners dans le passe disponible
                # pour ce fold -> pas de signal, on retombe sur le taux de base plutot que planter
                proba[idx] = y_train.mean() if len(y_train) else 0.0
                continue
            m = clone(model).fit(X[train_mask], y_train)
            proba[idx] = m.predict_proba(X_val.iloc[idx])[:, 1]

        seuil, ba = best_threshold(y_val, pd.Series(proba, index=X_val.index))
        rows.append({"cutoff": c, "ba": ba, "seuil": seuil, "n_val": len(X_val), "n_pos": int(y_val.sum())})
    return pd.DataFrame(rows)


def mean_ba(model, X, y, cutoff, val_cutoffs=None, n_splits=5, random_state=0):
    """Moyenne (ponderee par n_val) de la BA sur toutes les coupures de validation."""
    r = multi_cutoff_cv(model, X, y, cutoff, val_cutoffs, n_splits, random_state)
    if len(r) == 0:
        return np.nan, r
    weighted = (r["ba"] * r["n_val"]).sum() / r["n_val"].sum()
    return weighted, r
