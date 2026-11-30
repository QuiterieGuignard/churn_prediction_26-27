import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def temporal_cv(model, X, y, cutoff, n_splits=5, random_state=0):
    """Validation temporelle + par utilisateur.

    On valide sur la dernière date de coupure. Les utilisateurs de cette date sont répartis
    en `n_splits` groupes ; pour chaque groupe, le modèle est entraîné sur les dates de
    coupure ANTÉRIEURES et sur les AUTRES utilisateurs, puis prédit ce groupe.
    -> même situation que le test : nouveaux utilisateurs, date future.

    Renvoie (y_val, proba, fold) pour les lignes de la dernière date de coupure.
    """
    last = cutoff.max()
    is_val = (cutoff == last).to_numpy()
    is_past = (cutoff < last).to_numpy()
    users = X.index.to_numpy()

    X_val, y_val = X[is_val], y[is_val]
    proba = np.zeros(len(X_val))
    fold = np.zeros(len(X_val), dtype=int)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for k, (_, idx) in enumerate(sgkf.split(X_val, y_val, groups=X_val.index)):
        val_users = X_val.index[idx]
        train_mask = is_past & ~np.isin(users, val_users)
        m = clone(model).fit(X[train_mask], y[train_mask])
        proba[idx] = m.predict_proba(X_val.iloc[idx])[:, 1]
        fold[idx] = k

    return y_val, pd.Series(proba, index=X_val.index, name="proba"), fold


def best_threshold(y_val, proba, seuils=np.arange(0.01, 1.0, 0.01)):
    """Seuil qui maximise la balanced accuracy (métrique Kaggle). Renvoie (seuil, balanced accuracy)."""
    ba = [balanced_accuracy_score(y_val, proba >= s) for s in seuils]
    i = int(np.argmax(ba))
    return seuils[i], ba[i]


def scores(y_val, proba, fold):
    """PR AUC et ROC AUC : moyenne et écart-type sur les groupes d'utilisateurs."""
    pr = [average_precision_score(y_val[fold == k], proba[fold == k]) for k in np.unique(fold)]
    roc = [roc_auc_score(y_val[fold == k], proba[fold == k]) for k in np.unique(fold)]
    return {"pr_auc": np.mean(pr), "pr_auc_std": np.std(pr),
            "roc_auc": np.mean(roc), "roc_auc_std": np.std(roc)}
