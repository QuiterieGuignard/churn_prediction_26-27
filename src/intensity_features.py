"""Features d'intensite : estimer l'activite FUTURE de chaque utilisateur (et donc son risque de churn).

Le risque de churn ~ (visites futures des 4 pages qui menent a Cancel) x (probabilite de transition).
Les features de src/mech_features.py mesurent cette intensite sur des fenetres fixes ; ici :
  - risque pondere par la recence (demi-vies de 1 a 45 jours), normalise par l'exposition :
      dhaz_tau    = somme des P(Cancel | page, niveau, simulation) des visites, poids exp(-age / tau)
      dsmooth_tau = activite ponderee (nb d'evenements) x risque moyen par evenement au niveau actuel
      dact_tau    = activite ponderee seule
  - rythme des sessions : ecart moyen entre sessions, temps depuis la derniere activite, "retard"
    (temps depuis la derniere activite / ecart moyen : un utilisateur qui decroche ne peut plus resilier) ;
  - dynamique du niveau free/paid (changements recents).
Probabilites et groupes de simulation estimes uniquement avant la coupure (pas de fuite).

build_train_set_full / build_test_set_full : features de base (src/features.py) + mecaniques
(src/mech_features.py) + intensite, une ligne par utilisateur et par coupure (94 colonnes).
"""
import numpy as np
import pandas as pd

from src.features import WINDOW, CUTOFF_TEST, build_features
from src.mech_features import (assign_group, transition_probs, PRED_PAGES, prepare,
                                build_train_set_mech, build_test_set_mech, build_mech_features)

TAUS = (1, 3, 7, 14, 21, 30, 45)
FILL = {"days_since_level_change": 60, "mean_gap_days": 60, "overdue": 0}


def _event_risk(hist, g, probs):
    """P(Cancel | page, niveau, groupe) de chaque evenement (0 hors des 4 pages) + niveaux et groupes."""
    gu = hist["userId"].map(g).fillna(3).astype(int).to_numpy()
    lv = hist["level"].astype(str).to_numpy()
    is_pred = hist["page"].isin(PRED_PAGES).to_numpy()
    p = np.zeros(len(hist))
    k = pd.MultiIndex.from_arrays([hist["page"].astype(str).to_numpy()[is_pred], lv[is_pred], gu[is_pred]])
    p[is_pred] = probs.reindex(k).fillna(0).to_numpy()
    return p, lv, gu


def build_intensity_features(df, cutoff, probs_df=None):
    """df : passe par prepare() (src.mech_features). probs_df : pour le test, train+test (estimation des
    probabilites et du risque moyen par evenement) ; par defaut df."""
    hist = df[df["time"] < cutoff]
    g = assign_group(df, cutoff)["grp"]
    if probs_df is None:
        src, g_src = hist, g
    else:
        src = probs_df[probs_df["time"] < cutoff]
        g_src = assign_group(probs_df, cutoff)["grp"]
    probs = transition_probs(src, cutoff, g_src, use_run=True)

    # risque moyen par evenement r(niveau, groupe)
    p_src, lv_src, gu_src = _event_risk(src, g_src, probs)
    tot = pd.Series(1.0, index=src.index).groupby([lv_src, gu_src]).sum()
    r = (pd.Series(p_src, index=src.index).groupby([lv_src, gu_src]).sum() / tot).fillna(0)

    users = hist["userId"].unique()
    first = hist.groupby("userId")["time"].min()
    span = ((cutoff - first).dt.total_seconds() / 86400).clip(lower=1 / 24)
    age = ((cutoff - hist["time"]).dt.total_seconds() / 86400).to_numpy()
    p, _, _ = _event_risk(hist, g, probs)
    last = hist.loc[hist.groupby("userId")["time"].idxmax(), ["userId", "level"]].set_index("userId")["level"].astype(str)
    r_now = pd.Series(r.reindex(pd.MultiIndex.from_arrays([last.to_numpy(), last.index.map(g).fillna(3).astype(int)]))
                      .fillna(0).to_numpy(), index=last.index)
    uid = hist["userId"].to_numpy()

    f = {}
    for tau in TAUS:
        w = np.exp(-age / tau)
        norm = tau * (1 - np.exp(-span / tau))
        f[f"dhaz_{tau}"] = pd.Series(p * w).groupby(uid).sum() / norm
        act = pd.Series(w).groupby(uid).sum() / norm
        f[f"dsmooth_{tau}"] = act * r_now.reindex(act.index)
        if tau <= 14:
            f[f"dact_{tau}"] = act
    for tau in (3, 7):
        f[f"pchurn_dhaz_{tau}"] = 1 - np.exp(-10 * f[f"dhaz_{tau}"])
        f[f"pchurn_dsmooth_{tau}"] = 1 - np.exp(-10 * f[f"dsmooth_{tau}"])

    # rythme des sessions
    s = hist.groupby(["userId", "sessionId"], observed=True)["time"].min().rename("start").reset_index()
    s = s.sort_values(["userId", "start"])
    gap = s.groupby("userId")["start"].diff().dt.total_seconds() / 86400
    mean_gap = gap.groupby(s["userId"]).mean()
    since = (cutoff - hist.groupby("userId")["time"].max()).dt.total_seconds() / 86400
    f["mean_gap_days"] = mean_gap
    f["since_last_days"] = since
    f["overdue"] = since / mean_gap.reindex(since.index)
    f["sess_rate"] = s.groupby("userId").size() / span
    for d in (1, 2, 4):
        f[f"sess_last_{d}d"] = s[s["start"] >= cutoff - pd.Timedelta(days=d)].groupby("userId").size()

    # dynamique du niveau
    f["now_paid"] = last.eq("paid").astype(int)
    chg = hist[hist["page"].isin(["Submit Downgrade", "Submit Upgrade"])]
    f["days_since_level_change"] = (cutoff - chg.groupby("userId")["time"].max()).dt.total_seconds() / 86400
    rec = chg[chg["time"] >= cutoff - pd.Timedelta(days=14)]
    f["n_downgrade_14d"] = rec[rec["page"] == "Submit Downgrade"].groupby("userId").size()
    f["n_upgrade_14d"] = rec[rec["page"] == "Submit Upgrade"].groupby("userId").size()
    return pd.DataFrame(f).reindex(users).fillna(FILL).fillna(0)


# ---------------------------------------------------------------------------
# Jeux complets : base + mecaniques + intensite
# ---------------------------------------------------------------------------
LONG_TAUS = ("_21", "_30", "_45")
PC = ["userId", "sessionId", "ts", "itemInSession", "time", "page", "level"]


def _ordered(inten):
    """Ordre des colonnes de la soumission : demi-vies longues (21-45 j) en dernier."""
    long = [c for c in inten.columns if c.endswith(LONG_TAUS)]
    return inten[[c for c in inten.columns if c not in long] + long]


def _combine(a, b):
    """train + test (colonnes PC), identifiants entiers, passe par prepare()."""
    d = pd.concat([a[PC], b[PC]], ignore_index=True)
    d["userId"] = d["userId"].astype("int64")
    for c in ["page", "level"]:
        d[c] = d[c].astype(str).astype("category")
    return prepare(d)


def build_train_set_full(df, cutoffs, window=WINDOW, **mech_kw):
    """df : train passe par prepare(). Renvoie X, y et la coupure de chaque ligne."""
    Xs, ys, cs = [], [], []
    for c in cutoffs:
        Xc, yc = build_train_set_mech(df, [c], window=window, **mech_kw)
        inten = _ordered(build_intensity_features(df, c))
        Xs.append(Xc.join(inten.reindex(Xc.index)))
        ys.append(yc)
        cs.append(pd.Series(c, index=Xc.index, name="coupure"))
    return pd.concat(Xs).fillna(0), pd.concat(ys), pd.concat(cs)


def build_test_set_full(train_raw, test_raw, columns, cutoff=CUTOFF_TEST, window=WINDOW, probs="train+test", **mech_kw):
    """Features du test a la coupure finale.

    probs : ou estimer P(Cancel | page, niveau, groupe) et le risque moyen par evenement.
      - "train+test" (soumissions 0,70606 et 0,70697) : BIAISE. Le test ne contient aucune annulation (les
        utilisateurs qui ont annule avant le 20/11 sont tous dans le train) : les probabilites estimees sur
        train + test sont sous-estimees d'environ 16 %, et les features de risque du test ne sont pas sur la
        meme echelle que celles du train ;
      - "train" (a partir de la v7) : estimees sur le train seul, comme pour les lignes d'entrainement.
    """
    test_li = test_raw[test_raw["auth"] == "Logged In"]
    if probs == "train":
        X = build_features(test_li, cutoff, window=window, momentum=False)
        train_p = _combine(train_raw, train_raw.iloc[:0])
        test_p = _combine(test_li, test_li.iloc[:0])
        mech = build_mech_features(test_p, cutoff, use_run=True, probs_df=train_p, **mech_kw).add_suffix("_g4")
        inten = build_intensity_features(test_p, cutoff, probs_df=train_p)
        for o in (mech, inten):
            o.index = o.index.astype(str)
        X = X.join(mech.reindex(X.index)).join(inten.reindex(X.index))
        return X.reindex(columns=columns, fill_value=0).fillna(0)
    X = build_test_set_mech(train_raw, test_raw, list(columns), cutoff=cutoff, window=window, **mech_kw)
    test_p = prepare(test_li.copy())
    test_p["userId"] = test_p["userId"].astype("int64")
    inten = build_intensity_features(test_p, cutoff, probs_df=_combine(train_raw, test_li))
    inten.index = inten.index.astype(str)
    X = X.drop(columns=[c for c in inten.columns if c in X.columns]).join(inten.reindex(X.index))
    return X.reindex(columns=columns, fill_value=0).fillna(0)
