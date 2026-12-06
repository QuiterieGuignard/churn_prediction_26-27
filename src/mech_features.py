"""Features "mecaniques" : reproduisent le mecanisme de churn du simulateur.

Dans les donnees, la page "Cancel" n'est atteinte que depuis 4 pages (Downgrade, Roll Advert,
Settings, Thumbs Down), avec une probabilite fixe qui depend du niveau (free/paid). Le risque de
churn sur les prochains jours est donc ~ (frequence de visite de ces pages) x (probabilite de
transition vers Cancel). Les probabilites sont estimees uniquement sur les evenements AVANT la
coupure (pas de fuite).

Groupes de simulation : les donnees melangent plusieurs simulations (reperables par le compteur de
sessionId : une bande "rapide" et 3 lignes "lentes") dont les probabilites de transition different
fortement. Idee tiree du rapport d'exploration partage dans l'equipe, verifiee puis etendue ici.
C'est un artefact de la generation des donnees (ne se transposerait pas a un vrai service) :
`use_run=False` le desactive.
  - grouping="run"  : 2 groupes (rapide / lent)
  - grouping="line" : 4 groupes (rapide + 3 lignes lentes)
"""
import numpy as np
import pandas as pd

from src.features import build_features, build_labels, WINDOW, CUTOFF_TEST

T0 = pd.Timestamp("2018-10-01")
PRED_PAGES = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down"]
WINDOWS = (20, 7, 3)


def c_slow(day):
    """Compteur de sessionId de la simulation 'lente' (estime sur le train)."""
    return 6500 + 580 * day


def prepare(df):
    """Tri + page precedente dans la session. A appeler une seule fois sur le DataFrame brut."""
    df = df.sort_values(["userId", "sessionId", "ts", "itemInSession"])
    df["prev_page"] = df.groupby(["userId", "sessionId"], sort=False)["page"].shift()
    return df


def assign_run(df, cutoff):
    """1 = simulation 'rapide', 0 = 'lente', d'apres les sessions anterieures a la coupure."""
    h = df[df["time"] < cutoff]
    us = h.groupby(["userId", "sessionId"])["time"].min().reset_index()
    day = (us["time"] - T0).dt.total_seconds() / 86400
    above = us["sessionId"] > c_slow(day) + 3000
    return above.groupby(us["userId"]).any().astype(int).rename("run_rapide")


def transition_probs(df, cutoff, run, use_run=True):
    """P(Cancel | page precedente, level[, run]) estimee sur les evenements avant la coupure."""
    h = df[(df["time"] < cutoff) & df["prev_page"].isin(PRED_PAGES)]
    keys = ["prev_page", "level"]
    d = pd.DataFrame({"prev_page": h["prev_page"].astype(str), "level": h["level"].astype(str),
                      "cancel": h["page"].eq("Cancel")})
    if use_run:
        d["run"] = h["userId"].map(run).fillna(1).astype(int)
        keys.append("run")
    return d.groupby(keys, observed=True)["cancel"].mean()


# ---------------------------------------------------------------------------
# Version fine : 4 simulations. La bande "lente" du compteur de sessionId se divise en 3 lignes
# (vers J9 et J12-18) ; chaque ligne = une simulation avec ses propres probabilites de churn.
# Valeurs = bord superieur de densite des sessionId des utilisateurs lents, par jour, estime sur
# train+test (aucun label utilise). Indice du jour = fin du jour (1 = 02/10 00:00).
# ---------------------------------------------------------------------------
LINE_DAYS = np.arange(1.0, 51.0)
LINE_BOT = np.array([4300, 5200, 6100, 7000, 7700, 8100, 8800, 9200, 9671, 9930, 10189, 10448, 10707, 10965,
                     11224, 11483, 11742, 12001, 12200, 12500, 12700, 13000, 13300, 13600, 13900, 14200, 14500,
                     14600, 14800, 15000, 15300, 15600, 15800, 16000, 16200, 16300, 16500, 16700, 17000, 17100,
                     17400, 17500, 17600, 17800, 18000, 18200, 18400, 18600, 18600, 18700], dtype=float)
LINE_MID = np.array([4300, 5200, 6100, 7000, 7700, 8100, 8800, 9200, 9900, 10600, 11500, 12181, 12662, 13142,
                     13622, 14102, 14582, 15063, 15600, 16000, 16200, 17000, 17400, 17900, 18700, 19100, 19600,
                     19900, 20200, 20800, 21100, 21800, 22300, 22800, 23100, 23400, 23900, 24400, 24700, 25300,
                     25600, 25800, 26200, 26600, 27100, 27600, 28100, 28300, 28600, 29000], dtype=float)
LINE_TOP = np.array([4300, 5200, 6100, 7000, 7700, 8100, 8800, 9200, 9900, 10600, 11500, 12800, 13200, 13700,
                     14300, 15100, 15900, 16400, 17300, 18000, 18500, 19000, 19800, 20600, 21200, 22000, 22700,
                     23100, 23900, 24300, 25100, 25900, 26700, 27400, 27700, 28200, 28900, 29500, 30700, 31200,
                     31900, 32300, 33000, 33600, 34200, 35000, 35700, 36400, 36900, 37300], dtype=float)
GROUPS = ["lent_bas", "lent_milieu", "lent_haut", "rapide"]
LINE_TOL = 300
SPLIT_DAY = 12  # avant, les 3 lignes lentes sont confondues


def assign_group(df, cutoff):
    """Groupe 0..3 (GROUPS) d'apres les sessions anterieures a la coupure, + ecart a la ligne.

    groupe = premiere ligne compatible avec TOUTES les sessions (un sessionId ne peut pas depasser
    le compteur de sa simulation). `grp_gap` = plus petit ecart (ligne - sessionId) parmi les sessions
    posterieures a la separation des lignes : petit = session "fraiche" sur la ligne = groupe sur.
    """
    h = df[df["time"] < cutoff]
    us = h.groupby(["userId", "sessionId"], observed=True)["time"].min().reset_index()
    d = (us["time"] - T0).dt.total_seconds().to_numpy() / 86400
    s = us["sessionId"].to_numpy().astype(float)
    L = np.vstack([np.interp(d, LINE_DAYS, LINE_BOT), np.interp(d, LINE_DAYS, LINE_MID),
                   np.interp(d, LINE_DAYS, LINE_TOP)])
    # marge au-dessus de chaque ligne avant de conclure "ligne superieure" :
    # - lignes lentes : ~moitie de l'ecart avec la ligne suivante (bornee 300-1500) ; quand les lignes
    #   sont encore confondues (ecart ~0), 1500 pour ne pas classer sur du bruit ;
    # - ligne haute -> rapide : 3000 (la bande rapide est des dizaines de milliers d'ids au-dessus).
    gaps = np.vstack([L[1] - L[0], L[2] - L[1]])
    tol = np.clip(np.maximum(gaps / 2, 1500 - gaps), LINE_TOL, 1500)
    thr = np.maximum.accumulate(np.vstack([L[0] + tol[0], L[1] + tol[1], L[2] + 3000]), axis=0)
    us["g"] = (s[None, :] > thr).sum(axis=0)
    grp = us.groupby("userId")["g"].max().rename("grp")
    ug = us["userId"].map(grp).to_numpy()
    Lg = np.where(ug == 0, L[0], np.where(ug == 1, L[1], np.where(ug == 2, L[2], np.nan)))
    gap = pd.Series(np.where(d >= SPLIT_DAY, Lg - s, np.nan), index=us.index)
    gap = gap.groupby(us["userId"]).min().clip(lower=0).rename("grp_gap")
    return pd.concat([grp, gap], axis=1)


def _smooth_features(hist, src_hist, run, run_src, probs, cutoff, windows, first_seen):
    """Risque "lisse" : activite (nb d'evenements par niveau) x taux de risque commun par evenement
    r(level, groupe) = somme_pages freq(page | level, groupe) x P(Cancel | page, level, groupe).
    Moins bruite que le comptage des 4 pages, surtout sur les fenetres courtes."""
    gs = src_hist["userId"].map(run_src).fillna(1).astype(int)
    lv = src_hist["level"].astype(str)
    tot = src_hist.groupby([lv, gs]).size()
    m = src_hist["page"].isin(PRED_PAGES)
    pr = src_hist[m]
    pv = probs.reindex(pd.MultiIndex.from_arrays([pr["page"].astype(str), lv[m], gs[m]])).fillna(0).to_numpy()
    r = (pd.Series(pv, index=pr.index).groupby([lv[m], gs[m]]).sum() / tot).fillna(0)

    last = hist.loc[hist.groupby("userId")["time"].idxmax(), ["userId", "level"]].set_index("userId")["level"].astype(str)
    g_now = last.index.map(run).fillna(1).astype(int)
    r_now = pd.Series(r.reindex(pd.MultiIndex.from_arrays([last.to_numpy(), g_now])).fillna(0).to_numpy(), index=last.index)
    out = {}
    for w in windows:
        win = hist[hist["time"] >= cutoff - pd.Timedelta(days=w)]
        gw = win["userId"].map(run).fillna(1).astype(int)
        ev = win.groupby([win["userId"], win["level"].astype(str), gw]).size()
        rv = r.reindex(pd.MultiIndex.from_arrays([ev.index.get_level_values(1), ev.index.get_level_values(2)])).fillna(0).to_numpy()
        sm = pd.Series(ev.to_numpy() * rv, index=ev.index.get_level_values(0)).groupby(level=0).sum()
        span = ((cutoff - first_seen).dt.total_seconds() / 86400).clip(upper=w).clip(lower=1)
        out[f"smooth_hazard_{w}d"] = sm / span.reindex(sm.index)
        act = win.groupby("userId").size()
        out[f"smooth_cur_{w}d"] = act / span.reindex(act.index) * r_now.reindex(act.index)
    return out


def build_mech_features(df, cutoff, use_run=True, windows=WINDOWS, grouping="run", probs_df=None, smooth=False):
    """df doit avoir ete passe par prepare().

    grouping="run"  : 2 simulations (rapide / lente), via assign_run.
    grouping="line" : 4 simulations (3 lignes lentes + rapide), via assign_group.
    probs_df : DataFrame (prepare()) sur lequel estimer les probabilites de transition
               (par defaut df ; pour le test, passer train+test).
    """
    if grouping == "line" and use_run:
        g = assign_group(df, cutoff)
        run = g["grp"]
        src = df if probs_df is None else probs_df
        run_src = run if probs_df is None else assign_group(probs_df, cutoff)["grp"]
        probs = transition_probs(src, cutoff, run_src, use_run=True)
    else:
        run = assign_run(df, cutoff)
        src = df if probs_df is None else probs_df
        run_src = run if probs_df is None else assign_run(probs_df, cutoff)
        probs = transition_probs(src, cutoff, run_src, use_run=use_run)
    hist = df[df["time"] < cutoff]
    first_seen = hist.groupby("userId")["time"].min()
    pred = hist[hist["page"].isin(PRED_PAGES)]

    feats = {}
    if use_run and grouping == "line":
        feats["grp"] = g["grp"]
        feats["grp_gap"] = g["grp_gap"]
        for i, name in enumerate(GROUPS):
            feats[f"grp_{name}"] = g["grp"].eq(i).astype(int)
    elif use_run:
        feats["run_rapide"] = run
    for w in windows:
        win = pred[pred["time"] >= cutoff - pd.Timedelta(days=w)]
        cnt = win.groupby(["userId", "page", "level"], observed=True).size().rename("n").reset_index()
        keys = [cnt["page"].astype(str), cnt["level"].astype(str)]
        if use_run:
            keys.append(cnt["userId"].map(run).fillna(1).astype(int))
        idx = pd.MultiIndex.from_arrays(keys)
        cnt["p"] = probs.reindex(idx).fillna(0).to_numpy()
        haz = (cnt["n"] * cnt["p"]).groupby(cnt["userId"]).sum()
        # exposition : w jours, ou moins si l'utilisateur est apparu dans la fenetre
        span = ((cutoff - first_seen).dt.total_seconds() / 86400).clip(upper=w).clip(lower=1)
        rate = (haz / span.reindex(haz.index)).rename(f"hazard_{w}d")
        feats[f"hazard_{w}d"] = rate
    if smooth and use_run:
        src_hist = src[src["time"] < cutoff]
        sm = _smooth_features(hist, src_hist, run, run_src, probs, cutoff, windows, first_seen)
        feats.update(sm)
    out = pd.DataFrame(feats).reindex(first_seen.index)
    for c in [c for c in out.columns if c.startswith("smooth_")]:
        out[c] = out[c].fillna(0)
        out[f"log_{c}"] = np.log(out[c] + 1e-4)
    if "grp_gap" in out:
        out["grp_gap"] = out["grp_gap"].fillna(50000)  # aucune session apres la separation : incertain
    for w in windows:
        out[f"hazard_{w}d"] = out[f"hazard_{w}d"].fillna(0)
        out[f"log_hazard_{w}d"] = np.log(out[f"hazard_{w}d"] + 1e-4)
    out["p_churn_10d"] = 1 - np.exp(-10 * out["hazard_20d"])
    return out


# ---------------------------------------------------------------------------
# Jeux d'entrainement / de test : features de base (src/features.py) + features mecaniques
# ---------------------------------------------------------------------------
def build_train_set_mech(df, cutoffs, window=WINDOW, **mech_kw):
    """df : train brut passe par prepare(). Renvoie X, y (une ligne par utilisateur et par coupure)."""
    Xs, ys = [], []
    for c in cutoffs:
        base = build_features(df, c, window=window, momentum=False)
        mech = build_mech_features(df, c, use_run=True, **mech_kw).add_suffix("_g4")
        gone, churn = build_labels(df, c)
        base = base.drop(index=gone, errors="ignore")
        Xs.append(base.join(mech.reindex(base.index)))
        ys.append(pd.Series(base.index.isin(churn).astype(int), index=base.index, name="churn"))
    return pd.concat(Xs).fillna(0), pd.concat(ys)


def build_test_set_mech(train_raw, test_raw, columns, cutoff=CUTOFF_TEST, window=WINDOW, **mech_kw):
    """Features du test a la coupure finale. Les probabilites P(Cancel | page, level, groupe) sont
    estimees sur train + test (evenements anterieurs a la coupure, aucun label du test utilise)."""
    pc = ["userId", "sessionId", "ts", "itemInSession", "time", "page", "level"]
    test_li = test_raw[test_raw["auth"] == "Logged In"]
    base = build_features(test_li, cutoff, window=window, momentum=False)
    both = pd.concat([train_raw[pc], test_raw[pc]], ignore_index=True)
    both["userId"] = both["userId"].astype("int64")
    for c in ["page", "level"]:
        both[c] = both[c].astype(str).astype("category")
    both = prepare(both)
    mech = build_mech_features(prepare(test_li.copy()), cutoff, use_run=True, probs_df=both, **mech_kw).add_suffix("_g4")
    return base.join(mech.reindex(base.index)).reindex(columns=columns, fill_value=0).fillna(0)
