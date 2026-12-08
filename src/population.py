"""Population complete : ajouter les utilisateurs du TEST aux coupures d'entrainement passees.

Le decoupage train / test n'est pas aleatoire :
  - le train contient TOUS les utilisateurs qui ont annule avant le 20/11 (4 271) et une partie des survivants ;
  - le test contient 2 904 survivants, nettement plus actifs (19 evenements par jour en mediane contre 12,8 pour
    les survivants du train, et plus actifs a toutes les dates) : il est selectionne sur l'activite.
Aux coupures passees, ces utilisateurs sont donc de vrais negatifs (aucune annulation avant le 20/11) qui
manquent a l'apprentissage, et ce sont justement des survivants tres actifs. On les ajoute avec le label 0 :
features calculees a chaque coupure (probabilites estimees sur le train seul) et cibles d'etape 1 (intensite
future) calculees sur leurs propres evenements.
"""
import numpy as np
import pandas as pd

from src.features import WINDOW, build_features
from src.mech_features import assign_group, transition_probs, build_mech_features, PRED_PAGES
from src.intensity_features import build_intensity_features, _combine


def test_history_rows(train_raw, test_raw, cutoffs, columns, window=WINDOW, horizon_days=10, **mech_kw):
    """Renvoie XT (features, index "<userId>_t<mmjj>"), TT (fut_haz, fut_act) et les identifiants utilisateurs."""
    test_li = test_raw[test_raw["auth"] == "Logged In"]
    train_p = _combine(train_raw, train_raw.iloc[:0])
    test_li_p = _combine(test_li, test_li.iloc[:0])
    test_all_p = _combine(test_raw, test_raw.iloc[:0])          # tous les evenements, pour l'activite future
    XT, TT = [], []
    for c in cutoffs:
        base = build_features(test_li, c, window=window, momentum=False)
        mech = build_mech_features(test_li_p, c, use_run=True, probs_df=train_p, **mech_kw).add_suffix("_g4")
        inten = build_intensity_features(test_li_p, c, probs_df=train_p)
        for o in (base, mech, inten):
            o.index = o.index.astype(str)
        Xc = base.join(mech.reindex(base.index)).join(inten.reindex(base.index)).reindex(columns=columns, fill_value=0).fillna(0)
        # cibles d'etape 1 : aucun utilisateur du test n'annule avant le 20/11, exposition = 10 jours
        ids = Xc.index.astype("int64")
        fut = test_all_p[(test_all_p["time"] >= c) & (test_all_p["time"] < c + pd.Timedelta(days=horizon_days))]
        g_tr = assign_group(train_p, c)["grp"]
        probs = transition_probs(train_p, c, g_tr, use_run=True)
        g_te = assign_group(test_all_p, c)["grp"]
        isp = fut["page"].isin(PRED_PAGES).to_numpy()
        k = pd.MultiIndex.from_arrays([fut["page"].astype(str).to_numpy()[isp], fut["level"].astype(str).to_numpy()[isp],
                                       fut["userId"].map(g_te).fillna(3).astype(int).to_numpy()[isp]])
        p = np.zeros(len(fut))
        p[isp] = probs.reindex(k).fillna(0).to_numpy()
        haz = pd.Series(p).groupby(fut["userId"].to_numpy()).sum().reindex(ids).fillna(0).to_numpy()
        n_ev = fut.groupby("userId").size().reindex(ids).fillna(0).to_numpy()
        Xc.index = Xc.index + "_t" + c.strftime("%m%d")
        XT.append(Xc)
        TT.append(pd.DataFrame({"fut_haz": np.log1p(haz / horizon_days * 1000), "fut_act": np.log1p(n_ev / horizon_days)},
                               index=Xc.index))
    XT, TT = pd.concat(XT), pd.concat(TT)
    return XT, TT, XT.index.str.split("_").str[0].to_numpy()
