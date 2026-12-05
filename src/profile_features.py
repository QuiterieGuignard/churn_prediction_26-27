"""Features de "profil utilisateur" : inspirees d'une piste partagee par l'equipe (capture d'un
rapport d'exploration), reimplementees ici a partir de la description (pas du code original) :

- rate_<page>_<niveau> : taux de visite de certaines pages, par chanson ecoutee, separe par niveau
  (free/paid), avec un lissage empirique (vers le taux moyen global) pour stabiliser les utilisateurs
  avec peu d'evenements.
- 4 features liees aux publicites vues en paid (part de pubs en free/paid, pubs par jour en paid,
  pubs sur les 14 derniers jours en paid).

A noter : la piste originale mentionnait aussi un artefact du simulateur (4 runs identifiables via
sessionId, taux de churn tres differents) -- deliberement PAS repris ici car ce serait une fuite de
donnees qui ne generaliserait pas a un vrai service.
"""
import numpy as np
import pandas as pd

from src.features import build_features, build_labels

# Pages pour lesquelles le taux (visites / chansons ecoutees, meme niveau) est informatif.
# Les niveaux listes sont ceux qui ont un sens comportemental (ex. "Downgrade" seulement en paid).
PROFILE_PAGES = {
    "Roll Advert":  ["free"],
    "Thumbs Up":    ["free", "paid"],
    "Thumbs Down":  ["free", "paid"],
    "Downgrade":    ["paid"],
    "Upgrade":      ["free"],
    "Settings":     ["free", "paid"],
    "Home":         ["free", "paid"],
    "Logout":       ["free", "paid"],
}

SMOOTH_K = 5          # force du lissage (= k "chansons virtuelles" au taux moyen global)
ADS_RECENT_DAYS = 14


def _rate_columns(recent):
    songs = recent[recent["page"] == "NextSong"]
    nb_songs = songs.groupby(["userId", "level"]).size().unstack(fill_value=0)

    out = {}
    for page, levels in PROFILE_PAGES.items():
        hits = recent[recent["page"] == page]
        nb_hits = hits.groupby(["userId", "level"]).size().unstack(fill_value=0)
        for lvl in levels:
            count = nb_hits[lvl] if lvl in nb_hits else pd.Series(0, index=nb_songs.index)
            denom = nb_songs[lvl] if lvl in nb_songs else pd.Series(0, index=nb_songs.index)
            count, denom = count.align(denom, fill_value=0)
            global_rate = count.sum() / denom.sum() if denom.sum() > 0 else 0.0
            name = f"rate_{page.lower().replace(' ', '_')}_{lvl}"
            out[name] = (count + SMOOTH_K * global_rate) / (denom + SMOOTH_K)
    return pd.DataFrame(out)


def _ads_columns(recent, cutoff):
    is_ads = recent["page"] == "Roll Advert"
    is_paid = recent["level"] == "paid"
    is_free = recent["level"] == "free"
    u = recent["userId"]

    ads_paid = (is_ads & is_paid).groupby(u).sum()
    ads_free = (is_ads & is_free).groupby(u).sum()
    events_paid = is_paid.groupby(u).sum()
    events_free = is_free.groupby(u).sum()
    active_days = recent.assign(day=recent["time"].dt.normalize()).groupby("userId")["day"].nunique()

    last14 = recent[recent["time"] >= cutoff - pd.Timedelta(days=ADS_RECENT_DAYS)]
    ads_14d_paid = ((last14["page"] == "Roll Advert") & (last14["level"] == "paid")).groupby(last14["userId"]).sum()

    return pd.DataFrame({
        "ads_share_free":   ads_free / events_free.replace(0, np.nan),
        "ads_share_paid":   ads_paid / events_paid.replace(0, np.nan),
        "ads_per_day_paid": ads_paid / active_days.replace(0, np.nan),
        "ads_14d_paid":     ads_14d_paid,
    })


def build_profile_features(df, cutoff, window):
    hist = df[df["time"] < cutoff]
    recent = hist[hist["time"] >= cutoff - window]
    feats = _rate_columns(recent).join(_ads_columns(recent, cutoff), how="outer")
    return feats.fillna(0)


def build_features_v2(df, cutoff, window, momentum=False):
    """Features de Quiterie (build_features) + nos features de profil."""
    base = build_features(df, cutoff, window=window, momentum=momentum)
    profile = build_profile_features(df, cutoff, window=window)
    return base.join(profile, how="left").fillna(0)


def build_train_set_v2(df, cutoffs, window=pd.Timedelta(days=20), momentum=False):
    """Equivalent de build_train_set (features.py) mais avec build_features_v2."""
    Xs, ys, cs = [], [], []
    for c in cutoffs:
        Xc = build_features_v2(df, c, window=window, momentum=momentum)
        gone, churn = build_labels(df, c)
        Xc = Xc.drop(index=gone, errors="ignore")
        Xs.append(Xc)
        ys.append(pd.Series(Xc.index.isin(churn).astype(int), index=Xc.index, name="churn"))
        cs.append(pd.Series(c, index=Xc.index, name="cutoff"))
    X = pd.concat(Xs).fillna(0)
    y = pd.concat(ys)
    cutoff = pd.concat(cs)
    return X, y, cutoff
