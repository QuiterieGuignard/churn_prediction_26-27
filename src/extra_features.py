"""Nouvelles pistes de features (pas testees par Quiterie), construites par-dessus
build_features (src/features.py) sans modifier son code.

- device    : famille d'OS / mobile vs desktop, extraite de userAgent
- location  : frequence de la zone geographique (metro/etat) parmi les users actifs
- session   : regularite des sessions (coefficient de variation de l'ecart entre sessions),
              duree moyenne de session
- diversity : part de chansons/artistes uniques parmi les ecoutes (vs ecoute en boucle)
- trend     : pente de regression de l'activite quotidienne sur la fenetre (remplace la
              comparaison 7j vs 7j-precedents de build_momentum_features)
"""
import numpy as np
import pandas as pd

from src.features import build_features, build_labels


def _os_family(ua):
    if pd.isna(ua):
        return "unknown"
    ua = str(ua)
    if "iPhone" in ua or "iPad" in ua:
        return "ios"
    if "Android" in ua:
        return "android"
    if "Macintosh" in ua or "Mac OS" in ua:
        return "mac"
    if "Windows" in ua:
        return "windows"
    if "Linux" in ua:
        return "linux"
    return "other"


def build_device_features(df, cutoff, window):
    hist = df[df["time"] < cutoff]
    recent = hist[hist["time"] >= cutoff - window]
    ua = recent.groupby("userId")["userAgent"].first()
    fam = ua.map(_os_family)
    out = pd.get_dummies(fam, prefix="os").astype(int)
    out["is_mobile"] = fam.isin(["ios", "android"]).astype(int)
    return out


def build_location_features(df, cutoff, window):
    """Frequence de la zone geographique de l'utilisateur parmi les users actifs recents.
    (pas de one-hot par etat : trop de categories pour le nombre d'exemples)."""
    hist = df[df["time"] < cutoff]
    recent = hist[hist["time"] >= cutoff - window]
    loc = recent.groupby("userId")["location"].first()
    vc = loc.value_counts(normalize=True)
    return pd.DataFrame({"location_freq": loc.map(vc)})


def build_session_features(df, cutoff, window):
    hist = df[df["time"] < cutoff]
    recent = hist[hist["time"] >= cutoff - window]
    g = recent.groupby(["userId", "sessionId"])["time"]
    dur = (g.max() - g.min()).dt.total_seconds() / 60  # minutes
    starts = g.min().reset_index().sort_values(["userId", "time"])
    gaps = starts.groupby("userId")["time"].diff().dt.total_seconds() / 3600  # heures
    gap_stats = gaps.groupby(starts["userId"]).agg(["mean", "std"])
    cv = (gap_stats["std"] / gap_stats["mean"].replace(0, np.nan)).rename("session_gap_cv")
    avg_dur = dur.groupby("userId").mean().rename("avg_session_minutes")
    return pd.concat([cv, avg_dur], axis=1)


def build_diversity_features(df, cutoff, window):
    hist = df[df["time"] < cutoff]
    recent = hist[hist["time"] >= cutoff - window]
    songs = recent[recent["page"] == "NextSong"]
    g = songs.groupby("userId")
    nb = g.size()
    return pd.DataFrame({
        "song_diversity":   g["song"].nunique() / nb.replace(0, np.nan),
        "artist_diversity": g["artist"].nunique() / nb.replace(0, np.nan),
    })


def build_trend_features(df, cutoff, window):
    hist = df[df["time"] < cutoff]
    recent = hist[hist["time"] >= cutoff - window].copy()
    recent["day_idx"] = (cutoff.normalize() - recent["time"].dt.normalize()).dt.days
    daily = recent.groupby(["userId", "day_idx"]).size().rename("n").reset_index()

    def slope(g):
        if len(g) < 2:
            return 0.0
        x = -g["day_idx"].to_numpy()  # jours croissants dans le temps
        y = g["n"].to_numpy()
        x = x - x.mean()
        denom = (x ** 2).sum()
        return float((x * (y - y.mean())).sum() / denom) if denom > 0 else 0.0

    sl = daily.groupby("userId").apply(slope, include_groups=False)
    return pd.DataFrame({"activity_trend_slope": sl})


EXTRA_BUILDERS = {
    "device":    build_device_features,
    "location":  build_location_features,
    "session":   build_session_features,
    "diversity": build_diversity_features,
    "trend":     build_trend_features,
}


def build_features_v3(df, cutoff, window, extras=()):
    base = build_features(df, cutoff, window=window, momentum=False)
    for name in extras:
        extra = EXTRA_BUILDERS[name](df, cutoff, window)
        base = base.join(extra, how="left")
    return base.fillna(0)


def build_train_set_v3(df, cutoffs, window=pd.Timedelta(days=20), extras=()):
    """Equivalent de build_train_set (features.py) mais avec build_features_v3."""
    Xs, ys, cs = [], [], []
    for c in cutoffs:
        Xc = build_features_v3(df, c, window=window, extras=extras)
        gone, churn = build_labels(df, c)
        Xc = Xc.drop(index=gone, errors="ignore")
        Xs.append(Xc)
        ys.append(pd.Series(Xc.index.isin(churn).astype(int), index=Xc.index, name="churn"))
        cs.append(pd.Series(c, index=Xc.index, name="cutoff"))
    X = pd.concat(Xs).fillna(0)
    y = pd.concat(ys)
    cutoff = pd.concat(cs)
    return X, y, cutoff
