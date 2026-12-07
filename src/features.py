import pandas as pd
import numpy as np

WINDOW = pd.Timedelta(days=20)    # historique utilisé pour les comptages
HORIZON = pd.Timedelta(days=10)   # période où l'on regarde le churn
CUTOFFS_TRAIN = pd.to_datetime(["2018-10-21", "2018-10-31", "2018-11-10"])
CUTOFF_TEST = pd.Timestamp("2018-11-20")


MOMENTUM_SPAN = 20  # jours : la plus ancienne coupure (21/10) n'a que 20 jours d'historique


def build_momentum_features(df, cutoff, span=MOMENTUM_SPAN):
    """Features d'évolution récente, calculées sur les `span` derniers jours avant `cutoff`.

    Limitées à `span` jours pour être comparables entre coupures (et avec le test).
    """
    hist = df[(df["time"] < cutoff) & (df["time"] >= cutoff - pd.Timedelta(days=span))]
    u = hist["userId"]
    age = (cutoff - hist["time"]) / pd.Timedelta(days=1)   # ancienneté de l'événement, en jours
    page = hist["page"]
    song = page.eq("NextSong")

    def count(mask):
        return mask.groupby(u).sum()

    def days_since(p):
        """Jours depuis la dernière visite de la page p (span si jamais vue)."""
        m = page.eq(p)
        return age[m].groupby(u[m]).min()

    last7 = hist[age < 7]
    f = pd.DataFrame({
        # activité récente
        "songs_3d":           count(song & (age < 3)),
        "songs_7d":           count(song & (age < 7)),
        "songs_prev7d":       count(song & (age >= 7) & (age < 14)),
        "songs_span":         count(song),
        "sessions_7d":        last7.groupby("userId")["sessionId"].nunique(),
        "active_days_7d":     last7.assign(day=last7["time"].dt.normalize())
                                   .groupby("userId")["day"].nunique(),
        # signaux d'intention / frictions sur 7 jours
        "downgrade_7d":       count(page.eq("Downgrade") & (age < 7)),
        "advert_7d":          count(page.eq("Roll Advert") & (age < 7)),
        "thumbs_down_7d":     count(page.eq("Thumbs Down") & (age < 7)),
        "error_help_7d":      count(page.isin(["Error", "Help"]) & (age < 7)),
        # part du temps passé en abonnement payant (détecte un passage paid -> free)
        "paid_share_span":    hist["level"].eq("paid").groupby(u).mean(),
    })
    for p in ["Downgrade", "Submit Downgrade", "Submit Upgrade"]:
        f["days_since_" + p.lower().replace(" ", "_")] = days_since(p)

    # tendances : l'activité baisse-t-elle par rapport à la période précédente ?
    f = f.fillna({c: 0 for c in f.columns if not c.startswith(("days_since", "paid_share"))})
    f["trend_songs_7d"] = np.log1p(f["songs_7d"]) - np.log1p(f["songs_prev7d"])
    f["share_songs_3d"] = f["songs_3d"] / f["songs_span"].replace(0, np.nan)
    f["share_songs_7d"] = f["songs_7d"] / f["songs_span"].replace(0, np.nan)
    return f


def build_rate_features(df, cutoff):
    """Rythme d'activité par jour sur TOUT l'historique disponible avant `cutoff`.

    Divisé par le nombre de jours observés (depuis le premier événement) : comparable entre
    les coupures du train (20 à 40 jours d'historique) et le test (50 jours).
    """
    hist = df[df["time"] < cutoff]
    hist = hist[~hist["page"].isin(["Cancel", "Cancellation Confirmation"])]
    g = hist.groupby("userId")
    days_obs = ((cutoff - g["time"].min()) / pd.Timedelta(days=1)).clip(lower=1)

    f = pd.DataFrame({
        "rate_events":      g.size(),
        "rate_sessions":    g["sessionId"].nunique(),
        "active_day_ratio": hist.assign(day=hist["time"].dt.normalize()).groupby("userId")["day"].nunique(),
    })
    pages = pd.crosstab(hist["userId"], hist["page"])
    pages.columns = ["rate_" + p.lower().replace(" ", "_") for p in pages.columns]
    # pas de feature "jours observés" : elle vaut au plus 40 dans le train mais 50 dans le test
    return f.join(pages).div(days_obs, axis=0)


def build_features(df, cutoff, window=WINDOW, momentum=False, rates=False):
    # Conversion seulement si besoin (ex. CSV) : évite de copier tout le DataFrame
    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        df = df.assign(time=pd.to_datetime(df["time"]),
                       registration=pd.to_datetime(df["registration"]))

    hist = df[df["time"] < cutoff].sort_values(["userId", "time"])   # tout le passé
    recent = hist[hist["time"] >= cutoff - window]                   # fenêtre récente
    recent = recent.assign(day=recent["time"].dt.normalize())

    gh = hist.groupby("userId")
    gr = recent.groupby("userId")
    songs = recent[recent["page"] == "NextSong"].groupby("userId")

    feats = pd.DataFrame({
        "days_since_last": (cutoff - gh["time"].max()).dt.days,
        "seniority_days":  (cutoff - gh["registration"].first()).dt.days,
        "is_paid":         gh["level"].last().eq("paid").astype(int),
        "is_male":         gh["gender"].first().eq("M").astype(int),
    })
    feats = feats.join(pd.DataFrame({
        "nb_events":       gr.size(),
        "nb_sessions":     gr["sessionId"].nunique(),
        "nb_active_days":  gr["day"].nunique(),
        "nb_songs":        songs.size(),
        "total_listening": songs["length"].sum(),
        "nb_artists":      songs["artist"].nunique(),
    }))

    pages = pd.crosstab(recent["userId"], recent["page"]).add_prefix("page_")
    feats = feats.join(pages)
    feats = feats.drop(columns=["page_Cancel", "page_Cancellation Confirmation",
                                "page_NextSong"], errors="ignore")

    n = feats["nb_songs"].replace(0, np.nan)
    feats["thumbs_up_rate"] = feats.get("page_Thumbs Up", 0) / n
    feats["thumbs_down_rate"] = feats.get("page_Thumbs Down", 0) / n
    feats["songs_per_session"] = feats["nb_songs"] / feats["nb_sessions"].replace(0, np.nan)
    feats["songs_per_day"] = feats["nb_songs"] / feats["nb_active_days"].replace(0, np.nan)

    if momentum:
        m = build_momentum_features(df, cutoff)
        feats = feats.join(m)
        # valeurs neutres pour les utilisateurs absents des derniers jours
        ds = [c for c in m.columns if c.startswith("days_since")]
        feats[ds] = feats[ds].fillna(MOMENTUM_SPAN)
        feats["paid_share_span"] = feats["paid_share_span"].fillna(feats["is_paid"])
    if rates:
        feats = feats.join(build_rate_features(df, cutoff))
    return feats.fillna(0)


def build_labels(df, cutoff, horizon=HORIZON):
    t = pd.to_datetime(df["time"])
    cancel = df["page"] == "Cancellation Confirmation"
    already_gone = df.loc[cancel & (t < cutoff), "userId"].unique()
    churn_window = df.loc[cancel & (t >= cutoff) & (t < cutoff + horizon), "userId"].unique()
    return already_gone, churn_window


def build_train_set(df, cutoffs=CUTOFFS_TRAIN, window=WINDOW, momentum=False, rates=False):
    """Renvoie X, y et la date de coupure de chaque ligne (index = userId)."""
    Xs, ys, cs = [], [], []
    for c in cutoffs:
        Xc = build_features(df, c, window=window, momentum=momentum, rates=rates)
        gone, churn = build_labels(df, c)
        Xc = Xc.drop(index=gone, errors="ignore")
        Xs.append(Xc)
        ys.append(pd.Series(Xc.index.isin(churn).astype(int), index=Xc.index, name="churn"))
        cs.append(pd.Series(c, index=Xc.index, name="cutoff"))
    X = pd.concat(Xs).fillna(0)
    y = pd.concat(ys)
    cutoff = pd.concat(cs)
    return X, y, cutoff
