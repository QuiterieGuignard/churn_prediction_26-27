import pandas as pd
import numpy as np

WINDOW = pd.Timedelta(days=20)    # historique utilisé pour les comptages
HORIZON = pd.Timedelta(days=10)   # période où l'on regarde le churn
CUTOFFS_TRAIN = pd.to_datetime(["2018-10-21", "2018-10-31", "2018-11-10"])
CUTOFF_TEST = pd.Timestamp("2018-11-20")


def build_features(df, cutoff, window=WINDOW):
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["registration"] = pd.to_datetime(df["registration"])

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
    return feats.fillna(0)


def build_labels(df, cutoff, horizon=HORIZON):
    t = pd.to_datetime(df["time"])
    cancel = df["page"] == "Cancellation Confirmation"
    already_gone = df.loc[cancel & (t < cutoff), "userId"].unique()
    churn_window = df.loc[cancel & (t >= cutoff) & (t < cutoff + horizon), "userId"].unique()
    return already_gone, churn_window


def build_train_set(df, cutoffs=CUTOFFS_TRAIN):
    Xs, ys = [], []
    for c in cutoffs:
        Xc = build_features(df, c)
        gone, churn = build_labels(df, c)
        Xc = Xc.drop(index=gone, errors="ignore")
        Xs.append(Xc)
        ys.append(pd.Series(Xc.index.isin(churn).astype(int), index=Xc.index, name="churn"))
    X = pd.concat(Xs).fillna(0)
    y = pd.concat(ys)
    return X, y
