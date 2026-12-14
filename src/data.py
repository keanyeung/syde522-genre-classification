"""Loading, cleaning, preprocessing and splitting. Both of us import from here so
every experiment uses identical data and identical splits."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


# ---------------------------------------------------------------- cleaning
def clean(raw: pd.DataFrame, genres=C.GENRES, drop_rereleases=True):
    """Return (clean_df, log). log is a list of (step, rows_remaining) for the paper."""
    log = []
    df = raw.loc[:, ~raw.columns.str.startswith("Unnamed")].copy()
    log.append(("raw dataset", len(df)))

    missing = set(genres) - set(df[C.LABEL].unique())
    if missing:
        raise ValueError(f"Genres not in dataset: {missing}")

    df = df[df[C.LABEL].isin(genres)]
    log.append(("keep selected genres", len(df)))

    df = df.dropna(subset=["track_id", "artists", "track_name"])
    log.append(("drop rows with missing artist/track", len(df)))

    # Same track_id filed under 2+ of our genres -> ambiguous label, drop every copy.
    n_genres = df.groupby("track_id")[C.LABEL].nunique()
    conflicting = n_genres[n_genres > 1].index
    df = df[~df["track_id"].isin(conflicting)]
    log.append(("drop track_ids with conflicting genres", len(df)))

    # Same track_id repeated within one genre -> keep one copy.
    df = df.drop_duplicates(subset="track_id")
    log.append(("drop repeated track_ids", len(df)))

    df[C.GROUP] = df["artists"].str.split(";").str[0].str.strip()

    if drop_rereleases:
        # Same song (name + primary artist) on several albums under different track_ids.
        key = df["track_name"].str.lower().str.strip() + "||" + df[C.GROUP].str.lower()
        n_g = df.groupby(key)[C.LABEL].transform("nunique")
        df = df[n_g == 1]                       # re-release in two genres -> drop all
        log.append(("drop re-releases with conflicting genres", len(df)))
        df = df.loc[~key.loc[df.index].duplicated()]
        log.append(("drop repeated re-releases", len(df)))

    if C.MAX_TRACKS_PER_ARTIST:
        # Random (but fixed, seed 0) subset of each artist's tracks.
        df = (df.sample(frac=1, random_state=0)
                .groupby(C.GROUP).head(C.MAX_TRACKS_PER_ARTIST)
                .sort_index())
        log.append((f"cap at {C.MAX_TRACKS_PER_ARTIST} tracks per artist", len(df)))

    df["explicit"] = df["explicit"].astype(int)
    df["mode"] = df["mode"].astype(int)
    return df.reset_index(drop=True), log


def load_clean():
    """What experiment scripts should call."""
    return pd.read_csv(C.CLEAN_CSV)


# ----------------------------------------------------------- preprocessing
def make_preprocessor(feature_set="all_audio"):
    """Scaler/encoder. Put inside a Pipeline so it is fit on training folds only."""
    fs = C.FEATURE_SETS[feature_set]
    parts = [("num", StandardScaler(), fs["numeric"])]
    if fs["categorical"]:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), fs["categorical"]))
    if fs["binary"]:
        parts.append(("bin", "passthrough", fs["binary"]))
    return ColumnTransformer(parts)


# ----------------------------------------------------------------- splits
def split(df, seed, group_by_artist=True):
    """Return dict with 'dev' and 'test' row indices plus 'folds' (list of
    (train_idx, val_idx) into the dev rows, as positions in df).

    group_by_artist=True: no artist appears on both sides of any split.
    group_by_artist=False: plain stratified random split (only for the Exp 5
    memorization comparison).
    """
    y = df[C.LABEL].to_numpy()
    groups = df[C.GROUP].to_numpy()
    n_test_splits = round(1 / C.TEST_FRACTION)

    if group_by_artist:
        outer = StratifiedGroupKFold(n_test_splits, shuffle=True, random_state=seed)
        dev, test = next(outer.split(df, y, groups))
        inner = StratifiedGroupKFold(C.N_FOLDS, shuffle=True, random_state=seed)
        folds = [(dev[tr], dev[va]) for tr, va in inner.split(dev, y[dev], groups[dev])]
    else:
        outer = StratifiedKFold(n_test_splits, shuffle=True, random_state=seed)
        dev, test = next(outer.split(df, y))
        inner = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed)
        folds = [(dev[tr], dev[va]) for tr, va in inner.split(dev, y[dev])]

    return {"dev": dev, "test": test, "folds": folds}
