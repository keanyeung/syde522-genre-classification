"""Run once: python -m scripts.clean_data
Reads data/raw/dataset.csv, writes data/processed/tracks_clean.csv,
results/genre_counts.csv and results/cleaning_log.csv."""
import pandas as pd

from src import config as C
from src.data import clean, split


def main():
    raw = pd.read_csv(C.RAW_CSV)
    df, log = clean(raw)

    C.CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(C.CLEAN_CSV, index=False)

    log_df = pd.DataFrame(log, columns=["step", "rows_remaining"])
    log_df["rows_removed"] = (-log_df["rows_remaining"].diff()).fillna(0).astype(int)
    log_df.to_csv(C.RESULTS_DIR / "cleaning_log.csv", index=False)

    # Before/after counts per genre (for the dataset table in the paper)
    before = raw[raw[C.LABEL].isin(C.GENRES)][C.LABEL].value_counts().rename("before")
    after = df[C.LABEL].value_counts().rename("after")
    counts = pd.concat([before, after], axis=1).reindex(C.GENRES)
    counts["artists"] = df.groupby(C.LABEL)[C.GROUP].nunique().reindex(C.GENRES)
    counts.to_csv(C.RESULTS_DIR / "genre_counts.csv")

    print(log_df.to_string(index=False), "\n")
    print(counts.to_string(), "\n")

    # Check the artist-grouped split for seed 0
    s = split(df, seed=0)
    test_share = df.iloc[s["test"]][C.LABEL].value_counts(normalize=True).reindex(C.GENRES)
    print(f"Seed 0: dev={len(s['dev'])}, test={len(s['test'])} "
          f"({len(s['test']) / len(df):.1%})")
    print("Test-set genre share:", test_share.round(3).to_dict())
    overlap = set(df.iloc[s["dev"]][C.GROUP]) & set(df.iloc[s["test"]][C.GROUP])
    print("Artists in both dev and test:", len(overlap))


if __name__ == "__main__":
    main()
