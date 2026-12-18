"""Shared settings. Change things here, not in individual experiment scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "dataset.csv"          # Kaggle file, unchanged
CLEAN_CSV = ROOT / "data" / "processed" / "tracks_clean.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Five genres (decided Dec 14). Fallback pair if rock/alt-rock overlap too much:
# replace "rock", "alt-rock" with "house", "edm".
GENRES = ["classical", "hip-hop", "metal", "rock", "alt-rock"]

# Cap tracks per artist so one artist can't dominate a genre or a split
# (Mozart alone was 259 of 800 classical tracks, which skewed every test split).
MAX_TRACKS_PER_ARTIST = 30

# Every experiment repeats over these seeds (guide requires >= 5 trials).
SEEDS = [0, 1, 2, 3, 4]
N_FOLDS = 5          # cross-validation folds inside the training/validation portion
TEST_FRACTION = 0.2  # held-out test set (1 / N_TEST_SPLITS)

# ---- Features (matches Section I.B of the draft) ----
NUMERIC = [
    "popularity", "duration_ms", "danceability", "energy", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo",
]
AUDIO_DESCRIPTORS = [n for n in NUMERIC if n not in ("popularity", "duration_ms")]
CATEGORICAL = ["key", "time_signature"]   # one-hot encoded
BINARY = ["mode", "explicit"]             # already 0/1

LABEL = "track_genre"
GROUP = "primary_artist"  # first artist listed; used so no artist is in both train and test

FEATURE_SETS = {
    # Exp 1-4 and Exp 5 (i)
    "all_audio": {"numeric": NUMERIC, "categorical": CATEGORICAL, "binary": BINARY},
    # Exp 5 (iii)
    "audio_plus_artist": {"numeric": NUMERIC, "categorical": CATEGORICAL + [GROUP], "binary": BINARY},
    # Exp 5 (ii): only the nine continuous Spotify audio descriptors. Drops track
    # metadata (popularity, duration, explicit) and key/mode/time signature.
    # Chosen up front, not from results, so it does not peek at validation scores.
    "reduced": {"numeric": AUDIO_DESCRIPTORS, "categorical": [], "binary": []},
}
