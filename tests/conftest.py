"""Shared fixtures: a small synthetic dataset with the cleaned CSV's schema, and
output folders redirected to a temporary directory."""
import numpy as np
import pandas as pd
import pytest

from src import config

ARTISTS_PER_GENRE = 10
TRACKS_PER_ARTIST = 6


def make_tracks(seed=0):
    """300 synthetic tracks; genre shifts the numeric feature means so models can learn."""
    rng = np.random.default_rng(seed)
    rows = []
    for genre_index, genre in enumerate(config.GENRES):
        for artist_index in range(ARTISTS_PER_GENRE):
            artist = f"{genre}-artist-{artist_index}"
            for track in range(TRACKS_PER_ARTIST):
                row = {"track_id": f"{artist}-{track}", "artists": artist,
                       "album_name": "album", "track_name": f"track {track}",
                       config.LABEL: genre, config.GROUP: artist,
                       "key": int(rng.integers(12)), "time_signature": int(rng.choice([3, 4, 5])),
                       "mode": int(rng.integers(2)), "explicit": int(rng.integers(2))}
                for feature_index, feature in enumerate(config.NUMERIC):
                    shift = genre_index * ((feature_index % 3) - 1) * 0.8
                    row[feature] = rng.normal(loc=shift, scale=1.0)
                rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def tracks():
    return make_tracks()


@pytest.fixture
def output_dirs(tmp_path, monkeypatch):
    """Send every results/ and figures/ write to a temporary folder."""
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    return tmp_path
