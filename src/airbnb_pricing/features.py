"""Feature engineering.

Two kinds of features are kept apart:

* `basic_features` is row-wise and uses no statistics of other rows, so it can be computed
  once for the whole dataset.
* `TargetAwareFeatures` learns from the training prices (word-price correlations, neighbourhood
  price levels, amenity values). It is fitted on the training rows of each cross-validation fold
  and applied to the held-out rows, so no listing is scored with its own price.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


# Price "hubs" chosen by domain knowledge in the original project: city centre, Bosphorus
# shore, islands and holiday-villa districts. Each listing gets sum(exp(-0.3 * km to hub)).
HUBS = {
    "Besiktas": (41.0422, 29.0067),
    "Sariyer": (41.1663, 29.0541),
    "Beyoglu": (41.0286, 28.9744),
    "Sisli": (41.0526, 28.9873),
    "Adalar": (40.8744, 29.0911),
    "Sile": (41.1764, 29.6134),
    "Silivri": (41.0729, 28.2413),
    "Basaksehir": (41.0977, 28.8065),
    "Zeytinburnu": (40.9881, 28.9036),
}
DECAY = 0.3

NUMERIC_COLUMNS = [
    "accommodates", "bedrooms", "beds", "minimum_nights", "maximum_nights",
    "availability_30", "availability_60", "availability_90", "availability_365",
    "number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d", "reviews_per_month",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
    "review_scores_value", "host_listings_count",
    "calculated_host_listings_count", "calculated_host_listings_count_entire_homes",
    "calculated_host_listings_count_private_rooms", "calculated_host_listings_count_shared_rooms",
    "latitude", "longitude",
]
FLAG_COLUMNS = ["host_is_superhost", "host_has_profile_pic", "host_identity_verified", "has_availability"]
TEXT_COLUMNS = {  # column -> min_df used by the original project
    "name": 20,
    "description": 20,
    "host_about": 20,
    "property_type": 10,
}
# The 2026 Inside Airbnb snapshot no longer publishes host_since, host response time/rate,
# acceptance rate, instant_bookable or neighborhood_overview, which the original project used.
# Host experience now comes from hosts_time_as_host_years/months.


# ----------------------------------------------------------------------------- row-wise

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def extract_bathrooms(text) -> float:
    if not isinstance(text, str):
        return np.nan
    text = text.lower()
    if "half-bath" in text or "half bath" in text:
        return 0.5
    match = re.search(r"\d+(\.\d+)?", text)
    return float(match.group()) if match else np.nan


def parse_amenities(text) -> list[str]:
    try:
        items = json.loads(text)
    except (TypeError, ValueError):
        return []
    return [re.sub(r"\s+", "_", str(item).strip().lower()) for item in items]


def basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    for col in FLAG_COLUMNS:
        out[col] = df[col].map({"t": 1.0, "f": 0.0})

    # Beds and bedrooms fill each other (assumption from the original: two beds per bedroom).
    beds, bedrooms = out["beds"].copy(), out["bedrooms"].copy()
    out["beds"] = beds.fillna(bedrooms * 2)
    out["bedrooms"] = bedrooms.fillna(beds // 2)

    text = df["bathrooms_text"].fillna("").str.lower()
    out["bathrooms"] = df["bathrooms_text"].map(extract_bathrooms)
    out["bathrooms_shared"] = text.str.contains("shared").astype(float)

    out["host_experience_years"] = (pd.to_numeric(df["hosts_time_as_host_years"], errors="coerce")
                                    + pd.to_numeric(df["hosts_time_as_host_months"], errors="coerce") / 12)

    for room in ["Entire home/apt", "Private room", "Hotel room", "Shared room"]:
        out[f"room_{room.split()[0].lower()}"] = (df["room_type"] == room).astype(float)

    out["n_amenities"] = df["amenities"].map(lambda s: len(parse_amenities(s)))
    out["description_length"] = df["description"].fillna("").str.len()

    gravity = np.zeros(len(df))
    for lat, lon in HUBS.values():
        gravity += np.exp(-DECAY * haversine_km(df["latitude"].values, df["longitude"].values, lat, lon))
    out["location_score"] = gravity
    return out


# ----------------------------------------------------------------------------- target-aware

def clean_text(text) -> str:
    """Strip HTML and keep letters only. Unlike the original ([^a-zA-Z]) this keeps Turkish
    letters, so "Beşiktaş" is not reduced to "beikta"."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^\w\s]|[\d_]", " ", text)
    return text.lower()


def _pearson_with_target(counts, y: np.ndarray) -> np.ndarray:
    """Pearson correlation between word presence (binary) and y, computed on a sparse matrix."""
    present = (counts > 0).astype(np.float64)
    n = present.shape[0]
    mean_x = np.asarray(present.mean(axis=0)).ravel()
    mean_y = y.mean()
    cov = np.asarray(present.T @ y).ravel() / n - mean_x * mean_y
    std_x = np.sqrt(mean_x * (1 - mean_x))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / (std_x * y.std())
    return np.nan_to_num(corr)


class WordPriceScorer:
    """Score = mean correlation (with log price) of the known words in a text.

    `aggregate="sum"` is used for amenities, where having more valuable amenities should add up.
    """

    def __init__(self, column: str, min_df: int = 20, analyzer=None, aggregate: str = "mean"):
        self.column, self.min_df, self.aggregate = column, min_df, aggregate
        if analyzer is None:
            self.vec = CountVectorizer(min_df=min_df, stop_words="english", preprocessor=clean_text)
        else:
            self.vec = CountVectorizer(min_df=min_df, analyzer=analyzer)

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        counts = self.vec.fit_transform(df[self.column].fillna(""))
        self.corr_ = _pearson_with_target(counts, np.asarray(y, dtype=np.float64))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        counts = self.vec.transform(df[self.column].fillna("")).astype(np.float64)
        total = np.asarray(counts @ self.corr_).ravel()
        if self.aggregate == "sum":
            return total
        n_known = np.asarray(counts.sum(axis=1)).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(n_known > 0, total / n_known, np.nan)


class TargetAwareFeatures:
    """All features that look at the training prices. Fit on fold-train rows only."""

    def __init__(self, smoothing: float = 20.0):
        self.smoothing = smoothing

    def fit(self, df: pd.DataFrame, y):
        y = np.asarray(y, dtype=np.float64)
        self.scorers_ = {
            f"{col}_score": WordPriceScorer(col, min_df).fit(df, y)
            for col, min_df in TEXT_COLUMNS.items()
        }
        self.scorers_["amenities_score"] = WordPriceScorer(
            "amenities", min_df=20, analyzer=parse_amenities, aggregate="sum"
        ).fit(df, y)

        # Smoothed mean log price per neighbourhood.
        self.global_mean_ = y.mean()
        stats = pd.DataFrame({"n": df["neighbourhood_cleansed"].values, "y": y}).groupby("n")["y"]
        count, mean = stats.count(), stats.mean()
        self.neigh_map_ = ((count * mean + self.smoothing * self.global_mean_)
                           / (count + self.smoothing)).to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for name, scorer in self.scorers_.items():
            out[name] = scorer.transform(df)
        out["neighbourhood_score"] = (
            df["neighbourhood_cleansed"].map(self.neigh_map_).fillna(self.global_mean_).astype(float)
        )
        return out


def image_features(df: pd.DataFrame, clip: pd.DataFrame | None, with_embeddings: bool = False) -> pd.DataFrame:
    """Join CLIP features by listing id. Embedding PCA is fitted later, inside each fold."""
    out = pd.DataFrame(index=df.index)
    if clip is None:
        return out
    merged = df[["id"]].merge(clip, on="id", how="left")
    out["image_luxury_score"] = merged["image_luxury_score"].values
    if with_embeddings:
        emb_cols = [c for c in clip.columns if c.startswith("clip_")]
        out = pd.concat([out, merged[emb_cols].set_index(out.index)], axis=1)
    return out
