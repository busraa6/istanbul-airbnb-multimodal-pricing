"""Loading, target cleaning and train/test splitting for the Inside Airbnb Istanbul snapshot."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SNAPSHOT = "2026-09-25"
LISTINGS_URL = (
    "https://data.insideairbnb.com/turkey/marmara/istanbul/"
    f"{SNAPSHOT}/data/listings.csv.gz"
)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_PATH = DATA_DIR / "raw" / "listings.csv.gz"

TARGET = "log_price"

# Columns that are the price itself, a function of the price, or only identifiers/URLs.
# `price_quote_*` holds a scraped quote for a specific stay and `estimated_revenue_l365d`
# is price x estimated occupancy, so both leak the target directly.
LEAKY_COLUMNS = [
    "price_quote_checkin_date",
    "price_quote_checkout_date",
    "price_quote_total_price",
    "price_quote_price_per_night",
    "price_quote_raw",
    "estimated_revenue_l365d",
]
ID_URL_COLUMNS = [
    "listing_url", "scrape_id", "last_scraped", "source", "host_url", "host_profile_id",
    "host_profile_url", "host_name", "host_thumbnail_url", "host_picture_url",
    "calendar_last_scraped", "calendar_updated", "license", "neighbourhood",
    "neighbourhood_group_cleansed", "host_neighbourhood", "host_location",
]


def download(url: str = LISTINGS_URL, dest: Path = RAW_PATH) -> Path:
    """Download the listings snapshot once (about 14 MB)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def clean_price(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")


def load_listings(path: Path = RAW_PATH, iqr_factor: float = 1.5) -> pd.DataFrame:
    """Load listings, build the log-price target and remove extreme prices.

    Outliers are removed on log(price) with the 1.5 x IQR rule, as in the original project.
    This is done once on the whole snapshot, before the split, because it defines which
    listings are in scope (it uses only the target's own distribution, not features).
    """
    df = pd.read_csv(path)
    df["price"] = clean_price(df["price"])
    df = df[df["price"] > 0].copy()
    df[TARGET] = np.log1p(df["price"])

    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    keep = df[TARGET].between(q1 - iqr_factor * iqr, q3 + iqr_factor * iqr)
    df = df[keep].drop(columns=LEAKY_COLUMNS + ID_URL_COLUMNS, errors="ignore")
    return df.reset_index(drop=True)


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Hold out a test set grouped by host.

    Hosts with many listings often copy the same title, description and price, so a plain
    random split would put near-duplicates on both sides. Grouping by `host_id` keeps every
    host entirely in train or entirely in test.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df["host_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
