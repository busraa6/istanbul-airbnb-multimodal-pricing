"""Figures for the README, built from results/metrics.json and results/test_predictions.csv.

Usage:  python -m airbnb_pricing.plots
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .data import TARGET, clean_price, download, load_listings, split  # noqa: E402
from .features import HUBS, TargetAwareFeatures, basic_features  # noqa: E402
from .train import RESULTS_DIR  # noqa: E402

FIG_DIR = RESULTS_DIR.parent / "docs" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def model_chart(m: dict) -> None:
    """Dot plot of CV and test RMSE per model (differences are small, so no truncated bars)."""
    res = m["ensemble"]["models"]
    names = list(res)
    cv, test = [res[n]["cv_rmse"] for n in names], [res[n]["test_rmse"] for n in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(names) + 1.5))
    for i in y:
        ax.plot([cv[i], test[i]], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter(cv, y, s=64, color=BLUE, marker="s", edgecolors="white", linewidths=1.5, zorder=3,
               label="5-fold cross-validation (grouped by host)")
    ax.scatter(test, y, s=64, color=AQUA, marker="D", edgecolors="white", linewidths=1.5, zorder=3,
               label="Held-out test (unseen hosts)")
    for i in y:
        ax.text(test[i] + 0.002, i, f"{test[i]:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, names)
    ax.set_ylim(len(names) - 0.5, -0.6)
    ax.set_xlim(min(cv) - 0.01, max(test) + 0.012)
    ax.set_xlabel("RMSE on log(1 + price), lower is better")
    ax.grid(axis="y", visible=False)
    ax.set_title("Base models and the Ridge stack", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.5)
    fig.savefig(FIG_DIR / "models.png")
    plt.close(fig)


def price_distribution(raw: pd.DataFrame, df: pd.DataFrame) -> None:
    """log(1 + price) before cleaning, with the 1.5 x IQR bounds that define the modelled range."""
    log_raw = np.log1p(raw["price"])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(log_raw, bins=80, color=BLUE, edgecolor="white", linewidth=0.5)
    lo, hi = log_raw.quantile(0.25) - 1.5 * (log_raw.quantile(0.75) - log_raw.quantile(0.25)),         log_raw.quantile(0.75) + 1.5 * (log_raw.quantile(0.75) - log_raw.quantile(0.25))
    for b in (lo, hi):
        ax.axvline(b, color=INK2, ls="--", lw=1)
    ax.text(hi + 0.05, ax.get_ylim()[1] * 0.9, "1.5 x IQR bounds", fontsize=8.5, color=INK2)
    ticks = [100, 300, 1000, 3000, 10000, 30000, 100000]
    ax.set_xticks(np.log1p(ticks), [f"{t:,}" for t in ticks])
    ax.set_xlim(np.log1p(150), np.log1p(200000))
    ax.set_xlabel("Nightly price (TRY, log scale)")
    ax.set_ylabel("Listings")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Price distribution: median {df['price'].median():,.0f} TRY", loc="left")
    fig.savefig(FIG_DIR / "price_distribution.png")
    plt.close(fig)


def neighbourhood_chart(df: pd.DataFrame, top: int = 15) -> None:
    g = df.groupby("neighbourhood_cleansed")["price"].agg(["median", "size"])
    g = g[g["size"] >= 100].sort_values("median", ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(g) + 1.1))
    ax.barh(g.index, g["median"], height=0.65, color=BLUE)
    for i, (med, n) in enumerate(zip(g["median"], g["size"])):
        ax.text(med + 60, i, f"{med:,.0f}  (n={n:,})", va="center", fontsize=8, color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, g["median"].max() * 1.3)
    ax.set_xlabel("Median nightly price (TRY)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Most expensive districts (at least 100 listings)", loc="left")
    fig.savefig(FIG_DIR / "neighbourhoods.png")
    plt.close(fig)


def word_chart(train: pd.DataFrame, k: int = 12) -> None:
    """Words in listing titles and amenities most correlated with log price (fitted on train)."""
    taf = TargetAwareFeatures().fit(train, train[TARGET].values)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.27 * 2 * k + 1.2))
    for ax, (key, title) in zip(axes, [("name_score", "Listing title words"), ("amenities_score", "Amenities")]):
        sc = taf.scorers_[key]
        corr = pd.Series(sc.corr_, index=sc.vec.get_feature_names_out()).sort_values()
        sel = pd.concat([corr.head(k), corr.tail(k)])
        labels = [w.replace("_", " ")[:32] for w in sel.index]
        ax.barh(labels, sel.values, height=0.7, color=[ORANGE if v < 0 else BLUE for v in sel.values])
        ax.axvline(0, color=INK2, lw=0.8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Correlation with log price")
        ax.set_title(title, loc="left")
    fig.suptitle("What raises and lowers the price (blue: higher, orange: lower)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "price_words.png")
    plt.close(fig)


def ablation_chart(m: dict) -> None:
    ab = m["ablation"]
    names = list(ab)
    test, cv = [ab[n]["test_rmse"] for n in names], [ab[n]["cv_rmse"] for n in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(names) + 1.6))
    ax.plot(cv, y, color=BLUE, lw=2, marker="s", ms=7, mec="white", label="Cross-validation")
    ax.plot(test, y, color=AQUA, lw=2, marker="D", ms=7, mec="white", label="Held-out test")
    for i, v in enumerate(test):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE on log(1 + price), LightGBM, lower is better")
    ax.grid(axis="y", visible=False)
    ax.set_title("Adding one data source at a time", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    fig.savefig(FIG_DIR / "ablation.png")
    plt.close(fig)


def importance_chart(m: dict, top: int = 15) -> None:
    imp = pd.Series(m["ensemble"]["lgbm_importance"]).sort_values(ascending=False).head(top)
    imp = imp / imp.sum() * 100
    fig, ax = plt.subplots(figsize=(7, 0.32 * top + 1))
    ax.barh(imp.index, imp.values, height=0.65, color=BLUE)
    ax.invert_yaxis()
    ax.set_xlabel("Share of total LightGBM gain among the top features (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Top {top} features", loc="left")
    fig.savefig(FIG_DIR / "feature_importance.png")
    plt.close(fig)


def prediction_chart() -> None:
    pred = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hb = ax.hexbin(pred["log_price"], pred["pred"], gridsize=45, cmap=BLUES, mincnt=1, linewidths=0)
    lo, hi = pred[["log_price", "pred"]].min().min(), pred[["log_price", "pred"]].max().max()
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.set_xlabel("Actual log(1 + price)")
    ax.set_ylabel("Predicted log(1 + price)")
    ax.set_title("Held-out test predictions (stack)", loc="left")
    fig.colorbar(hb, ax=ax, label="Listings")
    fig.savefig(FIG_DIR / "predicted_vs_actual.png")
    plt.close(fig)


def location_map() -> None:
    df = load_listings(download())
    score = basic_features(df)["location_score"]
    offsets = {"Besiktas": (6, 4), "Sisli": (-4, 9), "Beyoglu": (-48, 6), "Zeytinburnu": (-62, -10),
               "Sariyer": (5, 4), "Basaksehir": (-30, 8), "Adalar": (6, -4), "Sile": (5, 5), "Silivri": (5, 5)}
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    sc = ax.scatter(df["longitude"], df["latitude"], c=score, cmap=BLUES, s=3, alpha=0.8, linewidths=0)
    for name, (lat, lon) in HUBS.items():
        ax.plot(lon, lat, marker="X", ms=8, color=ORANGE, mec="white", mew=1)
        ax.annotate(name, (lon, lat), xytext=offsets[name], textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1 / np.cos(np.radians(41)))
    ax.grid(False)
    ax.set_title("Location score around nine price hubs", loc="left")
    fig.colorbar(sc, ax=ax, label="Sum of exp(-0.3 x km to hub)", shrink=0.7, pad=0.02)
    fig.savefig(FIG_DIR / "location_score_map.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads((RESULTS_DIR / "metrics.json").read_text())
    raw = pd.read_csv(download(), usecols=["price"])
    raw["price"] = clean_price(raw["price"])
    raw = raw[raw["price"] > 0]
    df = load_listings(download())
    train, _ = split(df)
    price_distribution(raw, df)
    neighbourhood_chart(df)
    word_chart(train)
    model_chart(m)
    ablation_chart(m)
    importance_chart(m)
    prediction_chart()
    location_map()
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
