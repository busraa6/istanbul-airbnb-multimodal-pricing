"""Grouped K-fold stacking ensemble and the per-source ablation.

Price-dependent features (word scores, amenity scores, neighbourhood encoding) and the CLIP
PCA are fitted on the training rows of each fold only, then applied to that fold's validation
rows and to the test set.

Usage:
    python -m airbnb_pricing.train            # everything, writes results/metrics.json
    python -m airbnb_pricing.train --quick    # LightGBM only, fewer trees (smoke test)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBRegressor

from .data import DATA_DIR, TARGET, download, load_listings, split
from .features import TargetAwareFeatures, basic_features, image_features

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
CLIP_PATH = DATA_DIR / "processed" / "clip_features.parquet"
SEED = 42
N_FOLDS = 5
N_PCA = 16

LOCATION = ["latitude", "longitude", "location_score", "neighbourhood_score"]
TEXT = ["name_score", "description_score", "host_about_score", "property_type_score", "amenities_score"]


def make_models(quick: bool = False) -> dict:
    n = 300 if quick else 1500
    models = {
        "LightGBM": LGBMRegressor(n_estimators=n, learning_rate=0.03, num_leaves=63,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  min_child_samples=20, random_state=SEED, verbose=-1),
    }
    if quick:
        return models
    models["XGBoost"] = XGBRegressor(n_estimators=n, learning_rate=0.03, max_depth=7,
                                     subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                                     tree_method="hist", random_state=SEED)
    models["CatBoost"] = CatBoostRegressor(iterations=n, learning_rate=0.05, depth=7,
                                           random_seed=SEED, verbose=0, thread_count=-1)
    models["MLP"] = make_pipeline(
        # Counts such as minimum_nights are extremely heavy-tailed; a quantile transform keeps
        # one extreme fold from blowing up the network (plain standard scaling did).
        SimpleImputer(strategy="median"), QuantileTransformer(output_distribution="normal", random_state=SEED),
        MLPRegressor(hidden_layer_sizes=(256, 128, 64), alpha=1e-3, learning_rate_init=1e-3,
                     early_stopping=True, max_iter=300, random_state=SEED),
    )
    return models


@dataclass
class FeatureSet:
    """Which feature groups to use. CLIP PCA is fitted per fold (unsupervised)."""
    location: bool = True
    text: bool = True
    image: bool = True
    clip_pca: bool = False
    name: str = "all"
    drop: list = field(default_factory=list)

    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in X.columns if not c.startswith("clip_")]
        if not self.location:
            cols = [c for c in cols if c not in LOCATION]
        if not self.text:
            cols = [c for c in cols if c not in TEXT]
        if not self.image:
            cols = [c for c in cols if c != "image_luxury_score"]
        return X[[c for c in cols if c not in self.drop]]


def build(df_fit, y_fit, frames, base, clip_cols, fs: FeatureSet):
    """Fit target-aware features (and PCA) on df_fit; return matrices for every frame."""
    taf = TargetAwareFeatures().fit(df_fit, y_fit)
    out = [pd.concat([base[i], taf.transform(f)], axis=1) for i, f in enumerate(frames)]
    out = [fs.select(X) for X in out]
    if fs.clip_pca:
        imp = SimpleImputer(strategy="mean").fit(clip_cols[0])
        pca = PCA(n_components=N_PCA, random_state=SEED).fit(imp.transform(clip_cols[0]))
        for i in range(len(out)):
            comps = pca.transform(imp.transform(clip_cols[i]))
            out[i] = pd.concat([out[i], pd.DataFrame(comps, index=out[i].index,
                                                      columns=[f"clip_pc{k}" for k in range(N_PCA)])], axis=1)
    return out


def rmse(y, p) -> float:
    return float(root_mean_squared_error(y, p))


def run_cv(train: pd.DataFrame, test: pd.DataFrame, clip, fs: FeatureSet, models: dict) -> dict:
    """K-fold OOF predictions for each base model + Ridge stack, and averaged test predictions."""
    y, y_test = train[TARGET].values, test[TARGET].values
    base_tr, base_te = basic_features(train), basic_features(test)
    img_tr, img_te = image_features(train, clip, True), image_features(test, clip, True)
    emb = [c for c in img_tr.columns if c.startswith("clip_")]
    base_tr = pd.concat([base_tr, img_tr.drop(columns=emb)], axis=1)
    base_te = pd.concat([base_te, img_te.drop(columns=emb)], axis=1)
    emb_tr, emb_te = img_tr[emb], img_te[emb]

    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(train, groups=train["host_id"]))
    oof = {m: np.zeros(len(train)) for m in models}
    test_pred = {m: np.zeros(len(test)) for m in models}

    for tr, va in folds:
        X_tr, X_va, X_te_k = build(
            train.iloc[tr], y[tr], [train.iloc[tr], train.iloc[va], test],
            [base_tr.iloc[tr], base_tr.iloc[va], base_te],
            [emb_tr.iloc[tr], emb_tr.iloc[va], emb_te], fs)
        for name, model in models.items():
            model.fit(X_tr, y[tr])
            oof[name][va] = model.predict(X_va)
            test_pred[name] += model.predict(X_te_k) / N_FOLDS

    result = {"n_features": int(X_tr.shape[1]), "models": {}}
    for name in models:
        result["models"][name] = {"cv_rmse": rmse(y, oof[name]), "test_rmse": rmse(y_test, test_pred[name])}

    if len(models) > 1:
        meta = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(np.column_stack(list(oof.values())), y)
        stack_oof = meta.predict(np.column_stack(list(oof.values())))
        stack_test = meta.predict(np.column_stack(list(test_pred.values())))
        result["models"]["Stack (Ridge)"] = {
            "cv_rmse": rmse(y, stack_oof), "test_rmse": rmse(y_test, stack_test),
            "weights": dict(zip(models, map(float, meta.coef_))),
        }
        final = stack_test
    else:
        final = next(iter(test_pred.values()))

    ape = np.abs(np.expm1(final) - np.expm1(y_test)) / np.expm1(y_test)
    result["test_extra"] = {
        "mae_try": float(mean_absolute_error(np.expm1(y_test), np.expm1(final))),
        "r2_log": float(r2_score(y_test, final)),
        "median_ape": float(np.median(ape)),
        "share_within_25pct": float(np.mean(ape <= 0.25)),
        "share_within_50pct": float(np.mean(ape <= 0.50)),
    }
    result["_test_pred"] = final
    if hasattr(models.get("LightGBM"), "feature_importances_"):
        result["lgbm_importance"] = dict(zip(X_tr.columns, models["LightGBM"].booster_
                                             .feature_importance("gain").tolist()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    df = load_listings(download())
    train, test = split(df)
    clip = pd.read_parquet(CLIP_PATH) if CLIP_PATH.exists() else None
    print(f"{len(df)} listings after cleaning: {len(train)} train / {len(test)} test, "
          f"CLIP features: {'yes' if clip is not None else 'no'}")

    metrics = {
        "data": {"n_listings": len(df), "n_train": len(train), "n_test": len(test),
                 "n_hosts": int(df["host_id"].nunique()),
                 "median_price_try": float(df["price"].median())},
        "baseline_train_mean_test_rmse": rmse(test[TARGET], np.full(len(test), train[TARGET].mean())),
    }

    full = FeatureSet(image=clip is not None, clip_pca=clip is not None)
    print("\n== stacking ensemble ==")
    res = run_cv(train, test, clip, full, make_models(args.quick))
    pred = res.pop("_test_pred")
    metrics["ensemble"] = res
    for m, r in res["models"].items():
        print(f"  {m:14s} CV RMSE {r['cv_rmse']:.4f}   test RMSE {r['test_rmse']:.4f}")
    pd.DataFrame({"id": test["id"], "log_price": test[TARGET], "pred": pred}).to_csv(
        RESULTS_DIR / "test_predictions.csv", index=False)

    print("\n== ablation (LightGBM) ==")
    ablations = [
        FeatureSet(location=False, text=False, image=False, name="tabular"),
        FeatureSet(text=False, image=False, name="+ location"),
        FeatureSet(image=False, name="+ text scores"),
    ]
    if clip is not None:
        ablations += [FeatureSet(name="+ CLIP luxury score"),
                      FeatureSet(clip_pca=True, name="+ CLIP embedding PCA-16")]
    metrics["ablation"] = {}
    for fs in ablations:
        res = run_cv(train, test, clip, fs, {"LightGBM": make_models(args.quick)["LightGBM"]})
        r = res["models"]["LightGBM"]
        metrics["ablation"][fs.name] = {**r, "n_features": res["n_features"]}
        print(f"  {fs.name:26s} CV {r['cv_rmse']:.4f}  test {r['test_rmse']:.4f}  ({res['n_features']} features)")

    metrics["runtime_min"] = round((time.time() - t0) / 60, 1)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved results/metrics.json ({metrics['runtime_min']} min)")


RESULTS_DIR.mkdir(exist_ok=True)

if __name__ == "__main__":
    main()
