# Istanbul Airbnb Price Prediction: Tabular, Text, Location and Image Features

Predicting the nightly price of Istanbul Airbnb listings from listing attributes, free text, location and the cover photo, with a cross-validated stacking ensemble.

<p align="center"><img src="docs/figures/price_words.png" width="820" alt="Title words and amenities most correlated with price"></p>

**Summary.** The model uses 23,664 listings and 64 engineered features from four sources:
- structured listing data
- word-price scores mined from titles, descriptions and amenities
- a distance-decay location score
- CLIP image features from each cover photo

LightGBM, XGBoost, CatBoost and an MLP are stacked with a Ridge meta-learner. The test set holds back 4,726 listings from hosts never seen in training. On it, the stack reaches **RMSE 0.437 on log(1 + price)** (R² 0.64), against 0.731 for always predicting the mean. The median listing is predicted within **24%** of its real price.

**Tech:** Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, PyTorch, Hugging Face Transformers (CLIP), matplotlib

---

## Data

The data is the public [Inside Airbnb](https://insideairbnb.com/get-the-data/) snapshot of Istanbul from 25 September 2026 (`listings.csv.gz`, CC BY 4.0, 27,232 listings, 90 columns). The code downloads it; it is not stored in the repository.

### Cleaning

| Step | Detail |
|---|---|
| Target | `price` is parsed from text (`$` and `,` removed); 24,553 listings have a price. The model predicts `log(1 + price)` because prices are strongly right-skewed |
| Outliers | Listings outside 1.5 × IQR of the log price are removed: 889 listings under 537 or over 26,020 TRY per night. 23,664 remain |
| Dropped columns | Identifiers, URLs, scrape metadata, and columns derived from the price itself (`price_quote_*`, `estimated_revenue_l365d`) |
| Bathrooms | Parsed from free text: "1.5 shared baths" becomes 1.5 plus a shared flag; "half-bath" becomes 0.5 |
| Beds and bedrooms | When one is missing, it is filled from the other (2 beds per bedroom); anything still missing is left to the models |
| Missing reviews | 33% of listings have no reviews yet. Their review scores stay missing: the tree models learn a split for it, and the MLP gets the median |
| Split | 80 / 20, grouped by `host_id`: 18,938 train, 4,726 test, 8,060 hosts. Large hosts reuse titles, descriptions and prices across listings, so a random split would put near-duplicates on both sides |

<p align="center"><img src="docs/figures/price_distribution.png" width="640" alt="Distribution of nightly prices on a log scale with the IQR bounds"></p>

### What the data shows

- **Room type** splits the market: entire homes (69% of listings) have a median of 4,326 TRY per night, private rooms (29%) 2,600 TRY.
- **Stay length:** 31% of listings require 30 nights or more. They are priced as monthly rentals, with a median of 2,209 TRY per night against 4,409 TRY for the rest. This makes `minimum_nights` the strongest single feature.
- **Words in the title** (figure above):
  - Higher prices: "view", "pool", "bosphorus", "galata", "maslak", "luxury" and "br" (bedrooms).
  - Lower prices: "room", "oda" (room), "kiralık" (for rent), "günlük" (daily) and "tek" (single).
  - Titles mix Turkish and English, so the tokenizer keeps Turkish letters.
- **Amenities:** the most price-positive amenities (dishwasher, dining table, microwave, wine glasses) are the ones a full apartment has. "Lock on bedroom door" is the strongest negative one, because it marks a room in a shared flat.
- **Districts:** the islands (Adalar), Zeytinburnu, Şile and Sarıyer have the highest medians. Beyoğlu has the most listings (6,782).

<p align="center"><img src="docs/figures/neighbourhoods.png" width="560" alt="Median price for the 15 most expensive districts"></p>

## Features

| Group | Features | Learned from prices |
|---|---|---|
| Listing | accommodates, bedrooms, beds, bathrooms, shared bath, minimum and maximum nights, availability (30/60/90/365 days), review counts and seven review scores, room type (one-hot), amenity count, description length | no |
| Host | superhost, verified identity, profile picture, years as host, number of listings (total, entire homes, private and shared rooms) | no |
| Location | latitude, longitude, and a **gravity score** (see below) | no |
| Neighbourhood | smoothed mean log price of the listing's district | yes |
| Text | word-price scores for `name`, `description`, `host_about`, `property_type` and `amenities` (see below) | yes |
| Image | CLIP luxury score and 16 PCA components of the CLIP image embedding | no |

Features learned from prices are fitted on the training rows of each cross-validation fold, then applied to that fold's held-out rows. No listing is ever scored using its own price.

### Text mining: word-price scores

Each text column goes through the same steps:

1. A `CountVectorizer` builds a binary word-presence matrix. HTML and digits are stripped, English stop words removed and Turkish letters kept. A word needs to appear in at least 20 listings (10 for `property_type`).
2. The Pearson correlation between each word's presence and log price is computed in closed form on the sparse matrix.
3. A listing's score is the mean correlation of the words it uses.

Amenities are tokenised as whole phrases ("hot tub", "lock on bedroom door"), and their score is the **sum**, so that more valuable amenities add up.

This turns about 4,900 words and amenities into five dense, interpretable features, which suits gradient boosting better than a wide sparse matrix.

### Neighbourhood encoding

Each of the 39 districts is encoded by its mean log price, shrunk toward the global mean: `(n · mean + 20 · global_mean) / (n + 20)`. This stops a small district from getting an extreme value from a handful of listings.

### Location: gravity score

Nine price hubs were chosen by domain knowledge:
- the city centre: Beşiktaş, Beyoğlu, Şişli
- the Bosphorus: Sarıyer
- the islands: Adalar
- holiday-villa districts: Şile, Silivri
- two newer centres: Başakşehir, Zeytinburnu

Each listing scores `Σ exp(-0.3 · d_km)` over the hubs, using the haversine distance. A listing close to any hub scores high, which a single distance to the city centre cannot express.

<p align="center"><img src="docs/figures/location_score_map.png" width="640" alt="Location score map with the nine hubs"></p>

### Image: CLIP

Each listing's cover photo is fetched as a 320 px thumbnail from the Airbnb CDN (about 25 KB; nothing is stored) and encoded with CLIP ViT-B/32. 99% of the photos could be fetched. Two kinds of features come from it:

- **Luxury score:** zero-shot probability that the photo matches "a luxury high-end modern apartment" rather than "a cheap basic room".
- **Embedding PCA:** the normalised 512-d image embedding reduced to 16 principal components (PCA fitted per fold). These carry visual information beyond the single luxury direction, such as room type, view or interior style.

## Model

- **Validation:** 5-fold `GroupKFold` by host on the training set.
- **Base models:**
  - LightGBM: 1,500 trees, learning rate 0.03, 63 leaves, row and column subsampling 0.8
  - XGBoost: 1,500 trees, depth 7, histogram method
  - CatBoost: 1,500 iterations, depth 7
  - MLP: 256-128-64 units, with median imputation, a quantile-normal transform and early stopping. The quantile transform is needed because counts such as `minimum_nights` are heavy-tailed
- **Stacking:**
  - The out-of-fold predictions of the four models train a `RidgeCV` meta-learner.
  - Test predictions are the average of the five fold models, combined with the same Ridge weights.

## Results

| Model | CV RMSE | Test RMSE |
|---|---|---|
| LightGBM | 0.4209 | 0.4390 |
| XGBoost | 0.4197 | 0.4399 |
| CatBoost | 0.4179 | 0.4392 |
| MLP | 0.4820 | 0.4859 |
| **Stack (Ridge)** | **0.4143** | **0.4371** |
| Predict the mean | | 0.7307 |

RMSE is on log(1 + price). On the original price scale, the stack's test predictions have:

- a median absolute percentage error of 23.7%
- 52% of listings within ±25% of the real price, and 81% within ±50%
- a mean absolute error of 1,446 TRY, on a median price of 3,719 TRY

The Ridge weights are CatBoost 0.46, XGBoost 0.33, LightGBM 0.17 and MLP 0.06. The three boosted models make similar errors, so stacking gains only about 0.002 over the best single model.

<p align="center"><img src="docs/figures/models.png" width="620" alt="CV and test RMSE per model"></p>

### Contribution of each data source

LightGBM, adding one feature group at a time:

| Features | Count | CV RMSE | Test RMSE |
|---|---|---|---|
| Listing and host attributes | 38 | 0.4884 | 0.4962 |
| + location (coordinates, gravity, district) | 42 | 0.4574 | 0.4673 |
| + text scores | 47 | 0.4375 | 0.4544 |
| + CLIP luxury score | 48 | 0.4280 | 0.4445 |
| + CLIP embedding PCA-16 | 64 | 0.4209 | **0.4390** |

<p align="center"><img src="docs/figures/ablation.png" width="600" alt="RMSE as feature groups are added"></p>

Every source improves the held-out score:
- Location gives the largest gain (−0.029), then text (−0.013).
- The cover photo is worth −0.015 in total: −0.010 from the one-number luxury score and another −0.005 from the embedding components.

<p align="center">
  <img src="docs/figures/feature_importance.png" width="440" alt="Top 15 features by LightGBM gain">
  <img src="docs/figures/predicted_vs_actual.png" width="380" alt="Predicted vs actual log price on the test set">
</p>

### Limitations

- The listed price is set by the host and changes with the season. A single snapshot cannot see demand or the calendar, which limits how much of the variance any model can explain.
- Only the cover photo is used, though most listings have many more photos.
- Very cheap and very expensive listings are pulled toward the middle (see the scatter plot). This is typical for a squared-error objective on a noisy target.

## Run it

```bash
pip install -r requirements.txt
pip install -e .

python -m airbnb_pricing.images      # CLIP features for all listings (~1 h on CPU)
python -m airbnb_pricing.train       # downloads the snapshot (14 MB), trains the stack and the ablation (~10 min on CPU)
python -m airbnb_pricing.plots       # figures in docs/figures/
```

`train.py --quick` trains only LightGBM, with fewer trees. If the CLIP step has not been run, training runs without image features.

## Project structure

```
src/airbnb_pricing/
  data.py       download, target cleaning, outlier removal, host-grouped split
  features.py   row-wise features, word-price scorer, neighbourhood encoding, location score
  images.py     CLIP luxury score and image embeddings from listing thumbnails
  train.py      grouped K-fold stacking and the ablation
  plots.py      README figures
results/        metrics.json, training log, test predictions
docs/figures/   figures used in this README
```

## Authors

- **Büşra Şahin** and **Gonca Kaplan**: original project (October to December 2025).
- **Büşra Şahin**: this version (December 2026): rebuilt on public data with host-grouped evaluation, CLIP embedding features, the ablation study and documentation.

Data: [Inside Airbnb](https://insideairbnb.com/), licensed under CC BY 4.0.
