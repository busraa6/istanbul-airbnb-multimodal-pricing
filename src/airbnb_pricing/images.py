"""CLIP features for the listing cover photos.

Each listing has one cover photo (`picture_url`). We fetch a 320 px thumbnail from the Airbnb
CDN (no images are stored), encode it with CLIP ViT-B/32 and keep two things per listing:

* `image_luxury_score`: zero-shot probability that the photo matches
  "a luxury high-end modern apartment" rather than "a cheap basic room" (the original idea);
* the normalised 512-d image embedding, used for a small PCA ablation.

Neither uses the price, so they can be computed once for the whole snapshot without leakage.

Usage:  python -m airbnb_pricing.images  [--limit N]
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from .data import DATA_DIR, download

MODEL_ID = "openai/clip-vit-base-patch32"
PROMPTS = ["a cheap basic room", "a luxury high-end modern apartment"]
OUT_PATH = DATA_DIR / "processed" / "clip_features.parquet"


def thumbnail_url(url: str, width: int = 320) -> str:
    """Ask the CDN for a resized copy: /pictures/x.jpg -> /im/pictures/x.jpg?im_w=320."""
    if "muscache.com/pictures/" in url:
        url = url.replace("muscache.com/pictures/", "muscache.com/im/pictures/", 1)
    return f"{url.split('?')[0]}?im_w={width}"


def fetch(url: str, session: requests.Session) -> Image.Image | None:
    try:
        r = session.get(thumbnail_url(url), timeout=20)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return None


def _as_tensor(out) -> torch.Tensor:
    """transformers >= 5 returns a model output object; older versions return the tensor."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()
def encode(ids, urls, batch_size: int = 64, workers: int = 16) -> pd.DataFrame:
    model = CLIPModel.from_pretrained(MODEL_ID).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)

    text_inputs = processor(text=PROMPTS, return_tensors="pt", padding=True)
    text_emb = _as_tensor(model.get_text_features(**text_inputs))
    text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    scale = model.logit_scale.exp()

    rows = []
    session = requests.Session()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in tqdm(range(0, len(urls), batch_size), desc="CLIP batches"):
            b_ids = ids[start:start + batch_size]
            b_urls = urls[start:start + batch_size]
            images = list(pool.map(lambda u: fetch(u, session), b_urls))
            ok = [i for i, im in enumerate(images) if im is not None]
            for i in set(range(len(b_ids))) - set(ok):
                rows.append({"id": b_ids[i], "image_ok": False})
            if not ok:
                continue
            pix = processor(images=[images[i] for i in ok], return_tensors="pt")
            emb = _as_tensor(model.get_image_features(**pix))
            emb = emb / emb.norm(dim=-1, keepdim=True)
            probs = (scale * emb @ text_emb.T).softmax(dim=-1)[:, 1]
            for j, i in enumerate(ok):
                rows.append({
                    "id": b_ids[i],
                    "image_ok": True,
                    "image_luxury_score": float(probs[j]),
                    **{f"clip_{k}": float(v) for k, v in enumerate(emb[j].tolist())},
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="score only the first N listings")
    args = parser.parse_args()

    listings = pd.read_csv(download(), usecols=["id", "picture_url"]).dropna()
    if args.limit:
        listings = listings.head(args.limit)
    feats = encode(listings["id"].tolist(), listings["picture_url"].tolist())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(OUT_PATH, index=False)
    print(f"Saved {len(feats)} rows ({feats['image_ok'].mean():.1%} images fetched) to {OUT_PATH}")


if __name__ == "__main__":
    main()
