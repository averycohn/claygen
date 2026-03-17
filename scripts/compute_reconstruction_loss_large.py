#!/usr/bin/env python3
"""
compute_reconstruction_loss_large.py  —  Strategy B: sample + linear probe (> 200 chips)
==========================================================================================
For large embedding collections where running the Clay decoder on every chip
is impractical (~35 s/chip on CPU → hours for a 12-month / large-AOI run):

  1. Select a geographically representative sample via k-means on (lon, lat)
     so that the sample covers the spatial extent of the AOI evenly.
  2. Run the Clay v1.5 decoder on only that sample to get ground-truth L1 losses.
  3. Fit a Ridge linear regression:  embeddings[sample] → loss[sample]
     and report cross-validated R² as a quality check.
  4. Predict reconstruction loss for all remaining chips using the linear probe.
     Predictions are clipped to the training min/max to avoid extrapolation.
  5. Tag every row with loss_source = "decoder" or "linear_probe".
  6. Plot output/tsne_reconstruction.png with the same LULC-color / loss-size
     encoding as Strategy A; the title notes how many chips are decoder vs. predicted.

When to use
-----------
  > 200 chips total in the parquet.

Sample size heuristic
---------------------
  n_sample = max(50, min(200, int(0.15 * n_chips)))

  Override with --n-sample if you want tighter control.

Interpreting the linear probe R²
---------------------------------
  R² ≥ 0.5  →  Embeddings carry useful reconstruction-loss signal; predictions trustworthy.
  R² < 0.4  →  Loss is noisy or driven by factors not captured in embedding space.
               Consider spatial or LULC stratification instead of pure k-means sampling.

Architecture notes (see compute_reconstruction_loss.py for full details)
  - Clay v1.5 large + 256 px chips: patch size P = 8, 1,024 patches per chip.
  - Decoder output [B, 1024, C·P·P]; use F.l1_loss(patches, recon) over all patches.
  - Parquet embedding column dtype=object; unwrap inner array before sklearn/numpy calls.

Dependencies
  - ode-geoai  https://github.com/Ode-PBLLC/ode-geoai
    Provides ClayMAEModule and the Sentinel-2 STAC/stackstac inference pipeline.
  - sklearn ≥ 1.5 (max_iter= kwarg for TSNE; Ridge; KMeans; cross_val_score)

Usage
-----
  # Default sample size (15 % of chips, min 50, max 200):
  conda run -n ode-geoai python -u scripts/compute_reconstruction_loss_large.py

  # Explicit sample size:
  conda run -n ode-geoai python -u scripts/compute_reconstruction_loss_large.py \\
      --n-sample 100

  # Resume after interruption (already-computed decoder chips are skipped):
  conda run -n ode-geoai python -u scripts/compute_reconstruction_loss_large.py \\
      --n-sample 100 --save-every 5

  # Background with live log:
  nohup conda run -n ode-geoai python -u scripts/compute_reconstruction_loss_large.py \\
      --save-every 5 > output/recon_loss.log 2>&1 &
  tail -f output/recon_loss.log
"""

import os

# ── GDAL performance flags (same as ode-geoai/generate.py) ──────────────────
os.environ.update({
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_TIMEOUT": "60",
    "GDAL_HTTP_MAX_CONNECTIONS": "16",
    "GDAL_CACHEMAX": "512",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "500000000",
    "CPL_VSIL_CURL_CACHE_SIZE": "50000000",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2",
    "GDAL_PAM_ENABLED": "NO",
})

import sys
import math
import time
import warnings
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import pyproj
import pystac_client
import stackstac
import yaml
from einops import rearrange
from rasterio.enums import Resampling
from shapely.geometry import box as shapely_box
from shapely.ops import transform as shp_transform
from torchvision.transforms import v2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

# ── Paths (relative to project root, i.e. the dir containing ode-geoai/) ─────
ROOT           = Path(__file__).parent.parent   # scripts/ → project root
REPO           = ROOT / "ode-geoai"
CKPT_PATH      = REPO / "ode_geoai/embeddings/clay/clay-v1.5.ckpt"
CLAY_DIR       = REPO / "ode_geoai/embeddings/clay"
CLAY_MODEL_DIR = CLAY_DIR / "clay_model"
METADATA_PATH  = CLAY_MODEL_DIR / "configs/metadata.yaml"
PARQUET_PATH   = ROOT / "output/embeddings_dated.parquet"
OUTPUT_DIR     = ROOT / "output"

# ── S2 / Clay config  (must match original inference run: e84 provider, 4 bands) ─
PATCH_SIZE   = 8        # 256 px chip → 32×32 = 1,024 patches  (P=8, NOT 16)
GSD          = 10.0
PLATFORM     = "sentinel-2-l2a"
BANDS        = ["blue", "green", "red", "nir"]   # Element 84 band names
BAND_MAPPING = {b: b for b in BANDS}
E84_STAC     = "https://earth-search.aws.element84.com/v1"

# ── LULC palettes ─────────────────────────────────────────────────────────────
LULC_CLASSES = {
    1: "Water",       2: "Trees",       4: "Flooded Veg.", 5: "Crops",
    7: "Built Area",  8: "Bare Ground", 9: "Snow & Ice",
    10: "Clouds",    11: "Rangeland",
}
LULC_COLORS = {
    1: "#419BDF",  2: "#397D49",  4: "#7A87C6",  5: "#E49635",
    7: "#C4281B",  8: "#A59B8F",  9: "#B39FE1",  10: "#CCCCCC",  11: "#DFC35A",
}

###############################################################################
# Model loader (lazy singleton)
###############################################################################

_model = _device = _meta = None


def load_model(ckpt_path: Path = None):
    global _model, _device, _meta
    if _model is not None:
        return _model, _device, _meta

    # Add ode-geoai Clay module to path
    sys.path.insert(0, str(CLAY_DIR))
    sys.path.insert(0, str(CLAY_MODEL_DIR))
    from claymodel.module import ClayMAEModule  # noqa: PLC0415

    _device = torch.device("cpu")
    resolved = ckpt_path or CKPT_PATH
    print(f"Loading Clay checkpoint: {resolved} …")
    _model = ClayMAEModule.load_from_checkpoint(
        str(resolved),
        model_size="large",
        metadata_path=str(METADATA_PATH),
        dolls=[16, 32, 64, 128, 256, 768, 1024],
        doll_weights=[1, 1, 1, 1, 1, 1, 1],
        mask_ratio=0.0,
        shuffle=False,
        map_location="cpu",
    )
    _model.eval()
    _meta = yaml.safe_load(open(METADATA_PATH))
    print(f"Model ready on {_device}")
    return _model, _device, _meta


###############################################################################
# Geometry / normalisation helpers  (ported from ode-geoai/generate.py)
###############################################################################

def reproject_8857_to_4326(bounds):
    tfm = pyproj.Transformer.from_crs("EPSG:8857", "EPSG:4326", always_xy=True)
    return shp_transform(tfm.transform, shapely_box(*bounds)).bounds


def norm_timestamp(dt):
    w = dt.isocalendar().week * 2 * np.pi / 52
    h = dt.hour * 2 * np.pi / 24
    return (math.sin(w), math.cos(w)), (math.sin(h), math.cos(h))


def norm_latlon(lat, lon):
    lr, lgr = lat * np.pi / 180, lon * np.pi / 180
    return (math.sin(lr), math.cos(lr)), (math.sin(lgr), math.cos(lgr))


def build_normalization(meta):
    s2 = meta[PLATFORM]["bands"]
    return v2.Normalize(
        [s2["mean"][BAND_MAPPING[b]] for b in BANDS],
        [s2["std"][BAND_MAPPING[b]]  for b in BANDS],
    )


def get_wavelengths(meta):
    return [meta[PLATFORM]["bands"]["wavelength"][BAND_MAPPING[b]] for b in BANDS]


###############################################################################
# Per-chip: fetch imagery + run Clay encoder+decoder → L1 loss
###############################################################################

def fetch_pixels(bounds_8857, start_d: str, end_d: str, meta):
    """Return normalised pixel tensor [1,C,H,W] or None on failure."""
    b4326 = reproject_8857_to_4326(bounds_8857)
    catalog = pystac_client.Client.open(E84_STAC)
    try:
        items = list(catalog.search(
            collections=["sentinel-2-l2a"],
            datetime=f"{start_d}/{end_d}",
            bbox=b4326,
            max_items=100,
            query={"eo:cloud_cover": {"lt": 80}},
        ).items())
    except Exception as e:
        print(f"    STAC search failed: {e}")
        return None

    if not items:
        print("    No STAC items found")
        return None

    try:
        stack = stackstac.stack(
            items, assets=BANDS, bounds=bounds_8857,
            epsg=8857, snap_bounds=False, resolution=GSD,
            resampling=Resampling.nearest, dtype="float32",
            fill_value=np.float32(0), rescale=False,
        ).compute()
    except Exception as e:
        print(f"    stackstac failed: {e}")
        return None

    stack = stack.where(stack != 0, np.nan)
    if not len(stack.time):
        return None

    cov = float((~stack.isnull()).any(dim=["time", "band"]).sum().values) \
          / stack.isel(time=0, band=0).size
    if cov < 0.95:
        print(f"    Low coverage ({cov:.1%})")
        return None

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"All-NaN slice encountered")
        comp = stack.reduce(np.nanmedian, dim="time", keep_attrs=True)
    comp = comp.expand_dims(dim={"time": [pd.to_datetime(end_d)]})

    pix = torch.from_numpy(comp.data.astype(np.float32))
    return build_normalization(meta)(pix)   # [1, C, H, W]


def decoder_loss(bounds, start_d: str, end_d: str, lat: float, lon: float) -> float | None:
    """Run Clay encoder+decoder and return scalar L1 loss, or None on failure."""
    model, device, meta = load_model()
    pix = fetch_pixels(bounds, start_d, end_d, meta)
    if pix is None:
        return None

    pix = pix.to(device)
    dt = pd.to_datetime(end_d)
    tw, th = norm_timestamp(dt)
    ls, ll = norm_latlon(lat, lon)

    datacube = {
        "platform": PLATFORM,
        "time":   torch.tensor([*tw, *th], dtype=torch.float32).unsqueeze(0).to(device),
        "latlon": torch.tensor([*ls, *ll], dtype=torch.float32).unsqueeze(0).to(device),
        "pixels": pix,
        "gsd":    torch.tensor(GSD, dtype=torch.float32).to(device),
        "waves":  torch.tensor(get_wavelengths(meta), dtype=torch.float32).to(device),
    }

    try:
        with torch.no_grad():
            enc, ui, mi, mm = model.model.encoder(datacube)
            recon, _ = model.model.decoder(
                enc, ui, mi, mm,
                datacube["time"], datacube["latlon"],
                datacube["gsd"],  datacube["waves"],
            )
            # Manual L1 over all patches — per_pixel_loss() divides by
            # masked_matrix.sum() which equals 0 when mask_ratio=0 → NaN.
            patches = rearrange(
                datacube["pixels"],
                "B C (h p1) (w p2) -> B (h w) (C p1 p2)",
                p1=PATCH_SIZE, p2=PATCH_SIZE,
            )
            return F.l1_loss(patches, recon, reduction="mean").item()
    except Exception as e:
        print(f"    Inference error: {e}")
        return None


###############################################################################
# Embedding extraction (handles parquet object-dtype wrapper)
###############################################################################

def extract_embeddings(df: pd.DataFrame) -> np.ndarray:
    """
    Return float64 matrix (n_chips, embedding_dim).

    Parquet stores each embedding as ndarray(shape=(1,), dtype=object)
    where element [0] is the actual float64 vector of shape (dim,).
    """
    rows = []
    for e in df["embedding"]:
        arr = np.asarray(e)
        if arr.dtype == object:
            arr = np.asarray(arr[0], dtype=np.float64)
        rows.append(arr.flatten())
    return np.vstack(rows).astype(np.float64)


###############################################################################
# Geographic sample selection
###############################################################################

def select_geographic_sample(df: pd.DataFrame, n_sample: int) -> list[int]:
    """
    Pick n_sample row indices that are evenly spread across the AOI.

    Uses k-means on (lon, lat) to partition the AOI into n_sample spatial
    clusters and selects the chip closest to each cluster centroid — this
    avoids over-representing dense urban areas and ensures the linear probe
    is trained on a spatially representative distribution.

    Parameters
    ----------
    df       : DataFrame with centroid_x (lon) and centroid_y (lat) columns.
    n_sample : Number of chips to select.

    Returns
    -------
    List of integer positional indices into df (iloc, not label-based).
    """
    coords    = df[["centroid_x", "centroid_y"]].values   # (lon, lat)
    n_clusters = min(n_sample, len(df))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(coords)

    selected = []
    for k in range(n_clusters):
        members  = np.where(km.labels_ == k)[0]
        centroid = km.cluster_centers_[k]
        dists    = np.linalg.norm(coords[members] - centroid, axis=1)
        selected.append(int(members[np.argmin(dists)]))

    return selected


###############################################################################
# Linear probe
###############################################################################

def fit_linear_probe(
    embeddings: np.ndarray,
    losses: np.ndarray,
) -> tuple[StandardScaler, Ridge]:
    """
    Fit a Ridge linear regression (embeddings → loss) and report CV R².

    Parameters
    ----------
    embeddings : float64 matrix (n_sample, dim)
    losses     : float64 vector (n_sample,)

    Returns
    -------
    (scaler, ridge)  fitted on the full sample; use for predicting unseen chips.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(embeddings)
    ridge = Ridge(alpha=1.0)
    n_folds = min(5, len(losses))
    if n_folds >= 2:
        cv_r2 = cross_val_score(ridge, X, losses, cv=n_folds, scoring="r2")
        print(f"  Linear probe CV R² = {cv_r2.mean():.3f} ± {cv_r2.std():.3f}")
        if cv_r2.mean() < 0.4:
            print("  ⚠  R² < 0.4 — loss signal is weak in embedding space. "
                  "Consider spatial or LULC stratification of the sample.")
    ridge.fit(X, losses)
    return scaler, ridge


###############################################################################
# t-SNE reconstruction plot
###############################################################################

def plot_tsne_reconstruction(df: pd.DataFrame, output_path: Path):
    embs   = extract_embeddings(df)
    losses = df["reconstruction_loss"].values.astype(float)
    valid  = ~np.isnan(losses)

    print(f"Running t-SNE on {len(embs)} chips …")
    coords = TSNE(
        n_components=2, random_state=42, perplexity=30, max_iter=1000
    ).fit_transform(embs)

    # ── Size scaling: loss → [0.5×, 3×] of base size 12 ─────────────────────
    BASE, MIN_S, MAX_S = 12, 6.0, 36.0
    sizes = np.full(len(df), float(BASE))
    if valid.sum() > 1:
        lmin, lmax = losses[valid].min(), losses[valid].max()
        if lmax > lmin:
            sizes[valid] = MIN_S + (losses[valid] - lmin) / (lmax - lmin) * (MAX_S - MIN_S)

    colors = [LULC_COLORS.get(int(c), "#888888") for c in df["lulc_class"]]

    # ── Different marker edges for decoder vs. predicted chips ───────────────
    edge_colors = ["white"] * len(df)
    edge_widths = [0.4] * len(df)
    if "loss_source" in df.columns:
        for i, src in enumerate(df["loss_source"]):
            if src == "decoder":
                edge_colors[i] = "#333333"
                edge_widths[i] = 1.0

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colors, s=sizes, alpha=0.85,
        edgecolors=edge_colors, linewidths=edge_widths,
    )

    # LULC class legend
    present = sorted(df["lulc_class"].unique())
    lulc_h  = [mpatches.Patch(
        color=LULC_COLORS.get(int(c), "#888888"),
        label=LULC_CLASSES.get(int(c), f"Class {c}"),
    ) for c in present]
    leg1 = ax.legend(handles=lulc_h, loc="upper left",
                     fontsize=8, title="LULC Class", framealpha=0.92)
    ax.add_artist(leg1)

    # Loss size legend
    if valid.sum() > 1:
        lr = losses[valid]
        sh = [ax.scatter([], [], c="grey",
                         s=MIN_S + f * (MAX_S - MIN_S), alpha=0.75,
                         edgecolors="white", linewidths=0.4, label=lbl)
              for f, lbl in [
                  (0.0, f"Low  {lr.min():.3f}"),
                  (0.5, f"Med  {float(np.median(lr)):.3f}"),
                  (1.0, f"High {lr.max():.3f}"),
              ]]
        ax.legend(handles=sh, loc="upper right", fontsize=8,
                  title="Reconstruction Loss\n(point size)", framealpha=0.92)

    # Source annotation
    source_note = ""
    if "loss_source" in df.columns:
        n_dec  = (df["loss_source"] == "decoder").sum()
        n_pred = (df["loss_source"] == "linear_probe").sum()
        source_note = f"\n{n_dec} decoder  ·  {n_pred} predicted by linear probe"
        ax.scatter([], [], c="grey", edgecolors="#333333", linewidths=1.0,
                   s=BASE, label="decoder chip")
        ax.scatter([], [], c="grey", edgecolors="white", linewidths=0.4,
                   s=BASE, label="linear probe prediction")

    ax.set_title(
        f"Clay v1.5 — t-SNE  |  Color = LULC  |  Size = reconstruction loss"
        f"{source_note}",
        fontsize=10,
    )
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.set_facecolor("#f8f8f8")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


###############################################################################
# CLI
###############################################################################

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute Clay reconstruction loss (large collection, sample + linear probe)"
    )
    p.add_argument("--parquet",        default=str(PARQUET_PATH),
                   help="Input parquet (default: output/embeddings_dated.parquet)")
    p.add_argument("--output-parquet", default=None,
                   help="Where to write updated parquet (default: overwrites input)")
    p.add_argument("--output-plot",    default=str(OUTPUT_DIR / "tsne_reconstruction.png"))
    p.add_argument("--checkpoint",     default=str(CKPT_PATH))
    p.add_argument("--n-sample",       type=int, default=None,
                   help="Number of chips to run decoder on (default: max(50, min(200, 15%% of chips)))")
    p.add_argument("--skip-inference", action="store_true",
                   help="Skip decoder + probe; just re-plot from existing columns")
    p.add_argument("--save-every",     type=int, default=10,
                   help="Checkpoint parquet every N decoder chips (default: 10)")
    return p.parse_args()


def main():
    args = parse_args()

    pq       = Path(args.parquet)
    out_pq   = Path(args.output_parquet) if args.output_parquet else pq
    out_plot = Path(args.output_plot)
    out_plot.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(pq)
    n  = len(df)
    print(f"Loaded {n} chips from {pq}")

    if not args.skip_inference:
        load_model(Path(args.checkpoint))

        # ── Sample size ───────────────────────────────────────────────────────
        n_sample = args.n_sample or max(50, min(200, int(0.15 * n)))
        print(f"Sample size: {n_sample} chips ({n_sample/n:.1%} of collection)")

        # ── Geographic sample selection ───────────────────────────────────────
        sample_idx = select_geographic_sample(df, n_sample)
        print(f"Selected {len(sample_idx)} geographically distributed chips")

        # Initialise (or reload) columns
        losses      = [np.nan] * n
        loss_source = [""] * n
        if "reconstruction_loss" in df.columns:
            for i, (lo, src) in enumerate(
                zip(df["reconstruction_loss"], df.get("loss_source", [""] * n))
            ):
                if not np.isnan(float(lo)):
                    losses[i]      = float(lo)
                    loss_source[i] = str(src) if src else "decoder"

        # ── Run decoder on sample ─────────────────────────────────────────────
        for rank, i in enumerate(sample_idx):
            if not np.isnan(losses[i]):
                print(f"  [{rank+1}/{len(sample_idx)}] chip {i}: already done "
                      f"(loss={losses[i]:.4f})")
                continue

            row = df.iloc[i]
            b   = (float(row["minx"]), float(row["miny"]),
                   float(row["maxx"]), float(row["maxy"]))
            print(f"  [{rank+1}/{len(sample_idx)}] chip {i} "
                  f"({b[0]:.0f},{b[1]:.0f}) "
                  f"{str(row['start_date'])[:10]}→{str(row['end_date'])[:10]}")

            t0   = time.time()
            loss = decoder_loss(
                b,
                str(row["start_date"])[:10],
                str(row["end_date"])[:10],
                float(row["centroid_y"]),   # centroid_y = latitude
                float(row["centroid_x"]),   # centroid_x = longitude
            )
            elapsed = time.time() - t0
            losses[i]      = loss if loss is not None else np.nan
            loss_source[i] = "decoder"
            print(f"    → {'%.5f' % loss if loss else 'FAILED'}  ({elapsed:.1f}s)")

            if (rank + 1) % args.save_every == 0:
                df["reconstruction_loss"] = losses
                df["loss_source"]         = loss_source
                df.to_parquet(out_pq)
                print(f"    [checkpoint → {out_pq}]")

        # ── Fit linear probe ──────────────────────────────────────────────────
        decoder_ok = [i for i in sample_idx if not np.isnan(losses[i])]
        print(f"\nFitting linear probe on {len(decoder_ok)} decoder chips …")

        embs_all = extract_embeddings(df)
        X_train  = embs_all[decoder_ok]
        y_train  = np.array([losses[i] for i in decoder_ok], dtype=np.float64)

        scaler, ridge = fit_linear_probe(X_train, y_train)

        # ── Predict remaining chips ───────────────────────────────────────────
        predict_idx = [i for i in range(n) if np.isnan(losses[i])]
        if predict_idx:
            X_pred = scaler.transform(embs_all[predict_idx])
            y_pred = np.clip(ridge.predict(X_pred), y_train.min(), y_train.max())
            for i, yp in zip(predict_idx, y_pred):
                losses[i]      = float(yp)
                loss_source[i] = "linear_probe"
            print(f"Predicted loss for {len(predict_idx)} chips via linear probe")

        # ── Save ──────────────────────────────────────────────────────────────
        df["reconstruction_loss"] = losses
        df["loss_source"]         = loss_source
        df.to_parquet(out_pq)
        print(f"\nSaved: {out_pq}")

        dec_losses = [losses[i] for i in decoder_ok]
        all_valid  = [l for l in losses if not np.isnan(l)]
        print(f"\n=== Summary ===")
        print(f"  Decoder sample  (n={len(dec_losses)}): "
              f"mean={np.mean(dec_losses):.4f}  std={np.std(dec_losses):.4f}")
        print(f"  Full collection (n={len(all_valid)}): "
              f"min={min(all_valid):.4f}  max={max(all_valid):.4f}")

    print("\nGenerating t-SNE reconstruction plot …")
    plot_tsne_reconstruction(df, out_plot)
    print("Done.")


if __name__ == "__main__":
    main()
