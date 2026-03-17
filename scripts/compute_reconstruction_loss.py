#!/usr/bin/env python3
"""
compute_reconstruction_loss.py  —  Strategy A: direct decoder (≤ 200 chips)
============================================================================
For each chip in an embedding parquet produced by the claygen pipeline:
  1. Re-fetch Sentinel-2 L2A imagery via Element 84 STAC
     (same provider/bands as the original ode-geoai inference run)
  2. Run the Clay v1.5 encoder + decoder with mask_ratio=0.0
     (unmasked reconstruction — all patches are decoded)
  3. Compute L1 loss over ALL patches:
       patches = rearrange(pixels, "B C (h p1) (w p2) -> B (h w) (C p1 p2)", p1=8, p2=8)
       loss    = F.l1_loss(patches, decoded, reduction="mean")
     Note: the built-in per_pixel_loss() divides by masked_matrix.sum(), which is 0
     when mask_ratio=0 — always use the manual form above.
  4. Add a 'reconstruction_loss' column to the parquet (checkpoints every N chips)
  5. Plot output/tsne_reconstruction.png:
       color = LULC class  (same palette as tsne_lulc.png)
       size  = L1 loss, linearly scaled from 6 px (0.5× base, min loss)
               to 36 px (3× base, max loss); larger = worse reconstruction

Architecture notes (Clay v1.5 large, 256 px chips, 4-band Sentinel-2 via e84)
  - Patch size P = 8  →  32 × 32 = 1,024 patches per chip  (NOT 16 / 256 patches)
  - Decoder output shape: [B, 1024, C·P·P] = [1, 1024, 256]
  - Parquet embedding column: ndarray(shape=(1,), dtype=object); unwrap with
      arr = np.asarray(arr[0], dtype=np.float64) if arr.dtype == object else arr

Dependencies
  - ode-geoai  https://github.com/Ode-PBLLC/ode-geoai
    Provides ClayMAEModule, the Sentinel-2 STAC/stackstac pipeline, and
    the Clay v1.5 model weights (clay-v1.5.ckpt, 4.8 GB, not included here).
  - The ode-geoai conda environment (Python 3.11, see ode-geoai/environment.yml)

Usage
-----
  # Run from the project directory that contains ode-geoai/ and output/
  conda run -n ode-geoai python -u scripts/compute_reconstruction_loss.py

  # Resume an interrupted run (skips chips already in the parquet):
  conda run -n ode-geoai python -u scripts/compute_reconstruction_loss.py --skip-inference

  # Custom paths:
  conda run -n ode-geoai python -u scripts/compute_reconstruction_loss.py \\
      --parquet output/embeddings_dated.parquet \\
      --output-plot output/tsne_reconstruction.png

  # Background with live log (always use -u to avoid buffering):
  nohup conda run -n ode-geoai python -u scripts/compute_reconstruction_loss.py \\
      --save-every 5 > output/recon_loss.log 2>&1 &
  tail -f output/recon_loss.log
"""

import os

# ── GDAL performance flags (same as generate.py) ────────────────────────────
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["GDAL_HTTP_MAX_RETRY"] = "3"
os.environ["GDAL_HTTP_RETRY_DELAY"] = "1"
os.environ["GDAL_HTTP_TIMEOUT"] = "60"
os.environ["GDAL_HTTP_MAX_CONNECTIONS"] = "16"
os.environ["GDAL_CACHEMAX"] = "512"
os.environ["VSI_CACHE"] = "TRUE"
os.environ["VSI_CACHE_SIZE"] = "500000000"
os.environ["CPL_VSIL_CURL_CACHE_SIZE"] = "50000000"
os.environ["GDAL_HTTP_MULTIPLEX"] = "YES"
os.environ["GDAL_HTTP_VERSION"] = "2"
os.environ["GDAL_PAM_ENABLED"] = "NO"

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
from sklearn.manifold import TSNE

# ── Canonical paths ───────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent
REPO          = ROOT / "ode-geoai"
CKPT_PATH     = REPO / "ode_geoai" / "embeddings" / "clay" / "clay-v1.5.ckpt"
CLAY_DIR      = REPO / "ode_geoai" / "embeddings" / "clay"
CLAY_MODEL_DIR = CLAY_DIR / "clay_model"
METADATA_PATH = CLAY_MODEL_DIR / "configs" / "metadata.yaml"
PARQUET_PATH  = ROOT / "output" / "embeddings_dated.parquet"
OUTPUT_DIR    = ROOT / "output"

# ── S2 / Clay config  (must match original run: provider=e84, 4 bands) ────────
PATCH_SIZE   = 8    # Clay large: 256px chip → 32×32 = 1024 patches (P=8, not 16)
GSD          = 10.0
PLATFORM     = "sentinel-2-l2a"
BANDS        = ["blue", "green", "red", "nir"]   # e84 band names
BAND_MAPPING = {"blue": "blue", "green": "green", "red": "red", "nir": "nir"}
E84_STAC_API = "https://earth-search.aws.element84.com/v1"
COLLECTION   = "sentinel-2-l2a"

# ── LULC palettes (identical to run_pipeline.py) ──────────────────────────────
LULC_CLASSES = {
    1:  "Water",
    2:  "Trees",
    4:  "Flooded Veg.",
    5:  "Crops",
    7:  "Built Area",
    8:  "Bare Ground",
    9:  "Snow & Ice",
    10: "Clouds",
    11: "Rangeland",
}
LULC_COLORS = {
    1:  "#419BDF",
    2:  "#397D49",
    4:  "#7A87C6",
    5:  "#E49635",
    7:  "#C4281B",
    8:  "#A59B8F",
    9:  "#B39FE1",
    10: "#CCCCCC",
    11: "#DFC35A",
}

###############################################################################
# Model loader (lazy singleton)
###############################################################################

_model    = None
_device   = None
_metadata = None


def load_model(ckpt_path: Path = None, use_gpu: bool = False):
    global _model, _device, _metadata

    if _model is not None:
        return _model, _device, _metadata

    # Add Clay module paths
    sys.path.insert(0, str(CLAY_DIR))
    sys.path.insert(0, str(CLAY_MODEL_DIR))
    from claymodel.module import ClayMAEModule  # noqa: PLC0415

    resolved_ckpt = ckpt_path or CKPT_PATH

    # Device selection
    if use_gpu and torch.backends.mps.is_available():
        _device = torch.device("mps")
        print("Device: MPS (Apple Silicon GPU)")
    elif use_gpu and torch.cuda.is_available():
        _device = torch.device("cuda")
        print("Device: CUDA")
    else:
        _device = torch.device("cpu")
        print("Device: CPU")

    print(f"Loading Clay checkpoint: {resolved_ckpt} …")
    _model = ClayMAEModule.load_from_checkpoint(
        str(resolved_ckpt),
        model_size="large",
        metadata_path=str(METADATA_PATH),
        dolls=[16, 32, 64, 128, 256, 768, 1024],
        doll_weights=[1, 1, 1, 1, 1, 1, 1],
        mask_ratio=0.0,
        shuffle=False,
        map_location=torch.device("cpu"),   # always load to CPU first
    )
    _model.eval()
    _model = _model.to(_device)

    _metadata = yaml.safe_load(open(METADATA_PATH))
    print(f"Clay model ready on {_device}")
    return _model, _device, _metadata


###############################################################################
# Geometry / math helpers  (ported directly from generate.py)
###############################################################################

def reproject_bounds_8857_to_4326(bounds_8857):
    minx, miny, maxx, maxy = bounds_8857
    tfm = pyproj.Transformer.from_crs(
        pyproj.CRS("EPSG:8857"), pyproj.CRS("EPSG:4326"), always_xy=True
    )
    poly_4326 = shp_transform(tfm.transform, shapely_box(minx, miny, maxx, maxy))
    return poly_4326.bounds   # (lon_min, lat_min, lon_max, lat_max)


def normalize_timestamp(dt):
    week = dt.isocalendar().week * 2 * np.pi / 52
    hour = dt.hour * 2 * np.pi / 24
    return (math.sin(week), math.cos(week)), (math.sin(hour), math.cos(hour))


def normalize_latlon(lat, lon):
    lat_r, lon_r = lat * np.pi / 180, lon * np.pi / 180
    return (math.sin(lat_r), math.cos(lat_r)), (math.sin(lon_r), math.cos(lon_r))


def build_normalization(meta: dict) -> v2.Compose:
    """Per-band z-score from metadata.yaml (bands: blue/green/red/nir)."""
    s2 = meta[PLATFORM]
    means = [s2["bands"]["mean"][BAND_MAPPING[b]] for b in BANDS]
    stds  = [s2["bands"]["std"][BAND_MAPPING[b]]  for b in BANDS]
    return v2.Compose([v2.Normalize(mean=means, std=stds)])


def get_wavelengths(meta: dict) -> list:
    s2 = meta[PLATFORM]
    return [s2["bands"]["wavelength"][BAND_MAPPING[b]] for b in BANDS]


###############################################################################
# Per-chip: fetch imagery → run inference → return L1 loss
###############################################################################

def fetch_and_compute_loss(
    bounds_8857, start_date_str, end_date_str, lat_center, lon_center,
    model, device, meta
):
    """
    Returns scalar float (reconstruction loss) or None on any failure.

    Pipeline mirrors generate.py's process_tile_group / process_single_tile_data:
      STAC query (E84, <80% cloud) → stackstac (EPSG:8857, 10m)
      → mask zeros → nanmedian composite → v2.Normalize
      → encoder + decoder (mask_ratio=0.0)
      → L1(patches_original, patches_decoded)
    """
    bounds_4326 = reproject_bounds_8857_to_4326(bounds_8857)

    # ── STAC search ────────────────────────────────────────────────────────────
    try:
        catalog = pystac_client.Client.open(E84_STAC_API)
        search  = catalog.search(
            collections=[COLLECTION],
            datetime=f"{start_date_str}/{end_date_str}",
            bbox=bounds_4326,
            max_items=100,
            query={"eo:cloud_cover": {"lt": 80}},
        )
        items = list(search.items())
    except Exception as e:
        print(f"    STAC search failed: {e}")
        return None

    if not items:
        print("    No STAC items found")
        return None

    # ── stackstac ──────────────────────────────────────────────────────────────
    try:
        stack = stackstac.stack(
            items,
            assets=BANDS,
            bounds=bounds_8857,
            epsg=8857,
            snap_bounds=False,
            resolution=GSD,
            resampling=Resampling.nearest,
            dtype="float32",
            fill_value=np.float32(0),
            rescale=False,
        ).compute()
    except Exception as e:
        print(f"    stackstac failed: {e}")
        return None

    # ── Mask nodata zeros (same as generate.py) ────────────────────────────────
    stack = stack.where(stack != 0, np.nan)

    if "time" not in stack.dims or len(stack.time) == 0:
        print("    No time dimension after stack")
        return None

    # ── Spatial coverage check ─────────────────────────────────────────────────
    cov = float((~stack.isnull()).any(dim=["time", "band"]).sum().values) / stack.isel(time=0, band=0).size
    if cov < 0.95:
        print(f"    Low spatial coverage ({cov:.1%}), skipping")
        return None

    # ── Temporal median composite ──────────────────────────────────────────────
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"All-NaN slice encountered")
        composite = stack.reduce(np.nanmedian, dim="time", keep_attrs=True)

    # Restore time dim so composite.data → (1, C, H, W) like generate.py
    composite = composite.expand_dims(dim={"time": [pd.to_datetime(end_date_str)]})

    # ── Normalise ──────────────────────────────────────────────────────────────
    transform_fn = build_normalization(meta)
    pixels = torch.from_numpy(composite.data.astype(np.float32))  # [1, C, H, W]
    pixels = transform_fn(pixels).to(device)

    # ── Build datacube ─────────────────────────────────────────────────────────
    dt       = pd.to_datetime(end_date_str)
    t_week, t_hour = normalize_timestamp(dt)
    lat_sc, lon_sc = normalize_latlon(lat_center, lon_center)

    datacube = {
        "platform": PLATFORM,
        "time":  torch.tensor([*t_week, *t_hour],
                               dtype=torch.float32).unsqueeze(0).to(device),
        "latlon": torch.tensor([*lat_sc, *lon_sc],
                                dtype=torch.float32).unsqueeze(0).to(device),
        "pixels": pixels,
        "gsd":   torch.tensor(GSD, dtype=torch.float32).to(device),
        "waves": torch.tensor(get_wavelengths(meta),
                               dtype=torch.float32).to(device),
    }

    # ── Encoder + Decoder ─────────────────────────────────────────────────────
    try:
        with torch.no_grad():
            encoded, unmasked_idx, masked_idx, masked_matrix = (
                model.model.encoder(datacube)
            )
            # decoded pixels: [1, L, C*P*P]   (L = num_patches = 256 for 256px chips)
            pixels_recon, _ = model.model.decoder(
                encoded, unmasked_idx, masked_idx, masked_matrix,
                datacube["time"], datacube["latlon"],
                datacube["gsd"],  datacube["waves"],
            )

            # Patchify original pixels for L1 comparison
            # per_pixel_loss() does this but divides by masked_matrix.sum() which
            # is 0 when mask_ratio=0.0 → NaN.  Compute over ALL patches instead.
            patches = rearrange(
                datacube["pixels"],
                "B C (h p1) (w p2) -> B (h w) (C p1 p2)",
                p1=PATCH_SIZE, p2=PATCH_SIZE,
            )  # [1, 256, 4*16*16]

            loss = F.l1_loss(patches, pixels_recon, reduction="mean").item()

        return loss

    except Exception as e:
        print(f"    Inference error: {e}")
        import traceback
        traceback.print_exc()
        return None


###############################################################################
# t-SNE reconstruction plot
###############################################################################

def plot_tsne_reconstruction(df: pd.DataFrame, output_path: Path):
    # ── Extract embeddings matrix ──────────────────────────────────────────────
    # Parquet stores each embedding as ndarray(shape=(1,), dtype=object)
    # where element [0] is the actual float64 vector of shape (1024,)
    embs = []
    for e in df["embedding"]:
        arr = np.asarray(e)
        if arr.dtype == object:      # unwrap object wrapper
            arr = np.asarray(arr[0], dtype=np.float64)
        arr = arr.flatten()          # ensure 1-D
        embs.append(arr)
    embeddings = np.vstack(embs).astype(np.float64)

    losses = df["reconstruction_loss"].values.astype(float)
    valid  = ~np.isnan(losses)

    print(f"Running t-SNE on {len(embeddings)} chips …")
    tsne   = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    coords = tsne.fit_transform(embeddings)

    # ── Point sizes: linear map loss → [6, 36] ────────────────────────────────
    BASE     = 12                  # base size used in tsne_lulc.png
    MIN_SIZE = 0.5 * BASE          # 6  → lowest loss
    MAX_SIZE = 3.0 * BASE          # 36 → highest loss

    sizes = np.full(len(df), float(BASE))
    if valid.sum() > 1:
        l_min, l_max = losses[valid].min(), losses[valid].max()
        if l_max > l_min:
            sizes[valid] = (
                MIN_SIZE
                + (losses[valid] - l_min) / (l_max - l_min)
                * (MAX_SIZE - MIN_SIZE)
            )
        else:
            sizes[valid] = BASE

    colors = [LULC_COLORS.get(int(c), "#888888") for c in df["lulc_class"]]

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colors, s=sizes, alpha=0.85,
        edgecolors="white", linewidths=0.4,
    )

    # LULC legend
    present = sorted(df["lulc_class"].unique())
    lulc_handles = [
        mpatches.Patch(
            color=LULC_COLORS.get(int(c), "#888888"),
            label=LULC_CLASSES.get(int(c), f"Class {c}"),
        )
        for c in present
    ]
    leg1 = ax.legend(
        handles=lulc_handles, loc="upper left",
        fontsize=8, title="LULC Class", framealpha=0.92,
    )
    ax.add_artist(leg1)

    # Loss size legend
    if valid.sum() > 1:
        l_range = losses[valid]
        size_items = [
            (0.0, f"Low  {l_range.min():.3f}"),
            (0.5, f"Med  {float(np.median(l_range)):.3f}"),
            (1.0, f"High {l_range.max():.3f}"),
        ]
        size_handles = [
            ax.scatter(
                [], [],
                c="grey",
                s=MIN_SIZE + frac * (MAX_SIZE - MIN_SIZE),
                alpha=0.75,
                edgecolors="white", linewidths=0.4,
                label=label,
            )
            for frac, label in size_items
        ]
        ax.legend(
            handles=size_handles,
            loc="upper right",
            fontsize=8,
            title="Reconstruction Loss\n(point size)",
            framealpha=0.92,
        )

    ax.set_title(
        "Clay v1.5 Embeddings — t-SNE\n"
        "Color = LULC class  |  Size = reconstruction loss  (larger → worse)",
        fontsize=11,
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
        description="Compute Clay reconstruction loss per chip and plot t-SNE"
    )
    p.add_argument("--parquet",
                   default=str(PARQUET_PATH),
                   help="Input parquet (default: output/embeddings_dated.parquet)")
    p.add_argument("--output-parquet",
                   default=None,
                   help="Where to write updated parquet (default: overwrites input)")
    p.add_argument("--output-plot",
                   default=str(OUTPUT_DIR / "tsne_reconstruction.png"),
                   help="Output plot path")
    p.add_argument("--checkpoint",
                   default=str(CKPT_PATH),
                   help="Clay checkpoint (.ckpt)")
    p.add_argument("--use-gpu",
                   action="store_true",
                   help="Use MPS/CUDA if available (default: CPU)")
    p.add_argument("--skip-inference",
                   action="store_true",
                   help="Skip re-fetching imagery; just re-plot from existing column")
    p.add_argument("--save-every",
                   type=int, default=10,
                   help="Checkpoint-save interval in chips (default: 10)")
    return p.parse_args()


def main():
    args = parse_args()

    parquet_path = Path(args.parquet)
    out_parquet  = Path(args.output_parquet) if args.output_parquet else parquet_path
    out_plot     = Path(args.output_plot)
    out_plot.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"  {len(df)} chips")

    # ── Inference pass ────────────────────────────────────────────────────────
    if not args.skip_inference:
        model, device, meta = load_model(
            ckpt_path=Path(args.checkpoint), use_gpu=args.use_gpu
        )

        # Initialise (or reuse) reconstruction_loss column
        if "reconstruction_loss" not in df.columns:
            losses = [np.nan] * len(df)
        else:
            losses = list(df["reconstruction_loss"].astype(float).values)

        for i, row in df.iterrows():
            if not np.isnan(losses[i]):
                print(f"[{i+1:>3}/{len(df)}] already done (loss={losses[i]:.5f})")
                continue

            bounds  = (float(row["minx"]), float(row["miny"]),
                       float(row["maxx"]), float(row["maxy"]))
            start_d = str(row["start_date"])[:10]
            end_d   = str(row["end_date"])[:10]
            lat     = float(row["centroid_y"])   # centroid_y = latitude
            lon     = float(row["centroid_x"])   # centroid_x = longitude

            print(f"[{i+1:>3}/{len(df)}] bounds=({bounds[0]:.0f},{bounds[1]:.0f}) "
                  f"{start_d}→{end_d}  lat={lat:.3f} lon={lon:.3f}")

            t0   = time.time()
            loss = fetch_and_compute_loss(
                bounds, start_d, end_d, lat, lon, model, device, meta
            )
            elapsed = time.time() - t0

            if loss is not None:
                losses[i] = loss
                print(f"  → loss = {loss:.5f}  ({elapsed:.1f}s)")
            else:
                losses[i] = np.nan
                print(f"  → FAILED  ({elapsed:.1f}s)")

            # Periodic checkpoint save
            if (i + 1) % args.save_every == 0:
                df["reconstruction_loss"] = losses
                df.to_parquet(out_parquet)
                print(f"  [checkpoint → {out_parquet}]")

        df["reconstruction_loss"] = losses
        df.to_parquet(out_parquet)
        print(f"\nSaved updated parquet: {out_parquet}")

        # Summary
        valid_losses = [l for l in losses if not np.isnan(l)]
        print(f"\n=== Reconstruction Loss Summary ===")
        print(f"  Chips with valid loss : {len(valid_losses)} / {len(df)}")
        if valid_losses:
            print(f"  Min  : {min(valid_losses):.5f}")
            print(f"  Max  : {max(valid_losses):.5f}")
            print(f"  Mean : {float(np.mean(valid_losses)):.5f}")
            print(f"  Std  : {float(np.std(valid_losses)):.5f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\nGenerating t-SNE reconstruction plot …")
    plot_tsne_reconstruction(df, out_plot)
    print("Done.")


if __name__ == "__main__":
    main()
