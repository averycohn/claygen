Run the Clay v1.5 geospatial inference pipeline on a user-drawn area of interest.

## Steps

### 1 — Confirm Prerequisites

Make sure the user has:

- **ode-geoai repo** cloned with the Clay checkpoint at `ode-geoai/ode_geoai/embeddings/clay/clay-v1.5.ckpt`
  If missing, download it (4.8 GB):
  ```bash
  curl -L https://huggingface.co/made-with-clay/Clay/resolve/main/v1.5/clay-v1.5.ckpt \
    -o ode-geoai/ode_geoai/embeddings/clay/clay-v1.5.ckpt
  ```
- **ode-geoai conda environment** activated:
  ```bash
  conda activate ode-geoai
  ```

### 2 — Draw Bounding Box on geojson.io

Open geojson.io in the browser:
```bash
open https://geojson.io
```

Guide the user:
1. Use the **rectangle tool** (square icon in the left toolbar) to draw a bounding box
2. Click **Save → GeoJSON** to download — file will be named `map.geojson`
3. Ask for the path to the downloaded file

### 3 — Validate AOI Size

Check the area against the SF Bay Area reference (~1,100 km²):

```python
import json, math
from shapely.geometry import shape

with open(aoi_path) as f:
    fc = json.load(f)

geom = shape(fc["features"][0]["geometry"] if fc.get("type") == "FeatureCollection" else fc)
b = geom.bounds
lat_mid = (b[1] + b[3]) / 2
area_km2 = (b[2] - b[0]) * 111.0 * math.cos(math.radians(lat_mid)) * (b[3] - b[1]) * 111.0
```

**If `area_km2 > 1100`**, warn before proceeding:

> ⚠️ Your area (~{area_km2:.0f} km²) is larger than the SF Bay Area (~1,100 km²). Clay tiles
> your AOI into 256px chips — the SF Bay Area produced ~100 chips and took ~15–20 min/month on CPU.
> A 12-month run scales proportionally. Proceed, or draw a smaller box?

### 4 — Set Up Project Directory

```python
from pathlib import Path
import shutil

project_dir = Path.cwd() / "clay_run"
(project_dir / "output").mkdir(parents=True, exist_ok=True)
shutil.copy(aoi_path, project_dir / "map.geojson")

# Copy the bundled pipeline script
pipeline_src = Path.home() / "Desktop/claude-code-test/clay_gen/clay-geo-inference/scripts/run_pipeline.py"
shutil.copy(pipeline_src, project_dir / "run_pipeline.py")
```

### 5 — Run the Pipeline (12 months default)

```bash
cd clay_run
conda run -n ode-geoai python -u run_pipeline.py \
  --aoi map.geojson \
  --repo /path/to/ode-geoai \
  --months 12 \
  --output output/
```

Key flags:
| Flag | Default | Description |
|------|---------|-------------|
| `--months` | `12` | Months of embeddings (one Clay run per month) |
| `--skip-inference` | false | Reload existing parquets, skip Clay |
| `--skip-labeling` | false | Skip ESRI LULC labeling |
| `--lulc-year` | `2023` | ESRI LULC vintage |
| `--end-date` | first of current month | End of date range |

To run in the background with live log output:
```bash
nohup conda run -n ode-geoai python -u run_pipeline.py \
  --aoi map.geojson --repo /path/to/ode-geoai --months 12 --output output/ \
  > run.log 2>&1 &
tail -f run.log
```

> **Always use `python -u`** (unbuffered) when redirecting to a log file — otherwise output is
> buffered and the log appears empty while the process runs.

### 6 — Review Outputs

All files written to `clay_run/output/`:

| File | Description |
|------|-------------|
| `tsne_lulc.png` | t-SNE colored by ESRI 10m land cover class |
| `tsne_by_date.png` | 3-panel t-SNE: acquisition month · cloud cover · # scenes |
| `pca_lulc.png` | PCA colored by land cover |
| `spatial_map.png` | Chip footprints on OSM basemap |
| `class_distribution.png` | LULC class bar chart |
| `embedding_stats.txt` | Stats report |
| `embeddings_labeled.parquet` | All embeddings + labels |

**Note on `tsne_by_date.png`:** With 12 months, each point = one chip at one month. Seasonal clusters (vegetation, snow, crops) shift in embedding space — this is Clay capturing phenological change.

### 7 — Reconstruction Loss

Compute per-chip reconstruction loss (L1 between original and decoded pixels) and produce a t-SNE where **color = LULC class** and **point size ∝ loss** (6 px = best, 36 px = worst). Point size range is 0.5× to 3× of the base size used in `tsne_lulc.png`.

#### Architecture notes (required to implement this correctly)

- Clay v1.5 large with 256 px chips → **patch size = 8 px**, giving a 32×32 = **1,024 patch** grid (not 256 — do not assume P=16)
- Decoder is called with `mask_ratio=0.0`, so `masked_matrix` is all zeros; `per_pixel_loss()` divides by `masked_matrix.sum()` which equals 0 → use a manual L1 over all patches instead:
  ```python
  from einops import rearrange
  patches = rearrange(pixels, "B C (h p1) (w p2) -> B (h w) (C p1 p2)", p1=8, p2=8)
  loss = F.l1_loss(patches, pixels_recon, reduction="mean").item()
  ```
- Decoder output shape: `[B, 1024, C*P*P]` = `[1, 1024, 256]` for 4-band chips — **note dimension order** (L before C·P·P)
- Parquet stores embeddings as `ndarray(shape=(1,), dtype=object)` — unwrap with:
  ```python
  arr = np.asarray(e)
  if arr.dtype == object:
      arr = np.asarray(arr[0], dtype=np.float64)
  arr = arr.flatten()
  ```
- sklearn TSNE: use `max_iter=` (not the deprecated `n_iter=`)

#### Choose a strategy based on collection size

Count total chips in the parquet (n_chips = len(df)):

| Collection size | Strategy |
|---|---|
| **≤ 200 chips** | Run decoder on every chip |
| **> 200 chips** | Sample → decoder → linear probe → predict remainder |

---

#### Strategy A — Direct decoder (≤ 200 chips)

Write `compute_reconstruction_loss.py` in the project directory:

```python
#!/usr/bin/env python3
"""Compute Clay reconstruction loss for every chip (direct decoder, ≤200 chips)."""
import os, sys, math, time, warnings, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import pyproj, pystac_client, stackstac, yaml
from einops import rearrange
from rasterio.enums import Resampling
from shapely.geometry import box as shapely_box
from shapely.ops import transform as shp_transform
from torchvision.transforms import v2
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from sklearn.manifold import TSNE

# ── GDAL env vars ─────────────────────────────────────────────────────────────
os.environ.update({
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1", "GDAL_HTTP_TIMEOUT": "60",
    "GDAL_HTTP_MAX_CONNECTIONS": "16", "GDAL_CACHEMAX": "512",
    "VSI_CACHE": "TRUE", "VSI_CACHE_SIZE": "500000000",
    "CPL_VSIL_CURL_CACHE_SIZE": "50000000", "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2", "GDAL_PAM_ENABLED": "NO",
})

ROOT          = Path(__file__).parent
REPO          = ROOT / "ode-geoai"
CKPT_PATH     = REPO / "ode_geoai/embeddings/clay/clay-v1.5.ckpt"
CLAY_DIR      = REPO / "ode_geoai/embeddings/clay"
CLAY_MODEL_DIR = CLAY_DIR / "clay_model"
METADATA_PATH = CLAY_MODEL_DIR / "configs/metadata.yaml"
PARQUET_PATH  = ROOT / "output/embeddings_dated.parquet"
OUTPUT_DIR    = ROOT / "output"

PATCH_SIZE = 8      # 256px chip → 32×32 = 1024 patches (P=8, NOT 16)
GSD        = 10.0
PLATFORM   = "sentinel-2-l2a"
BANDS      = ["blue", "green", "red", "nir"]
BAND_MAPPING = {b: b for b in BANDS}
E84_STAC   = "https://earth-search.aws.element84.com/v1"

LULC_CLASSES = {1:"Water",2:"Trees",4:"Flooded Veg.",5:"Crops",7:"Built Area",
                8:"Bare Ground",9:"Snow & Ice",10:"Clouds",11:"Rangeland"}
LULC_COLORS  = {1:"#419BDF",2:"#397D49",4:"#7A87C6",5:"#E49635",7:"#C4281B",
                8:"#A59B8F",9:"#B39FE1",10:"#CCCCCC",11:"#DFC35A"}

_model = _device = _meta = None

def load_model(ckpt=None):
    global _model, _device, _meta
    if _model: return _model, _device, _meta
    sys.path.insert(0, str(CLAY_DIR)); sys.path.insert(0, str(CLAY_MODEL_DIR))
    from claymodel.module import ClayMAEModule
    _device = torch.device("cpu")
    _model = ClayMAEModule.load_from_checkpoint(
        str(ckpt or CKPT_PATH), model_size="large", metadata_path=str(METADATA_PATH),
        dolls=[16,32,64,128,256,768,1024], doll_weights=[1,1,1,1,1,1,1],
        mask_ratio=0.0, shuffle=False, map_location="cpu")
    _model.eval()
    _meta = yaml.safe_load(open(METADATA_PATH))
    print(f"Model ready on {_device}")
    return _model, _device, _meta

def reproject_8857_to_4326(bounds):
    tfm = pyproj.Transformer.from_crs("EPSG:8857","EPSG:4326",always_xy=True)
    return shp_transform(tfm.transform, shapely_box(*bounds)).bounds

def norm_timestamp(dt):
    w = dt.isocalendar().week * 2*np.pi/52; h = dt.hour * 2*np.pi/24
    return (math.sin(w),math.cos(w)),(math.sin(h),math.cos(h))

def norm_latlon(lat,lon):
    lr,lgr = lat*np.pi/180, lon*np.pi/180
    return (math.sin(lr),math.cos(lr)),(math.sin(lgr),math.cos(lgr))

def build_norm(meta):
    s2 = meta[PLATFORM]["bands"]
    return v2.Normalize([s2["mean"][b] for b in BANDS],[s2["std"][b] for b in BANDS])

def get_waves(meta):
    return [meta[PLATFORM]["bands"]["wavelength"][b] for b in BANDS]

def fetch_pixels(bounds_8857, start_d, end_d):
    """Fetch imagery → normalized [1,C,H,W] tensor or None."""
    b4326 = reproject_8857_to_4326(bounds_8857)
    catalog = pystac_client.Client.open(E84_STAC)
    items = list(catalog.search(
        collections=["sentinel-2-l2a"], datetime=f"{start_d}/{end_d}",
        bbox=b4326, max_items=100, query={"eo:cloud_cover":{"lt":80}}).items())
    if not items: return None
    try:
        stack = stackstac.stack(items, assets=BANDS, bounds=bounds_8857,
            epsg=8857, snap_bounds=False, resolution=GSD,
            resampling=Resampling.nearest, dtype="float32",
            fill_value=np.float32(0), rescale=False).compute()
    except: return None
    stack = stack.where(stack != 0, np.nan)
    if not len(stack.time): return None
    cov = float((~stack.isnull()).any(dim=["time","band"]).sum().values) / stack.isel(time=0,band=0).size
    if cov < 0.95: return None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"All-NaN slice encountered")
        comp = stack.reduce(np.nanmedian, dim="time", keep_attrs=True)
    comp = comp.expand_dims(dim={"time":[pd.to_datetime(end_d)]})
    pix = torch.from_numpy(comp.data.astype(np.float32))
    return build_norm(_meta)(pix)   # [1,C,H,W]

def decoder_loss(bounds, start_d, end_d, lat, lon):
    """Return scalar L1 reconstruction loss or None."""
    model, device, meta = load_model()
    pix = fetch_pixels(bounds, start_d, end_d)
    if pix is None: return None
    pix = pix.to(device)
    dt = pd.to_datetime(end_d)
    tw,th = norm_timestamp(dt); ls,ll = norm_latlon(lat,lon)
    dc = {
        "platform": PLATFORM,
        "time":   torch.tensor([*tw,*th],dtype=torch.float32).unsqueeze(0).to(device),
        "latlon": torch.tensor([*ls,*ll],dtype=torch.float32).unsqueeze(0).to(device),
        "pixels": pix,
        "gsd":    torch.tensor(GSD).to(device),
        "waves":  torch.tensor(get_waves(meta),dtype=torch.float32).to(device),
    }
    try:
        with torch.no_grad():
            enc,ui,mi,mm = model.model.encoder(dc)
            recon,_ = model.model.decoder(enc,ui,mi,mm,dc["time"],dc["latlon"],dc["gsd"],dc["waves"])
            # Patchify original: [1,1024,256] for 4-band 256px chip with P=8
            patches = rearrange(dc["pixels"],"B C (h p1) (w p2)->B (h w) (C p1 p2)",p1=PATCH_SIZE,p2=PATCH_SIZE)
            return F.l1_loss(patches, recon, reduction="mean").item()
    except: return None

def extract_embeddings(df):
    """Safely unwrap parquet embedding column → float64 matrix (n, dim)."""
    rows = []
    for e in df["embedding"]:
        arr = np.asarray(e)
        if arr.dtype == object:           # ndarray(shape=(1,),dtype=object)
            arr = np.asarray(arr[0], dtype=np.float64)
        rows.append(arr.flatten())
    return np.vstack(rows).astype(np.float64)

def plot_tsne_reconstruction(df, out_path):
    embs   = extract_embeddings(df)
    losses = df["reconstruction_loss"].values.astype(float)
    valid  = ~np.isnan(losses)
    coords = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000).fit_transform(embs)
    BASE, MIN_S, MAX_S = 12, 6.0, 36.0
    sizes = np.full(len(df), float(BASE))
    if valid.sum() > 1:
        lmin,lmax = losses[valid].min(), losses[valid].max()
        if lmax > lmin:
            sizes[valid] = MIN_S + (losses[valid]-lmin)/(lmax-lmin)*(MAX_S-MIN_S)
    colors = [LULC_COLORS.get(int(c),"#888888") for c in df["lulc_class"]]
    fig,ax = plt.subplots(figsize=(10,8))
    ax.scatter(coords[:,0],coords[:,1],c=colors,s=sizes,alpha=0.85,edgecolors="white",linewidths=0.4)
    handles = [mpatches.Patch(color=LULC_COLORS.get(int(c),"#888888"),
               label=LULC_CLASSES.get(int(c),f"Class {c}")) for c in sorted(df["lulc_class"].unique())]
    leg1 = ax.legend(handles=handles,loc="upper left",fontsize=8,title="LULC Class",framealpha=0.92)
    ax.add_artist(leg1)
    if valid.sum() > 1:
        lr = losses[valid]
        sh = [ax.scatter([],[],c="grey",s=MIN_S+f*(MAX_S-MIN_S),alpha=0.75,
              edgecolors="white",linewidths=0.4,label=lbl)
              for f,lbl in [(0,"Low %.3f"%lr.min()),(0.5,"Med %.3f"%float(np.median(lr))),
                            (1,"High %.3f"%lr.max())]]
        ax.legend(handles=sh,loc="upper right",fontsize=8,
                  title="Reconstruction Loss\n(point size)",framealpha=0.92)
    source_note = ""
    if "loss_source" in df.columns:
        n_dec = (df["loss_source"]=="decoder").sum()
        n_pred = (df["loss_source"]=="linear_probe").sum()
        source_note = f"\n{n_dec} decoder · {n_pred} predicted by linear probe"
    ax.set_title(f"Clay v1.5 — t-SNE  |  Color=LULC  |  Size=reconstruction loss{source_note}",fontsize=10)
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2"); ax.set_facecolor("#f8f8f8")
    fig.tight_layout(); fig.savefig(out_path,dpi=150,bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {out_path}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet",default=str(PARQUET_PATH))
    p.add_argument("--output-parquet",default=None)
    p.add_argument("--output-plot",default=str(OUTPUT_DIR/"tsne_reconstruction.png"))
    p.add_argument("--checkpoint",default=str(CKPT_PATH))
    p.add_argument("--skip-inference",action="store_true")
    p.add_argument("--save-every",type=int,default=10)
    return p.parse_args()

def main():
    args = parse_args()
    pq = Path(args.parquet); out_pq = Path(args.output_parquet or args.parquet)
    df = pd.read_parquet(pq); print(f"{len(df)} chips")
    if not args.skip_inference:
        load_model(Path(args.checkpoint))
        losses = list(df.get("reconstruction_loss", pd.Series([np.nan]*len(df))).values)
        for i,row in df.iterrows():
            if not np.isnan(losses[i]): print(f"[{i+1}/{len(df)}] skip (loss={losses[i]:.4f})"); continue
            b=(float(row["minx"]),float(row["miny"]),float(row["maxx"]),float(row["maxy"]))
            print(f"[{i+1}/{len(df)}] ({b[0]:.0f},{b[1]:.0f})")
            t0=time.time(); loss=decoder_loss(b,str(row["start_date"])[:10],str(row["end_date"])[:10],
                                               float(row["centroid_y"]),float(row["centroid_x"]))
            losses[i]=loss if loss else np.nan; print(f"  → {'%.5f'%loss if loss else 'FAILED'} ({time.time()-t0:.1f}s)")
            if (i+1)%args.save_every==0:
                df["reconstruction_loss"]=losses; df.to_parquet(out_pq); print(f"  [checkpoint]")
        df["reconstruction_loss"]=losses; df.to_parquet(out_pq)
        valid=[l for l in losses if not np.isnan(l)]
        print(f"\nLoss: min={min(valid):.4f} max={max(valid):.4f} mean={np.mean(valid):.4f} n={len(valid)}/{len(df)}")
    plot_tsne_reconstruction(df, Path(args.output_plot))

if __name__=="__main__": main()
```

Run it:
```bash
nohup conda run -n ode-geoai python -u compute_reconstruction_loss.py \
  --save-every 5 > output/recon_loss.log 2>&1 &
tail -f output/recon_loss.log
```

---

#### Strategy B — Sample + Linear Probe (> 200 chips)

For large collections, decoder inference on every chip is impractical (~35 s/chip on CPU).
Instead: run the decoder on a geographically-representative sample, fit a linear model on those
embeddings, and predict the rest.

```python
#!/usr/bin/env python3
"""
compute_reconstruction_loss_large.py
======================================
For large embedding collections (>200 chips):
  1. Select a geographically-representative sample via k-means on (lon, lat)
  2. Run Clay decoder on the sample to get ground-truth L1 losses
  3. Fit Ridge regression: embeddings → reconstruction_loss
  4. Predict loss for remaining chips
  5. Plot t-SNE with color=LULC, size=loss (decoder chips have solid edge, predicted are faint)
"""
import os, sys, math, time, warnings, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import pyproj, pystac_client, stackstac, yaml
from einops import rearrange
from rasterio.enums import Resampling
from shapely.geometry import box as shapely_box
from shapely.ops import transform as shp_transform
from torchvision.transforms import v2
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from sklearn.manifold import TSNE
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score

# (same GDAL env vars, constants, helpers, and decoder_loss() as Strategy A)
# ... [paste the relevant sections from Strategy A here] ...

def select_geographic_sample(df, n_sample):
    """
    Pick n_sample chips that are geographically spread across the AOI.
    Uses k-means on (lon, lat) to cluster the AOI into n_sample regions,
    then picks the chip closest to each cluster centroid.
    Returns a list of integer row indices into df.
    """
    coords = df[["centroid_x", "centroid_y"]].values  # lon, lat
    n_clusters = min(n_sample, len(df))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(coords)
    # For each cluster, pick the chip closest to the centroid
    selected = []
    for k in range(n_clusters):
        members = np.where(km.labels_ == k)[0]
        centroid = km.cluster_centers_[k]
        dists = np.linalg.norm(coords[members] - centroid, axis=1)
        selected.append(int(members[np.argmin(dists)]))
    return selected

def fit_linear_probe(embeddings, losses):
    """
    Fit Ridge regression (embeddings → loss) and report cross-val R².
    Returns (scaler, ridge) fitted on the provided data.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(embeddings)
    ridge = Ridge(alpha=1.0)
    cv_scores = cross_val_score(ridge, X, losses, cv=min(5, len(losses)), scoring="r2")
    print(f"  Linear probe CV R² = {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    ridge.fit(X, losses)
    return scaler, ridge

def main_large():
    args = parse_args()
    pq = Path(args.parquet); out_pq = Path(args.output_parquet or args.parquet)
    df = pd.read_parquet(pq); n = len(df)
    print(f"{n} chips → using sample + linear probe strategy")

    # Determine sample size: ~15 % of collection, min 50, max 200
    n_sample = max(50, min(200, int(0.15 * n)))
    print(f"Sampling {n_sample} chips for decoder inference …")

    if not args.skip_inference:
        load_model(Path(args.checkpoint))

        # ── Select geographically representative sample ─────────────────────
        sample_idx = select_geographic_sample(df, n_sample)
        print(f"Selected {len(sample_idx)} sample chips")

        # Initialise columns
        losses      = [np.nan] * n
        loss_source = [""] * n

        # Reload existing decoder results if resuming
        if "reconstruction_loss" in df.columns:
            for i, (l, s) in enumerate(zip(df["reconstruction_loss"], df.get("loss_source", [""] * n))):
                if not np.isnan(float(l)):
                    losses[i] = float(l)
                    loss_source[i] = str(s) if s else "decoder"

        # ── Run decoder on sample ───────────────────────────────────────────
        for rank, i in enumerate(sample_idx):
            if not np.isnan(losses[i]):
                print(f"[{rank+1}/{len(sample_idx)}] chip {i} already done (loss={losses[i]:.4f})")
                continue
            row = df.iloc[i]
            b = (float(row["minx"]),float(row["miny"]),float(row["maxx"]),float(row["maxy"]))
            print(f"[{rank+1}/{len(sample_idx)}] chip {i} ({b[0]:.0f},{b[1]:.0f})")
            t0 = time.time()
            loss = decoder_loss(b, str(row["start_date"])[:10], str(row["end_date"])[:10],
                                float(row["centroid_y"]), float(row["centroid_x"]))
            losses[i] = loss if loss is not None else np.nan
            loss_source[i] = "decoder"
            print(f"  → {'%.5f'%loss if loss else 'FAILED'} ({time.time()-t0:.1f}s)")

            # Checkpoint every save_every sample chips
            if (rank + 1) % args.save_every == 0:
                df["reconstruction_loss"] = losses
                df["loss_source"] = loss_source
                df.to_parquet(out_pq)
                print(f"  [checkpoint saved]")

        # ── Fit linear probe on decoder-confirmed chips ─────────────────────
        decoder_ok = [i for i in sample_idx if not np.isnan(losses[i])]
        print(f"\nFitting linear probe on {len(decoder_ok)} decoder chips …")

        embs_all = extract_embeddings(df)
        X_train  = embs_all[decoder_ok]
        y_train  = np.array([losses[i] for i in decoder_ok])

        scaler, ridge = fit_linear_probe(X_train, y_train)

        # ── Predict loss for all non-decoder chips ──────────────────────────
        predict_idx = [i for i in range(n) if np.isnan(losses[i])]
        if predict_idx:
            X_pred   = scaler.transform(embs_all[predict_idx])
            y_pred   = ridge.predict(X_pred)
            # Clip predictions to the range seen during training (don't extrapolate wildly)
            y_pred   = np.clip(y_pred, y_train.min(), y_train.max())
            for i, yp in zip(predict_idx, y_pred):
                losses[i]      = float(yp)
                loss_source[i] = "linear_probe"
            print(f"Predicted loss for {len(predict_idx)} chips via linear probe")

        df["reconstruction_loss"] = losses
        df["loss_source"] = loss_source
        df.to_parquet(out_pq)

        valid = [l for l in losses if not np.isnan(l)]
        dec   = [losses[i] for i in decoder_ok]
        print(f"\nDecoder  (n={len(dec)}):  mean={np.mean(dec):.4f}  std={np.std(dec):.4f}")
        print(f"All      (n={len(valid)}): min={min(valid):.4f}  max={max(valid):.4f}  mean={np.mean(valid):.4f}")

    plot_tsne_reconstruction(df, Path(args.output_plot))

if __name__ == "__main__": main_large()
```

Run it:
```bash
nohup conda run -n ode-geoai python -u compute_reconstruction_loss_large.py \
  --save-every 5 > output/recon_loss.log 2>&1 &
tail -f output/recon_loss.log
```

---

#### Output: `tsne_reconstruction.png`

| Encoding | Meaning |
|----------|---------|
| Color | LULC class (same palette as `tsne_lulc.png`) |
| Size | L1 reconstruction loss: 6 px (0.5× base) = best, 36 px (3× base) = worst |
| Title note | "N decoder · M predicted by linear probe" (Strategy B only) |

**What to look for:**
- Land cover types Clay reconstructs poorly (large points) indicate spectrally complex or heterogeneous chips
- Outlier chips with very high loss may be cloud-contaminated, edge tiles, or unusual surface types
- If linear probe R² < 0.4, the loss signal is noisy and spatial/LULC stratification should be used instead

### 8 — Review All Outputs

Final output inventory:

| File | Description |
|------|-------------|
| `tsne_lulc.png` | t-SNE colored by LULC class |
| `tsne_by_date.png` | 3-panel t-SNE by date, cloud cover, and scene count |
| `tsne_reconstruction.png` | t-SNE with size = reconstruction loss |
| `pca_lulc.png` | PCA colored by land cover |
| `spatial_map.png` | Chip footprints on OSM basemap |
| `class_distribution.png` | LULC class bar chart |
| `embedding_stats.txt` | Dimensionality / variance stats |
| `embeddings_labeled.parquet` | Embeddings + LULC labels + reconstruction_loss + loss_source |

## Troubleshooting

**Bugs confirmed in practice — always apply these fixes:**

- **Patch size is 8, not 16**: Clay v1.5 large with 256 px chips uses P=8, giving 32×32 = 1,024 patches per chip. Rearrange must use `p1=8, p2=8`.
- **Decoder output shape**: `pixels_recon` is `[B, L, C·P·P]` = `[1, 1024, 256]` for 4-band chips — L and C·P·P are **not** transposed.
- **`per_pixel_loss()` divides by zero with mask_ratio=0**: the built-in loss function multiplies by `masked_matrix` (all zeros) → NaN. Always use `F.l1_loss(patches, recon, reduction="mean")` directly.
- **Parquet embedding dtype**: embeddings are stored as `ndarray(shape=(1,), dtype=object)` containing a `float64` inner array. Always unwrap: `arr = np.asarray(arr[0], dtype=np.float64) if arr.dtype == object else arr`.
- **sklearn TSNE `n_iter` removed**: use `max_iter=` keyword (changed in sklearn 1.5+).
- **Log buffering with nohup**: always use `python -u` (unbuffered stdout) when redirecting to a log file, otherwise the log appears empty while the process runs.
- **Cloudy months → no embeddings**: Normal. Those months are skipped in the combined parquet.
- **`name 'start_date' is not defined`**: Known ode-geoai bug in RGB export. Embeddings are fine; ignore.
- **Edge tiles fail on S3**: Expected for chips at Sentinel-2 scene boundaries. Non-critical; the chip is skipped.
- **Checkpoint not found**: `find ~ -name "clay-v1.5.ckpt" 2>/dev/null`
