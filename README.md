# claygen

A [Claude Code](https://claude.ai/claude-code) slash command that runs the
[Clay v1.5](https://clay-foundation.github.io/model/) Earth observation foundation model
over a user-drawn area of interest, labels chips with ESRI 10m LULC, and produces a suite
of embedding visualisations including a reconstruction-loss-scaled t-SNE.

---

## Built on ode-geoai

> **This command is a wrapper around [Ode-PBLLC/ode-geoai](https://github.com/Ode-PBLLC/ode-geoai).**
> The Clay inference engine, Sentinel-2 fetching pipeline, STAC integration, and chip-tiling
> logic all come from that library. You must clone it and download the Clay checkpoint before
> using this command.

---

## What it does

1. Prompts you to draw a bounding-box AOI on [geojson.io](https://geojson.io)
2. Warns if the area exceeds the SF Bay Area (~1,100 km²) so you can gauge runtime
3. Tiles the AOI into 256 px Sentinel-2 chips and runs Clay v1.5 embedding inference
4. Labels each chip with the majority ESRI 10m Annual Land Use/Land Cover class (Planetary Computer)
5. Generates t-SNE, PCA, spatial-map, and class-distribution plots
6. Computes per-chip **reconstruction loss** (L1 between original and Clay-decoded pixels)
   and overlays it as point size on a second t-SNE

---

## Repository layout

```
claygen/
├── claygen.md                              # Claude Code slash command (copy to ~/.claude/commands/)
└── scripts/
    ├── compute_reconstruction_loss.py      # Strategy A: direct decoder (≤ 200 chips)
    └── compute_reconstruction_loss_large.py  # Strategy B: sample + linear probe (> 200 chips)
```

---

## Prerequisites

### 1 — Clone ode-geoai and download the Clay checkpoint

```bash
git clone https://github.com/Ode-PBLLC/ode-geoai.git
curl -L https://huggingface.co/made-with-clay/Clay/resolve/main/v1.5/clay-v1.5.ckpt \
  -o ode-geoai/ode_geoai/embeddings/clay/clay-v1.5.ckpt   # 4.8 GB
```

### 2 — Set up the conda environment

```bash
cd ode-geoai
conda env create -f environment.yml
conda activate ode-geoai
```

### 3 — Install the slash command

```bash
cp claygen.md ~/.claude/commands/claygen.md
```

---

## Usage

In any Claude Code session, type:

```
/claygen
```

Claude will walk you through drawing an AOI, validating its size, running inference, and
generating all outputs.

---

## Reconstruction loss

The `scripts/` directory contains two standalone scripts for computing per-chip
reconstruction loss after the main pipeline has run.

**What it measures:** Clay is a masked autoencoder. With `mask_ratio=0.0` the decoder
receives *all* patch tokens and reconstructs the full image. The L1 distance between the
original normalised pixels and the decoded pixels is the reconstruction loss — a measure of
how well the model can reproduce a given chip's spectral signature from its latent embedding.

**Architecture note (confirmed empirically):** Clay v1.5 large with 256 px chips uses
patch size **P = 8**, giving a 32 × 32 = **1,024 patch** grid per chip. The decoder output
shape is `[B, 1024, C·P·P]` = `[1, 1024, 256]` for 4-band chips.

### Choose a script

| Collection size | Script | Method |
|---|---|---|
| **≤ 200 chips** | `compute_reconstruction_loss.py` | Decoder on every chip |
| **> 200 chips** | `compute_reconstruction_loss_large.py` | Sample → decoder → Ridge regression → predict remainder |

### Strategy A — direct decoder

```bash
conda run -n ode-geoai python -u scripts/compute_reconstruction_loss.py \
  --parquet output/embeddings_dated.parquet \
  --save-every 5
```

### Strategy B — sample + linear probe

```bash
conda run -n ode-geoai python -u scripts/compute_reconstruction_loss_large.py \
  --parquet output/embeddings_dated.parquet \
  --n-sample 80        # override default (max(50, 15% of chips))
```

Both scripts add a `reconstruction_loss` column to the parquet and write
`output/tsne_reconstruction.png`.

---

## Outputs

| File | Description |
|------|-------------|
| `output/tsne_lulc.png` | t-SNE coloured by ESRI LULC class |
| `output/tsne_by_date.png` | 3-panel t-SNE: acquisition month · cloud cover · scene count |
| `output/tsne_reconstruction.png` | t-SNE with point size ∝ reconstruction loss |
| `output/pca_lulc.png` | PCA coloured by land cover |
| `output/spatial_map.png` | Chip footprints on OSM basemap |
| `output/class_distribution.png` | LULC class bar chart |
| `output/embedding_stats.txt` | Dimensionality and variance statistics |
| `output/embeddings_labeled.parquet` | Embeddings + LULC labels + reconstruction loss |

---

## Known gotchas

| Issue | Fix |
|-------|-----|
| Patch size assumption | Clay large + 256 px → P = **8** (not 16). Use `p1=8, p2=8` in `rearrange`. |
| `per_pixel_loss()` returns NaN | It divides by `masked_matrix.sum()` which is 0 when `mask_ratio=0.0`. Use `F.l1_loss(patches, recon, reduction="mean")` directly. |
| Parquet embedding column dtype | Stored as `ndarray(shape=(1,), dtype=object)`. Unwrap: `arr = np.asarray(arr[0], dtype=np.float64) if arr.dtype == object else arr` |
| sklearn TSNE kwarg | Use `max_iter=` not the removed `n_iter=` |
| Empty nohup log | Always pass `python -u` (unbuffered stdout) when redirecting to a log file |
| RGB composite error | `name 'start_date' is not defined` is a known ode-geoai bug — embeddings are unaffected |

---

## Attribution

- **Clay model** — [Clay Foundation Model v1.5](https://clay-foundation.github.io/model/),
  released under the Apache 2.0 licence by the Clay Foundation.
- **Inference pipeline** — [Ode-PBLLC/ode-geoai](https://github.com/Ode-PBLLC/ode-geoai),
  which provides the Sentinel-2 STAC fetching, chip tiling, Cloud masking, and
  `ClayMAEModule` wrapper used by the scripts in this repo.
- **Land cover labels** — ESRI 10m Annual Land Use Land Cover
  ([io-lulc-annual-v02](https://planetarycomputer.microsoft.com/dataset/io-lulc-annual-v02))
  via Microsoft Planetary Computer.

---

## License

MIT — see [LICENSE](LICENSE).
The ode-geoai library and Clay model weights carry their own separate licences.
