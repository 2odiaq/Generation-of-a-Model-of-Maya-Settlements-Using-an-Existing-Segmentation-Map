# Quick Start Guide

Get up and running with the Maya Buildings Classification Tool in a few minutes.

## Prerequisites

- Python 3.10 or higher installed
- A DEM GeoTIFF file and a segmentation mask GeoTIFF for your site

## Step 1 — Install Dependencies

```bash
pip install -r requirements.txt
```

Verify everything is importable:

```bash
python -c "import rasterio, ezdxf, cv2, numpy; print('All dependencies OK')"
```

## Step 2 — Run Classification

### Minimal command (default: 3D frustums + uniform canonical sizes)

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif
```

Output: `output/DEM21_opt_buildings.dxf`

By default each building is exported as a 3D truncated pyramid whose height equals the structure's elevation above the surrounding ground, and every building of the same type uses the standardised footprint dimensions defined in `buildings_rules.txt`. Ball courts and playgrounds are always rendered as flat rectangles.

### Flat 2D rectangles instead of pyramids

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif --no-3d
```

### Real detected dimensions instead of canonical sizes

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif --actual-sizes
```

### Export a text summary

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif --export-txt
```

Output: `output/DEM21_opt_buildings.txt` (tab-separated, one building per line)

### Typical research workflow

```bash
python main.py \
  --dem DEM/DEM21_opt.tif \
  --mask DEM/DEM21_opt_Mounds_Agreg.tif \
  --export-txt \
  --verbose
```

3D and canonical sizes are on by default — add `--no-3d` or `--actual-sizes` only if you want to opt out.

## Step 3 — Open in QGIS

### 2D view

1. Open QGIS.
2. **Layer → Add Layer → Add Vector Layer**.
3. Browse to `output/DEM21_opt_buildings.dxf` → **Add**.
4. In the import dialog select geometry type **Polygon**.
5. Each building type appears on its own color-coded layer.

### 3D view

1. Load the DXF as above (requires `--3d` output).
2. **View → 3D Map Views → New 3D Map View**.
3. Set **Terrain** to **Flat** in the 3D view settings.
4. The pyramid frustums will be visible immediately.

## All Command-Line Options

| Flag | Description |
|---|---|
| `--dem PATH` | **(Required)** Path to DEM GeoTIFF |
| `--mask PATH` | **(Required)** Path to segmentation mask GeoTIFF |
| `--output PATH` | Output DXF path (default: `output/<dem_name>_buildings.dxf`) |
| `--config PATH` | JSON config file (default: `config.json`) |
| `--3d` | Export 3D truncated pyramids (default: enabled) |
| `--no-3d` | Export flat 2D rectangles instead of 3D frustums |
| `--canonical-sizes` | Use uniform per-type sizes from `buildings_rules.txt` (default: enabled) |
| `--actual-sizes` | Draw each building with its actual detected dimensions |
| `--export-txt` | Also write a `.txt` summary |
| `--min-area FLOAT` | Minimum object area in pixels (default: `10.0`) |
| `--verbose` / `-v` | Print detailed processing information |

## Expected Console Output

```
============================================================
Maya Buildings Classification Tool
Rule-based building extraction from DEM data
============================================================

Loading DEM: DEM/DEM21_opt.tif
  Shape: (34995, 22003)
  Resolution: 1.00m x 1.00m per pixel
  CRS: EPSG:32616
Loading segmentation mask: DEM/DEM21_opt_Mounds_Agreg.tif
  Shape: (34995, 22003)
Extracting objects (min area: 10.0 pixels)...
  Found 156 objects
Calculating features (ground buffer: 3.0m)...
Classifying buildings using advanced rule-based system...

Classification Results:
============================================================
Total buildings detected: 156
  Houses (01)...........................  71
  Double Houses (02)....................  12
  Palaces (03)..........................  18
  Large Palaces (04)....................   9
  Two-Story Palaces (08)................   5
  Temple Pyramids (11)..................   8
  Ball Courts / Juego (12)..............   3
  Small Platforms (15)..................  14
  Large Platforms (16)..................  10
  Unidentified Buildings................   6
============================================================

Exporting to DXF: output/DEM21_opt_buildings.dxf
  DXF 3D export complete
  [OK] 3D truncated pyramids (frustums):
     - Canonical uniform sizes per type
     - Pyramid height = building height above ground (metres)
     - Open in QGIS 3D view or any DXF 3D viewer

Processing completed in 54.12 seconds
Output saved to: output/DEM21_opt_buildings.dxf
```

## Common Problems

| Problem | Solution |
|---|---|
| `Found 0 objects` | Check mask has non-zero pixels; use `--verbose` to inspect; lower `--min-area` |
| `MemoryError` | Crop the DEM to a smaller region in QGIS; use a machine with 8+ GB RAM |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| DXF won't open in QGIS | Set geometry type to **Polygon** in the import dialog |
| Heights look wrong | Confirm DEM elevation is in metres; adjust `ground_buffer_distance` in `config.json` |

## Next Steps

- Read **[README.md](../README.md)** for full project documentation.
- See **[INSTALLATION.md](INSTALLATION.md)** for detailed system requirements.
- Edit **`config.json`** to adjust classification thresholds for your site.
- Edit **`CANONICAL_SIZES`** in `src/dxf_exporter.py` to tune per-type display sizes.
