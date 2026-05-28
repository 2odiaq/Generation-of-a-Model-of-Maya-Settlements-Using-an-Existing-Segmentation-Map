# Maya Buildings Classification Tool

Automated extraction, classification, and 3D visualization of ancient Maya settlement structures from LiDAR-derived Digital Elevation Model (DEM) data.

**Author:** Oleh Pelypenko — Bachelor's Project  
**Based on:** Martin Bacovsky's Diploma Project on Maya settlement analysis

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [How It Works](#how-it-works)
3. [Building Categories](#building-categories)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Quick Start](#quick-start)
7. [Command-Line Reference](#command-line-reference)
8. [Output Formats](#output-formats)
9. [Viewing Results in QGIS](#viewing-results-in-qgis)
10. [Configuration](#configuration)
11. [Canonical Sizes for Visualization](#canonical-sizes-for-visualization)
12. [Troubleshooting](#troubleshooting)
13. [Performance Notes](#performance-notes)

---

## Project Overview

This tool automates the identification and classification of Maya archaeological structures from LiDAR elevation data. Given a **Digital Elevation Model (DEM)** GeoTIFF and a **segmentation mask** that marks where elevated mounds are, the tool:

1. Extracts individual building objects from the mask.
2. Computes geometric and elevation features for each object (dimensions, height above ground, orientation, volume).
3. Classifies each building into one of 14 categories using a rule-based decision tree grounded in Maya architectural archaeology.
4. Exports results to **DXF** (2D rectangles or full **3D truncated pyramids**) and an optional **tab-separated text** summary.

The outputs are georeferenced and ready to open directly in **QGIS**, where each building type appears on its own color-coded layer.

---

## How It Works

### Processing Pipeline

```
DEM GeoTIFF  ──┐
               ├──► Object Extraction ──► Feature Calculation ──► Classification ──► Export
Mask GeoTIFF  ──┘
```

#### Step 1 — Data Loading (`src/data_loader.py`)

- Reads DEM GeoTIFF: elevation values, coordinate reference system (CRS), spatial resolution (metres/pixel), and affine transform.
- Reads segmentation mask GeoTIFF: a binary raster where non-zero pixels indicate elevated mound areas.
- Validates that DEM and mask share the same pixel dimensions.

#### Step 2 — Object Extraction (`src/object_extractor.py`)

- Finds contours of all connected regions in the mask using **OpenCV**.
- Filters out objects below a minimum area threshold (default: 10 pixels) to remove noise.
- Fits a minimum-area oriented bounding rectangle (`minAreaRect`) to each contour.

#### Step 3 — Feature Calculation (`src/feature_calculator.py`)

For each detected object the following features are calculated:

| Feature | Description |
|---|---|
| `width` / `length` | Sorted bounding-box dimensions in metres |
| `rect_width` / `rect_height` | Raw bounding-box dimensions (unsorted, preserve orientation) |
| `raw_angle` | Orientation angle from `minAreaRect` |
| `height` | Peak elevation minus median ground elevation (see below) |
| `height_difference` | Same as `height`; used in classification logic |
| `average_height_in_mask` | Mean DEM elevation across all mask pixels |
| `volume` | Approximate volume = footprint area × height |
| `aspect_ratio` / `wall_ratio` | length ÷ width |
| `centroid_world` | Geographic (X, Y) coordinates of the object centre |

**Height calculation detail:**  
A buffer ring of `ground_buffer_distance` metres (default 3 m) is sampled around each building. The **median** of those surrounding DEM values is used as the ground level. This makes the result robust to slopes and terrain variation.

**Shape decomposition (`src/shape_decomposition.py`):**  
L-, T-, and U-shaped footprints are automatically split into two or more rectangular sub-parts using convexity-defect analysis. Each sub-part is classified independently, so elongated composite structures are handled correctly.

#### Step 4 — Classification (`src/classifier.py`)

A rule-based decision tree evaluates each building's features in priority order:

```
height_difference > temple_height AND large volume AND square?  →  11_temple_pyramida
height_difference high AND rectangular?                         →  03/04/08 palace variants
height_difference moderate?                                     →  01 house / palace / platform
low height AND square?                                          →  15/16 platform
very elongated (wall_ratio ≥ 3.1)?                              →  02_double_house
two parallel structures nearby?                                 →  12_juego (ball court)
```

Long merged structures are **split** into 2–4 equal parts before classification. Two parallel narrow structures found within a proximity threshold are **merged** into a single `12_juego` ball court entry.

#### Step 5 — Export (`src/dxf_exporter.py`)

- Converts pixel coordinates to real-world georeferenced coordinates.
- Creates a DXF R2018 document with one **layer per building type** (color-coded).
- Writes either:
  - **2D flat rectangles** (default), or
  - **3D truncated pyramids / frustums** (`--3d` flag).
- Optionally writes a **tab-separated text** summary (`--export-txt` flag).

---

## Building Categories

The tool classifies structures into 14 categories. Categories marked **"flat"** are rendered as flat rectangles even in 3D mode (they are open courts, not roofed buildings).

| Code | Name | Shape | Typical Height | Description |
|---|---|---|---|---|
| `01_house` | Residential house | Rectangular | 0.5–2.5 m | Common narrow dwelling for ordinary inhabitants |
| `01_house_M` | Merged houses | Rectangular | 0.5–2.5 m | Two or more houses joined end-to-end |
| `02_double_house` | Double house | Elongated rect. | 0.2–0.9 m | Very long structure, two rooms |
| `03_palace` | Palace (small) | Rectangular | 1.5–4.5 m | Narrower elite residential/administrative building |
| `03_palace_M` | Palace (merged) | Rectangular | 1.5–4.5 m | Merged narrow palaces |
| `04_palace` | Palace (medium) | Rectangular | 1.45–3.5 m | Mid-size palace structure |
| `08_palace_double_2st` | Two-storey palace | Wide rect. | ≥ 2.8 m | Large multi-room palace complex |
| `11_temple_pyramida` | Temple pyramid | Square | ≥ 2.5 m | Ceremonial pyramid; large square footprint |
| `12_playground` | Ball court (square) | Square | 2.0–2.2 m | Square patio-type court — **flat in 3D** |
| `12_juego` | Ball court (merged) | Elongated | 2.0–5.0 m | Two parallel grandstands merged — **flat in 3D** |
| `12_juego_sports_field` | Sports field | Elongated | ≥ 2.0 m | Large sports field with grandstands — **flat in 3D** |
| `15_platform_small` | Small platform | Square | 0–0.6 m | Low raised foundation or terrace |
| `16_platform_large` | Large platform | Square | 0.5–2.2 m | Wide raised platform |
| `UNKNOWN` | Unidentified | Any | Any | Does not fit any category criteria |

### Layer Colors (AutoCAD Color Index / QGIS)

| Layer | Color |
|---|---|
| `01_house` | Green (3) |
| `01_house_M` | Light green (93) |
| `02_double_house` | Lime green (83) |
| `03_palace` | Blue (5) |
| `03_palace_M` | Light blue (163) |
| `04_palace` | Red (1) |
| `08_palace_double_2st` | Dark red (11) |
| `11_temple_pyramida` | Magenta (6) |
| `12_playground` | Light cyan (170) |
| `12_juego` | Cyan (4) |
| `12_juego_sports_field` | Bright cyan (140) |
| `15_platform_small` | Yellow (2) |
| `16_platform_large` | Orange (52) |
| `UNKNOWN` | Gray (8) |

---

## Project Structure

```
Oleh_Pelypenko_BP/
│
├── main.py                          # CLI entry point — run this
├── config.json                      # Classification thresholds and parameters
├── requirements.txt                 # Python dependencies
├── buildings_rules.txt              # Archaeological rules reference (Slovak/English)
│
├── src/                             # Core library
│   ├── __init__.py
│   ├── data_loader.py               # DEM and mask I/O (rasterio)
│   ├── object_extractor.py          # Contour detection (OpenCV)
│   ├── feature_calculator.py        # Height, dimensions, volume, orientation
│   ├── shape_decomposition.py       # L/T/U shape splitting into rectangles
│   ├── building_utils.py            # Split-building and juego geometry helpers
│   ├── classifier.py                # Rule-based classification + juego merging
│   ├── dxf_exporter.py              # 2D rectangle and 3D frustum DXF export
│   └── utils.py                     # Config loading, path helpers
│
├── DEM/                             # Input data (not included in repo)
│   ├── DEM21_opt.tif                # LiDAR-derived DEM (elevation GeoTIFF)
│   └── DEM21_opt_Mounds_Agreg.tif   # Segmentation mask (binary GeoTIFF)
│
├── output/                          # Generated DXF and TXT files
│
├── test/                            # Unit and regression tests
│   ├── test_classification.py
│   ├── test_shape_decomposition.py
│   ├── test_splitting.py
│   └── ...
│
├── docs/                            # Supplementary documentation
│   ├── INSTALLATION.md
│   ├── QUICKSTART.md
│   ├── VISUALIZATION_GUIDE.md
│   └── ...
│
├── example_classification_code/     # Reference implementation (original rules)
└── ignore/                          # Experimental / alternative scripts (not used by main.py)
```

---

## Installation

### Requirements

- **Python** 3.10 or higher
- **Operating system**: Windows 10/11, Linux, or macOS
- **RAM**: 4 GB minimum; 8–16 GB recommended for large DEMs (35 000 × 22 000 px)

### 1. Clone or copy the project

```bash
cd Oleh_Pelypenko_BP
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The required packages are:

| Package | Purpose |
|---|---|
| `numpy` | Numerical arrays and matrix operations |
| `opencv-python` | Contour extraction from the segmentation mask |
| `rasterio` | Reading GeoTIFF DEM and mask files with georeferencing |
| `ezdxf` | Writing DXF files (2D and 3D) |
| `geopandas` / `shapely` / `fiona` | GeoPackage export support |
| `matplotlib` | Optional visualisation utilities |
| `scikit-learn` / `seaborn` | Optional analysis and plotting |

### 4. Verify the installation

```bash
python -c "import rasterio, ezdxf, cv2, numpy; print('All dependencies OK')"
```

---

## Quick Start

### Minimum command (2D rectangles)

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif
```

Output: `output/DEM21_opt_buildings.dxf`

### 3D truncated pyramids

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif --3d
```

Each building becomes a **frustum** (truncated pyramid). Height = building height above ground. Taller structures taper more towards the top.  
Ball courts (`12_juego`, `12_playground`, `12_juego_sports_field`) are rendered as flat rectangles.

Open the result in **QGIS → View → 3D Map Views → New 3D Map View** to see the 3D scene.

### Uniform canonical sizes per building type

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif --3d --canonical-sizes
```

Instead of the real detected footprint, every building of the same type gets the same standardised dimensions (see [Canonical Sizes](#canonical-sizes-for-visualization)). The orientation and geographic position are still taken from the real detection.

### Export text summary

```bash
python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif --export-txt
```

Output: `output/DEM21_opt_buildings.txt` (tab-separated)

### All flags combined

```bash
python main.py \
  --dem DEM/DEM21_opt.tif \
  --mask DEM/DEM21_opt_Mounds_Agreg.tif \
  --output output/my_site.dxf \
  --3d \
  --canonical-sizes \
  --export-txt \
  --verbose
```

---

## Command-Line Reference

```
python main.py [OPTIONS]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--dem PATH` | **Yes** | — | Path to DEM GeoTIFF file |
| `--mask PATH` | **Yes** | — | Path to segmentation mask GeoTIFF |
| `--output PATH` | No | `output/<dem_name>_buildings.dxf` | Output DXF file path |
| `--config PATH` | No | `config.json` | JSON configuration file |
| `--3d` | No | off | Export 3D truncated pyramids instead of 2D rectangles |
| `--canonical-sizes` | No | off | Use uniform per-type sizes for all buildings of the same class |
| `--export-txt` | No | off | Also write a `.txt` summary alongside the DXF |
| `--min-area FLOAT` | No | `10.0` | Minimum object area in pixels (smaller objects are discarded as noise) |
| `--verbose` / `-v` | No | off | Print detailed processing information |

---

## Output Formats

### DXF file (`.dxf`)

DXF R2018 format, readable by QGIS, AutoCAD, FreeCAD, and most CAD/GIS software.

**2D mode (default):** Each building is a closed flat polyline (rectangle) at z = 0.

**3D mode (`--3d`):** Each building is a set of `3DFACE` entities forming a frustum:
- **Base face** — the building footprint at ground level (z = 0)
- **Top face** — a smaller rectangle at z = `building_height`
- **4 slanted side faces** — connecting base to top

The taper ratio (`top_scale`) is computed per building:

```
top_scale = max(0.05,  0.6 − height × 0.04)
```

| Building height | Top is … of base |
|---|---|
| 2 m | 52 % |
| 5 m | 40 % |
| 10 m | 20 % |
| ≥ 14 m | 5 % (minimum) |

Ball courts and playgrounds are always flat (one base face only).

**Layers:** One DXF layer per building type. Layer colors match the AutoCAD Color Index table above.

**Extended data (XDATA):** Each entity stores `Type`, `Height`, `Width`, `Length`, `Area`, `Orientation`, and `ID` in the `MAYA_BUILDINGS` XDATA group.

### Text file (`.txt`)

Tab-separated values, one building per line:

```
ID    Type                X           Y           Width_m  Length_m  Height_m  Area_m2  Orientation_deg
1     01_house            368412.50   2134987.30  4.20     11.80     1.35      49.56    12.4
2     11_temple_pyramida  368552.10   2135102.80  28.40    30.10     5.20      854.74   2.1
...
```

---

## Viewing Results in QGIS

### 2D view

1. Open QGIS.
2. **Layer → Add Layer → Add Vector Layer**.
3. Select the output `.dxf` file → **Add**.
4. In the import dialog select geometry type **Polygon** (or **LineString** for outlines).
5. Each building type appears as a separate sub-layer, already color-coded.

### 3D view (requires `--3d` flag)

1. Load the DXF as above.
2. **View → 3D Map Views → New 3D Map View**.
3. In the 3D view toolbar click the settings icon and set **Terrain** to **Flat**.
4. The frustum shapes will be visible immediately.

> **Tip:** Add a hillshade raster (`DEM/DEM21_opt_Hillshade.tif` if available) as a background layer for geographic context. Drag it below all vector layers.

### Identify buildings

Use the **Identify Features** tool (ℹ icon) and click any shape to see its attributes: type, height, width, length, area, orientation, and object ID.

---

## Configuration

All classification thresholds are stored in `config.json`. Edit this file to adapt the tool to a different archaeological site or to refine classification results.

### Key sections

#### `general_parameters`

Controls the boundary conditions that trigger special logic:

```json
"temple_height": 2.5,           // min height_difference to consider temple classification
"merged_wall_ratio": 2.3,       // min length/width ratio to attempt splitting
"merged_longer_wall": 20.0,     // min longer side (m) to attempt splitting
"very_long_wall_threshold": 40.0, // min length to allow 4-way split
"merge_distance_threshold": 35.0, // max distance (m) between juego pair
"merge_angle_tolerance": 15.0,  // max angle difference (°) for juego pairing
"ground_buffer_distance": 3.0   // ring width (m) for ground-level sampling
```

#### `building_categories`

Each category has min/max bounds for `width`, `height` (length), `difference` (elevation difference). Example:

```json
"03_palace": {
  "min_width": 5.5,   "max_width": 20.0,
  "min_height": 12.0, "max_height": 25.0,
  "min_difference": 1.5, "max_difference": 4.5
}
```

#### `processing`

```json
"min_object_area": 10.0,       // pixels — smaller blobs are discarded
"min_building_width": 2.0,     // metres — very thin objects are skipped
"min_volume_threshold": 12.0   // m³ — very flat blobs are skipped
```

#### `shape_decomposition`

```json
"enable": true,
"rectangularity_threshold": 0.75,  // lower = decompose more shapes
"max_rectangles_per_shape": 4
```

Set `"enable": false` to disable L/T/U shape splitting.

---

## Canonical Sizes for Visualization

When `--canonical-sizes` is used, every building of the same type receives the same footprint dimensions. The **orientation** (rotation angle) and **geographic position** of the real detection are preserved; only the width and length are replaced.

Sizes are defined in `CANONICAL_SIZES` inside `src/dxf_exporter.py`:

| Type | Length (m) | Width (m) | Source |
|---|---|---|---|
| `01_house` | 13.0 | 5.5 | buildings_rules.txt: ruin width 3–6 m, length ≥ 8 m |
| `01_house_M` | 13.0 | 5.5 | same |
| `02_double_house` | 20.0 | 5.5 | two house rooms end-to-end |
| `03_palace` | 13.0 | 7.0 | buildings_rules.txt: ruin width 5–9 m, length ≥ 10 m |
| `03_palace_M` | 15.0 | 8.0 | merged variant |
| `04_palace` | 16.0 | 8.0 | mid-range of classifier thresholds |
| `08_palace_double_2st` | 30.0 | 15.0 | large two-storey complex |
| `11_temple_pyramida` | 35.0 | 35.0 | square plan, archaeological evidence |
| `12_playground` | 35.0 | 35.0 | square court |
| `12_juego` | actual | actual | composite — always keeps real dims |
| `12_juego_sports_field` | actual | actual | composite — always keeps real dims |
| `15_platform_small` | 12.0 | 12.0 | buildings_rules.txt context |
| `16_platform_large` | 25.0 | 25.0 | buildings_rules.txt context |
| `UNKNOWN` | 15.0 | 10.0 | neutral fallback |

To adjust these sizes, edit the `CANONICAL_SIZES` dictionary in `src/dxf_exporter.py`.

---

## Troubleshooting

### No objects detected

```
Found 0 objects
```

- Verify the mask file has non-zero pixels (`--verbose` shows pixel statistics).
- Check that DEM and mask have identical pixel dimensions.
- Try lowering `--min-area` (e.g. `--min-area 5.0`).

### All buildings classified as UNKNOWN

- Run with `--verbose` and check reported `height_difference` values.
- Confirm DEM elevation units are **metres** (not feet or centimetres).
- Try adjusting `ground_buffer_distance` in `config.json` (2.0–5.0 m range).

### DXF does not open in QGIS

- Ensure QGIS 3.28 or higher is installed.
- In the DXF import dialog, make sure **Geometry type** is set to **Polygon** or **LineString** (not Point).
- Verify the DEM has a valid CRS (EPSG code) — check with `gdalinfo DEM/DEM21_opt.tif`.

### Memory error on large DEMs

```
MemoryError: Unable to allocate …
```

- Crop the DEM to a smaller region in QGIS: **Raster → Extraction → Clip Raster by Extent**.
- The sample DEM (`DEM21_opt.tif`) is 35 000 × 22 000 px and requires ~4 GB RAM. A machine with 8+ GB is recommended.
- Close other applications before running.

### Heights look wrong (all 0 or very large)

- Check that the segmentation mask and DEM are spatially aligned (same extent and CRS).
- Increase `ground_buffer_distance` if the buffer falls outside the DEM bounds for small objects.

---

## Performance Notes

Processing time scales roughly linearly with the number of detected objects.

| Objects | DEM size | Approx. time |
|---|---|---|
| ~50 | any | < 5 s |
| ~150 | 35 K × 22 K | 30–60 s |
| ~1 000 | 35 K × 22 K | 1–3 min |
| ~6 000 | 35 K × 22 K | 5–10 min |

**Key optimisation:** Feature calculation uses per-object bounding-box crops of the DEM rather than the full raster, reducing memory reads by 100–1 000×.

---

## Archaeological Background

The classification rules are based on published research on ancient Maya lowland settlements studied through LiDAR remote sensing:

- **Residential houses** — the most common structure type; narrow elongated mounds (ruins of pole-and-thatch or masonry walls).
- **Palaces** — wider, taller structures; elite residential or administrative buildings, often arranged around plazas.
- **Temple pyramids** — the most prominent structures; stepped square platforms with a shrine on top; typically located at settlement centres.
- **Ball courts (juego de pelota)** — pairs of parallel grandstand structures facing each other across a playing alley; identified by proximity, parallelism, and similar height.
- **Platforms** — low raised foundations that may have supported perishable structures; often form the base of house groups.
- **Orientation** — Maya buildings are generally aligned to cardinal or astronomical directions (N–S / E–W, ±10–12°).

Reference: Bacovsky, M. (2024). *Automated 3D Reconstruction of Ancient Maya Settlements from LiDAR Data*. Diploma Thesis, Brno University of Technology.

---

## License

This is an academic project submitted as a Bachelor's thesis. For educational and research use only.
