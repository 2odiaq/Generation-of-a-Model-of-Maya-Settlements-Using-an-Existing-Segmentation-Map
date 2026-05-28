# Installation Guide

## System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| **Python** | 3.10 | 3.11 or 3.12 |
| **RAM** | 4 GB | 8–16 GB |
| **Disk space** | 500 MB (code + venv) | + space for your DEM files |
| **OS** | Windows 10, Linux, macOS | any of the three |

> The sample DEM (`DEM21_opt.tif`) is 35 000 × 22 000 pixels and requires approximately 4 GB of RAM to load. A machine with 8 GB or more is strongly recommended for full-site processing.

---

## Step-by-Step Installation

### 1. Check Python version

```bash
python --version
# Must print Python 3.10.x or higher
```

If Python is not installed, download it from [python.org](https://www.python.org/downloads/).

### 2. Navigate to the project directory

```bash
cd Oleh_Pelypenko_BP
```

### 3. Create a virtual environment (recommended)

A virtual environment isolates the project's dependencies from your system Python.

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**
```bash
python -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the start of your prompt.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages. Internet access is required for the first install.

### 5. Verify the installation

```bash
python -c "import rasterio, ezdxf, cv2, numpy, geopandas; print('All dependencies OK')"
```

Expected output:
```
All dependencies OK
```

---

## Dependencies

All packages are listed in `requirements.txt` and installed automatically.

| Package | Version | Purpose |
|---|---|---|
| `numpy` | ≥ 1.24 | Numerical arrays, matrix operations |
| `opencv-python` | ≥ 4.8 | Contour detection from segmentation masks |
| `rasterio` | ≥ 1.3 | Reading GeoTIFF DEMs with georeferencing |
| `ezdxf` | ≥ 1.1 | Writing DXF R2018 files (2D and 3D geometry) |
| `geopandas` | ≥ 0.14 | GeoPackage export support |
| `shapely` | ≥ 2.0 | Geometry operations |
| `fiona` | ≥ 1.9 | Geospatial file I/O backend |
| `matplotlib` | ≥ 3.7 | Optional visualisation utilities |
| `scikit-learn` | ≥ 1.3 | Optional analysis helpers |
| `seaborn` | ≥ 0.12 | Optional plotting |

---

## Input Data Format

| File | Format | Description |
|---|---|---|
| DEM | GeoTIFF (`.tif`) | Single-band raster; pixel values are elevation in **metres** |
| Segmentation mask | GeoTIFF (`.tif`) | Single-band binary raster; non-zero pixels mark elevated mounds |

Both files **must** have the same pixel dimensions and ideally the same CRS and spatial extent. The tool validates compatibility on startup.

---

## Troubleshooting Installation

### `pip` is slow or fails

Try upgrading pip first:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### `rasterio` or `fiona` fails on Windows

These packages depend on GDAL. If the standard `pip install` fails, use prebuilt wheels from [Christoph Gohlke's site](https://www.lfd.uci.edu/~gohlke/pythonlibs/) or install via conda:
```bash
conda install -c conda-forge rasterio fiona geopandas
```

### `cv2` (opencv-python) not found

```bash
pip install opencv-python
```

### `ModuleNotFoundError` at runtime

Make sure your virtual environment is activated before running `main.py`:
```bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### Memory error on large DEMs

```
MemoryError: Unable to allocate …
```

Options:
1. **Crop the DEM** to a smaller area in QGIS: **Raster → Extraction → Clip Raster by Extent**.
2. **Increase virtual memory** (swap) in your OS settings.
3. **Close other applications** to free RAM before running.

---

## Next Steps

After a successful installation:

1. See [QUICKSTART.md](QUICKSTART.md) for usage examples and all command-line flags.
2. Read [../README.md](../README.md) for full project documentation.
3. Edit `config.json` to adjust classification thresholds for your site.
