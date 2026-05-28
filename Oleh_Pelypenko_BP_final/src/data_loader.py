"""
Data loader module for reading DEM and segmentation mask files.
"""

import numpy as np
import rasterio
from typing import Tuple, Dict, Any


class DEMData:
    """Container for DEM data and metadata."""
    
    def __init__(self, data: np.ndarray, transform: Any, crs: Any, 
                 resolution: Tuple[float, float], nodata_value: float = None):
        """
        Initialize DEM data container.
        
        Args:
            data: 2D numpy array with elevation values
            transform: Affine transform for georeferencing
            crs: Coordinate reference system
            resolution: Tuple of (x_resolution, y_resolution) in meters per pixel
            nodata_value: Value representing no data in the array
        """
        self.data = data
        self.transform = transform
        self.crs = crs
        self.resolution = resolution
        self.nodata_value = nodata_value
        
    def get_elevation_at_pixel(self, row: int, col: int) -> float:
        """
        Get elevation value at pixel coordinates.
        
        Args:
            row: Row index
            col: Column index
            
        Returns:
            Elevation value in meters
        """
        if 0 <= row < self.data.shape[0] and 0 <= col < self.data.shape[1]:
            value = self.data[row, col]
            if self.nodata_value is not None and value == self.nodata_value:
                return np.nan
            return float(value)
        return np.nan
    
    def pixel_to_coords(self, row: int, col: int) -> Tuple[float, float]:
        """
        Convert pixel coordinates to real-world coordinates.
        
        Args:
            row: Row index
            col: Column index
            
        Returns:
            Tuple of (x, y) coordinates in the CRS of the DEM
        """
        x, y = rasterio.transform.xy(self.transform, row, col, offset='center')
        return (x, y)


def load_dem(filepath: str) -> DEMData:
    """
    Load Digital Elevation Model from GeoTIFF file.
    
    Args:
        filepath: Path to the DEM .tif file
        
    Returns:
        DEMData object containing elevation data and metadata
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be read or has invalid format
    """
    try:
        with rasterio.open(filepath) as src:
            # Check file size and warn if very large
            height, width = src.height, src.width
            size_mb = (height * width * 4) / (1024 * 1024)  # float32 = 4 bytes
            
            if size_mb > 100:
                print(f"  WARNING: Large file detected ({height}x{width} pixels, ~{size_mb:.0f} MB)")
                print(f"  This may require significant RAM. Please wait...")
            
            # Read the first band (DEM is single band)
            data = src.read(1).astype(np.float32)  # Convert to float32 to save memory
            
            # Get metadata
            transform = src.transform
            crs = src.crs
            nodata_value = src.nodata
            
            # Calculate resolution (meters per pixel)
            # transform.a is pixel width, transform.e is pixel height (usually negative)
            x_resolution = abs(transform.a)
            y_resolution = abs(transform.e)
            resolution = (x_resolution, y_resolution)
            
            # Handle nodata values
            if nodata_value is not None:
                data[data == nodata_value] = np.nan
            
            return DEMData(data, transform, crs, resolution, nodata_value)
            
    except rasterio.errors.RasterioIOError as e:
        raise FileNotFoundError(f"Could not read DEM file: {filepath}") from e
    except (MemoryError, np.core._exceptions._ArrayMemoryError) as e:
        file_size_info = ""
        try:
            with rasterio.open(filepath) as src:
                h, w = src.height, src.width
                file_size_info = f" File size: {h}x{w} pixels (~{(h*w*4)/(1024*1024):.0f} MB)."
        except:
            pass
        raise ValueError(
            f"Insufficient memory to load DEM file.{file_size_info}\n"
            f"  Suggestions:\n"
            f"  1. Use a smaller DEM file (crop in QGIS)\n"
            f"  2. Close other applications to free RAM\n"
            f"  3. Process on a machine with more RAM (8+ GB recommended)"
        ) from e
    except Exception as e:
        raise ValueError(f"Error loading DEM: {str(e)}") from e


def load_segmentation_mask(filepath: str) -> Tuple[np.ndarray, Any, Any]:
    """
    Load segmentation mask from GeoTIFF file.
    
    The mask should be a binary image where non-zero values indicate buildings.
    
    Args:
        filepath: Path to the segmentation mask .tif file
        
    Returns:
        Tuple of (mask_array, transform, crs) where:
        - mask_array is a binary numpy array (0 = background, 1 = building)
        - transform is the affine transform
        - crs is the coordinate reference system
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be read
    """
    try:
        with rasterio.open(filepath) as src:
            # Check file size and warn if very large
            height, width = src.height, src.width
            size_mb = (height * width) / (1024 * 1024)
            
            if size_mb > 100:
                print(f"  WARNING: Large file detected ({height}x{width} pixels, ~{size_mb:.0f} MB)")
                print(f"  This may require significant RAM. Please wait...")
            
            # Read the first band - this is where memory is allocated
            data = src.read(1)
            
            # Get metadata
            transform = src.transform
            crs = src.crs
            
            # Convert to binary mask (any non-zero value = building)
            # Direct boolean cast is most memory-efficient
            mask = (data > 0).astype(np.uint8)
            
            # Delete original data to free memory
            del data
            
            return mask, transform, crs
            
    except rasterio.errors.RasterioIOError as e:
        raise FileNotFoundError(f"Could not read mask file: {filepath}") from e
    except (MemoryError, np.core._exceptions._ArrayMemoryError) as e:
        file_size_info = ""
        try:
            with rasterio.open(filepath) as src:
                h, w = src.height, src.width
                file_size_info = f" File size: {h}x{w} pixels (~{(h*w)/(1024*1024):.0f} MB)."
        except:
            pass
        raise ValueError(
            f"Insufficient memory to load mask file.{file_size_info}\n"
            f"  Suggestions:\n"
            f"  1. Use a smaller DEM file (crop in QGIS)\n"
            f"  2. Close other applications to free RAM\n"
            f"  3. Process on a machine with more RAM (8+ GB recommended)\n"
            f"  4. Run the synthetic test instead: python tests/test_synthetic.py"
        ) from e
    except Exception as e:
        raise ValueError(f"Error loading mask: {str(e)}") from e


def get_georef_transform(filepath: str) -> Tuple[Any, Any]:
    """
    Extract coordinate reference system and affine transform from a GeoTIFF file.
    
    Args:
        filepath: Path to the GeoTIFF file
        
    Returns:
        Tuple of (transform, crs)
        
    Raises:
        FileNotFoundError: If the file doesn't exist
    """
    try:
        with rasterio.open(filepath) as src:
            return src.transform, src.crs
    except rasterio.errors.RasterioIOError as e:
        raise FileNotFoundError(f"Could not read file: {filepath}") from e


def validate_compatibility(dem_data: DEMData, mask: np.ndarray) -> bool:
    """
    Validate that DEM and mask are compatible (same dimensions).
    
    Args:
        dem_data: DEMData object
        mask: Segmentation mask array
        
    Returns:
        True if compatible, False otherwise
    """
    return dem_data.data.shape == mask.shape

