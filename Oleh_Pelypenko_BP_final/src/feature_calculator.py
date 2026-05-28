"""
Feature calculation module for extracting building characteristics from DEM and contour data.
"""

import numpy as np
import cv2
from typing import Tuple, Optional, List
from dataclasses import dataclass

from src.data_loader import DEMData
from src.object_extractor import DetectedObject


@dataclass
class BuildingFeatures:
    """
    Container for all calculated features of a building.
    
    Attributes:
        object_id: Unique identifier
        width: Width in meters (shorter dimension)
        length: Length in meters (longer dimension)
        aspect_ratio: Length / width ratio
        height: Height in meters above ground level
        area: Footprint area in square meters
        orientation: Orientation angle in degrees (0-180)
        centroid_pixel: Centroid in pixel coordinates (row, col)
        centroid_world: Centroid in world coordinates (x, y)
        ground_level: Calculated ground level elevation
        peak_elevation: Maximum elevation of the building
        volume: Volume estimate in cubic meters (area * height)
        height_difference: Height difference (same as height, for compatibility)
        wall_ratio: Ratio of longer wall to shorter wall (length / width)
        average_height_in_mask: Average elevation within the building mask
        rect_width: Original unsorted width from minAreaRect (along rotated X axis)
        rect_height: Original unsorted height from minAreaRect (along rotated Y axis)
        raw_angle: Raw angle from minAreaRect in degrees (range [-90, 0])
    """
    object_id: int
    width: float
    length: float
    aspect_ratio: float
    height: float
    area: float
    orientation: float
    centroid_pixel: Tuple[int, int]
    centroid_world: Tuple[float, float]
    ground_level: float
    peak_elevation: float
    volume: float
    height_difference: float
    wall_ratio: float
    average_height_in_mask: float
    rect_width: float
    rect_height: float
    raw_angle: float
    is_decomposed_part: bool = False  # True if this feature is one piece of an L/T/U-shaped parent
    
    def __str__(self) -> str:
        return (f"Building {self.object_id}: "
                f"{self.length:.1f}m x {self.width:.1f}m x {self.height:.1f}m, "
                f"area={self.area:.1f}m², volume={self.volume:.1f}m³, "
                f"wall_ratio={self.wall_ratio:.2f}")


class FeatureCalculator:
    """Calculator for building features from DEM and detected objects."""
    
    def __init__(self, dem_data: DEMData, ground_buffer_distance: float = 3.0):
        """
        Initialize feature calculator.
        
        Args:
            dem_data: DEMData object containing elevation information
            ground_buffer_distance: Distance in meters to use for ground level calculation
        """
        self.dem_data = dem_data
        self.ground_buffer_distance = ground_buffer_distance
        
        # Get pixel resolution
        self.x_resolution, self.y_resolution = dem_data.resolution
        # Use average resolution for area calculations
        self.avg_resolution = (self.x_resolution + self.y_resolution) / 2
    
    def calculate_features_for_object(self, detected_obj: DetectedObject, 
                                     decompose_params: dict = None,
                                     verbose: bool = False,
                                     mask: np.ndarray = None) -> List[BuildingFeatures]:
        """
        Calculate features for an object, handling complex shape decomposition.
        
        This method checks if the object is a complex shape (L, T, U-shaped) and
        decomposes it into simpler rectangles if needed. Returns a list of features,
        one for each rectangle (1 for simple shapes, 2-4 for complex shapes).
        
        Args:
            detected_obj: DetectedObject instance
            decompose_params: Optional dict with decomposition parameters
            verbose: Print debug information
            mask: Optional full segmentation mask for mask-aware decomposition
            
        Returns:
            List of BuildingFeatures (length 1-4 depending on shape complexity)
        """
        # Set default decomposition parameters
        if decompose_params is None:
            decompose_params = {
                'rectangularity_threshold': 0.85,
                'max_rectangles': 4,
                'min_depth_ratio': 0.05,
                'min_defect_angle': 120.0,
                'min_area_pixels': 50.0
            }
        
        # Perform shape decomposition check with mask
        detected_obj.decompose_if_complex(**decompose_params, verbose=verbose, mask=mask)
        
        # If simple shape, calculate features as before
        if not detected_obj.is_complex_shape:
            return [self.calculate_features(detected_obj)]
        
        # Complex shape - calculate features for each sub-rectangle
        features_list = []
        
        for sub_rect_info in detected_obj.sub_rectangles:
            # Create a temporary DetectedObject for this sub-rectangle
            # This allows us to reuse the existing calculate_features logic
            sub_contour = sub_rect_info['contour']
            sub_obj = DetectedObject(sub_contour, detected_obj.object_id)
            
            # Override the calculated properties with our decomposed values
            sub_obj.min_area_rect = sub_rect_info['min_area_rect']
            sub_obj.area_pixels = sub_rect_info['area']
            sub_obj.centroid = sub_rect_info['centroid']
            
            # Calculate features for this sub-rectangle
            features = self.calculate_features(sub_obj)
            features.is_decomposed_part = True
            features_list.append(features)
        
        return features_list
    
    def calculate_features(self, detected_obj: DetectedObject) -> BuildingFeatures:
        """
        Calculate all features for a detected object.
        
        Args:
            detected_obj: DetectedObject instance
            
        Returns:
            BuildingFeatures with all calculated properties
        """
        # Get dimensions in pixels
        width_px, length_px = detected_obj.get_dimensions_pixels()
        
        # Get unsorted dimensions (preserves original orientation)
        rect_width_px, rect_height_px = detected_obj.get_unsorted_dimensions_pixels()
        
        # Convert to meters
        width_m = width_px * self.avg_resolution
        length_m = length_px * self.avg_resolution
        rect_width_m = rect_width_px * self.avg_resolution
        rect_height_m = rect_height_px * self.avg_resolution
        
        # Calculate aspect ratio
        aspect_ratio = length_m / width_m if width_m > 0 else 1.0
        
        # Calculate area in square meters
        area_px = detected_obj.area_pixels
        area_m2 = area_px * (self.avg_resolution ** 2)
        
        # Calculate orientation
        orientation = self._calculate_orientation(detected_obj)
        
        # Get raw angle from minAreaRect (for splitting)
        _, _, raw_angle = detected_obj.min_area_rect
        
        # Get centroid
        centroid_pixel = detected_obj.centroid  # (col, row) in image coordinates
        centroid_world = self.dem_data.pixel_to_coords(centroid_pixel[1], centroid_pixel[0])
        
        # Calculate height
        height, ground_level, peak_elevation = self._calculate_height(detected_obj)
        
        # Calculate new features for advanced classification
        # Volume: area * height (rough estimate)
        volume = area_m2 * height if height > 0 else 0.0
        
        # Height difference: same as height (for compatibility with reference code)
        height_difference = height
        
        # Wall ratio: ratio of longer to shorter dimension
        wall_ratio = length_m / width_m if width_m > 0 else 1.0
        
        # Average height within mask (like avrg_h() in reference)
        average_height_in_mask = self._calculate_average_height_in_mask(detected_obj)
        
        return BuildingFeatures(
            object_id=detected_obj.object_id,
            width=width_m,
            length=length_m,
            aspect_ratio=aspect_ratio,
            height=height,
            area=area_m2,
            orientation=orientation,
            centroid_pixel=(centroid_pixel[1], centroid_pixel[0]),  # Convert to (row, col)
            centroid_world=centroid_world,
            ground_level=ground_level,
            peak_elevation=peak_elevation,
            volume=volume,
            height_difference=height_difference,
            wall_ratio=wall_ratio,
            average_height_in_mask=average_height_in_mask,
            rect_width=rect_width_m,
            rect_height=rect_height_m,
            raw_angle=raw_angle
        )
    
    def _calculate_orientation(self, detected_obj: DetectedObject) -> float:
        """
        Calculate orientation angle of the building.
        
        The angle is measured from North (0°) going clockwise.
        Normalized to 0-180° range.
        
        Args:
            detected_obj: DetectedObject instance
            
        Returns:
            Orientation angle in degrees (0-180)
        """
        # Get the angle from minAreaRect
        # OpenCV returns angle in range [-90, 0] for the way it orients rectangles
        _, _, angle = detected_obj.min_area_rect
        
        # Normalize to 0-180 range
        # The angle represents the rotation of the rectangle
        orientation = abs(angle)
        
        if orientation > 180:
            orientation = orientation - 180
        
        return orientation
    
    def _calculate_height(self, detected_obj: DetectedObject) -> Tuple[float, float, float]:
        """
        Calculate building height above ground level.
        
        Method:
        1. Find the elevation at the building center
        2. Calculate ground level from surrounding area
        3. Height = center elevation - ground level
        
        Args:
            detected_obj: DetectedObject instance
            
        Returns:
            Tuple of (height, ground_level, peak_elevation)
        """
        # Get centroid in pixel coordinates (col, row)
        cx, cy = detected_obj.centroid
        
        # Get elevation at center
        center_elevation = self.dem_data.get_elevation_at_pixel(cy, cx)
        
        if np.isnan(center_elevation):
            # No data at center, try to find maximum within contour
            center_elevation = self._get_max_elevation_in_contour(detected_obj.contour)
        
        # Calculate ground level
        ground_level = self._calculate_ground_level(detected_obj)
        
        # Height is difference
        height = center_elevation - ground_level if not np.isnan(center_elevation) else 0.0
        
        # Ensure height is non-negative
        height = max(0.0, height)
        
        return height, ground_level, center_elevation
    
    def _calculate_ground_level(self, detected_obj: DetectedObject) -> float:
        """
        Calculate ground level from area surrounding the building.
        
        OPTIMIZED: Works with bounding box region instead of full DEM image.
        This provides 100-1000x speedup for large DEMs.
        
        Args:
            detected_obj: DetectedObject instance
            
        Returns:
            Ground level elevation in meters
        """
        # Convert buffer distance to pixels
        buffer_pixels = int(self.ground_buffer_distance / self.avg_resolution)
        buffer_pixels = max(1, buffer_pixels)  # At least 1 pixel
        
        # Get bounding box with extra margin for buffer
        x, y, w, h = detected_obj.bounding_rect
        margin = buffer_pixels * 2 + 5
        
        # Clip to DEM bounds
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(self.dem_data.data.shape[1], x + w + margin)
        y2 = min(self.dem_data.data.shape[0], y + h + margin)
        
        # Work only with this small region
        region_width = x2 - x1
        region_height = y2 - y1
        
        if region_width <= 0 or region_height <= 0:
            # Fallback to simple centroid elevation
            cx, cy = detected_obj.centroid
            ground_level = self.dem_data.get_elevation_at_pixel(cy, cx)
            return float(ground_level) if not np.isnan(ground_level) else 0.0
        
        # Create small mask for just this region (much faster!)
        small_mask = np.zeros((region_height, region_width), dtype=np.uint8)
        
        # Translate contour to local coordinates
        contour_shifted = detected_obj.contour.copy()
        contour_shifted[:, :, 0] -= x1
        contour_shifted[:, :, 1] -= y1
        
        # Draw contour on small mask
        cv2.drawContours(small_mask, [contour_shifted], -1, 1, -1)
        
        # Dilate to create buffer zone (on small mask)
        kernel = np.ones((buffer_pixels * 2 + 1, buffer_pixels * 2 + 1), np.uint8)
        dilated = cv2.dilate(small_mask, kernel, iterations=1)
        
        # The buffer zone is dilated minus original
        buffer_zone = dilated - small_mask
        
        # Get elevations in buffer zone from DEM region
        dem_region = self.dem_data.data[y1:y2, x1:x2]
        elevations = dem_region[buffer_zone > 0]
        
        # Remove NaN values
        elevations = elevations[~np.isnan(elevations)]
        
        if len(elevations) > 0:
            # Use median (more robust than mean)
            ground_level = np.median(elevations)
        else:
            # Fallback: try to get elevation near centroid
            cx, cy = detected_obj.centroid
            ground_level = self.dem_data.get_elevation_at_pixel(cy, cx)
            
            if np.isnan(ground_level):
                ground_level = 0.0
        
        return float(ground_level)
    
    def _get_max_elevation_in_contour(self, contour: np.ndarray) -> float:
        """
        Get maximum elevation within a contour.
        
        OPTIMIZED: Works with bounding box region.
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Maximum elevation value
        """
        # Get bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        # Clip to DEM bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(self.dem_data.data.shape[1], x + w)
        y2 = min(self.dem_data.data.shape[0], y + h)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        # Create small mask for just this region
        region_height = y2 - y1
        region_width = x2 - x1
        small_mask = np.zeros((region_height, region_width), dtype=np.uint8)
        
        # Translate contour to local coordinates
        contour_shifted = contour.copy()
        contour_shifted[:, :, 0] -= x1
        contour_shifted[:, :, 1] -= y1
        
        # Draw contour on small mask
        cv2.drawContours(small_mask, [contour_shifted], -1, 1, -1)
        
        # Get elevations within mask from DEM region
        dem_region = self.dem_data.data[y1:y2, x1:x2]
        elevations = dem_region[small_mask > 0]
        elevations = elevations[~np.isnan(elevations)]
        
        if len(elevations) > 0:
            return float(np.max(elevations))
        else:
            return 0.0
    
    def _calculate_average_height_in_mask(self, detected_obj: DetectedObject) -> float:
        """
        Calculate average elevation within the building mask.
        
        This replicates the avrg_h() function from the reference implementation.
        OPTIMIZED: Works with bounding box region.
        
        Args:
            detected_obj: DetectedObject instance
            
        Returns:
            Average elevation within the mask in meters
        """
        contour = detected_obj.contour
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        # Clip to DEM bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(self.dem_data.data.shape[1], x + w)
        y2 = min(self.dem_data.data.shape[0], y + h)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        # Create small mask for just this region
        region_height = y2 - y1
        region_width = x2 - x1
        small_mask = np.zeros((region_height, region_width), dtype=np.uint8)
        
        # Translate contour to local coordinates
        contour_shifted = contour.copy()
        contour_shifted[:, :, 0] -= x1
        contour_shifted[:, :, 1] -= y1
        
        # Draw contour on small mask
        cv2.drawContours(small_mask, [contour_shifted], -1, 1, -1)
        
        # Get elevations within mask from DEM region
        dem_region = self.dem_data.data[y1:y2, x1:x2]
        elevations = dem_region[small_mask > 0]
        elevations = elevations[~np.isnan(elevations)]
        
        if len(elevations) > 0:
            return float(np.mean(elevations))
        else:
            return 0.0


def calculate_features_batch(dem_data: DEMData, 
                            detected_objects: list,
                            ground_buffer_distance: float = 3.0,
                            verbose: bool = False,
                            enable_shape_decomposition: bool = True,
                            decompose_params: dict = None,
                            mask: np.ndarray = None) -> list:
    """
    Calculate features for a batch of detected objects.
    
    This function now supports shape decomposition for complex forms.
    When enabled, L-shaped, T-shaped, and other complex buildings are
    automatically split into 2-4 simpler rectangles.
    
    Args:
        dem_data: DEMData object
        detected_objects: List of DetectedObject instances
        ground_buffer_distance: Distance for ground level calculation
        verbose: Print progress updates
        enable_shape_decomposition: Enable automatic decomposition of complex shapes
        decompose_params: Optional parameters for shape decomposition
        mask: Optional full segmentation mask for mask-aware decomposition
        
    Returns:
        List of BuildingFeatures (may be longer than input if shapes are decomposed)
    """
    calculator = FeatureCalculator(dem_data, ground_buffer_distance)
    
    features_list = []
    total = len(detected_objects)
    decomposed_count = 0
    
    # Progress tracking
    import time
    start_time = time.time()
    
    for idx, obj in enumerate(detected_objects):
        if enable_shape_decomposition:
            # Use new method that handles complex shapes with mask
            obj_features = calculator.calculate_features_for_object(obj, decompose_params, verbose=verbose, mask=mask)
            features_list.extend(obj_features)
            
            # Track decomposition statistics
            if len(obj_features) > 1:
                decomposed_count += 1
                if verbose:
                    print(f"  [DECOMPOSED] Object {obj.object_id}: "
                          f"rectangularity={obj.rectangularity:.2f} -> "
                          f"{len(obj_features)} parts")
        else:
            # Use old method for backward compatibility
            features = calculator.calculate_features(obj)
            features_list.append(features)
        
        # Print progress updates
        if verbose and (idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            remaining = (total - idx - 1) / rate if rate > 0 else 0
            print(f"  Progress: {idx + 1}/{total} objects ({100*(idx+1)/total:.1f}%) - "
                  f"Rate: {rate:.1f} obj/sec - ETA: {remaining:.0f}s - "
                  f"Decomposed: {decomposed_count}")
        elif not verbose and (idx + 1) % 500 == 0:
            # Less verbose progress for non-verbose mode
            print(f"  Progress: {idx + 1}/{total} objects ({100*(idx+1)/total:.1f}%)")
    
    if verbose and enable_shape_decomposition:
        print(f"\n  Shape decomposition: {decomposed_count} complex shapes split into "
              f"{len(features_list) - (total - decomposed_count)} additional parts")
        print(f"  Total features: {len(features_list)} (from {total} original objects)")
    
    return features_list

