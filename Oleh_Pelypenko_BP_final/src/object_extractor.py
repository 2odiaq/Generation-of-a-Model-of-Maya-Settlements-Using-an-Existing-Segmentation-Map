"""
Object extraction module for detecting building contours from segmentation masks.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any


class DetectedObject:
    """Container for a detected building object."""
    
    def __init__(self, contour: np.ndarray, object_id: int):
        """
        Initialize a detected object.
        
        Args:
            contour: OpenCV contour (numpy array of points)
            object_id: Unique identifier for this object
        """
        self.contour = contour
        self.object_id = object_id
        self.bounding_rect = None
        self.min_area_rect = None
        self.area_pixels = None
        self.centroid = None
        
        # Shape decomposition attributes
        self.is_complex_shape = False
        self.sub_rectangles = []  # List of sub-rectangle dicts for complex shapes
        self.rectangularity = None  # Cached rectangularity value
        
        # Calculate properties
        self._calculate_properties()
    
    def _calculate_properties(self):
        """Calculate geometric properties of the object."""
        # Area in pixels
        self.area_pixels = cv2.contourArea(self.contour)
        
        # Regular bounding rectangle (axis-aligned)
        x, y, w, h = cv2.boundingRect(self.contour)
        self.bounding_rect = (x, y, w, h)
        
        # Minimum area rectangle (oriented)
        # Returns: ((center_x, center_y), (width, height), angle)
        if len(self.contour) >= 5:  # minAreaRect requires at least 5 points
            self.min_area_rect = cv2.minAreaRect(self.contour)
        else:
            # Fallback for very small contours
            center = (x + w/2, y + h/2)
            size = (w, h)
            self.min_area_rect = (center, size, 0.0)
        
        # Centroid using moments
        M = cv2.moments(self.contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            self.centroid = (cx, cy)
        else:
            # Fallback to bounding rect center
            self.centroid = (x + w//2, y + h//2)
    
    def get_oriented_bbox(self) -> Tuple[np.ndarray, float]:
        """
        Get oriented bounding box points and angle.
        
        Returns:
            Tuple of (box_points, angle) where:
            - box_points is 4x2 array of corner coordinates
            - angle is rotation angle in degrees
        """
        box_points = cv2.boxPoints(self.min_area_rect)
        box_points = box_points.astype(np.int32)
        angle = self.min_area_rect[2]
        return box_points, angle
    
    def get_dimensions_pixels(self) -> Tuple[float, float]:
        """
        Get width and height in pixels from oriented bounding box.
        
        Returns:
            Tuple of (width, height) where width <= height (sorted)
        """
        center, size, angle = self.min_area_rect
        w, h = size
        # Return sorted so width is always the shorter dimension
        return (min(w, h), max(w, h))
    
    def get_unsorted_dimensions_pixels(self) -> Tuple[float, float]:
        """
        Get original unsorted width and height from min_area_rect.
        
        This preserves the original orientation where width is the first dimension
        returned by OpenCV minAreaRect (along rotated X axis), and height is the
        second dimension (along rotated Y axis).
        
        Returns:
            Tuple of (width, height) in original unsorted order from minAreaRect
        """
        center, size, angle = self.min_area_rect
        w, h = size
        return (w, h)
    
    def decompose_if_complex(self, 
                            rectangularity_threshold: float = 0.85,
                            max_rectangles: int = 4,
                            min_depth_ratio: float = 0.05,
                            min_defect_angle: float = 120.0,
                            min_area_pixels: float = 50.0,
                            verbose: bool = False,
                            mask: np.ndarray = None) -> None:
        """
        Check if this shape is complex and decompose it into simpler rectangles.
        
        Complex shapes (L-shaped, T-shaped, U-shaped) have low rectangularity
        and are decomposed into 2-4 simpler rectangles for better classification.
        
        Args:
            rectangularity_threshold: Threshold for simple rectangle (0.85 = 85%)
            max_rectangles: Maximum number of rectangles to create
            min_depth_ratio: Minimum defect depth ratio for splitting
            min_defect_angle: Maximum angle for defects (degrees)
            min_area_pixels: Minimum area for sub-rectangles
            verbose: Print debug information
            mask: Optional full segmentation mask for mask-aware decomposition
        """
        from src.shape_decomposition import (
            is_simple_rectangle, 
            decompose_complex_shape,
            calculate_rectangularity
        )
        
        # Calculate and cache rectangularity
        self.rectangularity = calculate_rectangularity(self.contour, self.min_area_rect)
        
        # Check if this is a simple rectangle
        if is_simple_rectangle(self.contour, rectangularity_threshold):
            self.is_complex_shape = False
            self.sub_rectangles = []
            if verbose and self.rectangularity < 0.80:
                print(f"  [SHAPE] Object {self.object_id}: rect={self.rectangularity:.2f} - simple (no defects)")
            return
        
        # Complex shape detected - decompose it
        self.is_complex_shape = True
        if verbose:
            print(f"  [SHAPE] Object {self.object_id}: rect={self.rectangularity:.2f} - complex, decomposing...")
        
        try:
            sub_contours = decompose_complex_shape(
                self.contour,
                max_rectangles=max_rectangles,
                rectangularity_threshold=rectangularity_threshold,
                min_depth_ratio=min_depth_ratio,
                min_defect_angle=min_defect_angle,
                min_area_pixels=min_area_pixels
            )
            
            # Create sub-rectangle info for each decomposed part
            self.sub_rectangles = []
            for idx, sub_contour in enumerate(sub_contours):
                # Calculate properties for this sub-rectangle
                if len(sub_contour) >= 5:
                    sub_rect = cv2.minAreaRect(sub_contour)
                else:
                    # Fallback for small contours
                    x, y, w, h = cv2.boundingRect(sub_contour)
                    sub_rect = ((x + w/2, y + h/2), (w, h), 0.0)
                
                area = cv2.contourArea(sub_contour)
                
                # Calculate centroid
                M = cv2.moments(sub_contour)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    centroid = (cx, cy)
                else:
                    centroid = sub_rect[0]  # Use center
                
                self.sub_rectangles.append({
                    'contour': sub_contour,
                    'min_area_rect': sub_rect,
                    'area': area,
                    'centroid': centroid,
                    'sub_index': idx
                })
        
        except Exception as e:
            # If decomposition fails, treat as simple shape
            print(f"Warning: Decomposition failed for object {self.object_id}: {e}")
            self.is_complex_shape = False
            self.sub_rectangles = []


def find_connected_components(mask: np.ndarray) -> np.ndarray:
    """
    Find connected components (separate regions) in a binary mask.
    
    Args:
        mask: Binary mask (0 = background, non-zero = foreground)
        
    Returns:
        Labeled image where each connected component has a unique integer label
    """
    # Use OpenCV's connected components
    num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
    return labels


def extract_contours(mask: np.ndarray, morphology_cleanup: bool = True) -> List[np.ndarray]:
    """
    Extract contours from a binary mask with optional morphological cleanup.
    
    Args:
        mask: Binary mask (0 = background, non-zero = foreground)
        morphology_cleanup: Apply morphological operations to reduce noise
        
    Returns:
        List of contours (each contour is a numpy array of points)
    """
    # Convert to binary uint8
    binary_mask = (mask > 0).astype(np.uint8) * 255
    
    if morphology_cleanup:
        # Apply morphological operations to clean up the mask
        # Close small holes (closing operation)
        kernel_close = np.ones((3, 3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)
        
        # Remove small noise (opening operation)
        kernel_open = np.ones((2, 2), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open)
    
    # Find contours using OpenCV
    # RETR_EXTERNAL: retrieve only external contours (ignore holes)
    # CHAIN_APPROX_SIMPLE: compress horizontal, vertical, and diagonal segments
    contours, hierarchy = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    return list(contours)


def filter_small_objects(contours: List[np.ndarray], 
                        min_area_pixels: float) -> List[np.ndarray]:
    """
    Filter out small objects and invalid contours based on area and shape criteria.
    
    Args:
        contours: List of contours
        min_area_pixels: Minimum area in pixels to keep
        
    Returns:
        Filtered list of contours
    """
    filtered = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Check minimum area
        if area < min_area_pixels:
            continue
        
        # Additional shape validation to filter out noise
        # Check if contour has enough points to be valid
        if len(contour) < 4:
            continue
        
        # Check aspect ratio is reasonable (not extremely elongated)
        # This helps filter out line-like artifacts
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        
        # Skip extremely elongated objects (likely artifacts)
        # Maximum aspect ratio of 10:1
        if aspect_ratio > 10.0:
            continue
        
        # Check that contour is not too small in both dimensions
        # (filtering out single-pixel wide lines)
        if w < 2 or h < 2:
            continue
        
        filtered.append(contour)
    
    return filtered


def extract_objects(mask: np.ndarray, 
                   min_area_pixels: float = 20.0,
                   morphology_cleanup: bool = True) -> List[DetectedObject]:
    """
    Extract all detected building objects from a segmentation mask.
    
    This is the main function that combines contour extraction, filtering,
    and object creation with optional morphological preprocessing.
    
    Args:
        mask: Binary segmentation mask
        min_area_pixels: Minimum area in pixels (default: 20)
        morphology_cleanup: Apply morphological operations to clean mask (default: True)
        
    Returns:
        List of DetectedObject instances
    """
    # Extract contours with optional morphological cleanup
    contours = extract_contours(mask, morphology_cleanup=morphology_cleanup)
    
    # Filter small objects and artifacts
    contours = filter_small_objects(contours, min_area_pixels)
    
    # Create DetectedObject instances
    objects = []
    for idx, contour in enumerate(contours):
        obj = DetectedObject(contour, object_id=idx)
        objects.append(obj)
    
    return objects


def get_bounding_rectangles(objects: List[DetectedObject]) -> List[Dict[str, Any]]:
    """
    Get oriented bounding rectangles for all objects.
    
    Args:
        objects: List of DetectedObject instances
        
    Returns:
        List of dictionaries containing rectangle information
    """
    rectangles = []
    for obj in objects:
        box_points, angle = obj.get_oriented_bbox()
        width, height = obj.get_dimensions_pixels()
        
        rect_info = {
            'object_id': obj.object_id,
            'box_points': box_points,
            'angle': angle,
            'width': width,
            'height': height,
            'centroid': obj.centroid,
            'area': obj.area_pixels
        }
        rectangles.append(rect_info)
    
    return rectangles


def visualize_objects(mask: np.ndarray, objects: List[DetectedObject]) -> np.ndarray:
    """
    Create a visualization of detected objects with bounding boxes.
    
    Args:
        mask: Original binary mask
        objects: List of detected objects
        
    Returns:
        RGB image with drawn contours and bounding boxes
    """
    # Convert mask to RGB for visualization
    vis = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)
    
    for obj in objects:
        # Draw contour in green
        cv2.drawContours(vis, [obj.contour], -1, (0, 255, 0), 2)
        
        # Draw oriented bounding box in red
        box_points, _ = obj.get_oriented_bbox()
        cv2.drawContours(vis, [box_points], 0, (0, 0, 255), 2)
        
        # Draw centroid in blue
        cv2.circle(vis, obj.centroid, 5, (255, 0, 0), -1)
        
        # Add object ID text
        cv2.putText(vis, f"ID:{obj.object_id}", 
                   (obj.centroid[0] + 10, obj.centroid[1]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return vis

