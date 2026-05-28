"""
Shape decomposition module for detecting and splitting complex building shapes.

This module provides functions to analyze building contours and decompose
complex shapes (L-shaped, T-shaped, U-shaped) into simpler rectangles for
better classification accuracy.

IMPROVED VERSION: Now uses mask-aware decomposition to ensure rectangles
align with actual building segments visible in the raster.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional


def calculate_rectangularity(contour: np.ndarray, min_area_rect: Optional[tuple] = None) -> float:
    """
    Calculate the rectangularity measure of a contour (0-1).
    
    Rectangularity is the ratio of the contour area to the minimum area rectangle.
    A perfect rectangle has rectangularity = 1.0, while complex shapes (L, T, U)
    have lower values (typically 0.5-0.8).
    
    Args:
        contour: OpenCV contour (numpy array of points)
        min_area_rect: Optional precomputed minAreaRect, computed if not provided
        
    Returns:
        Rectangularity value between 0 and 1
    """
    if len(contour) < 3:
        return 0.0
    
    # Get contour area
    contour_area = cv2.contourArea(contour)
    if contour_area <= 0:
        return 0.0
    
    # Get minimum area rectangle
    if min_area_rect is None:
        if len(contour) >= 5:
            min_area_rect = cv2.minAreaRect(contour)
        else:
            # Fallback for small contours
            x, y, w, h = cv2.boundingRect(contour)
            min_area_rect = ((x + w/2, y + h/2), (w, h), 0.0)
    
    # Calculate rectangle area
    (center, size, angle) = min_area_rect
    rect_area = size[0] * size[1]
    
    if rect_area <= 0:
        return 0.0
    
    # Rectangularity = contour_area / rect_area
    rectangularity = contour_area / rect_area
    
    # Clamp to [0, 1] range (sometimes can be slightly > 1 due to numerical issues)
    return min(1.0, max(0.0, rectangularity))


def is_simple_rectangle(contour: np.ndarray, threshold: float = 0.85) -> bool:
    """
    Check if a contour is a simple rectangle (not a complex shape).
    
    Args:
        contour: OpenCV contour
        threshold: Rectangularity threshold (default 0.85)
        
    Returns:
        True if the contour is a simple rectangle
    """
    rectangularity = calculate_rectangularity(contour)
    return rectangularity >= threshold


def decompose_by_erosion_dilation(mask_region: np.ndarray, 
                                  min_area_pixels: float = 50.0,
                                  max_rectangles: int = 4) -> List[np.ndarray]:
    """
    Decompose a complex shape by using morphological operations to separate segments.
    
    This method is more robust than defect-based splitting because it actually
    analyzes the mask structure to find natural separation points.
    
    Args:
        mask_region: Binary mask of the building (1=building, 0=background)
        min_area_pixels: Minimum area for sub-rectangles
        max_rectangles: Maximum number of rectangles to create
        
    Returns:
        List of contours representing the decomposed rectangles
    """
    # Make a copy to avoid modifying original
    mask = mask_region.copy()
    
    # Try different erosion strengths to find narrow connections
    for iterations in [1, 2, 3, 4]:
        # Use erosion to break at narrow points
        kernel_small = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask, kernel_small, iterations=iterations)
        
        # Find connected components in the eroded mask
        num_labels, labels = cv2.connectedComponents(eroded.astype(np.uint8))
        
        # If erosion separated the shape into multiple components, use those
        if num_labels > 2 and num_labels <= max_rectangles + 1:  # Background is label 0
            contours = []
            for label in range(1, num_labels):
                component_mask = (labels == label).astype(np.uint8)
                
                # Dilate back to approximate original size
                component_mask = cv2.dilate(component_mask, kernel_small, iterations=iterations)
                
                # Find contour of this component
                comp_contours, _ = cv2.findContours(
                    component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                
                if comp_contours:
                    # Take the largest contour
                    largest = max(comp_contours, key=cv2.contourArea)
                    area = cv2.contourArea(largest)
                    if area >= min_area_pixels:
                        contours.append(largest)
            
            if len(contours) >= 2:
                return contours
        
        # Stop if we've separated into too many pieces
        if num_labels > max_rectangles + 1:
            break
    
    # If erosion didn't work, try skeleton-based decomposition
    return decompose_by_skeleton(mask, min_area_pixels, max_rectangles)


def decompose_by_skeleton(mask_region: np.ndarray,
                          min_area_pixels: float = 50.0,
                          max_rectangles: int = 4) -> List[np.ndarray]:
    """
    Decompose using morphological operations to find narrow connections.
    
    Args:
        mask_region: Binary mask of the building
        min_area_pixels: Minimum area for sub-rectangles
        max_rectangles: Maximum number of rectangles
        
    Returns:
        List of contours
    """
    # Use distance transform to find central axis
    dist_transform = cv2.distanceTransform(mask_region.astype(np.uint8), cv2.DIST_L2, 5)
    
    # Threshold to get skeleton-like structure
    _, skeleton = cv2.threshold(dist_transform, dist_transform.max() * 0.3, 255, 0)
    skeleton = skeleton.astype(np.uint8)
    
    # Find branch points (junction points in skeleton)
    kernel = np.array([[1, 1, 1],
                       [1, 10, 1],
                       [1, 1, 1]], dtype=np.uint8)
    
    # Convolve skeleton with kernel
    filtered = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
    
    # Branch points are where filtered value > 12 (center + 3 or more neighbors)
    branch_points = np.where((filtered >= 13) & (skeleton > 0))
    
    if len(branch_points[0]) > 0:
        # Remove branch points from mask to separate segments
        mask_separated = mask_region.copy()
        for i in range(len(branch_points[0])):
            y, x = branch_points[0][i], branch_points[1][i]
            # Remove a small area around branch point
            cv2.circle(mask_separated, (x, y), 3, 0, -1)
        
        # Find separated components
        num_labels, labels = cv2.connectedComponents(mask_separated.astype(np.uint8))
        
        if num_labels > 2:
            contours = []
            for label in range(1, min(num_labels, max_rectangles + 1)):
                component_mask = (labels == label).astype(np.uint8)
                
                # Find contour
                comp_contours, _ = cv2.findContours(
                    component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                
                if comp_contours:
                    largest = max(comp_contours, key=cv2.contourArea)
                    area = cv2.contourArea(largest)
                    if area >= min_area_pixels:
                        contours.append(largest)
            
            if len(contours) >= 2:
                return contours
    
    # If skeleton didn't work, return original as single contour
    contours, _ = cv2.findContours(mask_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        return [max(contours, key=cv2.contourArea)]
    return []


def decompose_by_orientation_clustering(contour: np.ndarray,
                                       min_area_pixels: float = 50.0,
                                       max_rectangles: int = 4) -> List[np.ndarray]:
    """
    Decompose L/T-shaped buildings by detecting segments with different orientations.
    
    This method works by:
    1. Creating a mask from the contour
    2. Using erosion-dilation to separate at narrow connections
    3. Falling back to skeleton-based methods if needed
    
    Args:
        contour: OpenCV contour
        min_area_pixels: Minimum area for sub-rectangles
        max_rectangles: Maximum number of rectangles
        
    Returns:
        List of contours
    """
    # Get bounding box
    x, y, w, h = cv2.boundingRect(contour)
    
    # Create mask for this contour with extra padding
    padding = 10
    mask = np.zeros((h + 2*padding, w + 2*padding), dtype=np.uint8)
    contour_shifted = contour.copy()
    contour_shifted[:, :, 0] -= (x - padding)
    contour_shifted[:, :, 1] -= (y - padding)
    cv2.drawContours(mask, [contour_shifted], -1, 1, -1)
    
    # Try erosion-dilation based decomposition first (most robust)
    try:
        segments = decompose_by_erosion_dilation(mask, min_area_pixels // 2, max_rectangles)
        if len(segments) >= 2:
            # Shift contours back to original position
            result = []
            for seg in segments:
                seg_shifted = seg.copy()
                seg_shifted[:, :, 0] += (x - padding)
                seg_shifted[:, :, 1] += (y - padding)
                area = cv2.contourArea(seg_shifted)
                if area >= min_area_pixels:
                    result.append(seg_shifted)
            if len(result) >= 2:
                return result
    except Exception as e:
        print(f"  Debug: erosion-dilation error: {e}")
    
    # Try skeleton-based decomposition
    try:
        segments = decompose_by_skeleton(mask, min_area_pixels // 2, max_rectangles)
        if len(segments) >= 2:
            # Shift contours back to original position
            result = []
            for seg in segments:
                seg_shifted = seg.copy()
                seg_shifted[:, :, 0] += (x - padding)
                seg_shifted[:, :, 1] += (y - padding)
                area = cv2.contourArea(seg_shifted)
                if area >= min_area_pixels:
                    result.append(seg_shifted)
            if len(result) >= 2:
                return result
    except Exception as e:
        print(f"  Debug: skeleton error: {e}")
    
    # Fallback: return original contour
    return [contour]


def find_convexity_defects(contour: np.ndarray, 
                          min_depth_ratio: float = 0.05,
                          min_angle_deg: float = 120.0) -> List[Dict]:
    """
    Find convexity defects (concave points) in a contour.
    
    Convexity defects are points where the shape is "pulled inward",
    which indicate potential split points for complex shapes.
    
    Args:
        contour: OpenCV contour
        min_depth_ratio: Minimum depth as ratio of contour size (0.05 = 5%)
        min_angle_deg: Maximum angle to consider as defect (120° = sharp angle)
        
    Returns:
        List of defect dictionaries with keys:
        - 'start': start point of defect
        - 'end': end point of defect
        - 'far': farthest point from hull (the concave point)
        - 'depth': depth of the defect in pixels
        - 'angle': angle at the defect point (degrees)
    """
    if len(contour) < 5:
        return []
    
    # Compute convex hull
    hull = cv2.convexHull(contour, returnPoints=False)
    
    if hull is None or len(hull) < 3:
        return []
    
    try:
        # Find convexity defects
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:
        return []
    
    if defects is None:
        return []
    
    # Calculate minimum depth threshold based on contour size
    x, y, w, h = cv2.boundingRect(contour)
    max_dim = max(w, h)
    min_depth_pixels = max_dim * min_depth_ratio
    
    # Filter and parse defects
    significant_defects = []
    
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        
        # Get points
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])
        
        # Depth in pixels (d is in 256ths of a pixel)
        depth = d / 256.0
        
        # Filter by depth
        if depth < min_depth_pixels:
            continue
        
        # Calculate angle at the defect point
        # Vectors from far point to start and end
        v1 = np.array([start[0] - far[0], start[1] - far[1]], dtype=np.float32)
        v2 = np.array([end[0] - far[0], end[1] - far[1]], dtype=np.float32)
        
        # Normalize vectors
        len1 = np.linalg.norm(v1)
        len2 = np.linalg.norm(v2)
        
        if len1 > 0 and len2 > 0:
            v1 = v1 / len1
            v2 = v2 / len2
            
            # Calculate angle using dot product
            dot_product = np.dot(v1, v2)
            dot_product = np.clip(dot_product, -1.0, 1.0)
            angle_rad = np.arccos(dot_product)
            angle_deg = np.degrees(angle_rad)
            
            # Filter by angle (sharp angles indicate concavity)
            if angle_deg < min_angle_deg:
                significant_defects.append({
                    'start': start,
                    'end': end,
                    'far': far,
                    'depth': depth,
                    'angle': angle_deg,
                    'start_idx': s,
                    'end_idx': e,
                    'far_idx': f
                })
    
    return significant_defects


def decompose_complex_shape(contour: np.ndarray,
                           max_rectangles: int = 4,
                           rectangularity_threshold: float = 0.85,
                           min_depth_ratio: float = 0.05,
                           min_defect_angle: float = 120.0,
                           min_area_pixels: float = 50.0) -> List[np.ndarray]:
    """
    Recursively decompose a complex shape into simple rectangles.
    
    IMPROVED VERSION: Uses mask-aware decomposition for better alignment.
    
    Args:
        contour: Input contour to decompose
        max_rectangles: Maximum number of rectangles to create
        rectangularity_threshold: Threshold for simple rectangle (0.85 = 85%)
        min_depth_ratio: Minimum defect depth ratio
        min_defect_angle: Maximum angle for defects (degrees)
        min_area_pixels: Minimum area for sub-rectangles (filter noise)
        
    Returns:
        List of contours representing the decomposed rectangles
    """
    # Try orientation-based clustering first (most robust for L/T shapes)
    try:
        segments = decompose_by_orientation_clustering(
            contour, min_area_pixels, max_rectangles
        )
        if len(segments) >= 2:
            # Filter by area
            valid_segments = [s for s in segments if cv2.contourArea(s) >= min_area_pixels]
            if len(valid_segments) >= 2:
                return valid_segments[:max_rectangles]
    except Exception as e:
        pass
    
    # Fallback: return original contour
    return [contour]


def visualize_decomposition(image: np.ndarray, 
                           original_contour: np.ndarray,
                           sub_rectangles: List[np.ndarray],
                           defects: Optional[List[Dict]] = None) -> np.ndarray:
    """
    Visualize the decomposition of a complex shape (optional debugging tool).
    
    Args:
        image: Background image (grayscale or RGB)
        original_contour: Original complex contour
        sub_rectangles: List of decomposed rectangle contours
        defects: Optional list of defects to visualize
        
    Returns:
        RGB visualization image
    """
    # Convert to RGB if needed
    if len(image.shape) == 2:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image.copy()
    
    # Draw original contour in red
    cv2.drawContours(vis, [original_contour], -1, (0, 0, 255), 2)
    
    # Draw sub-rectangles in different colors
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 255, 255),  # Yellow
        (255, 0, 255),  # Magenta
    ]
    
    for i, rect_contour in enumerate(sub_rectangles):
        color = colors[i % len(colors)]
        
        # Get minimum area rectangle for visualization
        if len(rect_contour) >= 5:
            min_rect = cv2.minAreaRect(rect_contour)
            box = cv2.boxPoints(min_rect)
            box = box.astype(np.int32)
            cv2.drawContours(vis, [box], 0, color, 2)
    
    # Draw defects if provided
    if defects:
        for defect in defects:
            far_point = defect['far']
            cv2.circle(vis, far_point, 5, (255, 255, 0), -1)  # Cyan circles
    
    return vis
