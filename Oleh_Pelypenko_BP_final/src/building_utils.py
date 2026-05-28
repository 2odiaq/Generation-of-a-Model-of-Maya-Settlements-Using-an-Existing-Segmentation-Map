"""
Building utility functions for Maya building classification.

These functions are ported from the reference implementation 
(example_classification_code/buildingUtils.py) and provide essential
functionality for building splitting and geometric operations.
"""

import cv2
import numpy as np
from typing import List, Tuple


def avrg_h(house_mask: np.ndarray, height_patch: np.ndarray) -> float:
    """
    Calculate average height of an object within its mask.
    
    This function computes the mean elevation value for all pixels
    within the building mask, providing a representative height value.
    
    Args:
        house_mask: Binary mask of the building (0 = background, non-zero = building)
        height_patch: Corresponding elevation data from DEM
        
    Returns:
        Average height of the building in meters
    """
    return float(np.average(height_patch[house_mask != 0]))


def split_building(center_x: float, center_y: float, width: float, height: float, 
                   angle: float, split_count: int) -> List[Tuple[float, float]]:
    """
    Split a large building (e.g., palace complex) into multiple parts based on orientation.
    
    This function divides a building into N equal parts along its longer axis,
    which is useful for identifying merged residential structures or palace rooms.
    The split parts will be positioned edge-to-edge to form a continuous structure.
    
    IMPORTANT: The angle parameter must be the RAW angle from minAreaRect (not normalized).
    When drawing split rectangles, use the SAME angle value WITH NEGATION to ensure proper alignment.
    The angle must be negated (e.g., -angle) to match GIS coordinate system where Y-axis points up.
    Using a different angle (e.g., abs(angle)) or forgetting to negate will cause misalignment!
    
    Args:
        center_x: X-coordinate of the building center
        center_y: Y-coordinate of the building center
        width: Width of the building in meters (along rotated local X axis from minAreaRect)
        height: Height of the building in meters (along rotated local Y axis from minAreaRect)
        angle: RAW orientation angle from OpenCV minAreaRect (range [-90, 0] typically)
        split_count: Number of parts to split the building into (e.g., 2, 3, or 4)
        
    Returns:
        List of (x, y) coordinates for the centers of split parts
    """
    # Determine which dimension is longer and split along that axis
    is_horizontal = width >= height
    total_length = width if is_horizontal else height
    spacing = total_length / split_count
    
    # Calculate offset for first center (centered arrangement)
    offset_start = -((split_count - 1) / 2) * spacing
    
    # Generate centers along a line in the rotated coordinate system
    # The line goes through the building center in the direction of the split axis
    # CRITICAL: Negate angle to match GIS coordinate system (Y-axis points up, not down)
    angle_rad = np.radians(-angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    centers = []
    for i in range(split_count):
        offset = offset_start + i * spacing
        
        if is_horizontal:
            # Split along width (local X-axis at angle 'angle')
            # Move along the direction of angle
            dx = offset * cos_a
            dy = offset * sin_a
        else:
            # Split along height (local Y-axis at angle 'angle + 90°')
            # Move perpendicular to angle direction
            dx = -offset * sin_a
            dy = offset * cos_a
        
        centers.append((center_x + dx, center_y + dy))
    
    return centers


def rotate_point(cx: float, cy: float, angle_deg: float, 
                 px: float, py: float) -> Tuple[float, float]:
    """
    Rotate a point around a center by a given angle.
    
    This function performs 2D rotation transformation, useful for
    adjusting building orientations and split center positions.
    
    Args:
        cx: X-coordinate of rotation center
        cy: Y-coordinate of rotation center
        angle_deg: Rotation angle in degrees (positive = counterclockwise)
        px: X-coordinate of point to rotate
        py: Y-coordinate of point to rotate
        
    Returns:
        Tuple of (x, y) coordinates of the rotated point
    """
    # Convert angle to radians
    angle_rad = np.radians(angle_deg)
    
    # Translate point to origin
    dx = px - cx
    dy = py - cy
    
    # Apply rotation matrix
    qx = cx + np.cos(angle_rad) * dx - np.sin(angle_rad) * dy
    qy = cy + np.sin(angle_rad) * dx + np.cos(angle_rad) * dy
    
    return qx, qy


def are_parallel_structures(p1_dict: dict, p2_dict: dict, 
                           angle_tolerance: float = 15.0) -> bool:
    """
    Check if two structures are parallel (typical for sports field grandstands).
    
    Args:
        p1_dict: First structure dictionary with 'angle' key
        p2_dict: Second structure dictionary with 'angle' key
        angle_tolerance: Maximum angle difference in degrees to consider parallel
        
    Returns:
        True if structures are parallel (aligned within tolerance)
    """
    angle1 = p1_dict.get('angle', 0)
    angle2 = p2_dict.get('angle', 0)
    
    # Normalize angles to 0-180 range
    angle1 = abs(angle1) % 180
    angle2 = abs(angle2) % 180
    
    # Check if angles are similar (parallel)
    angle_diff = min(abs(angle1 - angle2), 180 - abs(angle1 - angle2))
    
    return angle_diff <= angle_tolerance


def check_sports_field_pattern(p1_dict: dict, p2_dict: dict,
                               min_distance: float = 15.0,
                               max_distance: float = 50.0,
                               size_tolerance: float = 0.3) -> bool:
    """
    Check if two structures form a sports field (ball court) pattern.
    
    Sports fields typically have two parallel grandstands on opposite sides,
    separated by 15-50 meters, with similar dimensions.
    
    Args:
        p1_dict: First structure dictionary
        p2_dict: Second structure dictionary
        min_distance: Minimum distance between grandstands (meters)
        max_distance: Maximum distance between grandstands (meters)
        size_tolerance: Maximum relative size difference (0.3 = 30%)
        
    Returns:
        True if structures match sports field pattern
    """
    # Calculate distance between structures
    dx = p1_dict['center_x'] - p2_dict['center_x']
    dy = p1_dict['center_y'] - p2_dict['center_y']
    distance = np.sqrt(dx**2 + dy**2)
    
    # Check distance is in valid range
    if not (min_distance <= distance <= max_distance):
        return False
    
    # Check if structures are parallel
    if not are_parallel_structures(p1_dict, p2_dict, angle_tolerance=15.0):
        return False
    
    # Check if structures have similar dimensions (typical for paired grandstands)
    feat1 = p1_dict.get('features')
    feat2 = p2_dict.get('features')
    
    if feat1 and feat2:
        # Compare lengths (should be similar for grandstands)
        length1 = feat1.length
        length2 = feat2.length
        length_ratio = min(length1, length2) / max(length1, length2) if max(length1, length2) > 0 else 0
        
        # Grandstands should have similar lengths
        if length_ratio < (1.0 - size_tolerance):
            return False
        
        # Check if structures are elongated (typical for grandstands)
        if feat1.wall_ratio < 2.0 or feat2.wall_ratio < 2.0:
            return False
    
    return True
