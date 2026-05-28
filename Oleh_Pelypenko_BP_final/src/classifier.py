"""
Advanced rule-based classification module for Maya building types.

This module implements the sophisticated classification logic from the reference
implementation (detectorGeneralRules.py) with 11+ building categories, merged
building detection, splitting, and juego (ball court) identification.

Building categories:
- 01_house / 01_house_M: Small residential buildings
- 02_double_house: Connected residential structures  
- 03_palace / 03_palace_M / 04_palace: Various palace sizes
- 08_palace_double_2st: Large two-story palace structures
- 11_temple_pyramida: Temple pyramids
- 12_juego: Ball courts (merged rectangular structures)
- 15_platform_small / 16_platform_large: Platform structures
"""

import json
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass

from src.feature_calculator import BuildingFeatures
from src.building_utils import split_building, are_parallel_structures, check_sports_field_pattern


# Configuration helper functions
def load_classifier_config(filepath: str) -> Dict[str, Any]:
    """
    Load classifier configuration from JSON file.
    
    Args:
        filepath: Path to configuration JSON file
        
    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


class BuildingClassifier:
    """Advanced rule-based classifier for Maya buildings with 11+ categories."""
    
    def __init__(self, config: Dict[str, Any], verbose: bool = False):
        """
        Initialize classifier with configuration.
        
        Args:
            config: Configuration dictionary loaded from JSON
            verbose: Enable diagnostic output for debugging juego detection
        """
        self.config = config
        self.general_params = config.get('general_parameters', {})
        self.building_categories = config.get('building_categories', {})
        self.split_priority = config.get('split_priority', [4, 3, 2])
        self.merged_building_types = config.get('merged_building_types', [])
        self.verbose = verbose
        self.juego_candidates = []  # Track structures that could be juego
    
    def _fits_category(self, category_name: str, width_sorted: float,
                       length_sorted: float, height_diff: float) -> bool:
        """Return True if (width, length, height_diff) lies inside the
        configured bounding box for ``category_name``.

        For ``04_palace`` we additionally require that the structure be either
        clearly elongated (>= 18 m on the long side) OR clearly tall (>= 2.5 m
        height).  The user's notion of "04_palace" is "the large palace", and
        without this extra rule every medium palace lands in 04_palace instead
        of 03_palace (e.g. id 7011 is 9x16x1.69 m and the user expects 03).
        """
        params = self.building_categories.get(category_name, {})
        min_w = params.get('min_width', 0.0)
        max_w = params.get('max_width', 9999.0)
        min_h = params.get('min_height', 0.0)
        max_h = params.get('max_height', 9999.0)
        min_d = params.get('min_difference', 0.0)
        max_d = params.get('max_difference', None)
        if max_d is None:
            max_d = max(height_diff, 9999.0)
        in_box = (min_w <= width_sorted <= max_w and
                  min_h <= length_sorted <= max_h and
                  min_d <= height_diff <= max_d)
        if not in_box:
            return False
        if category_name == '04_palace':
            return length_sorted >= 18.0 or height_diff >= 2.5
        return True

    def _find_single_category(self, width_sorted: float, length_sorted: float,
                              height_diff: float, candidates):
        """Return the first category among ``candidates`` whose bounding box
        contains the given dimensions, or ``None``."""
        for cat in candidates:
            if self._fits_category(cat, width_sorted, length_sorted, height_diff):
                return cat
        return None

    def classify_batch(self, features_list: List[BuildingFeatures]) -> List[Dict[str, Any]]:
        """
        Classify a batch of buildings using the advanced rules.
        
        This method implements the findBuildingsGeneralRules logic from the reference,
        including merged building detection, splitting, and juego identification.
        
        Args:
            features_list: List of BuildingFeatures
            
        Returns:
            List of dictionaries with classification results including split buildings
        """
        buildings = []
        parts = []  # Buffer for potential juego objects
        merged_object_ids = set()  # Track which objects have been merged into juego
        group_number = 0
        
        # Get filtering thresholds from config
        processing_params = self.config.get('processing', {})
        min_building_width = processing_params.get('min_building_width', 2.5)
        min_building_height = processing_params.get('min_building_height', 2.5)
        min_wall_ratio = processing_params.get('min_wall_ratio_threshold', 0.3)
        max_wall_ratio = processing_params.get('max_wall_ratio_threshold', 6.0)
        min_volume = processing_params.get('min_volume_threshold', 15.0)
        min_height_for_house = processing_params.get('min_height_for_house', 0.5)
        very_flat_max_height = processing_params.get('very_flat_max_height', 0.35)
        very_flat_max_volume = processing_params.get('very_flat_max_volume', 30.0)
        very_long_threshold = self.general_params.get('very_long_wall_threshold', 40.0)
        
        for i, features in enumerate(features_list):
            # Extract features
            center_x, center_y = features.centroid_world
            measured_width = features.width
            measured_height = features.length
            average_height = features.average_height_in_mask
            building_angle = features.orientation
            height_difference = features.height_difference
            building_volume = features.volume
            wall_ratio = features.wall_ratio
            is_decomposed = getattr(features, 'is_decomposed_part', False)
            
            # Get unsorted dimensions for proper splitting orientation
            rect_width = features.rect_width
            rect_height = features.rect_height
            raw_angle = features.raw_angle  # Raw angle from minAreaRect for splitting
            
            # === QUALITY FILTERING ===
            # Filter out objects that are too small, too thin, or have invalid dimensions.
            # In addition, drop ``very flat'' AND small objects which are usually
            # mask noise rather than real buildings (DEM artefacts, vegetation
            # edges, etc.).  Decomposed sub-rectangles are preserved because
            # they may be legitimate small wings (e.g. a low platform attached
            # to a complex residence) and we should rely on their parent shape
            # to give them context.
            very_flat_noise = (
                height_difference < very_flat_max_height and
                building_volume < very_flat_max_volume and
                not is_decomposed
            )

            # A rectangular ground-plan stub that is also very low and very
            # small (e.g. id 7045 is 6x12 m at 58 cm height) is most often a
            # foundation outline or a livestock pen / garden plot, not a Maya
            # residence.  Square shapes of the same size are real small
            # platforms, so this rule only fires for clearly rectangular ones.
            small_low_rect_noise = (
                wall_ratio > 1.4 and
                height_difference < 0.6 and
                building_volume < 40.0 and
                not is_decomposed
            )

            # Long, narrow and very flat is almost always a wall / causeway /
            # modern road segment captured by the mask, not a building.  We
            # require all of: high aspect ratio, low height and modest volume.
            elongated_flat_noise = (
                wall_ratio > 2.5 and
                height_difference < 0.7 and
                building_volume < 200.0 and
                not is_decomposed
            )
            if (measured_width < min_building_width or 
                measured_height < min_building_height or
                building_volume < min_volume or
                wall_ratio < min_wall_ratio or 
                wall_ratio > max_wall_ratio or
                very_flat_noise or
                elongated_flat_noise or
                small_low_rect_noise):
                # Skip this object - likely noise or artifact
                if self.verbose:
                    print(f"[FILTER] Skipping object {features.object_id}: "
                          f"width={measured_width:.1f}m, height={measured_height:.1f}m, "
                          f"volume={building_volume:.1f}m³, ratio={wall_ratio:.2f}, "
                          f"h_diff={height_difference:.2f}m")
                continue
            
            # Determine shape
            shape = 'square' if wall_ratio <= 1.4 else 'rectangular'
            longer_wall = max(measured_width, measured_height)
            
            classification = None
            
            # === MERGED BUILDING DETECTION ===
            # Check if building is long enough to be multiple merged structures
            if (wall_ratio >= self.general_params.get('merged_wall_ratio', 2.64) and
                height_difference <= self.general_params.get('merged_height_max', 2.0) and
                longer_wall >= self.general_params.get('merged_longer_wall', 30.0)):
                
                # === JUEGO CHECK BEFORE SPLITTING ===
                # Before splitting, check if this could be part of a juego (ball court)
                # Juego structures are: long, rectangular, moderate height (2-5m), not too wide
                is_potential_juego = (
                    shape == 'rectangular' and
                    longer_wall >= 30.0 and
                    wall_ratio >= 2.5 and
                    2.0 <= height_difference <= 5.0 and
                    min(measured_width, measured_height) <= 20.0
                )
                
                if is_potential_juego:
                    # Add to parts buffer for juego detection
                    parts.append({
                        'angle': building_angle,
                        'length': measured_height,
                        'width': measured_width,
                        'center_x': center_x,
                        'center_y': center_y,
                        'height': average_height,
                        'features': features,
                        'object_id': features.object_id,
                        'height_diff': height_difference
                    })
                    
                    if self.verbose:
                        print(f"[JUEGO CANDIDATE] Building {features.object_id}: "
                              f"{longer_wall:.1f}m long, ratio={wall_ratio:.2f}, checking for pair...")
                    
                    # Try to merge with previous parts (check for juego pattern)
                    merged = False
                    if len(parts) > 1:
                        # Check last structure against all previous ones
                        p2 = parts[-1]  # Current structure
                        
                        for idx in range(len(parts) - 1):
                            p1 = parts[idx]
                            
                            # Check distance between structures
                            dx = abs(p1['center_x'] - p2['center_x'])
                            dy = abs(p1['center_y'] - p2['center_y'])
                            distance = (dx**2 + dy**2)**0.5
                            
                            # Check if they're parallel (similar angles within tolerance)
                            angle1 = p1['angle'] % 180  # Normalize to 0-180
                            angle2 = p2['angle'] % 180
                            angle_diff = abs(angle1 - angle2)
                            if angle_diff > 90:
                                angle_diff = 180 - angle_diff
                            
                            # Check if heights are similar (within 30%)
                            height1 = p1.get('height_diff', p1['height'])
                            height2 = p2.get('height_diff', p2['height'])
                            height_ratio = min(height1, height2) / (max(height1, height2) + 1e-6)
                            
                            merge_dist_threshold = self.general_params.get('merge_distance_threshold', 35)
                            merge_angle_threshold = self.general_params.get('merge_angle_tolerance', 15.0)
                            
                            # Debug output for juego detection
                            if self.verbose and distance < merge_dist_threshold * 1.5:
                                print(f"\n  [JUEGO CHECK] Candidate pair:")
                                print(f"     Structure 1: ID={p1['object_id']} @ ({p1['center_x']:.1f}, {p1['center_y']:.1f}), angle={angle1:.1f}deg, height_diff={height1:.2f}m")
                                print(f"     Structure 2: ID={p2['object_id']} @ ({p2['center_x']:.1f}, {p2['center_y']:.1f}), angle={angle2:.1f}deg, height_diff={height2:.2f}m")
                                print(f"     Distance: {distance:.1f}m (threshold: {merge_dist_threshold}m) {'OK' if distance < merge_dist_threshold else 'NO'}")
                                print(f"     Angle diff: {angle_diff:.1f}deg (threshold: {merge_angle_threshold}deg) {'OK' if angle_diff < merge_angle_threshold else 'NO'}")
                                print(f"     Height ratio: {height_ratio:.2f} (min: 0.70) {'OK' if height_ratio > 0.7 else 'NO'}")
                            
                            # If close together, parallel, and similar height -> merge into juego
                            if (distance < merge_dist_threshold and
                                angle_diff < merge_angle_threshold and
                                height_ratio > 0.7):  # Heights within 30% of each other
                                
                                # Merge structures into a juego (ball court)
                                merged_center_x = (p1['center_x'] + p2['center_x']) / 2
                                merged_center_y = (p1['center_y'] + p2['center_y']) / 2
                                merged_angle = (p1['angle'] + p2['angle']) / 2
                                merged_height = (p1['height'] + p2['height']) / 2
                                
                                if self.verbose:
                                    print(f"  [JUEGO FOUND!] Merging {p1['object_id']} and {p2['object_id']} into juego")
                                
                                buildings.append({
                                    'object_id': features.object_id,
                                    'classification': "12_juego",
                                    'features': features,
                                    'center_x': merged_center_x,
                                    'center_y': merged_center_y,
                                    'angle': merged_angle,
                                    'height': merged_height,
                                    'group_number': -1,
                                    'is_split': False,
                                    'paired_structures': [p1['object_id'], p2['object_id']]
                                })
                                
                                # Mark both structures as merged
                                merged_object_ids.add(p1['object_id'])
                                merged_object_ids.add(p2['object_id'])
                                
                                # Remove BOTH merged parts from buffer
                                parts = [p for i, p in enumerate(parts) 
                                        if i != idx and i != len(parts) - 1]
                                classification = 'MERGED_JUEGO'
                                merged = True
                                break
                    
                    # If merged as juego, skip splitting
                    if merged:
                        pass  # Already added to buildings
                    else:
                        # Not merged yet, will try splitting below
                        pass
                
                # Only try splitting if NOT merged as juego
                if classification != 'MERGED_JUEGO':
                    # If was potential juego but no pair found, still try to split
                    if self.verbose:
                        if is_potential_juego:
                            print(f"[JUEGO NOT FOUND] Building {features.object_id}: No pair found, trying split")
                        print(f"[SPLIT CHECK] Building {features.object_id}: "
                              f"{longer_wall:.1f}m long, ratio={wall_ratio:.2f}, height_diff={height_difference:.2f}m")

                    # === UNSPLIT-FIRST GUARD ===
                    # Before splitting, see if the whole rectangle already matches a
                    # standalone palace category.  A single 8x21 (height 1.5 m) is
                    # a 04_palace, not "2x04_palace"; splitting in that case just
                    # invents an extra ruin.  We only accept categories whose
                    # height window is non-trivial (i.e. true palace categories,
                    # not the generic 01_house bucket) to avoid suppressing
                    # legitimate splits of low residential complexes.
                    width_sorted_unsplit = min(measured_width, measured_height)
                    length_sorted_unsplit = max(measured_width, measured_height)
                    unsplit_match = self._find_single_category(
                        width_sorted_unsplit, length_sorted_unsplit, height_difference,
                        ['08_palace_double_2st', '04_palace', '03_palace']
                    )
                    if unsplit_match is not None:
                        if self.verbose:
                            print(f"[UNSPLIT MATCH] Building {features.object_id}: "
                                  f"{width_sorted_unsplit:.1f}x{length_sorted_unsplit:.1f}m, "
                                  f"h={height_difference:.2f}m fits {unsplit_match} as-is - skip split")
                        classification = unsplit_match

                    # Decide split priority. For very long buildings prefer more
                    # parts (4 first, then 3, then 2) because a 50+m structure
                    # is almost always a multi-room palace, not a single hall.
                    if longer_wall >= very_long_threshold:
                        effective_split_priority = sorted(self.split_priority, reverse=True)
                    else:
                        effective_split_priority = list(self.split_priority)

                    # Try splitting into multiple parts (skipped if unsplit matched)
                    for split_count in (effective_split_priority if classification is None else []):
                        # For 4+ parts, only split VERY long buildings (e.g., >= 45m)
                        # This prevents over-splitting of moderately long buildings
                        if split_count >= 4:
                            very_long_threshold = self.general_params.get('very_long_wall_threshold', 45.0)
                            if longer_wall < very_long_threshold:
                                if self.verbose:
                                    print(f"  [SPLIT SKIP] {longer_wall:.1f}m < {very_long_threshold:.1f}m threshold for {split_count} parts")
                                continue  # Skip this split count, try next one
                        
                        # Use unsorted dimensions and raw angle to preserve orientation
                        split_centers = split_building(
                            center_x, center_y, 
                            rect_width, rect_height,
                            raw_angle, split_count
                        )
                        
                        # Calculate split dimensions using unsorted rect dimensions
                        # rect_width is along rotated X axis, rect_height is along rotated Y axis
                        if rect_width >= rect_height:
                            # Building is wider than tall - split along width (X axis)
                            split_width = rect_width / split_count
                            split_height = rect_height
                        else:
                            # Building is taller than wide - split along height (Y axis)
                            split_width = rect_width
                            split_height = rect_height / split_count
                        
                        split_classified = []
                        matched_category = None
                        
                        # Try to find ONE category that fits ALL split parts
                        for category_name in self.merged_building_types:
                            params = self.building_categories.get(category_name, {})
                            min_w = params.get('min_width', 0)
                            max_w = params.get('max_width', 999)
                            min_h = params.get('min_height', 0)
                            max_h = params.get('max_height', 999)
                            min_d = params.get('min_difference', 0)
                            max_d = params.get('max_difference', None)
                            if max_d is None:
                                max_d = height_difference
                            
                            # Check if split dimensions match category
                            # Compare sorted dimensions with category parameters
                            split_w_sorted = min(split_width, split_height)
                            split_h_sorted = max(split_width, split_height)
                            
                            dimension_ok = (min_w <= split_w_sorted <= max_w and 
                                          min_h <= split_h_sorted <= max_h)
                            diff_ok = min_d <= height_difference <= max_d
                            
                            if dimension_ok and diff_ok:
                                matched_category = category_name
                                break
                        
                        # If found matching category, create all split parts with SAME classification
                        if matched_category:
                            for idx, (split_x, split_y) in enumerate(split_centers):
                                split_classified.append({
                                    'object_id': features.object_id,
                                    'classification': matched_category,
                                    'features': features,
                                    'center_x': float(split_x),
                                    'center_y': float(split_y),
                                    'angle': float(raw_angle),  # Use raw_angle to match split_building calculation
                                    'height': float(average_height),
                                    'group_number': group_number,
                                    'split_width': float(split_width),
                                    'split_height': float(split_height),
                                    'is_split': True
                                })
                        
                        # If all parts classified successfully, use this split
                        if len(split_classified) == split_count:
                            buildings.extend(split_classified)
                            
                            # Diagnostic output for successful splits
                            if self.verbose:
                                split_type = split_classified[0]['classification']
                                split_w = split_classified[0]['split_width']
                                split_h = split_classified[0]['split_height']
                                print(f"[SPLIT SUCCESS] Building {features.object_id}: "
                                      f"{longer_wall:.1f}m (ratio {wall_ratio:.2f}) -> "
                                      f"{split_count} parts of {split_w:.1f}m x {split_h:.1f}m each "
                                      f"({split_type})")
                            
                            group_number += 1
                            classification = 'SPLIT'  # Mark as handled
                            break
            
            # === INDIVIDUAL BUILDING CLASSIFICATION ===
            if classification is None:
                # Temple / Multi-story palace (tallest structures)
                if height_difference > self.general_params.get('temple_height', 2.2):
                    # Temple requires BOTH sufficient height AND sufficient volume AND square shape
                    if (building_volume > self.general_params.get('large_volume_threshold', 900) and 
                        shape == 'square' and
                        measured_width >= 20.0 and measured_height >= 20.0):
                        classification = "11_temple_pyramida"
                    elif shape == 'square':
                        # Tall square structure but not large enough for temple
                        # Check if fits 04_palace criteria (treating near-square as rectangular)
                        palace_4_params = self.building_categories.get('04_palace', {})
                        width_sorted = min(measured_width, measured_height)
                        length_sorted = max(measured_width, measured_height)
                        fits_04_palace = self._fits_category(
                            '04_palace', width_sorted, length_sorted, height_difference
                        )
                        
                        if fits_04_palace:
                            classification = "04_palace"
                        else:
                            # Doesn't fit 04_palace criteria -> large platform or palace double
                            classification = "08_palace_double_2st"
                    elif shape == 'rectangular':
                        # Tall rectangular structure - could be palace or part of juego
                        # Add to parts buffer to check for juego pattern
                        parts.append({
                            'angle': building_angle,
                            'length': measured_height,
                            'width': measured_width,
                            'center_x': center_x,
                            'center_y': center_y,
                            'height': average_height,
                            'features': features,
                            'object_id': features.object_id,
                            'height_diff': height_difference
                        })
                        
                        # Try to merge with previous parts (check for juego pattern)
                        merged = False
                        if len(parts) > 1:
                            # Check last structure against all previous ones
                            p2 = parts[-1]  # Current structure
                            
                            for idx in range(len(parts) - 1):
                                p1 = parts[idx]
                                
                                # Check distance between structures (use Euclidean distance)
                                dx = abs(p1['center_x'] - p2['center_x'])
                                dy = abs(p1['center_y'] - p2['center_y'])
                                distance = (dx**2 + dy**2)**0.5
                                
                                # Check if they're parallel (similar angles within tolerance)
                                angle1 = p1['angle'] % 180  # Normalize to 0-180
                                angle2 = p2['angle'] % 180
                                angle_diff = abs(angle1 - angle2)
                                # Handle wraparound (e.g., 175° and 5° are similar)
                                if angle_diff > 90:
                                    angle_diff = 180 - angle_diff
                                
                                # Check if heights are similar (within 20%)
                                height1 = p1.get('height_diff', p1['height'])
                                height2 = p2.get('height_diff', p2['height'])
                                height_ratio = min(height1, height2) / (max(height1, height2) + 1e-6)
                                
                                merge_dist_threshold = self.general_params.get('merge_distance_threshold', 35)
                                merge_angle_threshold = self.general_params.get('merge_angle_tolerance', 15.0)
                                
                                # Debug output for juego detection
                                if self.verbose and distance < merge_dist_threshold * 1.5:
                                    print(f"\n  [JUEGO CHECK] Candidate pair (tall):")
                                    print(f"     Structure 1: ID={p1['object_id']} @ ({p1['center_x']:.1f}, {p1['center_y']:.1f}), angle={angle1:.1f}deg, height_diff={height1:.2f}m")
                                    print(f"     Structure 2: ID={p2['object_id']} @ ({p2['center_x']:.1f}, {p2['center_y']:.1f}), angle={angle2:.1f}deg, height_diff={height2:.2f}m")
                                    print(f"     Distance: {distance:.1f}m (threshold: {merge_dist_threshold}m) {'OK' if distance < merge_dist_threshold else 'NO'}")
                                    print(f"     Angle diff: {angle_diff:.1f}deg (threshold: {merge_angle_threshold}deg) {'OK' if angle_diff < merge_angle_threshold else 'NO'}")
                                    print(f"     Height ratio: {height_ratio:.2f} (min: 0.80) {'OK' if height_ratio > 0.8 else 'NO'}")
                                
                                # If close together, parallel, and similar height -> merge into juego
                                if (distance < merge_dist_threshold and
                                    angle_diff < merge_angle_threshold and
                                    height_ratio > 0.8):  # Heights within 20% of each other
                                    
                                    # Merge structures into a juego (ball court / sports field)
                                    merged_center_x = (p1['center_x'] + p2['center_x']) / 2
                                    merged_center_y = (p1['center_y'] + p2['center_y']) / 2
                                    merged_angle = (p1['angle'] + p2['angle']) / 2
                                    merged_height = (p1['height'] + p2['height']) / 2
                                    
                                    buildings.append({
                                        'object_id': features.object_id,
                                        'classification': "12_juego",
                                        'features': features,
                                        'center_x': merged_center_x,
                                        'center_y': merged_center_y,
                                        'angle': merged_angle,
                                        'height': merged_height,
                                        'group_number': -1,
                                        'is_split': False,
                                        'paired_structures': [p1['object_id'], p2['object_id']]
                                    })
                                    
                                    # Mark both structures as merged (so they won't be added individually)
                                    merged_object_ids.add(p1['object_id'])
                                    merged_object_ids.add(p2['object_id'])
                                    
                                    # Remove BOTH merged parts from buffer
                                    parts = [p for i, p in enumerate(parts) 
                                            if i != idx and i != len(parts) - 1]
                                    classification = 'MERGED_JUEGO'
                                    merged = True
                                    break
                        
                        # If not merged as juego, classify based on dimensions
                        if not merged:
                            # Check if fits 04_palace criteria first (medium-sized palaces)
                            # 04_palace: width 7.5-22m, length 11-32m, height 1.0-3.5m
                            palace_4_params = self.building_categories.get('04_palace', {})
                            width_sorted = min(measured_width, measured_height)
                            length_sorted = max(measured_width, measured_height)
                            fits_04_palace = self._fits_category(
                                '04_palace', width_sorted, length_sorted, height_difference
                            )
                            
                            if fits_04_palace:
                                classification = "04_palace"
                            else:
                                # Larger or taller structures -> 08_palace_double_2st
                                classification = "08_palace_double_2st"
                
                # Medium height structures - Potential sports fields and palaces
                elif (self.general_params.get('moderate_height_min', 2.0) < height_difference <= 
                      self.general_params.get('moderate_height_max', 2.5)):
                    if building_volume > self.general_params.get('medium_volume_threshold', 350):
                        if shape == 'rectangular':
                            # Potential sports field component - add to buffer for proximity merging
                            parts.append({
                                'angle': building_angle,
                                'length': measured_height,
                                'width': measured_width,
                                'center_x': center_x,
                                'center_y': center_y,
                                'height': average_height,
                                'features': features,
                                'object_id': features.object_id,
                                'height_diff': height_difference
                            })
                            
                            # Try to merge with previous parts (check for juego pattern)
                            merged = False
                            if len(parts) > 1:
                                # Check last structure against all previous ones
                                p2 = parts[-1]  # Current structure
                                
                                for idx in range(len(parts) - 1):
                                    p1 = parts[idx]
                                    
                                    # Check distance between structures
                                    dx = abs(p1['center_x'] - p2['center_x'])
                                    dy = abs(p1['center_y'] - p2['center_y'])
                                    distance = (dx**2 + dy**2)**0.5
                                    
                                    # Check if they're parallel (similar angles within tolerance)
                                    angle1 = p1['angle'] % 180  # Normalize to 0-180
                                    angle2 = p2['angle'] % 180
                                    angle_diff = abs(angle1 - angle2)
                                    # Handle wraparound (e.g., 175° and 5° are similar)
                                    if angle_diff > 90:
                                        angle_diff = 180 - angle_diff
                                    
                                    # Check if heights are similar (within 20%)
                                    height1 = p1.get('height_diff', p1['height'])
                                    height2 = p2.get('height_diff', p2['height'])
                                    height_ratio = min(height1, height2) / (max(height1, height2) + 1e-6)
                                    
                                    merge_dist_threshold = self.general_params.get('merge_distance_threshold', 35)
                                    merge_angle_threshold = self.general_params.get('merge_angle_tolerance', 15.0)
                                    
                                    # Debug output for juego detection
                                    if self.verbose and distance < merge_dist_threshold * 1.5:
                                        print(f"\n  [JUEGO CHECK] Candidate pair (medium):")
                                        print(f"     Structure 1: ID={p1['object_id']} @ ({p1['center_x']:.1f}, {p1['center_y']:.1f}), angle={angle1:.1f}deg, height_diff={height1:.2f}m")
                                        print(f"     Structure 2: ID={p2['object_id']} @ ({p2['center_x']:.1f}, {p2['center_y']:.1f}), angle={angle2:.1f}deg, height_diff={height2:.2f}m")
                                        print(f"     Distance: {distance:.1f}m (threshold: {merge_dist_threshold}m) {'OK' if distance < merge_dist_threshold else 'NO'}")
                                        print(f"     Angle diff: {angle_diff:.1f}deg (threshold: {merge_angle_threshold}deg) {'OK' if angle_diff < merge_angle_threshold else 'NO'}")
                                        print(f"     Height ratio: {height_ratio:.2f} (min: 0.80) {'OK' if height_ratio > 0.8 else 'NO'}")
                                    
                                    # If close together, parallel, and similar height -> merge into juego
                                    if (distance < merge_dist_threshold and
                                        angle_diff < merge_angle_threshold and
                                        height_ratio > 0.8):  # Heights within 20% of each other
                                        
                                        # Merge structures into a juego (sports field)
                                        merged_center_x = (p1['center_x'] + p2['center_x']) / 2
                                        merged_center_y = (p1['center_y'] + p2['center_y']) / 2
                                        merged_angle = (p1['angle'] + p2['angle']) / 2
                                        merged_height = (p1['height'] + p2['height']) / 2
                                        
                                        buildings.append({
                                            'object_id': features.object_id,
                                            'classification': "12_juego",
                                            'features': features,
                                            'center_x': merged_center_x,
                                            'center_y': merged_center_y,
                                            'angle': merged_angle,
                                            'height': merged_height,
                                            'group_number': -1,
                                            'is_split': False,
                                            'paired_structures': [p1['object_id'], p2['object_id']]
                                        })
                                        
                                        # Mark both structures as merged (so they won't be added individually)
                                        merged_object_ids.add(p1['object_id'])
                                        merged_object_ids.add(p2['object_id'])
                                        
                                        # Remove BOTH merged parts from buffer
                                        parts = [p for i, p in enumerate(parts) 
                                                if i != idx and i != len(parts) - 1]
                                        classification = 'MERGED_JUEGO'
                                        merged = True
                                        break
                            
                            # If not merged, classify as palace
                            if not merged:
                                classification = "08_palace_double_2st"
                        else:
                            classification = "08_palace_double_2st"
                    else:
                        # Moderate height but smaller volume - likely a house
                        if shape == 'rectangular':
                            classification = "01_house"
                        else:
                            classification = "15_platform_small"
                
                # Low to medium height structures
                elif (self.general_params.get('low_height_min', 0.8) < height_difference <=
                      self.general_params.get('low_height_max', 2.5)):
                    if shape == 'square':
                        # A "large platform" requires both sides to actually be large
                        # enough (16_platform_large.min_width). 7080 (11x14) is square
                        # and just over palace_volume_mix, but its short side is below
                        # 13 m so it is a small platform, not a large one.
                        width_sorted_sq = min(measured_width, measured_height)
                        length_sorted_sq = max(measured_width, measured_height)
                        fits_16 = self._fits_category(
                            '16_platform_large', width_sorted_sq, length_sorted_sq,
                            height_difference,
                        )
                        if (building_volume > self.general_params.get('palace_volume_mix', 110)
                                and fits_16):
                            classification = "16_platform_large"
                        else:
                            classification = "15_platform_small"
                    else:
                        # Rectangular with moderate height
                        # Check dimensions AND height for palace classification
                        width_sorted = min(measured_width, measured_height)
                        length_sorted = max(measured_width, measured_height)
                        
                        fits_04 = self._fits_category(
                            '04_palace', width_sorted, length_sorted, height_difference
                        )
                        fits_03 = self._fits_category(
                            '03_palace', width_sorted, length_sorted, height_difference
                        )

                        if fits_04:
                            classification = "04_palace"
                        elif fits_03:
                            classification = "03_palace"
                        else:
                            # Default to house for smaller rectangular structures
                            classification = "01_house"
                
                # Small to medium objects
                elif building_volume > self.general_params.get('small_volume_threshold', 1.0):
                    # Very elongated - likely double house
                    if wall_ratio >= self.general_params.get('double_house_wall_ratio', 3.1):
                        classification = "02_double_house"
                    
                    # Square-ish structures
                    elif shape == 'square':
                        width_sorted_sq = min(measured_width, measured_height)
                        length_sorted_sq = max(measured_width, measured_height)
                        fits_16 = self._fits_category(
                            '16_platform_large', width_sorted_sq, length_sorted_sq,
                            height_difference,
                        )
                        if height_difference < self.general_params.get('small_platform_height_max', 0.6):
                            classification = "15_platform_small"
                        elif fits_16 and (height_difference > 1.5 or building_volume > 80):
                            classification = "16_platform_large"
                        else:
                            classification = "15_platform_small"
                    
                    # Rectangular structures
                    elif shape == 'rectangular':
                        # Taller structures - prioritize houses unless clearly palace-sized
                        width_sorted_r = min(measured_width, measured_height)
                        length_sorted_r = max(measured_width, measured_height)
                        fits_16_r = self._fits_category(
                            '16_platform_large', width_sorted_r, length_sorted_r,
                            height_difference,
                        )
                        if height_difference > self.general_params.get('low_height_min', 0.8):
                            if measured_height > 14 and measured_width > 5.5 and building_volume > 250:
                                classification = "03_palace"
                            else:
                                classification = "01_house"
                        # Lower structures
                        elif height_difference > 0.4:
                            # Wide/long rectangular slab that fits the 16_platform_large
                            # bounding box (configured min_width=11, min_length=15)
                            # is a large flat platform, not a house.  Example: id 7017
                            # is 11x16x0.74 - clearly a platform, not a residence.
                            if fits_16_r and building_volume > 80:
                                classification = "16_platform_large"
                            elif building_volume > 180 and measured_height > 13:
                                classification = "03_palace"
                            else:
                                classification = "01_house"
                        # Very low
                        else:
                            if building_volume > 50:
                                classification = "15_platform_small"
                            else:
                                classification = "01_house"
                
                # Fallback - prefer house over unknown for valid-sized objects
                elif building_volume > 18:
                    if height_difference > 0.25:
                        classification = "01_house"
                    else:
                        # Very flat - could be noise
                        classification = "UNKNOWN"
                else:
                    # Very small volume - likely noise
                    classification = "UNKNOWN"
            
            # === DECOMPOSED-SUB-RECTANGLE BIAS ===
            # When a complex parent shape (L / T / U) was decomposed into pieces,
            # each piece carries ``is_decomposed_part=True``. Such pieces tend to
            # be small square fragments of a larger residential complex; without
            # this bias they get tagged 15_platform_small / 16_platform_large
            # because they are individually square and short, even though they
            # are clearly fragments of a multi-room house.  Convert those to
            # 01_house whenever the dimensions are residential-sized and the
            # height is non-trivial.
            if (
                is_decomposed
                and classification in ('15_platform_small', '16_platform_large')
            ):
                decomp_max_w = self.general_params.get('decomposed_house_max_width', 12.0)
                decomp_max_l = self.general_params.get('decomposed_house_max_length', 25.0)
                decomp_min_h = self.general_params.get('decomposed_house_min_height', 0.4)
                width_sorted_dec = min(measured_width, measured_height)
                length_sorted_dec = max(measured_width, measured_height)
                if (width_sorted_dec <= decomp_max_w and
                        length_sorted_dec <= decomp_max_l and
                        height_difference >= decomp_min_h):
                    if self.verbose:
                        print(f"[DECOMP-BIAS] Object {features.object_id}: "
                              f"{width_sorted_dec:.1f}x{length_sorted_dec:.1f}m h={height_difference:.2f}m "
                              f"reclassified {classification} -> 01_house "
                              f"(piece of complex parent)")
                    classification = "01_house"

            # === POST-CLASSIFICATION CLEANUP ===
            # A decomposed sub-rectangle that ends up classified as a residential
            # house but is extremely flat (h < ~0.5 m) and small (volume < ~35 m^3)
            # is almost always a low rubble stub clinging to a real palace; the
            # parent shape is real but this piece is mask noise.  Drop it
            # silently here so we do not emit a spurious "01_house".
            if (
                classification == "01_house"
                and is_decomposed
                and height_difference < very_flat_max_height
                and building_volume < very_flat_max_volume
            ):
                if self.verbose:
                    print(f"[POST-FILTER] Dropping flat decomposed stub ID={features.object_id}: "
                          f"h={height_difference:.2f}m vol={building_volume:.1f}m³")
                continue

            # Add non-split classified buildings (but skip if already merged into juego)
            if features.object_id not in merged_object_ids:
                if classification and classification not in ['SPLIT', 'MERGED', 'MERGED_SPORTS_FIELD', 'MERGED_JUEGO']:
                    buildings.append({
                        'object_id': features.object_id,
                        'classification': classification,
                        'features': features,
                        'center_x': center_x,
                        'center_y': center_y,
                        'angle': building_angle,
                        'height': average_height,
                        'group_number': -1,
                        'is_split': False
                    })
                elif classification is None:
                    # Catch any unclassified buildings
                    buildings.append({
                        'object_id': features.object_id,
                        'classification': "UNKNOWN",
                        'features': features,
                        'center_x': center_x,
                        'center_y': center_y,
                        'angle': building_angle,
                        'height': average_height,
                        'group_number': -1,
                        'is_split': False
                    })
        
        # === POST-PROCESSING: DETECT JUEGO FROM PARALLEL PALACES ===
        # After all classification, check if any palaces form juego patterns
        buildings = self._post_process_juego(buildings)
        
        return buildings
    
    def _post_process_juego(self, buildings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Post-process buildings to detect juego (ball courts) from parallel palace structures.
        
        Juego consists of TWO SEPARATE parallel long structures (grandstands) facing each other.
        IMPORTANT: This only merges buildings with DIFFERENT object_id (not split parts of same building).
        
        Args:
            buildings: List of classified buildings
            
        Returns:
            Updated list with juego pairs merged
        """
        # Find all palace-type structures that could be part of juego
        palace_types = ['03_palace', '03_palace_M', '04_palace', '08_palace_double_2st']
        potential_juego = []
        
        for b in buildings:
            classification = b['classification']
            features = b['features']
            
            # Check if this is a palace type AND has juego-like dimensions
            if classification in palace_types:
                width = min(features.width, features.length)
                length = max(features.width, features.length)
                height = features.height_difference
                
                # Juego structures are: long (>25m), narrow (<22m), rectangular, moderate height
                is_juego_like = (
                    length >= 25.0 and
                    width <= 22.0 and
                    length / width >= 1.8 and
                    1.5 <= height <= 5.5
                )
                
                if is_juego_like:
                    potential_juego.append(b)
        
        if self.verbose and len(potential_juego) > 0:
            print(f"\n[POST-JUEGO] Found {len(potential_juego)} potential juego structures:")
            for p in potential_juego:
                print(f"  - ID:{p['object_id']}, type:{p['classification']}, "
                      f"pos:({p['center_x']:.1f}, {p['center_y']:.1f}), "
                      f"dim:{p['features'].width:.1f}x{p['features'].length:.1f}m")
        
        # Try to find pairs
        # Use list to track which object_ids have been used in juegos
        used_object_ids = set()
        juegos = []
        buildings_to_remove = []  # Track exact building objects to remove
        
        for i, b1 in enumerate(potential_juego):
            # Skip if this object_id already used in a juego
            if b1['object_id'] in used_object_ids:
                continue
                
            for j, b2 in enumerate(potential_juego):
                if j <= i:
                    continue
                
                # Skip if this object_id already used in a juego
                if b2['object_id'] in used_object_ids:
                    continue
                
                # CRITICAL: Only pair buildings with DIFFERENT object_id
                # This prevents split parts of same building from forming juego
                if b1['object_id'] == b2['object_id']:
                    continue
                
                # Check if they form a juego pair
                dx = abs(b1['center_x'] - b2['center_x'])
                dy = abs(b1['center_y'] - b2['center_y'])
                distance = (dx**2 + dy**2)**0.5
                
                # Check angles (should be parallel)
                angle1 = b1['angle'] % 180
                angle2 = b2['angle'] % 180
                angle_diff = abs(angle1 - angle2)
                if angle_diff > 90:
                    angle_diff = 180 - angle_diff
                
                # Check heights (should be similar)
                height1 = b1['features'].height_difference
                height2 = b2['features'].height_difference
                height_ratio = min(height1, height2) / (max(height1, height2) + 1e-6)
                
                # Thresholds
                max_distance = self.general_params.get('merge_distance_threshold', 35.0)
                max_angle_diff = self.general_params.get('merge_angle_tolerance', 15.0)
                
                if self.verbose:
                    print(f"[POST-JUEGO] Checking pair {b1['object_id']} & {b2['object_id']}:")
                    print(f"  Distance: {distance:.1f}m (max: {max_distance}m)")
                    print(f"  Angle diff: {angle_diff:.1f}deg (max: {max_angle_diff}deg)")
                    print(f"  Height ratio: {height_ratio:.2f}")
                
                # If they match juego criteria, merge them
                if (distance < max_distance and
                    angle_diff < max_angle_diff and
                    height_ratio > 0.65):  # Heights within 35%
                    
                    if self.verbose:
                        print(f"  [OK] JUEGO FOUND! Merging {b1['object_id']} & {b2['object_id']}")
                    
                    # Mark these object_ids as used immediately
                    used_object_ids.add(b1['object_id'])
                    used_object_ids.add(b2['object_id'])
                    
                    # Calculate dimensions that encompass BOTH structures
                    # Get dimensions of both structures
                    f1 = b1['features']
                    f2 = b2['features']
                    
                    # Calculate juego dimensions to encompass both structures
                    # Use the maximum length (along the playing field) and total width (across field)
                    width1 = min(f1.width, f1.length)  # Shorter dimension (across field)
                    length1 = max(f1.width, f1.length)  # Longer dimension (along field)
                    width2 = min(f2.width, f2.length)
                    length2 = max(f2.width, f2.length)
                    
                    # Juego length: maximum of the two lengths (along the playing field)
                    juego_length = max(length1, length2)
                    
                    # Juego width: distance between centers + half-widths on each side
                    # This gives distance from outer edge of structure 1 to outer edge of structure 2
                    juego_width = distance + (width1 / 2) + (width2 / 2)
                    
                    if self.verbose:
                        print(f"  Juego dimensions: {juego_width:.1f}m x {juego_length:.1f}m "
                              f"(distance={distance:.1f}m + half-widths={width1/2:.1f}+{width2/2:.1f})")
                        print(f"  Marking object_ids {b1['object_id']} and {b2['object_id']} as used")
                    
                    # Create juego
                    merged_center_x = (b1['center_x'] + b2['center_x']) / 2
                    merged_center_y = (b1['center_y'] + b2['center_y']) / 2
                    merged_angle = (b1['angle'] + b2['angle']) / 2
                    merged_height = (b1['height'] + b2['height']) / 2
                    
                    juegos.append({
                        'object_id': b1['object_id'],  # Use first ID
                        'classification': "12_juego",
                        'features': b1['features'],
                        'center_x': merged_center_x,
                        'center_y': merged_center_y,
                        'angle': merged_angle,
                        'height': merged_height,
                        'group_number': -1,
                        'is_split': False,
                        'paired_structures': [b1['object_id'], b2['object_id']],
                        'juego_width': juego_width,   # Width encompassing both structures
                        'juego_length': juego_length  # Length of the playing field
                    })
                    
                    break  # Found pair for b1, move to next
        
        # Remove merged buildings and add juegos
        if len(juegos) > 0:
            if self.verbose:
                print(f"\n[POST-JUEGO] Created {len(juegos)} juego structures from {len(used_object_ids)} object_ids")
                print(f"[POST-JUEGO] Object IDs to remove: {sorted(used_object_ids)}")
            
            # Remove ALL buildings with these object_ids (including all split parts)
            buildings_before = len(buildings)
            buildings_to_keep = []
            removed_count = 0
            
            for b in buildings:
                if b['object_id'] in used_object_ids:
                    removed_count += 1
                    if self.verbose:
                        print(f"  Removing: ID={b['object_id']}, type={b['classification']}, "
                              f"pos=({b['center_x']:.1f}, {b['center_y']:.1f})")
                else:
                    buildings_to_keep.append(b)
            
            if self.verbose:
                print(f"[POST-JUEGO] Removed {removed_count} buildings (from {buildings_before} total)")
                print(f"[POST-JUEGO] Kept {len(buildings_to_keep)} buildings")
            
            buildings = buildings_to_keep
            
            # Add juegos
            buildings.extend(juegos)
            
            if self.verbose:
                print(f"[POST-JUEGO] Final count: {len(buildings)} buildings (including {len(juegos)} juegos)")
                print(f"[POST-JUEGO] Expected: {buildings_before} - {removed_count} + {len(juegos)} = {len(buildings)}")
        
        return buildings


def get_classification_statistics(classifications: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Calculate statistics on classification results.
    
    Args:
        classifications: List of classification result dictionaries
        
    Returns:
        Dictionary with counts for each building type
    """
    stats = {}
    
    for result in classifications:
        class_type = result['classification']
        if class_type not in stats:
            stats[class_type] = 0
        stats[class_type] += 1
    
    stats['TOTAL'] = len(classifications)
    
    return stats


def print_classification_summary(stats: Dict[str, int]):
    """
    Print a formatted summary of classification statistics.
    
    Args:
        stats: Statistics dictionary from get_classification_statistics
    """
    print("\nClassification Results:")
    print("=" * 60)
    print(f"Total buildings detected: {stats.get('TOTAL', 0)}")
    print("-" * 60)
    
    # Define display order and names
    category_names = {
        "01_house": "Houses (01)",
        "01_house_M": "Houses Merged (01_M)",
        "02_double_house": "Double Houses (02)",
        "03_palace": "Palaces (03)",
        "03_palace_M": "Palaces Merged (03_M)",
        "04_palace": "Large Palaces (04)",
        "08_palace_double_2st": "Two-Story Palaces (08)",
        "11_temple_pyramida": "Temple Pyramids (11)",
        "12_playground": "Playgrounds / Square Ball Courts (12)",
        "12_juego": "Ball Courts / Juego (12)",
        "12_juego_sports_field": "Sports Fields with Grandstands (12)",
        "15_platform_small": "Small Platforms (15)",
        "16_platform_large": "Large Platforms (16)",
        "UNKNOWN": "Unidentified Buildings"
    }
    
    # Print counts for each known category
    for cat_id, cat_name in category_names.items():
        count = stats.get(cat_id, 0)
        if count > 0:
            print(f"  {cat_name:.<45} {count:>4d}")
    
    # Print any unknown categories
    for cat_id, count in stats.items():
        if cat_id not in category_names and cat_id != 'TOTAL':
            print(f"  {cat_id:.<45} {count:>4d}")
    
    print("=" * 60)

