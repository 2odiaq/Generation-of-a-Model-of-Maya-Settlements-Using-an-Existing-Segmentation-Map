"""
DXF export module for creating 2D and 3D vector files compatible with QGIS.

Creates DXF files with:
- Separate layers for each building type
- Color-coded polygons
- Attributes for each building (type, dimensions, height)

Supports:
- 2D schematic rectangles (export_schematic_dxf)
- 3D truncated pyramids / frustums (export_3d_frustum_dxf)
- GeoPackage export for QGIS filled polygon visualization
"""

import ezdxf
from ezdxf.enums import TextEntityAlignment
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import geopandas as gpd
from shapely.geometry import Polygon

from src.data_loader import DEMData
from src.object_extractor import DetectedObject
from src.feature_calculator import BuildingFeatures
# Note: No longer importing BuildingClassifier constants since we use dynamic categories


# Canonical (schematic) sizes (length_m, width_m) per building type for uniform visualization.
#
# house / platform  — derived from buildings_rules.txt:
#   Residential ruin: width 3-6 m (avg 4.5 m), length ≥ 8 m (typical 8-12 m, avg 10 m)
#   Palace ruin:      width 5-9 m (avg 7 m),   length ≥ 10 m (typical 10-15 m, avg 13 m)
#   Platform small:   square plan ~12 m side (low square mound)
#   Platform large:   square plan ~25 m side
#
# Other types — mid-range of classifier thresholds / archaeological evidence.
# None means "keep actual detected dimensions" (used for composite structures like juego).

# Types that are open courts/plazas, not buildings — rendered as flat rectangles
# in 3D export (base face only, no pyramid sides/top).
FLAT_COURT_TYPES: frozenset = frozenset({
    "12_juego",
    "12_juego_sports_field",
    "12_playground",
})

CANONICAL_SIZES: dict = {
    # Residential buildings (buildings_rules.txt: width 3-6 m, length ≥ 8 m)
    "01_house":              (13.0,  5.5),
    "01_house_M":            (13.0,  5.5),
    "02_double_house":       (20.0,  5.5),   # Two rooms end-to-end
    # Palaces (buildings_rules.txt: width 5-9 m, length ≥ 10 m)
    "03_palace":             (13.0,  7.0),
    "03_palace_M":           (15.0,  8.0),
    "04_palace":             (16.0,  8.0),
    "08_palace_double_2st":  (30.0, 15.0),
    # Temple pyramid (square plan, typically 30-40 m side)
    "11_temple_pyramida":    (35.0, 35.0),
    # Ball courts — keep actual computed dimensions (composite structures)
    "12_playground":         (35.0, 35.0),
    "12_juego":              None,
    "12_juego_sports_field": None,
    # Platforms (buildings_rules.txt context: low square mounds)
    "15_platform_small":     (12.0, 12.0),
    "16_platform_large":     (25.0, 25.0),
    "UNKNOWN":               (15.0, 10.0),
}


# Color mapping for different building types (AutoCAD Color Index)
LAYER_COLORS = {
    "01_house": 3,                   # Green - Basic houses
    "01_house_M": 93,                # Light green - Merged houses
    "02_double_house": 83,           # Lime green - Double houses
    "03_palace": 5,                  # Blue - Small palaces
    "03_palace_M": 163,              # Light blue - Merged palaces
    "04_palace": 1,                  # Red - Large palaces
    "08_palace_double_2st": 11,      # Dark red - Two-story palaces
    "11_temple_pyramida": 6,         # Magenta - Temple pyramids
    "12_playground": 170,            # Light cyan - Playgrounds (square ball courts)
    "12_juego": 4,                   # Cyan - Ball courts (merged)
    "12_juego_sports_field": 140,    # Bright cyan - Sports fields with grandstands
    "15_platform_small": 2,          # Yellow - Small platforms
    "16_platform_large": 52,         # Orange - Large platforms
    "UNKNOWN": 8                     # Gray - Unknown
}


def _apply_canonical_size(classification: str,
                          rect_width: float,
                          rect_height: float) -> tuple:
    """
    Return (rect_width, rect_height) replaced by canonical values for the given
    building type while preserving the original orientation (which axis is longer).

    If the type has no canonical entry (None) the original dimensions are returned.
    """
    canon = CANONICAL_SIZES.get(classification)
    if canon is None:
        return rect_width, rect_height

    canonical_len, canonical_wid = canon
    if rect_width >= rect_height:
        return canonical_len, canonical_wid
    else:
        return canonical_wid, canonical_len


class DXFExporter:
    """Exporter for creating DXF files from classified buildings."""
    
    def __init__(self, dem_data: DEMData):
        """
        Initialize DXF exporter.
        
        Args:
            dem_data: DEMData object for coordinate transformations
        """
        self.dem_data = dem_data
        self.doc = None
        self.msp = None
    
    def create_document(self) -> ezdxf.document.Drawing:
        """
        Create a new DXF document with standard setup.
        
        Returns:
            DXF Drawing document
        """
        # Create new DXF R2018 document (compatible with most software)
        self.doc = ezdxf.new('R2018')
        self.msp = self.doc.modelspace()
        
        # Create layers for each building type
        self._create_layers()
        
        return self.doc
    
    def _create_layers(self):
        """Create layers for each building classification type."""
        for building_type, color in LAYER_COLORS.items():
            layer = self.doc.layers.add(name=building_type)
            layer.color = color
    
    def add_building(self, detected_obj: DetectedObject, 
                    features: BuildingFeatures, 
                    classification: str):
        """
        Add a building to the DXF document.
        
        Args:
            detected_obj: DetectedObject with contour information
            features: BuildingFeatures with calculated properties
            classification: Building type classification
        """
        if self.doc is None:
            raise RuntimeError("Document not created. Call create_document() first.")
        
        # Convert contour points from pixel to world coordinates
        world_points = self._contour_to_world_coords(detected_obj.contour)
        
        # Create polygon (closed polyline)
        polyline = self.msp.add_lwpolyline(
            world_points,
            close=True,
            dxfattribs={'layer': classification}
        )
        
        # Add attributes as extended data (XDATA)
        self._add_attributes(polyline, features, classification)
    
    def _contour_to_world_coords(self, contour: np.ndarray) -> List[Tuple[float, float]]:
        """
        Convert contour points from pixel coordinates to world coordinates.
        
        Args:
            contour: OpenCV contour array
            
        Returns:
            List of (x, y) tuples in world coordinates
        """
        world_points = []
        
        # Contour format is [[x, y]], need to reshape
        points = contour.reshape(-1, 2)
        
        for point in points:
            col, row = point  # OpenCV format is (x=col, y=row)
            x, y = self.dem_data.pixel_to_coords(int(row), int(col))
            world_points.append((x, y))
        
        return world_points
    
    def _add_attributes(self, entity, features: BuildingFeatures, classification: str):
        """
        Add building attributes to a DXF entity as extended data.
        
        Args:
            entity: DXF entity to add attributes to
            features: BuildingFeatures with properties
            classification: Building type
        """
        # Create extended data for attributes
        # DXF extended data format: (code, value) tuples
        xdata = [
            (1000, f"Type:{classification}"),
            (1000, f"Height:{features.height:.2f}m"),
            (1000, f"Width:{features.width:.2f}m"),
            (1000, f"Length:{features.length:.2f}m"),
            (1000, f"Area:{features.area:.2f}m2"),
            (1000, f"Orientation:{features.orientation:.1f}deg"),
            (1000, f"ID:{features.object_id}")
        ]
        
        # Register application if not exists
        if 'MAYA_BUILDINGS' not in self.doc.appids:
            self.doc.appids.add('MAYA_BUILDINGS')
        
        # Set extended data
        entity.set_xdata('MAYA_BUILDINGS', xdata)
    
    def add_text_label(self, features: BuildingFeatures, classification: str):
        """
        Add a text label at the building centroid.
        
        Args:
            features: BuildingFeatures with centroid position
            classification: Building type for the label
        """
        if self.doc is None:
            raise RuntimeError("Document not created. Call create_document() first.")
        
        # Get world coordinates of centroid
        x, y = features.centroid_world
        
        # Create label text with building name and ID
        label = f"{classification}\nID:{features.object_id}\nH:{features.height:.1f}m"
        
        # Add text entity
        self.msp.add_text(
            label,
            dxfattribs={
                'layer': classification,
                'height': 2.0,  # Text height in world units
                'style': 'Standard'
            }
        ).set_placement((x, y), align=TextEntityAlignment.MIDDLE_CENTER)
    
    def save(self, filepath: str):
        """
        Save the DXF document to file.
        
        Args:
            filepath: Output file path
        """
        if self.doc is None:
            raise RuntimeError("Document not created. Call create_document() first.")
        
        self.doc.saveas(filepath)


def export_to_dxf(classifications: List[Dict[str, Any]],
                  detected_objects: List[DetectedObject],
                  dem_data: DEMData,
                  output_path: str,
                  include_labels: bool = False) -> str:
    """
    Export classified buildings to DXF file.
    
    Args:
        classifications: List of classification results
        detected_objects: List of DetectedObject instances
        dem_data: DEMData for coordinate transformations
        output_path: Path to output DXF file
        include_labels: Whether to include text labels
        
    Returns:
        Path to saved file
    """
    # Create exporter
    exporter = DXFExporter(dem_data)
    exporter.create_document()
    
    # Create lookup for detected objects by ID
    objects_by_id = {obj.object_id: obj for obj in detected_objects}
    
    # Add each building
    for result in classifications:
        obj_id = result['object_id']
        classification = result['classification']
        features = result['features']
        
        detected_obj = objects_by_id.get(obj_id)
        if detected_obj is None:
            continue
        
        # Add building polygon
        exporter.add_building(detected_obj, features, classification)
        
        # Optionally add text label
        if include_labels:
            exporter.add_text_label(features, classification)
    
    # Save file
    exporter.save(output_path)
    
    return output_path


def export_to_gpkg(classifications: List[Dict[str, Any]],
                   detected_objects: List[DetectedObject],
                   dem_data: DEMData,
                   output_path: str) -> str:
    """
    Export classified buildings to GeoPackage file with filled polygons.
    GeoPackage format provides better visualization in QGIS with proper polygon fills.
    
    Args:
        classifications: List of classification results
        detected_objects: List of DetectedObject instances
        dem_data: DEMData for coordinate transformations
        output_path: Path to output GPKG file
        
    Returns:
        Path to saved file
    """
    # Create lookup for detected objects by ID
    objects_by_id = {obj.object_id: obj for obj in detected_objects}
    
    # Prepare data for GeoDataFrame
    geometries = []
    attributes = []
    
    for result in classifications:
        obj_id = result['object_id']
        classification = result['classification']
        features = result['features']
        
        detected_obj = objects_by_id.get(obj_id)
        if detected_obj is None:
            continue
        
        # Convert contour to world coordinates
        contour = detected_obj.contour.reshape(-1, 2)
        world_coords = []
        
        for point in contour:
            col, row = point  # OpenCV format
            x, y = dem_data.pixel_to_coords(int(row), int(col))
            world_coords.append((x, y))
        
        # Create Shapely Polygon
        if len(world_coords) >= 3:  # Need at least 3 points for polygon
            polygon = Polygon(world_coords)
            geometries.append(polygon)
            
            # Add attributes
            attrs = {
                'id': obj_id,
                'class': classification,
                'height': round(features.height, 2),
                'width': round(features.width, 2),
                'length': round(features.length, 2),
                'area': round(features.area, 2),
                'aspect_ratio': round(features.aspect_ratio, 2)
            }
            attributes.append(attrs)
    
    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(attributes, geometry=geometries, crs=dem_data.crs)
    
    # Save to GeoPackage
    gdf.to_file(output_path, driver='GPKG')
    
    return output_path


def export_schematic_dxf(classifications: List[Dict[str, Any]],
                        output_path: str,
                        use_rotation: bool = True,
                        include_labels: bool = True,
                        use_actual_footprints: bool = True,
                        use_canonical_sizes: bool = False) -> str:
    """
    Export classified buildings as rectangles to DXF file.

    IMPROVED: Uses actual building dimensions and orientations from features,
    ensuring rectangles align with the actual raster building masks.

    Args:
        classifications: List of classification results
        output_path: Path to output DXF file
        use_rotation: Whether to rotate rectangles to match building orientation (default: True)
        include_labels: Whether to add text labels (default: True)
        use_actual_footprints: Use actual building dimensions instead of schematic sizes (default: True)
        use_canonical_sizes: Replace per-building dimensions with type-level canonical sizes
            so that all buildings of the same type look the same on the map (default: False).
            Orientation and position are still taken from the detected building.

    Returns:
        Path to saved file
    """
    import numpy as np
    from ezdxf.enums import TextEntityAlignment
    
    # Create DXF document
    doc = ezdxf.new('R2018')
    msp = doc.modelspace()
    
    # Create layers for each building type
    for building_type, color in LAYER_COLORS.items():
        layer = doc.layers.add(name=building_type)
        layer.color = color
    
    # Add rectangles
    for result in classifications:
        classification = result['classification']
        features = result['features']
        
        # Check if this is a split building (long building divided into multiple parts)
        is_split = result.get('is_split', False)
        
        # Check if this is a juego (merged from two parallel structures)
        is_juego = classification == "12_juego" and 'juego_width' in result
        
        if is_juego:
            # For juego, use special dimensions that encompass BOTH structures
            rect_width = result['juego_width']   # Width: both structures + distance between
            rect_height = result['juego_length']  # Length: max of both structures
            center_x = result.get('center_x', features.centroid_world[0])
            center_y = result.get('center_y', features.centroid_world[1])
            rotation = result.get('angle', features.raw_angle) if use_rotation else 0.0
        elif is_split:
            # Use split dimensions and position from the split operation
            # This ensures each part of a long building is shown separately
            rect_width = result.get('split_width', features.rect_width)
            rect_height = result.get('split_height', features.rect_height)
            center_x = result.get('center_x', features.centroid_world[0])
            center_y = result.get('center_y', features.centroid_world[1])
            rotation = result.get('angle', features.raw_angle) if use_rotation else 0.0
        else:
            # Use actual building dimensions from features
            # This ensures rectangles align with the actual mask/raster buildings
            if use_actual_footprints:
                rect_width = features.rect_width
                rect_height = features.rect_height
            else:
                # Fallback to schematic sizes (old behavior)
                SCHEMATIC_SIZES = {
                    "01_house": (8.0, 6.0),
                    "01_house_M": (8.0, 6.0),
                    "02_double_house": (20.0, 11.0),
                    "03_palace": (13.0, 5.0),
                    "03_palace_M": (15.0, 7.0),
                    "04_palace": (22.0, 15.0),
                    "08_palace_double_2st": (35.0, 35.0),
                    "11_temple_pyramida": (40.0, 40.0),
                    "12_playground": (35.0, 35.0),
                    "12_juego": (45.0, 20.0),
                    "12_juego_sports_field": (50.0, 25.0),
                    "15_platform_small": (10.0, 10.0),
                    "16_platform_large": (27.0, 27.0),
                    "UNKNOWN": (20.0, 20.0)
                }
                rect_width, rect_height = SCHEMATIC_SIZES.get(classification, (20.0, 20.0))
            
            # Get center position from features
            center_x, center_y = features.centroid_world
            
            # Get rotation - use actual building orientation
            # CRITICAL FIX: Use the raw_angle from minAreaRect for proper alignment
            if use_rotation:
                # Use raw_angle which represents the actual orientation of the fitted rectangle
                rotation = features.raw_angle
            else:
                rotation = 0.0

        # Override with canonical sizes if requested (orientation is preserved)
        if use_canonical_sizes and not is_juego:
            rect_width, rect_height = _apply_canonical_size(
                classification, rect_width, rect_height
            )

        # Calculate rectangle corners using rect_width and rect_height
        # These preserve the original orientation from minAreaRect
        half_w = rect_width / 2.0
        half_h = rect_height / 2.0
        
        corners = np.array([
            [-half_w, -half_h],  # Bottom-left in local coords
            [half_w, -half_h],   # Bottom-right
            [half_w, half_h],    # Top-right
            [-half_w, half_h]    # Top-left
        ])
        
        # Rotate if needed
        # CRITICAL FIX: Negate angle to match GIS coordinate system (Y-axis points up)
        # This must match the negation in split_building() to ensure proper alignment
        if rotation != 0.0:
            angle_rad = np.radians(-rotation)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            rotation_matrix = np.array([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])
            corners = corners @ rotation_matrix.T
        
        # Translate to center
        corners[:, 0] += center_x
        corners[:, 1] += center_y
        
        # Convert to list of tuples
        coords = [(corners[i, 0], corners[i, 1]) for i in range(len(corners))]
        
        # Create polyline
        msp.add_lwpolyline(
            coords,
            close=True,
            dxfattribs={'layer': classification}
        )
        
        # Add text label if requested
        if include_labels:
            # Create label text with building name and ID
            if is_split:
                # For split buildings, show group number to indicate they belong together
                group_num = result.get('group_number', -1)
                label = f"{classification}\nID:{features.object_id}\nGroup:{group_num}\nH:{features.height:.1f}m"
            else:
                label = f"{classification}\nID:{features.object_id}\nH:{features.height:.1f}m"
            
            # Add text entity at center
            msp.add_text(
                label,
                dxfattribs={
                    'layer': classification,
                    'height': 2.0,  # Text height in world units
                    'style': 'Standard'
                }
            ).set_placement((center_x, center_y), align=TextEntityAlignment.MIDDLE_CENTER)
    
    # Save DXF
    doc.saveas(output_path)
    
    return output_path


def export_3d_frustum_dxf(classifications: List[Dict[str, Any]],
                          output_path: str,
                          use_rotation: bool = True,
                          include_labels: bool = True,
                          use_canonical_sizes: bool = False) -> str:
    """
    Export classified buildings as 3D truncated pyramids (frustums) to DXF file.

    Each building is represented as a frustum (усічена піраміда) where:
    - The base rectangle corresponds to the building footprint at ground level (z=0)
    - The top rectangle is placed at z=building_height
    - The top is scaled relative to the base: taller buildings taper more
      (top_scale = max(0.05, 0.6 - height * 0.04))

    The resulting DXF contains 3DFACE entities and can be opened in QGIS 3D view,
    AutoCAD, or any DXF-compatible 3D viewer.

    Args:
        classifications: List of classification results
        output_path: Path to output DXF file
        use_rotation: Whether to rotate frustums to match building orientation
        include_labels: Whether to add text labels at building centroids
        use_canonical_sizes: Replace per-building dimensions with type-level canonical sizes
            so all buildings of the same type look the same (default: False).
            Orientation and position are still taken from the detected building.

    Returns:
        Path to saved file
    """
    from ezdxf.math import Vec3
    from ezdxf.enums import TextEntityAlignment

    doc = ezdxf.new('R2018')
    msp = doc.modelspace()

    for building_type, color in LAYER_COLORS.items():
        layer = doc.layers.add(name=building_type)
        layer.color = color

    for result in classifications:
        classification = result['classification']
        features = result['features']

        is_split = result.get('is_split', False)
        is_juego = classification == "12_juego" and 'juego_width' in result

        if is_juego:
            rect_width = result['juego_width']
            rect_height = result['juego_length']
            center_x = result.get('center_x', features.centroid_world[0])
            center_y = result.get('center_y', features.centroid_world[1])
            rotation = result.get('angle', features.raw_angle) if use_rotation else 0.0
        elif is_split:
            rect_width = result.get('split_width', features.rect_width)
            rect_height = result.get('split_height', features.rect_height)
            center_x = result.get('center_x', features.centroid_world[0])
            center_y = result.get('center_y', features.centroid_world[1])
            rotation = result.get('angle', features.raw_angle) if use_rotation else 0.0
        else:
            rect_width = features.rect_width
            rect_height = features.rect_height
            center_x, center_y = features.centroid_world
            rotation = features.raw_angle if use_rotation else 0.0

        # Override with canonical sizes if requested (orientation is preserved)
        if use_canonical_sizes and not is_juego:
            rect_width, rect_height = _apply_canonical_size(
                classification, rect_width, rect_height
            )

        building_height = max(features.height, 0.5)

        # Height-dependent taper: taller buildings narrow more at the top
        top_scale = max(0.05, 0.6 - building_height * 0.04)

        # Base corners in local coordinate system
        half_w = rect_width / 2.0
        half_h = rect_height / 2.0

        base_local = np.array([
            [-half_w, -half_h],
            [half_w,  -half_h],
            [half_w,   half_h],
            [-half_w,  half_h]
        ])

        # Apply rotation to match actual building orientation
        if rotation != 0.0:
            angle_rad = np.radians(-rotation)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            base_local = base_local @ rot_matrix.T

        # Translate to world coordinates
        base_2d = base_local.copy()
        base_2d[:, 0] += center_x
        base_2d[:, 1] += center_y

        # Top corners: scaled around center point, elevated to building_height
        # (only needed for frustum shapes; courts use a flat base only)
        if classification not in FLAT_COURT_TYPES:
            top_2d = np.zeros_like(base_2d)
            for i in range(4):
                top_2d[i, 0] = center_x + top_scale * (base_2d[i, 0] - center_x)
                top_2d[i, 1] = center_y + top_scale * (base_2d[i, 1] - center_y)

        # Build Vec3 vertex lists for 3DFACE entities
        base_pts = [Vec3(base_2d[i, 0], base_2d[i, 1], 0.0) for i in range(4)]

        layer_name = classification

        if classification in FLAT_COURT_TYPES:
            # Courts / plazas are open areas — draw only a flat base rectangle
            msp.add_3dface(base_pts, dxfattribs={'layer': layer_name})
        else:
            top_pts = [Vec3(top_2d[i, 0], top_2d[i, 1], building_height) for i in range(4)]

            # Bottom face
            msp.add_3dface(base_pts, dxfattribs={'layer': layer_name})

            # Top face
            msp.add_3dface(top_pts, dxfattribs={'layer': layer_name})

            # Four slanted side faces
            for i in range(4):
                j = (i + 1) % 4
                msp.add_3dface(
                    [base_pts[i], base_pts[j], top_pts[j], top_pts[i]],
                    dxfattribs={'layer': layer_name}
                )

        if include_labels:
            if is_split:
                group_num = result.get('group_number', -1)
                label = f"{classification}\nID:{features.object_id}\nGroup:{group_num}\nH:{features.height:.1f}m"
            else:
                label = f"{classification}\nID:{features.object_id}\nH:{features.height:.1f}m"

            msp.add_text(
                label,
                dxfattribs={
                    'layer': classification,
                    'height': 2.0,
                    'style': 'Standard'
                }
            ).set_placement((center_x, center_y), align=TextEntityAlignment.MIDDLE_CENTER)

    doc.saveas(output_path)
    return output_path


def export_summary_txt(classifications: List[Dict[str, Any]],
                      output_path: str) -> str:
    """
    Export classification results to a simple text file.
    
    Format: One line per building with tab-separated values:
    ID  Type  X  Y  Width  Length  Height  Area  Orientation
    
    Args:
        classifications: List of classification results
        output_path: Path to output text file
        
    Returns:
        Path to saved file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        # Write header
        f.write("ID\tType\tX\tY\tWidth_m\tLength_m\tHeight_m\tArea_m2\tOrientation_deg\n")
        
        # Write data for each building
        for result in classifications:
            features = result['features']
            classification = result['classification']
            
            x, y = features.centroid_world
            
            line = (
                f"{features.object_id}\t"
                f"{classification}\t"
                f"{x:.2f}\t"
                f"{y:.2f}\t"
                f"{features.width:.2f}\t"
                f"{features.length:.2f}\t"
                f"{features.height:.2f}\t"
                f"{features.area:.2f}\t"
                f"{features.orientation:.1f}\n"
            )
            f.write(line)
    
    return output_path

