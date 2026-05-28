#!/usr/bin/env python3
"""
Maya Buildings Classification Tool

A rule-based tool for automated extraction and classification of Maya buildings
from DEM (Digital Elevation Model) data with 2D DXF export for QGIS visualization.

Author: Oleh Pelypenko
Based on: Martin Bacovsky's Diploma Project
"""

import argparse
import sys
import os
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_dem, load_segmentation_mask, validate_compatibility
from src.object_extractor import extract_objects
from src.feature_calculator import calculate_features_batch
from src.classifier import (
    BuildingClassifier, 
    get_classification_statistics,
    print_classification_summary
)
from src.dxf_exporter import export_summary_txt, export_schematic_dxf, export_3d_frustum_dxf
from src.utils import load_config, ensure_directory, validate_file_exists, get_default_output_path


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Maya Buildings Classification Tool - Rule-based building extraction from DEM data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default run (3D frustums, uniform per-type sizes)
  python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif

  # Flat 2D rectangles with real detected dimensions
  python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif \\
                 --no-3d --actual-sizes

  # Verbose mode with text export
  python main.py --dem DEM/DEM21_opt.tif --mask DEM/DEM21_opt_Mounds_Agreg.tif \\
                 --verbose --export-txt
        """
    )
    
    parser.add_argument('--dem', required=True, 
                       help='Path to DEM .tif file')
    parser.add_argument('--mask', required=True,
                       help='Path to segmentation mask .tif file')
    parser.add_argument('--output', default=None,
                       help='Output DXF file path (default: output/<dem_name>_buildings.dxf)')
    parser.add_argument('--config', default='config.json',
                       help='Configuration JSON file (default: config.json)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose output')
    parser.add_argument('--export-txt', action='store_true',
                       help='Also export results to text file')
    parser.add_argument('--min-area', type=float, default=None,
                       help='Minimum object area in pixels (overrides config)')
    parser.add_argument('--3d', dest='export_3d', action='store_true', default=True,
                       help='Export 3D truncated pyramids (frustums). Default: enabled. '
                            'Use --no-3d to fall back to flat 2D rectangles.')
    parser.add_argument('--no-3d', dest='export_3d', action='store_false',
                       help='Export flat 2D rectangles instead of 3D frustums.')
    parser.add_argument('--canonical-sizes', dest='canonical_sizes',
                       action='store_true', default=True,
                       help='Use canonical (uniform) sizes per building type for visualization. '
                            'Default: enabled. House/platform sizes follow buildings_rules.txt. '
                            'Use --actual-sizes to draw the real detected dimensions.')
    parser.add_argument('--actual-sizes', dest='canonical_sizes', action='store_false',
                       help='Draw each building with its actual detected dimensions instead '
                            'of the canonical per-type size.')

    return parser.parse_args()


def print_header():
    """Print application header."""
    print("=" * 60)
    print("Maya Buildings Classification Tool")
    print("Rule-based building extraction from DEM data")
    print("=" * 60)
    print()


def main():
    """Main application entry point."""
    # Parse arguments
    args = parse_arguments()
    
    # Print header
    print_header()
    
    # Start timing
    start_time = time.time()
    
    try:
        # Validate input files exist
        if args.verbose:
            print("Validating input files...")
        validate_file_exists(args.dem, "DEM file")
        validate_file_exists(args.mask, "Segmentation mask file")
        validate_file_exists(args.config, "Configuration file")
        
        # Load configuration
        if args.verbose:
            print(f"Loading configuration from: {args.config}")
        config = load_config(args.config)
        
        # Override min_area if specified
        min_area_pixels = config['processing'].get('min_object_area', 10.0)
        if args.min_area is not None:
            min_area_pixels = args.min_area
            if args.verbose:
                print(f"Using minimum area: {min_area_pixels} pixels")
        
        ground_buffer = config['processing'].get('ground_buffer_distance', 3.0)
        
        # Step 1: Load DEM data
        print(f"Loading DEM: {args.dem}")
        dem_data = load_dem(args.dem)
        if args.verbose:
            print(f"  Shape: {dem_data.data.shape}")
            print(f"  Resolution: {dem_data.resolution[0]:.2f}m x {dem_data.resolution[1]:.2f}m per pixel")
            print(f"  CRS: {dem_data.crs}")
        
        # Step 2: Load segmentation mask
        print(f"Loading segmentation mask: {args.mask}")
        mask, mask_transform, mask_crs = load_segmentation_mask(args.mask)
        if args.verbose:
            print(f"  Shape: {mask.shape}")
            print(f"  Objects detected (non-zero pixels): {mask.sum()}")
        
        # Validate compatibility
        if not validate_compatibility(dem_data, mask):
            print("ERROR: DEM and mask dimensions don't match!")
            print(f"  DEM shape: {dem_data.data.shape}")
            print(f"  Mask shape: {mask.shape}")
            return 1
        
        # Step 3: Extract objects from mask
        print(f"Extracting objects (min area: {min_area_pixels} pixels)...")
        detected_objects = extract_objects(mask, min_area_pixels=min_area_pixels)
        print(f"  Found {len(detected_objects)} objects")
        
        if len(detected_objects) == 0:
            print("WARNING: No objects detected. Check your segmentation mask.")
            return 1
        
        # Step 4: Calculate features with shape decomposition
        print(f"Calculating features (ground buffer: {ground_buffer}m)...")
        
        # Get shape decomposition parameters from config
        decomposition_config = config.get('shape_decomposition', {})
        enable_decomposition = decomposition_config.get('enable', True)
        
        if enable_decomposition:
            decompose_params = {
                'rectangularity_threshold': decomposition_config.get('rectangularity_threshold', 0.85),
                'max_rectangles': decomposition_config.get('max_rectangles_per_shape', 4),
                'min_depth_ratio': decomposition_config.get('min_defect_depth_ratio', 0.05),
                'min_defect_angle': decomposition_config.get('min_defect_angle', 120.0),
                'min_area_pixels': decomposition_config.get('min_sub_rectangle_area_pixels', 50.0)
            }
            
            if args.verbose:
                print(f"  Shape decomposition enabled (threshold: {decompose_params['rectangularity_threshold']:.2f})")
        else:
            decompose_params = None
            if args.verbose:
                print("  Shape decomposition disabled")
        
        features_list = calculate_features_batch(
            dem_data, 
            detected_objects,
            ground_buffer_distance=ground_buffer,
            verbose=args.verbose,
            enable_shape_decomposition=enable_decomposition,
            decompose_params=decompose_params,
            mask=mask
        )
        
        if args.verbose:
            print(f"  Completed feature calculation: {len(features_list)} features "
                  f"(from {len(detected_objects)} original objects)")
        
        # Step 5: Classify buildings
        print("Classifying buildings using advanced rule-based system...")
        classifier = BuildingClassifier(config, verbose=args.verbose)
        classifications = classifier.classify_batch(features_list)
        
        # Print statistics
        stats = get_classification_statistics(classifications)
        print_classification_summary(stats)
        
        # Step 6: Export results to DXF format
        if args.output is None:
            # Auto-generate output path
            output_path = get_default_output_path(args.dem, "output")
        else:
            output_path = args.output
        
        # Ensure output path has .dxf extension
        if not output_path.endswith('.dxf'):
            output_path = output_path.rsplit('.', 1)[0] + '.dxf'
        
        ensure_directory(output_path)
        
        # Export to DXF format
        print(f"\nExporting to DXF: {output_path}")
        canonical = args.canonical_sizes
        if args.export_3d:
            export_3d_frustum_dxf(
                classifications,
                output_path,
                use_rotation=True,
                include_labels=True,
                use_canonical_sizes=canonical
            )
            print(f"  DXF 3D export complete")
            print(f"  [OK] 3D truncated pyramids (frustums):")
            if canonical:
                print(f"     - Canonical uniform sizes per type (buildings_rules.txt for house/platform)")
            else:
                print(f"     - Base footprint matches detected building dimensions")
            print(f"     - Pyramid height = building height above ground (metres)")
            print(f"     - Taller buildings taper more (top_scale = 0.6 - height*0.04)")
            print(f"     - Open in QGIS 3D view or any DXF 3D viewer")
        else:
            export_schematic_dxf(
                classifications,
                output_path,
                use_rotation=True,
                include_labels=True,
                use_actual_footprints=True,
                use_canonical_sizes=canonical
            )
            print(f"  DXF 2D export complete")
            if canonical:
                print(f"  [OK] Canonical uniform sizes per type (buildings_rules.txt for house/platform):")
            else:
                print(f"  [OK] Rectangles using actual building footprints:")
            print(f"     - Rotation aligned with actual building orientation")
            print(f"     - Positioned at building centroid")
        
        # Optional text export
        if args.export_txt:
            output_txt = output_path.replace('.dxf', '.txt')
            print(f"\nExporting to text file: {output_txt}")
            export_summary_txt(classifications, output_txt)
            print(f"  Text export complete")
        
        # Print verbose details if requested
        if args.verbose:
            print("\nDetailed results:")
            print("-" * 60)
            for result in classifications[:10]:  # Show first 10
                features = result['features']
                classification = result['classification']
                print(f"  {classification:12s} | {features}")
            if len(classifications) > 10:
                print(f"  ... and {len(classifications) - 10} more")
        
        # End timing
        elapsed = time.time() - start_time
        print(f"\nProcessing completed in {elapsed:.2f} seconds")
        print(f"Output saved to: {output_path}")
        
        return 0
        
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1
    except ValueError as e:
        print(f"ERROR: {e}")
        return 1
    except Exception as e:
        print(f"UNEXPECTED ERROR: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())

