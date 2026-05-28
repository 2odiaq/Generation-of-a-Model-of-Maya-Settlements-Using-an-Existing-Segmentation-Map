"""
Utility functions for the Maya buildings classification tool.
"""

import json
import os
from typing import Dict, Any


def load_config(filepath: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        filepath: Path to JSON configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If JSON is invalid
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Configuration file not found: {filepath}")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            config = json.load(f)
        return config
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config file: {e}")


def ensure_directory(filepath: str):
    """
    Ensure the directory for a file path exists.
    
    Args:
        filepath: Path to a file
    """
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def validate_file_exists(filepath: str, file_description: str = "File"):
    """
    Validate that a file exists and is readable.
    
    Args:
        filepath: Path to file
        file_description: Description for error messages
        
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{file_description} not found: {filepath}")
    
    if not os.path.isfile(filepath):
        raise ValueError(f"{file_description} is not a file: {filepath}")


def get_default_output_path(input_dem_path: str, output_dir: str = "output") -> str:
    """
    Generate default output filename based on input DEM filename.
    
    Args:
        input_dem_path: Path to input DEM file
        output_dir: Output directory
        
    Returns:
        Path for output DXF file
    """
    basename = os.path.splitext(os.path.basename(input_dem_path))[0]
    output_filename = f"{basename}_buildings.dxf"
    return os.path.join(output_dir, output_filename)

