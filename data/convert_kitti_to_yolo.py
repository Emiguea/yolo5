"""KITTI Dataset to YOLO Format Converter

This script converts the KITTI object detection dataset format to YOLO format.

KITTI format:
- Images stored in .png format
- Labels stored in .txt files with 15 values per line:
  1. type (Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, Misc, DontCare)
  2. truncated (0-1)
  3. occluded (0-3)
  4. alpha (-pi to pi)
  5. bbox_left, bbox_top, bbox_right, bbox_bottom (pixel coordinates)
  6. height, width, length (3D dimensions)
  7. x, y, z (3D location)
  8. rotation_y (3D rotation)
  9. score (only for results)

YOLO format:
- Images stored in .png/.jpg format
- Labels stored in .txt files with 5 values per line:
  1. class_id (0-based)
  2. center_x (normalized 0-1)
  3. center_y (normalized 0-1)
  4. width (normalized 0-1)
  5. height (normalized 0-1)

Usage:
    python convert_kitti_to_yolo.py --kitti_path /path/to/kitti --output_path /path/to/output
"""

import os
import argparse
import shutil
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# KITTI class mapping
# Note: 'DontCare' class is excluded as it should be ignored
KITTI_CLASSES = {
    'Car': 0,
    'Van': 1,
    'Truck': 2,
    'Pedestrian': 3,
    'Person_sitting': 4,
    'Cyclist': 5,
    'Tram': 6,
    'Misc': 7,
    'DontCare': -1  # Excluded class
}

# Default KITTI image dimensions
# Note: Some images may have different sizes, so we'll read actual dimensions
DEFAULT_IMAGE_WIDTH = 1242
DEFAULT_IMAGE_HEIGHT = 375


def parse_kitti_annotation(label_file: str) -> List[Dict]:
    """Parse a KITTI annotation file.

    Args:
        label_file: Path to KITTI .txt label file

    Returns:
        List of dictionaries containing annotation information
    """
    annotations = []
    
    if not os.path.exists(label_file):
        return annotations
    
    with open(label_file, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 15:
            continue
        
        annotation = {
            'type': parts[0],
            'truncated': float(parts[1]),
            'occluded': int(parts[2]),
            'alpha': float(parts[3]),
            'bbox_left': float(parts[4]),
            'bbox_top': float(parts[5]),
            'bbox_right': float(parts[6]),
            'bbox_bottom': float(parts[7]),
            'height': float(parts[8]),
            'width': float(parts[9]),
            'length': float(parts[10]),
            'x': float(parts[11]),
            'y': float(parts[12]),
            'z': float(parts[13]),
            'rotation_y': float(parts[14])
        }
        
        annotations.append(annotation)
    
    return annotations


def kitti_to_yolo_bbox(
    bbox_left: float,
    bbox_top: float,
    bbox_right: float,
    bbox_bottom: float,
    img_width: int,
    img_height: int
) -> Tuple[float, float, float, float]:
    """Convert KITTI bounding box to YOLO format.

    KITTI format: bbox_left, bbox_top, bbox_right, bbox_bottom (pixel coordinates)
    YOLO format: center_x, center_y, width, height (normalized 0-1)

    Args:
        bbox_left: Left x coordinate of bounding box
        bbox_top: Top y coordinate of bounding box
        bbox_right: Right x coordinate of bounding box
        bbox_bottom: Bottom y coordinate of bounding box
        img_width: Image width
        img_height: Image height

    Returns:
        Tuple of (center_x, center_y, width, height) in normalized format
    """
    # Calculate bbox width and height
    bbox_width = bbox_right - bbox_left
    bbox_height = bbox_bottom - bbox_top
    
    # Calculate center coordinates
    center_x = bbox_left + bbox_width / 2.0
    center_y = bbox_top + bbox_height / 2.0
    
    # Normalize to 0-1 range
    center_x_normalized = center_x / img_width
    center_y_normalized = center_y / img_height
    width_normalized = bbox_width / img_width
    height_normalized = bbox_height / img_height
    
    return (center_x_normalized, center_y_normalized, width_normalized, height_normalized)


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """Get image dimensions using OpenCV.

    Args:
        image_path: Path to image file

    Returns:
        Tuple of (width, height)
    """
    img = cv2.imread(image_path)
    if img is None:
        return DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT
    height, width = img.shape[:2]
    return width, height


def convert_single_sample(
    image_path: str,
    label_path: str,
    output_image_path: str,
    output_label_path: str,
    exclude_dontcare: bool = True
) -> bool:
    """Convert a single KITTI sample to YOLO format.

    Args:
        image_path: Path to KITTI image
        label_path: Path to KITTI label file
        output_image_path: Path to save converted image
        output_label_path: Path to save converted label
        exclude_dontcare: Whether to exclude 'DontCare' class

    Returns:
        True if conversion was successful, False otherwise
    """
    # Check if files exist
    if not os.path.exists(image_path):
        return False
    
    # Get image dimensions
    img_width, img_height = get_image_dimensions(image_path)
    
    # Parse annotations
    annotations = parse_kitti_annotation(label_path)
    
    # Convert to YOLO format
    yolo_annotations = []
    
    for ann in annotations:
        class_name = ann['type']
        
        # Skip DontCare if specified
        if exclude_dontcare and class_name == 'DontCare':
            continue
        
        # Get class ID
        class_id = KITTI_CLASSES.get(class_name, -1)
        if class_id == -1:
            continue
        
        # Convert bbox
        yolo_bbox = kitti_to_yolo_bbox(
            ann['bbox_left'],
            ann['bbox_top'],
            ann['bbox_right'],
            ann['bbox_bottom'],
            img_width,
            img_height
        )
        
        # Create YOLO format line: class_id center_x center_y width height
        yolo_line = f"{class_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}"
        yolo_annotations.append(yolo_line)
    
    # Copy image to output directory
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    shutil.copy2(image_path, output_image_path)
    
    # Write YOLO annotations
    os.makedirs(os.path.dirname(output_label_path), exist_ok=True)
    with open(output_label_path, 'w') as f:
        for line in yolo_annotations:
            f.write(line + '\n')
    
    return True


def split_dataset(
    image_files: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    random_seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    """Split dataset into train, validation, and test sets.

    Args:
        image_files: List of image file paths
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (train_files, val_files, test_files)
    """
    # Set random seed for reproducibility
    random.seed(random_seed)
    
    # Shuffle the files
    shuffled_files = image_files.copy()
    random.shuffle(shuffled_files)
    
    # Calculate split indices
    total_files = len(shuffled_files)
    train_idx = int(total_files * train_ratio)
    val_idx = train_idx + int(total_files * val_ratio)
    
    # Split the files
    train_files = shuffled_files[:train_idx]
    val_files = shuffled_files[train_idx:val_idx]
    test_files = shuffled_files[val_idx:]
    
    return train_files, val_files, test_files


def main():
    """Main function to convert KITTI dataset to YOLO format."""
    parser = argparse.ArgumentParser(description='Convert KITTI dataset to YOLO format')
    parser.add_argument('--kitti_path', type=str, required=True,
                        help='Path to KITTI dataset root directory')
    parser.add_argument('--output_path', type=str, default='./datasets/kitti',
                        help='Path to output directory for YOLO formatted dataset')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='Ratio of training data (default: 0.8)')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='Ratio of validation data (default: 0.2)')
    parser.add_argument('--test_ratio', type=float, default=0.0,
                        help='Ratio of test data (default: 0.0)')
    parser.add_argument('--image_dir', type=str, default='training/image_2',
                        help='Subdirectory containing KITTI images (default: training/image_2)')
    parser.add_argument('--label_dir', type=str, default='training/label_2',
                        help='Subdirectory containing KITTI labels (default: training/label_2)')
    parser.add_argument('--exclude_dontcare', action='store_true', default=True,
                        help='Exclude DontCare class from annotations (default: True)')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for dataset splitting (default: 42)')
    
    args = parser.parse_args()
    
    # Validate paths
    kitti_path = Path(args.kitti_path)
    image_dir = kitti_path / args.image_dir
    label_dir = kitti_path / args.label_dir
    
    if not image_dir.exists():
        raise ValueError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise ValueError(f"Label directory not found: {label_dir}")
    
    # Get list of image files
    image_files = sorted(list(image_dir.glob('*.png')) + list(image_dir.glob('*.jpg')))
    print(f"Found {len(image_files)} images in {image_dir}")
    
    # Split dataset
    print(f"Splitting dataset with train_ratio={args.train_ratio}, val_ratio={args.val_ratio}, test_ratio={args.test_ratio}")
    train_files, val_files, test_files = split_dataset(
        image_files,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed
    )
    
    print(f"Train: {len(train_files)} images")
    print(f"Val: {len(val_files)} images")
    print(f"Test: {len(test_files)} images")
    
    # Create output directories
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in splits.items():
        if len(files) == 0:
            continue
        
        # Create output directories for this split
        split_image_dir = output_path / 'images' / split_name
        split_label_dir = output_path / 'labels' / split_name
        split_image_dir.mkdir(parents=True, exist_ok=True)
        split_label_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nProcessing {split_name} split ({len(files)} images)...")
        
        # Process each file
        for image_file in tqdm(files, desc=f"{split_name}"):
            # Get corresponding label file
            label_file = label_dir / (image_file.stem + '.txt')
            
            # Define output paths
            output_image = split_image_dir / image_file.name
            output_label = split_label_dir / (image_file.stem + '.txt')
            
            # Convert the sample
            convert_single_sample(
                str(image_file),
                str(label_file),
                str(output_image),
                str(output_label),
                exclude_dontcare=args.exclude_dontcare
            )
    
    print("\n" + "="*50)
    print("Conversion complete!")
    print(f"Output saved to: {output_path}")
    print("\nDirectory structure:")
    print(f"  {output_path}/")
    print(f"  ├── images/")
    print(f"  │   ├── train/")
    print(f"  │   ├── val/")
    if len(test_files) > 0:
        print(f"  │   └── test/")
    print(f"  └── labels/")
    print(f"      ├── train/")
    print(f"      ├── val/")
    if len(test_files) > 0:
        print(f"      └── test/")
    
    print("\nClasses (8 total):")
    for class_name, class_id in KITTI_CLASSES.items():
        if class_id != -1:
            print(f"  {class_id}: {class_name}")


if __name__ == '__main__':
    main()
