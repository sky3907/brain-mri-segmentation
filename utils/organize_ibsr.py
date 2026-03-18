"""
Reorganize IBSR dataset into train/val/test splits for the pipeline.

Usage:
    python organize_ibsr.py --ibsr_dir IBSR_nifti_stripped --output_dir data/ibsr
"""

import argparse
import shutil
from pathlib import Path


def organize_ibsr_dataset(ibsr_dir, output_dir, train_ratio=0.7, val_ratio=0.15):
    """
    Reorganize IBSR dataset into train/val/test splits.
    
    Args:
        ibsr_dir: Path to extracted IBSR_nifti_stripped directory
        output_dir: Output directory for organized data
        train_ratio: Proportion of data for training (default: 0.7)
        val_ratio: Proportion of data for validation (default: 0.15)
    """
    ibsr_dir = Path(ibsr_dir)
    output_dir = Path(output_dir)
    
    # Get all subject directories
    subject_dirs = sorted([d for d in ibsr_dir.iterdir() if d.is_dir() and d.name.startswith('IBSR')])
    
    print(f"Found {len(subject_dirs)} subjects in {ibsr_dir}")
    
    # Calculate split sizes
    n_total = len(subject_dirs)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    
    print(f"\nSplit: Train={n_train}, Val={n_val}, Test={n_test}")
    
    # Split subjects
    train_subjects = subject_dirs[:n_train]
    val_subjects = subject_dirs[n_train:n_train + n_val]
    test_subjects = subject_dirs[n_train + n_val:]
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy files
    def copy_split(subjects, split_name):
        print(f"\nCopying {split_name} data...")
        for subject_dir in subjects:
            subject_id = subject_dir.name
            
            # Find image and segmentation files
            image_file = subject_dir / f"{subject_id}_ana_strip.nii.gz"
            seg_file = subject_dir / f"{subject_id}_seg_ana.nii.gz"
            
            if not image_file.exists():
                # Try without .gz
                image_file = subject_dir / f"{subject_id}.nii.gz"
            
            if not seg_file.exists():
                seg_file = subject_dir / f"{subject_id}_seg.nii.gz"
            
            if image_file.exists() and seg_file.exists():
                # Copy to organized structure
                shutil.copy2(
                    image_file,
                    output_dir / split_name / 'images' / f"{subject_id}.nii.gz"
                )
                shutil.copy2(
                    seg_file,
                    output_dir / split_name / 'labels' / f"{subject_id}.nii.gz"
                )
                print(f"  ✓ {subject_id}")
            else:
                print(f"  ✗ {subject_id} - missing files")
    
    copy_split(train_subjects, 'train')
    copy_split(val_subjects, 'val')
    copy_split(test_subjects, 'test')
    
    print(f"\n✓ Dataset organized in: {output_dir}")
    print("\nDirectory structure:")
    print(f"{output_dir}/")
    print(f"├── train/ ({n_train} subjects)")
    print(f"│   ├── images/")
    print(f"│   └── labels/")
    print(f"├── val/ ({n_val} subjects)")
    print(f"│   ├── images/")
    print(f"│   └── labels/")
    print(f"└── test/ ({n_test} subjects)")
    print(f"    ├── images/")
    print(f"    └── labels/")


def main():
    parser = argparse.ArgumentParser(description="Organize IBSR dataset for training")
    parser.add_argument(
        '--ibsr_dir',
        type=str,
        required=True,
        help='Path to extracted IBSR_nifti_stripped directory'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/ibsr',
        help='Output directory for organized data (default: data/ibsr)'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.7,
        help='Training set ratio (default: 0.7)'
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help='Validation set ratio (default: 0.15)'
    )
    
    args = parser.parse_args()
    
    organize_ibsr_dataset(
        args.ibsr_dir,
        args.output_dir,
        args.train_ratio,
        args.val_ratio
    )


if __name__ == "__main__":
    main()
