"""
Combine day and night datasets into a single unified dataset
Copies all images and labels from day/ and night/ folders into dataset/ folder
"""

import shutil
from pathlib import Path
from tqdm import tqdm

def combine_datasets():
    # Source directories
    day_dir = Path('day')
    night_dir = Path('night')
    
    # Destination directory
    dest_dir = Path('dataset')
    
    # Splits to process
    splits = ['train', 'valid', 'test']
    
    for split in splits:
        print(f"\nProcessing {split} split...")
        
        # Process day dataset
        day_images = day_dir / split / 'images'
        day_labels = day_dir / split / 'labels'
        
        # Process night dataset
        night_images = night_dir / split / 'images'
        night_labels = night_dir / split / 'labels'
        
        # Destination paths
        dest_images = dest_dir / split / 'images'
        dest_labels = dest_dir / split / 'labels'
        
        # Copy day images
        if day_images.exists():
            day_img_files = list(day_images.glob('*.*'))
            print(f"  Copying {len(day_img_files)} day images...")
            for img_file in tqdm(day_img_files, desc=f"  Day images ({split})"):
                shutil.copy2(img_file, dest_images / img_file.name)
        
        # Copy day labels
        if day_labels.exists():
            day_lbl_files = list(day_labels.glob('*.txt'))
            print(f"  Copying {len(day_lbl_files)} day labels...")
            for lbl_file in tqdm(day_lbl_files, desc=f"  Day labels ({split})"):
                shutil.copy2(lbl_file, dest_labels / lbl_file.name)
        
        # Copy night images
        if night_images.exists():
            night_img_files = list(night_images.glob('*.*'))
            print(f"  Copying {len(night_img_files)} night images...")
            for img_file in tqdm(night_img_files, desc=f"  Night images ({split})"):
                shutil.copy2(img_file, dest_images / img_file.name)
        
        # Copy night labels
        if night_labels.exists():
            night_lbl_files = list(night_labels.glob('*.txt'))
            print(f"  Copying {len(night_lbl_files)} night labels...")
            for lbl_file in tqdm(night_lbl_files, desc=f"  Night labels ({split})"):
                shutil.copy2(lbl_file, dest_labels / lbl_file.name)
    
    print("\n" + "="*50)
    print("Dataset combination complete!")
    print("="*50)
    
    # Count final files
    for split in splits:
        dest_images = dest_dir / split / 'images'
        dest_labels = dest_dir / split / 'labels'
        
        if dest_images.exists():
            num_images = len(list(dest_images.glob('*.*')))
            num_labels = len(list(dest_labels.glob('*.txt')))
            print(f"{split.capitalize()}: {num_images} images, {num_labels} labels")

if __name__ == '__main__':
    combine_datasets()
