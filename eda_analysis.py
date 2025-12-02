"""
Exploratory Data Analysis (EDA) for Sonar Detection Dataset
Analyzes YOLOv11 format dataset with 4 classes: aircraft, fish, other, shipwreck
"""

import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load dataset configuration
with open('data.yaml', 'r') as f:
    config = yaml.safe_load(f)

CLASS_NAMES = config['names']
NUM_CLASSES = config['nc']

print("=" * 80)
print("EXPLORATORY DATA ANALYSIS - SONAR DETECTION DATASET")
print("=" * 80)
print(f"\nClasses: {CLASS_NAMES}")
print(f"Number of classes: {NUM_CLASSES}\n")

# Initialize data storage
data_stats = {
    'train': {'images': [], 'labels': [], 'bboxes': []},
    'valid': {'images': [], 'labels': [], 'bboxes': []},
    'test': {'images': [], 'labels': [], 'bboxes': []}
}

# Process each split
for split in ['train', 'valid', 'test']:
    print(f"Processing {split} split...")
    image_dir = Path(split) / 'images'
    label_dir = Path(split) / 'labels'
    
    image_files = sorted(list(image_dir.glob('*.jpg')))
    label_files = sorted(list(label_dir.glob('*.txt')))
    
    print(f"  Found {len(image_files)} images and {len(label_files)} label files")
    
    for img_path in image_files:
        # Get image info
        try:
            img = Image.open(img_path)
            width, height = img.size
            file_size = img_path.stat().st_size / 1024  # KB
            
            data_stats[split]['images'].append({
                'path': str(img_path),
                'width': width,
                'height': height,
                'aspect_ratio': width / height,
                'file_size_kb': file_size
            })
        except Exception as e:
            print(f"  Warning: Could not read {img_path}: {e}")
            continue
        
        # Get corresponding label file
        label_path = label_dir / (img_path.stem + '.txt')
        
        if label_path.exists():
            bboxes = []
            with open(label_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            w = float(parts[3])
                            h = float(parts[4])
                            
                            bboxes.append({
                                'class_id': class_id,
                                'x_center': x_center,
                                'y_center': y_center,
                                'width': w,
                                'height': h,
                                'area': w * h,
                                'aspect_ratio': w / h if h > 0 else 0
                            })
            
            data_stats[split]['labels'].append({
                'path': str(label_path),
                'num_bboxes': len(bboxes),
                'bboxes': bboxes
            })
            
            data_stats[split]['bboxes'].extend(bboxes)
        else:
            # Image with no labels
            data_stats[split]['labels'].append({
                'path': None,
                'num_bboxes': 0,
                'bboxes': []
            })

print("\n" + "=" * 80)
print("DATASET STATISTICS")
print("=" * 80)

# 1. Dataset Split Summary
print("\n1. DATASET SPLIT SUMMARY")
print("-" * 80)
total_images = 0
total_bboxes = 0

for split in ['train', 'valid', 'test']:
    num_images = len(data_stats[split]['images'])
    num_labels = len(data_stats[split]['labels'])
    num_bboxes = len(data_stats[split]['bboxes'])
    images_with_labels = sum(1 for lbl in data_stats[split]['labels'] if lbl['num_bboxes'] > 0)
    images_without_labels = num_images - images_with_labels
    
    total_images += num_images
    total_bboxes += num_bboxes
    
    print(f"\n{split.upper()}:")
    print(f"  Images: {num_images}")
    print(f"  Images with labels: {images_with_labels}")
    print(f"  Images without labels: {images_without_labels}")
    print(f"  Total bounding boxes: {num_bboxes}")
    print(f"  Average bboxes per image: {num_bboxes/num_images:.2f}" if num_images > 0 else "  Average bboxes per image: 0.00")

print(f"\nTOTAL:")
print(f"  Images: {total_images}")
print(f"  Total bounding boxes: {total_bboxes}")

# 2. Class Distribution
print("\n2. CLASS DISTRIBUTION")
print("-" * 80)

class_counts = {split: Counter() for split in ['train', 'valid', 'test']}
for split in ['train', 'valid', 'test']:
    for bbox in data_stats[split]['bboxes']:
        class_counts[split][bbox['class_id']] += 1

print("\nClass distribution across splits:")
print(f"{'Class':<15} {'Train':<10} {'Valid':<10} {'Test':<10} {'Total':<10}")
print("-" * 60)
for i, class_name in enumerate(CLASS_NAMES):
    train_count = class_counts['train'][i]
    valid_count = class_counts['valid'][i]
    test_count = class_counts['test'][i]
    total_count = train_count + valid_count + test_count
    print(f"{class_name:<15} {train_count:<10} {valid_count:<10} {test_count:<10} {total_count:<10}")

# 3. Image Statistics
print("\n3. IMAGE STATISTICS")
print("-" * 80)

for split in ['train', 'valid', 'test']:
    if not data_stats[split]['images']:
        continue
    
    df_images = pd.DataFrame(data_stats[split]['images'])
    
    print(f"\n{split.upper()} Split:")
    print(f"  Width:  min={df_images['width'].min()}, max={df_images['width'].max()}, mean={df_images['width'].mean():.1f}")
    print(f"  Height: min={df_images['height'].min()}, max={df_images['height'].max()}, mean={df_images['height'].mean():.1f}")
    print(f"  Aspect Ratio: min={df_images['aspect_ratio'].min():.3f}, max={df_images['aspect_ratio'].max():.3f}, mean={df_images['aspect_ratio'].mean():.3f}")
    print(f"  File Size: min={df_images['file_size_kb'].min():.1f} KB, max={df_images['file_size_kb'].max():.1f} KB, mean={df_images['file_size_kb'].mean():.1f} KB")

# 4. Bounding Box Statistics
print("\n4. BOUNDING BOX STATISTICS")
print("-" * 80)

for split in ['train', 'valid', 'test']:
    if not data_stats[split]['bboxes']:
        continue
    
    df_bboxes = pd.DataFrame(data_stats[split]['bboxes'])
    
    print(f"\n{split.upper()} Split:")
    print(f"  Width (normalized):  min={df_bboxes['width'].min():.4f}, max={df_bboxes['width'].max():.4f}, mean={df_bboxes['width'].mean():.4f}")
    print(f"  Height (normalized): min={df_bboxes['height'].min():.4f}, max={df_bboxes['height'].max():.4f}, mean={df_bboxes['height'].mean():.4f}")
    print(f"  Area (normalized):   min={df_bboxes['area'].min():.6f}, max={df_bboxes['area'].max():.6f}, mean={df_bboxes['area'].mean():.6f}")
    print(f"  Aspect Ratio:        min={df_bboxes['aspect_ratio'].min():.3f}, max={df_bboxes['aspect_ratio'].max():.3f}, mean={df_bboxes['aspect_ratio'].mean():.3f}")
    print(f"  X Center:            min={df_bboxes['x_center'].min():.4f}, max={df_bboxes['x_center'].max():.4f}, mean={df_bboxes['x_center'].mean():.4f}")
    print(f"  Y Center:            min={df_bboxes['y_center'].min():.4f}, max={df_bboxes['y_center'].max():.4f}, mean={df_bboxes['y_center'].mean():.4f}")

# 5. Bounding Boxes per Image
print("\n5. BOUNDING BOXES PER IMAGE")
print("-" * 80)

for split in ['train', 'valid', 'test']:
    bbox_counts = [lbl['num_bboxes'] for lbl in data_stats[split]['labels']]
    if bbox_counts:
        print(f"\n{split.upper()} Split:")
        print(f"  Min bboxes per image: {min(bbox_counts)}")
        print(f"  Max bboxes per image: {max(bbox_counts)}")
        print(f"  Mean bboxes per image: {np.mean(bbox_counts):.2f}")
        print(f"  Median bboxes per image: {np.median(bbox_counts):.2f}")
        print(f"  Images with 0 bboxes: {bbox_counts.count(0)}")
        print(f"  Images with 1 bbox: {bbox_counts.count(1)}")
        print(f"  Images with 2+ bboxes: {sum(1 for c in bbox_counts if c >= 2)}")

# Create visualizations
print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS...")
print("=" * 80)

# Create output directory for plots
os.makedirs('eda_plots', exist_ok=True)

# 1. Class Distribution Bar Chart
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Stacked bar chart
splits = ['train', 'valid', 'test']
x = np.arange(len(CLASS_NAMES))
width = 0.25

for i, split in enumerate(splits):
    counts = [class_counts[split][j] for j in range(len(CLASS_NAMES))]
    axes[0].bar(x + i*width, counts, width, label=split.capitalize(), alpha=0.8)

axes[0].set_xlabel('Class', fontsize=12)
axes[0].set_ylabel('Number of Bounding Boxes', fontsize=12)
axes[0].set_title('Class Distribution Across Splits', fontsize=14, fontweight='bold')
axes[0].set_xticks(x + width)
axes[0].set_xticklabels(CLASS_NAMES)
axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)

# Pie chart for total distribution
total_class_counts = [sum(class_counts[split][i] for split in splits) for i in range(len(CLASS_NAMES))]
axes[1].pie(total_class_counts, labels=CLASS_NAMES, autopct='%1.1f%%', startangle=90)
axes[1].set_title('Overall Class Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('eda_plots/1_class_distribution.png', dpi=300, bbox_inches='tight')
print("  [OK] Saved: eda_plots/1_class_distribution.png")
plt.close()

# 2. Image Statistics
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for idx, split in enumerate(['train', 'valid', 'test']):
    if not data_stats[split]['images']:
        continue
    
    df_images = pd.DataFrame(data_stats[split]['images'])
    
    # Image dimensions
    axes[0, 0].scatter(df_images['width'], df_images['height'], 
                       label=split.capitalize(), alpha=0.6, s=30)
    
    # Aspect ratio distribution
    axes[0, 1].hist(df_images['aspect_ratio'], bins=30, alpha=0.6, 
                    label=split.capitalize(), edgecolor='black')
    
    # File size distribution
    axes[1, 0].hist(df_images['file_size_kb'], bins=30, alpha=0.6, 
                    label=split.capitalize(), edgecolor='black')
    
    # Bboxes per image
    bbox_counts = [lbl['num_bboxes'] for lbl in data_stats[split]['labels']]
    axes[1, 1].hist(bbox_counts, bins=range(max(bbox_counts)+2), alpha=0.6, 
                    label=split.capitalize(), edgecolor='black')

axes[0, 0].set_xlabel('Width (pixels)', fontsize=11)
axes[0, 0].set_ylabel('Height (pixels)', fontsize=11)
axes[0, 0].set_title('Image Dimensions', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

axes[0, 1].set_xlabel('Aspect Ratio', fontsize=11)
axes[0, 1].set_ylabel('Frequency', fontsize=11)
axes[0, 1].set_title('Image Aspect Ratio Distribution', fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(axis='y', alpha=0.3)

axes[1, 0].set_xlabel('File Size (KB)', fontsize=11)
axes[1, 0].set_ylabel('Frequency', fontsize=11)
axes[1, 0].set_title('Image File Size Distribution', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(axis='y', alpha=0.3)

axes[1, 1].set_xlabel('Number of Bounding Boxes', fontsize=11)
axes[1, 1].set_ylabel('Number of Images', fontsize=11)
axes[1, 1].set_title('Bounding Boxes per Image', fontsize=12, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('eda_plots/2_image_statistics.png', dpi=300, bbox_inches='tight')
print("  [OK] Saved: eda_plots/2_image_statistics.png")
plt.close()

# 3. Bounding Box Statistics
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

all_bboxes = []
for split in ['train', 'valid', 'test']:
    all_bboxes.extend(data_stats[split]['bboxes'])

if all_bboxes:
    df_all_bboxes = pd.DataFrame(all_bboxes)
    
    # Width distribution
    axes[0, 0].hist(df_all_bboxes['width'], bins=50, alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Normalized Width', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('Bounding Box Width Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Height distribution
    axes[0, 1].hist(df_all_bboxes['height'], bins=50, alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Normalized Height', fontsize=11)
    axes[0, 1].set_ylabel('Frequency', fontsize=11)
    axes[0, 1].set_title('Bounding Box Height Distribution', fontsize=12, fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # Area distribution
    axes[0, 2].hist(df_all_bboxes['area'], bins=50, alpha=0.7, edgecolor='black')
    axes[0, 2].set_xlabel('Normalized Area', fontsize=11)
    axes[0, 2].set_ylabel('Frequency', fontsize=11)
    axes[0, 2].set_title('Bounding Box Area Distribution', fontsize=12, fontweight='bold')
    axes[0, 2].grid(axis='y', alpha=0.3)
    
    # Aspect ratio distribution
    axes[1, 0].hist(df_all_bboxes['aspect_ratio'], bins=50, alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Aspect Ratio (W/H)', fontsize=11)
    axes[1, 0].set_ylabel('Frequency', fontsize=11)
    axes[1, 0].set_title('Bounding Box Aspect Ratio Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Center position scatter
    axes[1, 1].scatter(df_all_bboxes['x_center'], df_all_bboxes['y_center'], 
                       alpha=0.3, s=10)
    axes[1, 1].set_xlabel('Normalized X Center', fontsize=11)
    axes[1, 1].set_ylabel('Normalized Y Center', fontsize=11)
    axes[1, 1].set_title('Bounding Box Center Positions', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(alpha=0.3)
    
    # Width vs Height scatter
    axes[1, 2].scatter(df_all_bboxes['width'], df_all_bboxes['height'], 
                       alpha=0.3, s=10)
    axes[1, 2].set_xlabel('Normalized Width', fontsize=11)
    axes[1, 2].set_ylabel('Normalized Height', fontsize=11)
    axes[1, 2].set_title('Bounding Box Width vs Height', fontsize=12, fontweight='bold')
    axes[1, 2].grid(alpha=0.3)
else:
    # If no bboxes, add text to indicate this
    fig.text(0.5, 0.5, 'No bounding boxes found', ha='center', va='center', fontsize=14)

plt.tight_layout()
plt.savefig('eda_plots/3_bbox_statistics.png', dpi=300, bbox_inches='tight')
print("  [OK] Saved: eda_plots/3_bbox_statistics.png")
plt.close()

# 4. Class-specific Bounding Box Statistics
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for class_id, class_name in enumerate(CLASS_NAMES):
    class_bboxes = [bbox for bbox in all_bboxes if bbox['class_id'] == class_id]
    
    if not class_bboxes:
        continue
    
    df_class = pd.DataFrame(class_bboxes)
    row = class_id // 2
    col = class_id % 2
    
    # Area distribution for this class
    axes[row, col].hist(df_class['area'], bins=30, alpha=0.7, edgecolor='black', color=f'C{class_id}')
    axes[row, col].set_xlabel('Normalized Area', fontsize=11)
    axes[row, col].set_ylabel('Frequency', fontsize=11)
    axes[row, col].set_title(f'{class_name.capitalize()} - Area Distribution', fontsize=12, fontweight='bold')
    axes[row, col].grid(axis='y', alpha=0.3)
    axes[row, col].text(0.95, 0.95, f'n={len(class_bboxes)}', 
                        transform=axes[row, col].transAxes, 
                        ha='right', va='top', fontsize=10,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('eda_plots/4_class_specific_statistics.png', dpi=300, bbox_inches='tight')
print("  [OK] Saved: eda_plots/4_class_specific_statistics.png")
plt.close()

# 5. Summary Statistics Table
fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('tight')
ax.axis('off')

# Prepare summary data
summary_data = []
for split in ['train', 'valid', 'test']:
    num_images = len(data_stats[split]['images'])
    num_bboxes = len(data_stats[split]['bboxes'])
    images_with_labels = sum(1 for lbl in data_stats[split]['labels'] if lbl['num_bboxes'] > 0)
    
    if data_stats[split]['images']:
        df_images = pd.DataFrame(data_stats[split]['images'])
        avg_width = df_images['width'].mean()
        avg_height = df_images['height'].mean()
    else:
        avg_width = avg_height = 0
    
    if data_stats[split]['bboxes']:
        df_bboxes = pd.DataFrame(data_stats[split]['bboxes'])
        avg_bbox_area = df_bboxes['area'].mean()
    else:
        avg_bbox_area = 0
    
    summary_data.append([
        split.capitalize(),
        num_images,
        images_with_labels,
        num_bboxes,
        f"{num_bboxes/num_images:.2f}" if num_images > 0 else "0.00",
        f"{avg_width:.0f}x{avg_height:.0f}",
        f"{avg_bbox_area:.4f}"
    ])

table = ax.table(cellText=summary_data,
                colLabels=['Split', 'Images', 'Images w/ Labels', 'Total BBoxes', 
                          'Avg BBoxes/Image', 'Avg Image Size', 'Avg BBox Area'],
                cellLoc='center',
                loc='center',
                bbox=[0, 0, 1, 1])

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Style header
for i in range(7):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

plt.title('Dataset Summary Statistics', fontsize=16, fontweight='bold', pad=20)
plt.savefig('eda_plots/5_summary_table.png', dpi=300, bbox_inches='tight')
print("  [OK] Saved: eda_plots/5_summary_table.png")
plt.close()

print("\n" + "=" * 80)
print("EDA ANALYSIS COMPLETE!")
print("=" * 80)
print(f"\nAll visualizations saved to 'eda_plots/' directory")
print(f"Total images analyzed: {total_images}")
print(f"Total bounding boxes analyzed: {total_bboxes}")
print("\nGenerated files:")
print("  1. eda_plots/1_class_distribution.png")
print("  2. eda_plots/2_image_statistics.png")
print("  3. eda_plots/3_bbox_statistics.png")
print("  4. eda_plots/4_class_specific_statistics.png")
print("  5. eda_plots/5_summary_table.png")

