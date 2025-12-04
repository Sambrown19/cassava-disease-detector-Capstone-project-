"""
Automatic Cassava Dataset Downloader using TensorFlow Datasets
NO KAGGLE API NEEDED! Downloads automatically!
9,430 images total (5,656 train + 1,889 validation + 1,885 test)
"""

import tensorflow as tf
import tensorflow_datasets as tfds
import os
import numpy as np
from PIL import Image

print("="*60)
print("🌿 CASSAVA DATASET AUTO-DOWNLOADER")
print("="*60)
print("\nThis will download the cassava dataset automatically!")
print("Dataset size: ~1.26 GB")
print("Total images: 9,430")
print("\nNO Kaggle verification needed!")
print("="*60)

# Ask user if they want to proceed
proceed = input("\nDo you want to download the dataset? (y/n): ")

if proceed.lower() != 'y':
    print("❌ Download cancelled")
    exit()

print("\n📥 Starting download...")
print("This may take 5-10 minutes depending on your internet speed...")

try:
    # Download the dataset
    (ds_train, ds_validation, ds_test), ds_info = tfds.load(
        'cassava',
        split=['train', 'validation', 'test'],
        with_info=True,
        as_supervised=True,
        download=True  # Force download
    )
    
    print("\n✅ Dataset downloaded successfully!")
    
    # Print dataset info
    print("\n" + "="*60)
    print("📊 DATASET INFORMATION")
    print("="*60)
    print(f"\nTotal images: {ds_info.splits['train'].num_examples + ds_info.splits['validation'].num_examples + ds_info.splits['test'].num_examples}")
    print(f"Training images: {ds_info.splits['train'].num_examples}")
    print(f"Validation images: {ds_info.splits['validation'].num_examples}")
    print(f"Test images: {ds_info.splits['test'].num_examples}")
    
    # Class names
    class_names = ds_info.features['label'].names
    print(f"\n📋 Classes ({len(class_names)}):")
    class_map = {
        'cbb': 'Cassava Bacterial Blight (CBB)',
        'cbsd': 'Cassava Brown Streak Disease (CBSD)',
        'cgm': 'Cassava Green Mottle (CGM)',
        'cmd': 'Cassava Mosaic Disease (CMD)',
        'healthy': 'Healthy'
    }
    for i, name in enumerate(class_names):
        print(f"   {i}: {class_map.get(name, name)}")
    
    print("\n" + "="*60)
    print("✅ DOWNLOAD COMPLETE!")
    print("="*60)
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Save dataset info
    with open('data/dataset_info.txt', 'w') as f:
        f.write("Cassava Dataset Information\n")
        f.write("="*60 + "\n")
        f.write(f"Total images: {ds_info.splits['train'].num_examples + ds_info.splits['validation'].num_examples + ds_info.splits['test'].num_examples}\n")
        f.write(f"Training: {ds_info.splits['train'].num_examples}\n")
        f.write(f"Validation: {ds_info.splits['validation'].num_examples}\n")
        f.write(f"Test: {ds_info.splits['test'].num_examples}\n")
        f.write(f"\nClasses: {', '.join(class_names)}\n")
    
    print("\n📝 Dataset info saved to: data/dataset_info.txt")
    
    print("\n🎯 NEXT STEPS:")
    print("   1. Run: python train_tfds_model.py")
    print("   2. Wait for training to complete (1-2 hours)")
    print("   3. Run: python -m streamlit run app_production.py")
    print("\n✨ You're ready to train!")

except Exception as e:
    print(f"\n❌ Error downloading dataset: {e}")
    print("\nTroubleshooting:")
    print("1. Check your internet connection")
    print("2. Make sure you have enough disk space (~2 GB)")
    print("3. Try installing tensorflow-datasets: pip install tensorflow-datasets")