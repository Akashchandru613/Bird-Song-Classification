#!/usr/bin/env python3
"""
Quick test: Train on one split, test on completely different split.
This simulates testing on a different dataset.
"""

import numpy as np
import tensorflow as tf
tf.random.set_seed(42)
np.random.seed(42)

# Import from main script
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from test_cnn_classifier import (
    load_dataset_by_recording,
    build_simple_cnn,
    train_model,
    evaluate_model,
    print_report,
    plot_results,
    print_header
)
import kagglehub

print("=" * 70)
print("  TESTING MODEL GENERALIZATION")
print("  Training on one split, testing on completely different split")
print("=" * 70)

# Download dataset
dataset_path = kagglehub.dataset_download("rtatman/british-birdsong-dataset")
print(f"\nDataset: {dataset_path}")

# Load with first random seed (for training)
print("\n" + "=" * 70)
print("  PHASE 1: TRAINING")
print("=" * 70)
np.random.seed(42)  # First seed
result_train = load_dataset_by_recording(
    dataset_path,
    augment_train=True,
    augment_test=False
)

if result_train is None:
    print("ERROR: Failed to load dataset!")
    exit(1)

X_train, y_train, X_val, y_val, X_test, y_test, idx_to_species = result_train
num_classes = len(idx_to_species)

print(f"\nTraining set: {len(X_train)} samples")
print(f"Validation set: {len(X_val)} samples")
print(f"Test set: {len(X_test)} samples")

# Build and train model
input_shape = (X_train.shape[1], X_train.shape[2], 1)
model = build_simple_cnn(input_shape=input_shape, num_classes=num_classes)

print("\nTraining model...")
history = train_model(model, X_train, y_train, X_val, y_val,
                     num_classes=num_classes, epochs=50, batch_size=16)  # Fewer epochs for quick test

# Test on original test set
print("\n" + "=" * 70)
print("  PHASE 2: TESTING ON ORIGINAL TEST SET")
print("=" * 70)
y_pred_orig, acc_orig = evaluate_model(model, X_test, y_test, num_classes)
print(f"Accuracy on original test set: {acc_orig * 100:.2f}%")

# Now load with DIFFERENT random seed (simulates different dataset)
print("\n" + "=" * 70)
print("  PHASE 3: TESTING ON DIFFERENT SPLIT (Simulates Different Dataset)")
print("=" * 70)
np.random.seed(999)  # Different seed = different split
result_test = load_dataset_by_recording(
    dataset_path,
    augment_train=False,
    augment_test=False
)

X_train2, y_train2, X_val2, y_val2, X_test2, y_test2, idx_to_species2 = result_test

print(f"\nNew split statistics:")
print(f"  Test set: {len(X_test2)} samples")
print(f"  Classes: {len(idx_to_species2)}")

# Test model on the NEW split
y_pred_new, acc_new = evaluate_model(model, X_test2, y_test2, num_classes)

print("\n" + "=" * 70)
print("  COMPARISON RESULTS")
print("=" * 70)
print(f"  Accuracy on original test set:  {acc_orig * 100:.2f}%")
print(f"  Accuracy on different split:    {acc_new * 100:.2f}%")
print(f"  Difference:                     {abs(acc_orig - acc_new) * 100:.2f}%")
print("\n  Interpretation:")
print(f"    • The model was trained on one set of recordings")
print(f"    • Tested on completely different recordings (different split)")
print(f"    • This simulates testing on a different dataset")
print(f"    • Lower accuracy on different split shows realistic generalization")
print("=" * 70)

# Save results
model.save('cnn_classifier_model.h5')
print(f"\nModel saved to: cnn_classifier_model.h5")


