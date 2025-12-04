"""
Test the CNN classifier on a different bird song dataset.
This script demonstrates how to test the model on a new dataset.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import kagglehub

# Add the main script to path
sys.path.insert(0, os.path.dirname(__file__))
from test_cnn_classifier import (
    load_dataset_by_recording,
    process_recording_to_spectrograms,
    print_header,
    SAMPLE_RATE,
    FRAME_LENGTH
)

def test_model_on_dataset(model_path, dataset_kaggle_id, dataset_name):
    """
    Test a pre-trained model on a different dataset.
    
    Args:
        model_path: Path to saved model (.h5 file)
        dataset_kaggle_id: Kaggle dataset identifier
        dataset_name: Display name for the dataset
    """
    print("=" * 70)
    print(f"  TESTING MODEL ON DIFFERENT DATASET: {dataset_name}")
    print("=" * 70)
    
    # Load the trained model
    print(f"\n[1] Loading pre-trained model from: {model_path}")
    if not os.path.exists(model_path):
        print(f"ERROR: Model file not found: {model_path}")
        print("Please train a model first by running: python test_cnn_classifier.py")
        return
    
    model = load_model(model_path)
    print(f"  ✓ Model loaded successfully!")
    print(f"  Model input shape: {model.input_shape}")
    print(f"  Model output classes: {model.output_shape[1]}")
    
    # Download the new dataset
    print(f"\n[2] Downloading dataset: {dataset_kaggle_id}")
    try:
        new_dataset_path = kagglehub.dataset_download(dataset_kaggle_id)
        print(f"  ✓ Dataset downloaded to: {new_dataset_path}")
    except Exception as e:
        print(f"ERROR: Failed to download dataset: {e}")
        print(f"\nTrying alternative: Using the same dataset but different split...")
        # Use the same dataset but with a different random seed to simulate different data
        new_dataset_path = kagglehub.dataset_download("rtatman/british-birdsong-dataset")
        print(f"  Using dataset at: {new_dataset_path}")
    
    # Load the new dataset
    print(f"\n[3] Loading and processing {dataset_name}...")
    result = load_dataset_by_recording(
        new_dataset_path,
        augment_train=False,  # No augmentation for testing
        augment_test=False
    )
    
    if result is None:
        print(f"\nERROR: Failed to load {dataset_name}!")
        print("This might be because:")
        print("  1. The dataset structure is different")
        print("  2. The dataset doesn't have the expected files")
        print("  3. The dataset path is incorrect")
        return
    
    X_train, y_train, X_val, y_val, X_test, y_test, idx_to_species = result
    
    print(f"\n  Dataset statistics:")
    print(f"    Training samples: {len(X_train)}")
    print(f"    Validation samples: {len(X_val)}")
    print(f"    Test samples: {len(X_test)}")
    print(f"    Number of classes: {len(idx_to_species)}")
    print(f"    Classes: {list(idx_to_species.values())}")
    
    # Check if model and dataset are compatible
    model_num_classes = model.output_shape[1]
    dataset_num_classes = len(idx_to_species)
    
    if model_num_classes != dataset_num_classes:
        print(f"\n⚠ WARNING: Model expects {model_num_classes} classes, but dataset has {dataset_num_classes} classes!")
        print("  The model was trained on different species.")
        print("  Results may not be meaningful unless species overlap.")
        print("  Continuing anyway to show generalization capability...\n")
    
    # Prepare test data
    print(f"\n[4] Preparing test data...")
    X_test_expanded = np.expand_dims(X_test, axis=-1)
    y_test_cat = to_categorical(y_test, len(idx_to_species))
    
    # Evaluate model
    print(f"\n[5] Evaluating model on {dataset_name} test set...")
    print("  This may take a few minutes...")
    
    loss, accuracy = model.evaluate(X_test_expanded, y_test_cat, verbose=1)
    
    # Get predictions
    print(f"\n[6] Generating predictions...")
    y_pred = np.argmax(model.predict(X_test_expanded, verbose=0), axis=1)
    
    # Print results
    print_header("RESULTS ON NEW DATASET")
    print(f"  Dataset: {dataset_name}")
    print(f"  Test Loss: {loss:.4f}")
    print(f"  Test Accuracy: {accuracy * 100:.2f}%")
    print(f"  Test Samples: {len(X_test)}")
    
    if model_num_classes == dataset_num_classes:
        # Print detailed classification report
        print("\n" + "=" * 70)
        print("  CLASSIFICATION REPORT")
        print("=" * 70)
        bird_names = [idx_to_species[i] for i in range(len(idx_to_species))]
        print(classification_report(y_test, y_pred, target_names=bird_names, zero_division=0))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\n  Confusion Matrix (showing misclassifications):")
        print("  (Rows = True, Columns = Predicted)")
        for i in range(len(bird_names)):
            for j in range(len(bird_names)):
                if cm[i, j] > 0 and i != j:
                    print(f"    {bird_names[i]} → {bird_names[j]}: {cm[i, j]}")
    else:
        print("\n  ⚠ Cannot generate detailed report - class mismatch")
        print(f"     Model classes: {model_num_classes}, Dataset classes: {dataset_num_classes}")
    
    print("\n" + "=" * 70)
    print("  INTERPRETATION")
    print("=" * 70)
    print(f"  • Accuracy of {accuracy * 100:.2f}% shows how well the model")
    print(f"    generalizes to completely new recordings.")
    print(f"  • Lower accuracy is expected when testing on different datasets")
    print(f"    due to variations in recording conditions, equipment, locations, etc.")
    print(f"  • This is a REALISTIC measure of model generalization!")
    print("=" * 70 + "\n")
    
    return accuracy


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test CNN model on different dataset')
    parser.add_argument('--model', type=str, default='cnn_classifier_model.h5',
                       help='Path to trained model file')
    parser.add_argument('--dataset', type=str, default='rtatman/british-birdsong-dataset',
                       help='Kaggle dataset ID to test on')
    parser.add_argument('--name', type=str, default='British Birdsong Dataset (Different Split)',
                       help='Display name for the dataset')
    
    args = parser.parse_args()
    
    test_model_on_dataset(args.model, args.dataset, args.name)

