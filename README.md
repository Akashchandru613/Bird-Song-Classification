# Bird Song Classification Using Deep Learning on Spectrograms

A deep learning project that classifies bird species from audio recordings using Convolutional Neural Networks (CNNs) trained on mel spectrograms. This project achieves **89.04% accuracy** on the British Birdsong Dataset with a lightweight model containing only ~28K parameters.

## 🎯 Overview

This project implements an automated bird species classification system that:
- Converts bird audio recordings into mel spectrograms (visual representations of audio)
- Trains a 2D CNN to recognize patterns in spectrograms
- Classifies bird species from audio files
- Handles real-world recordings with background noise

**Course**: CS 6140 - Machine Learning  
**Institution**: Northeastern University  
**Instructor**: Prof. Smruthi Mukund

## ✨ Features

- **Lightweight CNN Model**: Only 28,745 parameters, achieving 89.04% test accuracy
- **Robust Preprocessing**: Audio normalization, silence removal, and mel spectrogram generation
- **Data Augmentation**: 6x data expansion with time/frequency shifts, noise injection, and masking
- **Proper Train/Test Split**: Recording-level splitting to prevent data leakage
- **Comprehensive Evaluation**: Confusion matrix, classification reports, and training visualizations
- **Easy Inference**: Simple API to classify new audio files

## 📋 Requirements

- Python 3.12+
- TensorFlow 2.10.0+
- Keras 2.10.0+
- See `requirements.txt` for complete list

## 🚀 Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd Bird-Song-Classification
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up Kaggle credentials** (for dataset download):
   - Create a Kaggle account at https://www.kaggle.com/
   - Go to Account → API → Create New Token
   - Place `kaggle.json` in `~/.kaggle/` directory

## 📖 Usage

### Training the Model

Train the model on the default British Birdsong Dataset:

```bash
python test_cnn_classifier.py
```

Train on a different Kaggle dataset:

```bash
python test_cnn_classifier.py --dataset <kaggle-dataset-id>
```

### Testing on New Audio

Classify a new audio file using the pre-trained model:

```bash
python test_cnn_classifier.py --predict <path-to-audio-file>
```

Example:
```bash
python test_cnn_classifier.py --predict sample_data/xc64686.flac
```

### Testing Generalization

Test the model on a completely different data split:

```bash
python quick_test_different.py
```

## 📁 Project Structure

```
Bird-Song-Classification/
├── test_cnn_classifier.py          # Main training and evaluation script
├── quick_test_different.py         # Generalization testing script
├── test_different_dataset.py       # Cross-dataset evaluation
├── generate_pdf.py                 # PDF report generation
├── requirements.txt                # Python dependencies
├── cnn_classifier_model.h5         # Pre-trained model weights
├── cnn_confusion_matrix.png        # Confusion matrix visualization
├── cnn_training_history.png        # Training curves
├── PROJECT_REPORT.md               # Detailed project report
├── PRESENTATION_SLIDES.md          # Presentation slides
└── sample_data/                    # Sample audio files
    └── xc64686.flac
```

## 🏗️ Model Architecture

The model uses a simple 3-block CNN architecture:

```
Input: (64, 64, 1) mel spectrogram
  ↓
Block 1: 16 filters, Conv2D(3×3) + BatchNorm + ReLU + MaxPool + Dropout(0.3)
  ↓
Block 2: 32 filters, Conv2D(3×3) + BatchNorm + ReLU + MaxPool + Dropout(0.3)
  ↓
Block 3: 64 filters, Conv2D(3×3) + BatchNorm + ReLU + MaxPool + Dropout(0.4)
  ↓
GlobalAveragePooling2D
  ↓
Dense(64) + BatchNorm + ReLU + Dropout(0.5)
  ↓
Dense(9, softmax) → 9 bird species classes
```

**Total Parameters**: 28,745

## 📊 Dataset

- **Source**: British Birdsong Dataset (Kaggle)
- **Original Dataset**: Xeno-Canto database
- **Total Recordings**: 264 audio files
- **Species**: 9 selected species (top by recording count)
- **Format**: FLAC (lossless audio)
- **Sample Rate**: 22,050 Hz

### Classified Species

1. Common Redpoll
2. Marsh Warbler
3. European Green Woodpecker
4. Eurasian Magpie
5. Willow Warbler
6. Wood Warbler
7. Common Chiffchaff
8. Common Redstart
9. Common Pheasant

## 📈 Results

### Performance Metrics

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **89.04%** |
| Test Loss | 0.5612 |
| Macro Avg F1-Score | 0.87 |
| Weighted Avg F1-Score | 0.90 |

### Per-Class Performance

| Species | Precision | Recall | F1-Score |
|---------|-----------|--------|----------|
| Wood Warbler | 1.00 | 1.00 | 1.00 |
| Common Pheasant | 0.98 | 0.98 | 0.98 |
| Willow Warbler | 0.99 | 0.95 | 0.97 |
| Common Redstart | 0.98 | 0.93 | 0.95 |
| European Green Woodpecker | 1.00 | 0.86 | 0.93 |
| Common Chiffchaff | 1.00 | 0.65 | 0.78 |
| Marsh Warbler | 1.00 | 0.67 | 0.80 |
| Common Redpoll | 0.78 | 0.72 | 0.75 |
| Eurasian Magpie | 0.55 | 0.99 | 0.71 |

### Key Findings

- **Data Augmentation Critical**: Without augmentation, accuracy dropped to ~43% (severe overfitting)
- **Simple Models Work Best**: Lightweight CNN outperformed larger models (176K params) that overfit
- **Mel Spectrograms Effective**: Converting audio to mel spectrograms provides robust input representation

## 🔧 Technical Details

### Preprocessing Pipeline

1. **Audio Loading**: Load audio at 22,050 Hz sample rate
2. **Normalization**: Amplitude normalization to [-1, 1] range
3. **Silence Removal**: Remove silent segments using 20 dB threshold
4. **Frame Extraction**: 1-second frames with 50% overlap
5. **Mel Spectrogram**: 64 mel bands, 1-8 kHz frequency range
6. **Augmentation**: 6x expansion with time/frequency shifts, noise, masking

### Training Configuration

- **Optimizer**: Adam (learning rate: 1e-4)
- **Batch Size**: 16
- **Epochs**: 70
- **Loss Function**: Categorical Cross-Entropy
- **Regularization**: L2 (0.01) + Dropout (0.3-0.5)
- **Callbacks**: Early stopping, learning rate reduction, model checkpointing

### Data Split

- **Training**: 60% (3,448 samples)
- **Validation**: 20% (1,150 samples)
- **Test**: 20% (1,150 samples)

## 📝 Key Files

- `test_cnn_classifier.py`: Main script with training, evaluation, and inference functions
- `PROJECT_REPORT.md`: Comprehensive project report with methodology and results
- `PRESENTATION_SLIDES.md`: Presentation slides in markdown format
- `generate_pdf.py`: Script to generate PDF reports from markdown files

## 👥 Authors

- **Rohan Verma** - verma.roha@northeastern.edu
  - CNN architecture design and implementation
  - Training pipeline and callbacks
  - Ablation studies and visualizations

- **Akash Chandru C T** - chandrasekharantha.a@northeastern.edu
  - Audio preprocessing pipeline
  - Data augmentation strategies
  - Dataset handling and metadata parsing

## 📚 References

1. Kahl, S., et al. (2017). "Recognizing Birds from Sound - The 2018 BirdCLEF Baseline System."
2. McFee, B., et al. (2015). "librosa: Audio and Music Signal Analysis in Python."
3. Park, D. S., et al. (2019). "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition."
4. British Birdsong Dataset: https://www.kaggle.com/rtatman/british-birdsong-dataset
5. Xeno-Canto Database: https://www.xeno-canto.org/

## 📄 License

This project is part of coursework for CS 6140 Machine Learning at Northeastern University.

## 🙏 Acknowledgments

- Xeno-Canto community for providing bird recordings
- Kaggle for hosting the British Birdsong Dataset
- TensorFlow/Keras team for excellent deep learning tools
- Librosa developers for audio processing capabilities

---

**Note**: This project demonstrates effective use of CNNs for audio classification with limited data through careful preprocessing, augmentation, and regularization. The model achieves strong performance while remaining lightweight and interpretable.

