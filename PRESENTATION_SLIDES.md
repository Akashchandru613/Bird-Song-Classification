# Birdsong Classification Using Deep Learning on Spectrograms

## Presentation Slides Content (15 Slides)

---

## ROHAN'S SECTION (Slides 1-8)

---

### Slide 1: Title Slide

**Title:** Birdsong Classification Using Deep Learning on Spectrograms

**Subtitle:** CS 6140 - Machine Learning Project

**Team Members:**
- Rohan Verma (verma.roha@northeastern.edu)
- Akash Chandru C T (chandrasekharantha.a@northeastern.edu)

**Course:** CS 6140 Machine Learning  
**Instructor:** Prof. Smruthi Mukund  
**Date:** Fall 2025

---

### Slide 2: Problem & Objectives

**The Challenge:**
- Traditional bird identification requires expert ornithologists
- Limited scalability for large-scale biodiversity monitoring
- Need automated, accurate species classification from audio

**Our Solution:**
- Automated CNN-based classification system
- Converts audio → spectrograms → species prediction
- **89.04% accuracy** on 9 bird species

**Applications:**
- 🌍 Conservation & biodiversity monitoring
- 🔬 Ecological research at scale
- 👥 Citizen science enablement

---

### Slide 3: Dataset Overview

**British Birdsong Dataset**
- Source: Xeno-Canto via Kaggle
- 264 recordings, 88 species total
- Selected top 9 species (3 recordings each)

**Selected Species:**
Common Redpoll, Marsh Warbler, European Green Woodpecker, Eurasian Magpie, Willow Warbler, Wood Warbler, Common Chiffchaff, Common Redstart, Common Pheasant

**Challenge:** Only 27 original recordings!

**Solution:** Data augmentation → 5,748 training samples

---

### Slide 4: Model Architecture

**Simple 2D CNN Classifier**

```
Input: 64×64×1 mel spectrogram
         ↓
Block 1: Conv2D(16) → BatchNorm → ReLU → MaxPool → Dropout(0.3)
         ↓
Block 2: Conv2D(32) → BatchNorm → ReLU → MaxPool → Dropout(0.3)
         ↓
Block 3: Conv2D(64) → BatchNorm → ReLU → MaxPool → Dropout(0.4)
         ↓
GlobalAveragePooling2D → Dense(64) → Dropout(0.5) → Dense(9, softmax)
         ↓
Output: 9 class probabilities
```

**Total Parameters:** 28,745 (lightweight!)

---

### Slide 5: Design Principles

**Why This Architecture Works:**

✅ **Progressive Complexity**
- Filters: 16 → 32 → 64
- Learn simple edges → complex patterns

✅ **Heavy Regularization**
- Dropout: 0.3 → 0.5 (prevents overfitting)
- L2 regularization: 0.01
- Batch normalization at every layer

✅ **Matched Capacity**
- Small model for small dataset
- Large models overfit (tested 176K params = 20% accuracy!)

✅ **Efficient Design**
- Global average pooling reduces parameters
- Only 28K params vs 176K+ in large models

---

### Slide 6: Training Configuration

**Hyperparameters:**

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0001 (1e-4) |
| Batch Size | 16 |
| Epochs | 70 |
| Loss | Categorical Cross-Entropy |
| L2 Regularization | 0.01 |

**Training Strategies:**
- ⚡ Early Stopping (patience: 50 epochs)
- 📉 Learning Rate Reduction (0.5× on plateau, patience: 15)
- 💾 Restore best model weights

**Data Split:** 60% train / 20% validation / 20% test

**Training Time:** ~3-4 minutes on CPU (no GPU needed!)

---

### Slide 7: Results - Strong Performance! 🎉

**Overall Accuracy:**

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **89.04%** |
| Test Loss | 0.5612 |
| Test Samples | 1,150 |

**Top Performing Species:**

| Species | F1-Score |
|---------|----------|
| Wood Warbler | 1.00 (Perfect!) |
| Common Pheasant | 0.98 |
| Willow Warbler | 0.97 |
| Common Redstart | 0.95 |

**Model Performance:**
- Macro Average: 0.87 F1-score
- Weighted Average: 0.90 F1-score
- Best validation: 89.13% at epoch 59

**Visual:** Show training curves and confusion matrix

---

### Slide 8: Ablation Studies

**Impact of Data Augmentation:**

| Augmentation | Test Accuracy |
|--------------|---------------|
| None | ~43% (severe overfit!) |
| 6x Augmentation | **89.04%** ✅ |

**Impact of Model Complexity:**

| Model | Parameters | Test Accuracy |
|-------|------------|---------------|
| Large CNN | 176K | ~20% (overfit!) |
| **Simple CNN** | **28K** | **89.04%** ✅ |
| SVM + MFCC | - | ~65% |

**Key Insights:**
- Augmentation is CRITICAL for limited data (46% improvement!)
- Simpler models outperform complex ones
- Match model capacity to dataset size

---

## AKASH'S SECTION (Slides 9-15)

---

### Slide 9: From Audio to Spectrograms

**What is a Spectrogram?**
- Visual representation of sound
- X-axis: Time | Y-axis: Frequency | Color: Amplitude

**Why Mel Spectrograms?**
- Models human auditory perception
- Emphasizes bird vocalization range (1-8 kHz)
- Perfect input for CNNs (treat as images)

**Our Configuration:**
- 64 mel frequency bands
- 64 time frames
- Output: 64×64 grayscale images

**Visual:** Show audio waveform → mel spectrogram transformation

---

### Slide 10: Preprocessing Pipeline

**Step-by-Step Audio Processing:**

**1. Load & Normalize**
- Librosa at 22,050 Hz sample rate
- Normalize amplitude to [-1, 1]

**2. Remove Silence**
- 20 dB threshold filtering
- Focus on actual bird vocalizations

**3. Extract Frames**
- 1-second windows (22,050 samples)
- 50% overlap (11,025 hop length)
- 30-sec recording → ~59 frames

**4. Mel Spectrogram Generation**
- 64 mel bands, 1-8 kHz range
- Power to dB conversion
- Normalize: zero mean, unit variance

---

### Slide 11: Data Augmentation Strategy

**The Challenge:** Only 27 recordings → Need more data!

**6x Augmentation Techniques:**

1. ⏱️ **Time Shift** (±10 frames)
   - Simulates timing variation in song onset

2. 🎵 **Frequency Shift** (±3 bins)
   - Simulates pitch variation

3. 🔊 **Gaussian Noise** (σ=0.1)
   - Simulates environmental background noise

4. 🚫 **Time Masking** (10 frames)
   - SpecAugment technique, forces context learning

5. 🚫 **Frequency Masking** (5 bins)
   - Prevents over-reliance on specific frequencies

6. 🔄 **Combined Shifts**
   - Time + frequency transformation

**Result:** 27 recordings → 5,748 diverse training samples

---

### Slide 12: Why It Worked - Success Factors

**Key Technical Elements:**

🎵 **1. Mel Spectrograms**
- Perceptually-relevant audio features
- Bird-specific frequency filtering (1-8 kHz)

📊 **2. Extensive Augmentation**
- 6x expansion with realistic variations
- Prevents memorization, enables learning
- 46% accuracy improvement vs no augmentation

🧠 **3. Right-Sized Model**
- 28K parameters matched to data size
- Not too big (overfit), not too small (underfit)

🛡️ **4. Heavy Regularization**
- Multi-level: Dropout + L2 + BatchNorm
- Critical for small dataset generalization

📉 **5. Stable Training**
- Adam optimizer (LR=1e-4)
- Steady convergence without learning rate reduction

---

### Slide 13: Per-Class Performance Analysis

**Classification Report Highlights:**

| Species | Precision | Recall | Insight |
|---------|-----------|--------|---------|
| Wood Warbler | 1.00 | 1.00 | Perfect! 🌟 |
| Willow Warbler | 0.99 | 0.95 | Excellent |
| Common Redstart | 0.98 | 0.93 | Strong |
| Eurasian Magpie | 0.55 | 0.99 | High recall, lower precision |
| Common Chiffchaff | 1.00 | 0.65 | Perfect precision, moderate recall |

**Observations:**
- 3 species with F1-score ≥ 0.95
- Wood Warbler: Perfectly classified (100%)
- Some precision-recall tradeoffs exist
- Overall balanced: Macro avg F1 = 0.87

---

### Slide 14: Limitations & Future Work

**Current Limitations:**

⚠️ **Limited Scale**
- Only 9 species (vs. 1000+ in real-world)
- Only 27 original recordings
- Class imbalance in test set (29-357 samples)

⚠️ **Single-Label Only**
- Can't handle multiple birds simultaneously
- Real forests have chorus of species

⚠️ **Precision-Recall Tradeoffs**
- Some species have imbalanced metrics
- Eurasian Magpie: 99% recall but 55% precision

**Future Directions:**

🚀 **Scale to More Species**
- Use BirdCLEF dataset (1000+ species)
- Collect 50-100 recordings per species

🤖 **Advanced Techniques**
- Transfer learning (PANNs, VGGish)
- Multi-label classification
- Focal loss for class imbalance

📱 **Real-World Deployment**
- Mobile app for citizen scientists
- Real-time inference on edge devices
- Integration with conservation databases

---

### Slide 15: Conclusion & Q&A

**Project Summary:**

✨ **Achievement:** 89.04% accuracy on bird song classification

🔑 **Key Innovations:**
- Lightweight CNN (28K params) with heavy regularization
- 6x data augmentation strategy (46% accuracy gain)
- Mel spectrograms optimized for bird vocalizations

📊 **Best Results:**
- Wood Warbler: 100% F1-score
- Willow Warbler: 97% F1-score
- Weighted average: 90% F1-score

🌍 **Impact:**
- Enables automated biodiversity monitoring
- Democratizes ecological research
- Scalable to thousands of species

**Technical Contributions:**
- **Rohan:** CNN architecture, training pipeline, evaluation
- **Akash:** Preprocessing, augmentation, documentation

---

**Thank You! Questions?**

**Contact:**
- Rohan Verma: verma.roha@northeastern.edu
- Akash Chandru C T: chandrasekharantha.a@northeastern.edu