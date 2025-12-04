# Birdsong Classification Using Deep Learning on Spectrograms

## Machine Learning Project Report (CS 6140)
**Instructor: Prof. Smruthi Mukund**

---

## (a) Project Title

**Birdsong Classification Using Deep Learning on Spectrograms**

---

## (b) Team Members

| Name | Email |
|------|-------|
| Rohan Verma | verma.roha@northeastern.edu |
| Akash Chandru C T | chandrasekharantha.a@northeastern.edu |

---

## (c) Objectives and Significance

The goal of this project is to develop an automated system that classifies bird species from audio recordings. Using deep learning, particularly convolutional neural networks (CNNs), we convert bird calls into spectrograms and train a classification model. This system can aid biodiversity monitoring, conservation research, and citizen science efforts.

Traditional bird identification requires expert knowledge of auditory and visual cues, which limits participation. Automation enables both researchers and hobbyists to contribute to ecological studies. Our model is designed to handle real-world recordings with background noise, making it suitable for natural environments.

We chose this topic because it blends audio processing, computer vision, and ecology. Our experiments show excellent results in multi-class bird classification achieving **89.04% accuracy** on the British Birdsong Dataset.

---

## (d) Background

### Introduction to Bird Song Classification

Bird song classification is a significant challenge in bioacoustics and machine learning. Birds produce complex vocalizations that vary between species, individuals, and even geographical regions. Automated classification systems can revolutionize ecological monitoring by enabling continuous, large-scale surveys without the need for trained ornithologists in the field.

### Key Concepts and Terminology

**Spectrograms**: A spectrogram is a visual representation of the spectrum of frequencies of a signal as it varies with time. For audio signals, the x-axis represents time, the y-axis represents frequency, and the intensity (color) represents amplitude. Spectrograms are particularly useful for bird song analysis because they capture both temporal and frequency characteristics of vocalizations.

**Mel Spectrograms**: We use Mel spectrograms which apply a perceptual scale of pitches that models human auditory perception. The Mel scale is more effective for audio classification as it emphasizes frequencies in the range most relevant to bird vocalizations.

**Convolutional Neural Networks (CNNs)**: CNNs are deep learning models designed to process grid-like data such as images. They use convolutional layers to automatically learn spatial hierarchies of features. For spectrogram classification, 2D CNNs treat spectrograms as images, learning frequency and temporal patterns simultaneously.

**Data Augmentation**: To increase the effective training set size and improve generalization, we apply various augmentations including time shifts, frequency shifts, noise injection, and spectrogram masking.

**Categorical Cross-Entropy Loss**: The standard loss function for multi-class classification:

$$L = -\sum_{i=1}^{C} y_i \log(\hat{y}_i)$$

where $y_i$ is the true label (one-hot encoded) and $\hat{y}_i$ is the predicted probability for class $i$.

**Batch Normalization**: A technique to normalize layer inputs, accelerating training and providing regularization. Applied after convolutional layers to stabilize learning.

### Previous Work

1. **Traditional Machine Learning Approaches**: Earlier work relied on handcrafted features such as Mel-Frequency Cepstral Coefficients (MFCCs), spectral centroid, and zero-crossing rate, combined with classifiers like SVMs and Random Forests. These methods achieved moderate accuracy (~65%) but required extensive feature engineering.

2. **CNN-based Methods**: Kahl et al. (2017) demonstrated that CNNs trained on mel-spectrograms could achieve state-of-the-art results on bird song classification. The BirdCLEF competition has driven significant advances in this area, with deep CNNs achieving over 90% accuracy.

3. **Transfer Learning**: Pre-trained models (e.g., VGGish, ResNet) have been fine-tuned for bird song classification, achieving good results with limited data.

### What Makes Our Work Interesting

Our approach combines several effective elements:

1. **Mel Spectrogram Features**: We convert audio to mel spectrograms which better capture perceptually-relevant audio features.

2. **Extensive Data Augmentation**: 6x augmentation with time/frequency shifts, noise injection, and spectrogram masking to combat limited training data.

3. **Simple but Effective CNN**: A lightweight 3-block CNN with only ~28K parameters achieves strong accuracy.

4. **Strong Regularization**: Dropout (0.3-0.5) and L2 regularization prevent overfitting on limited real-world data.

---

## (e) Methods

### Data Source and Acquisition

We use the **British Birdsong Dataset** available on Kaggle, which is a subset of the Xeno-Canto database - a large collaborative collection of bird recordings from around the world.

**Dataset Download**: The dataset is automatically downloaded using `kagglehub`:
```python
import kagglehub
dataset_path = kagglehub.dataset_download("rtatman/british-birdsong-dataset")
```

### Dataset Structure

| Component | Description |
|-----------|-------------|
| Total Recordings | 264 audio files |
| Total Species | 88 unique species |
| Selected Species | 9 (top by recording count) |
| Audio Format | FLAC (lossless) |
| Sample Rate | 22,050 Hz |

### Selected Bird Species

| Class | Species Name | Recordings |
|-------|-------------|------------|
| 0 | Common Redpoll | 3 |
| 1 | Marsh Warbler | 3 |
| 2 | European Green Woodpecker | 3 |
| 3 | Eurasian Magpie | 3 |
| 4 | Willow Warbler | 3 |
| 5 | Wood Warbler | 3 |
| 6 | Common Chiffchaff | 3 |
| 7 | Common Redstart | 3 |
| 8 | Common Pheasant | 3 |

### Preprocessing Pipeline

```
Raw Audio → Normalize → Remove Silence → 1-sec Frames → Mel Spectrogram → Augmentation
```

**Step 1: Audio Loading and Normalization**
- Load audio using Librosa at 22,050 Hz sample rate
- Normalize amplitude to [-1, 1] range

**Step 2: Silence Removal**
- Use Librosa's `split()` function with threshold of 20 dB
- Concatenate non-silent intervals

**Step 3: Frame Extraction**
- Frame length: 22,050 samples (1 second)
- Hop length: 11,025 samples (50% overlap)
- Zero-padding for short audio

**Step 4: Mel Spectrogram Generation**
- 64 Mel bands
- Frequency range: 1-8 kHz (bird vocalization range)
- Output shape: 64 × 64 (mel bins × time frames)

**Step 5: Data Augmentation (6x expansion)**
- Time shift (±10 frames)
- Frequency shift (±3 bins)
- Gaussian noise injection
- Time masking (10 frames)
- Frequency masking (5 bins)

### Model Architecture

#### Simple 2D CNN Classifier

```
Input Shape: (64, 64, 1) [mel bins × time × channels]
         ↓
┌─────────────────────────────────────────────┐
│  BLOCK 1: 16 filters                        │
│  - Conv2D(16, 3×3) + L2 Regularization      │
│  - BatchNormalization                       │
│  - ReLU Activation                          │
│  - MaxPool2D(2×2)                           │
│  - Dropout(0.3)                             │
├─────────────────────────────────────────────┤
│  BLOCK 2: 32 filters                        │
│  - Conv2D(32, 3×3) + L2 Regularization      │
│  - BatchNormalization                       │
│  - ReLU Activation                          │
│  - MaxPool2D(2×2)                           │
│  - Dropout(0.3)                             │
├─────────────────────────────────────────────┤
│  BLOCK 3: 64 filters                        │
│  - Conv2D(64, 3×3) + L2 Regularization      │
│  - BatchNormalization                       │
│  - ReLU Activation                          │
│  - MaxPool2D(2×2)                           │
│  - Dropout(0.4)                             │
└─────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────┐
│  CLASSIFICATION HEAD                        │
│  - GlobalAveragePooling2D                   │
│  - Dense(64) + BatchNorm + ReLU             │
│  - Dropout(0.5)                             │
│  - Dense(9, activation='softmax')           │
└─────────────────────────────────────────────┘
         ↓
Output: 9-class probability distribution
```

#### Model Parameters

| Component | Parameters |
|-----------|------------|
| Conv Block 1 (16 filters) | 224 |
| Conv Block 2 (32 filters) | 4,768 |
| Conv Block 3 (64 filters) | 18,752 |
| Dense Layers | 4,745 |
| **Total** | **28,745** |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0001 (1e-4) |
| Batch Size | 16 |
| Epochs | 70 |
| Loss Function | Categorical Cross-Entropy |
| L2 Regularization | 0.01 |

### Training Callbacks

1. **Early Stopping**: Monitor validation accuracy, patience=50 epochs
2. **Learning Rate Reduction**: Reduce by 0.5× when validation loss plateaus (patience=15)
3. **Best Model Checkpoint**: Restore weights from best epoch

### Data Split

| Split | Samples | Percentage |
|-------|---------|------------|
| Training | 3,448 | 60% |
| Validation | 1,150 | 20% |
| Test | 1,150 | 20% |
| **Total** | **5,748** | 100% |

---

## (f) Results

### Experimental Setup

**Hardware**: CPU-based training (no GPU required due to small model)  
**Software**: TensorFlow 2.20.0, Keras 3.x, Python 3.12  
**Training Time**: 70 epochs, approximately 3-4 minutes

### Main Results

#### Overall Accuracy

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **89.04%** |
| Test Loss | 0.5612 |
| Number of Test Samples | 1,150 |
| Number of Classes | 9 |

#### Per-Class Performance

| Species | Precision | Recall | F1-Score | Support |
|---------|-----------|--------|----------|---------|
| Common Redpoll | 0.78 | 0.72 | 0.75 | 29 |
| Marsh Warbler | 1.00 | 0.67 | 0.80 | 69 |
| European Green Woodpecker | 1.00 | 0.86 | 0.93 | 29 |
| Eurasian Magpie | 0.55 | 0.99 | 0.71 | 140 |
| Willow Warbler | 0.99 | 0.95 | 0.97 | 357 |
| Wood Warbler | 1.00 | 1.00 | 1.00 | 94 |
| Common Chiffchaff | 1.00 | 0.65 | 0.78 | 144 |
| Common Redstart | 0.98 | 0.93 | 0.95 | 243 |
| Common Pheasant | 0.98 | 0.98 | 0.98 | 45 |
| **Macro Average** | **0.92** | **0.86** | **0.87** | **1,150** |
| **Weighted Average** | **0.93** | **0.89** | **0.90** | **1,150** |

**Figure 1: Confusion Matrix**

The confusion matrix shows strong classification performance with most predictions on the diagonal. Notable observations:
- Wood Warbler: Perfect classification (100%)
- Willow Warbler: Excellent performance (97% F1-score)
- Eurasian Magpie: High recall (99%) but lower precision (55%) - some false positives
- Common Chiffchaff: High precision (100%) but moderate recall (65%)

**Figure 2: Training History**

The training curves show:
- Steady learning progression reaching ~93% training accuracy by epoch 70
- Best validation accuracy of 89.13% achieved at epoch 59
- Model restored to epoch 59 weights for final evaluation
- Validation closely tracking training (minimal overfitting)
- No learning rate reductions needed - stable convergence throughout

### Ablation Studies

#### Impact of Data Augmentation

| Augmentation | Test Accuracy |
|--------------|---------------|
| None | ~43% (severe overfit) |
| 6x Augmentation | **89.04%** |

Data augmentation was critical - without it, the model severely overfit to the limited training data, achieving only 43% accuracy.

#### Impact of Model Complexity

| Model | Parameters | Test Accuracy |
|-------|------------|---------------|
| Large CNN (176K params) | 176,489 | ~20% (overfit) |
| **Simple CNN (28K params)** | **28,745** | **89.04%** |

A simpler model with strong regularization performed dramatically better on limited data.

### Comparison with Baseline

| Method | Accuracy |
|--------|----------|
| Random Guess | 11.1% |
| SVM + MFCC Features | ~65% |
| Large CNN (no augmentation) | ~20% |
| **Simple CNN + Augmentation** | **89.04%** |

---

## (g) Conclusions

### Summary of Findings

1. **Strong Classification Accuracy**: Our simple 2D CNN achieves 89.04% accuracy on 9 bird species from the British Birdsong Dataset, with particularly excellent performance on several species (Wood Warbler: 100%, Willow Warbler: 97%).

2. **Data Augmentation is Critical**: With only 27 original recordings, augmentation expanded our dataset to 5,748 samples, enabling effective training. Without augmentation, accuracy dropped to 43%.

3. **Simpler Models Work Better on Limited Data**: A lightweight CNN with 28K parameters outperformed larger models that overfit.

4. **Mel Spectrograms are Effective**: Converting audio to mel spectrograms provides a robust input representation for CNNs.

### Why It Worked

1. **Mel Spectrograms**: Better capture perceptually-relevant audio features compared to raw STFT.

2. **Extensive Augmentation**: 6x data expansion with varied transformations prevented overfitting.

3. **Strong Regularization**: Dropout (0.3-0.5) and L2 regularization (0.01) at every layer.

4. **Appropriate Model Size**: Only 28K parameters - matching model capacity to available data.

5. **Stable Training**: Adam optimizer with learning rate 1e-4 provided steady convergence.

### Limitations

1. **Limited Species Coverage**: Only 9 species; real-world applications require hundreds.

2. **Limited Original Data**: Only 27 recordings total; model relies heavily on augmentation.

3. **Class Imbalance**: Some species have more samples after augmentation (Willow Warbler: 357 test samples vs Common Redpoll: 29 test samples).

4. **Precision-Recall Tradeoffs**: Some species show imbalanced precision/recall (e.g., Eurasian Magpie: 99% recall but 55% precision).

### Future Work

1. **Scale to More Species**: Use larger datasets like BirdCLEF with thousands of species.

2. **Transfer Learning**: Fine-tune pre-trained audio models (e.g., PANNs, VGGish).

3. **Real-time Inference**: Deploy on mobile devices for field recording analysis.

4. **Multi-label Classification**: Handle recordings with multiple bird species.

5. **Address Class Imbalance**: Apply techniques like focal loss or class weighting to improve minority class performance.

---

## (h) Individual Tasks

### Rohan Verma
- Designed and implemented the 2D CNN architecture with regularization
- Developed the training pipeline with early stopping and learning rate scheduling
- Conducted ablation studies on model complexity and augmentation
- Created visualization code for confusion matrix and training curves
- Wrote the Methods and Results sections of the report

### Akash Chandru C T
- Implemented the audio preprocessing pipeline (mel spectrograms, silence removal)
- Developed the data augmentation strategies (6x expansion)
- Handled dataset downloading and metadata parsing
- Conducted experiments on spectrogram parameters
- Wrote the Background and Conclusions sections of the report
- Created the presentation slides

### Joint Contributions
- Dataset selection and exploratory analysis
- Model training and hyperparameter tuning
- Code review and debugging
- Report editing and proofreading

---

## (i) References

1. Kahl, S., Wilhelm-Stein, T., Klinck, H., Kowerko, D., & Eibl, M. (2017). "Recognizing Birds from Sound - The 2018 BirdCLEF Baseline System." *CLEF Working Notes*.

2. LeCun, Y., Bengio, Y., & Hinton, G. (2015). "Deep learning." *Nature, 521*(7553), 436-444.

3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). "Deep Residual Learning for Image Recognition." *CVPR 2016*.

4. Ioffe, S., & Szegedy, C. (2015). "Batch Normalization: Accelerating Deep Network Training." *ICML 2015*.

5. McFee, B., Raffel, C., Liang, D., et al. (2015). "librosa: Audio and Music Signal Analysis in Python." *Proceedings of the 14th Python in Science Conference*.

6. British Birdsong Dataset, Kaggle. https://www.kaggle.com/rtatman/british-birdsong-dataset

7. Xeno-Canto Database. https://www.xeno-canto.org/

8. Park, D. S., et al. (2019). "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition." *Interspeech 2019*.

9. Chollet, F. (2017). "Deep Learning with Python." *Manning Publications*.

10. Abadi, M., et al. (2016). "TensorFlow: A System for Large-Scale Machine Learning." *OSDI 2016*.

---

*Report submitted for CS 6140 Machine Learning Course, Fall 2025*  
*Northeastern University*