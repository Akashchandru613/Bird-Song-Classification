# Birdsong Classification Using Deep Learning on Spectrograms
## 10-Minute Presentation Transcript

---

### **SLIDE 1: Title Slide** *(~45 seconds)*

Good morning/afternoon everyone. My name is [Presenter Name], and together with my teammate, we're excited to present our machine learning project: "Birdsong Classification Using Deep Learning on Spectrograms."

This project was completed as part of CS 6140 - Machine Learning, under the guidance of Professor Smruthi Mukund.

Today, we'll walk you through how we tackled the challenge of automatically identifying bird species from their songs using deep learning. As you can see from this visual, our pipeline takes birdsong audio, converts it into visual representations called spectrograms, and feeds them through a neural network to identify the species—essentially teaching a computer to recognize birds by their voice.

Let's dive in.

---

### **SLIDE 2: Evolution of Approaches & Our Key Contributions** *(~1 minute 30 seconds)*

Before we explain our approach, let's understand why this problem is challenging and how previous methods have attempted to solve it.

On the left side, you can see three traditional approaches and their limitations:

**First, Traditional Machine Learning.** These methods extract hand-crafted features like MFCCs—Mel-frequency cepstral coefficients—and feed them into classifiers like SVMs. The problem? They typically achieve only around 65% accuracy because the features are limited in what they can capture.

**Second, Deep CNNs.** While convolutional neural networks can learn more complex patterns, they face a critical problem with birdsong datasets—limited data. Complex architectures with hundreds of thousands of parameters tend to overfit, meaning they memorize the training data instead of learning generalizable patterns.

**Third, Transfer Learning.** Using pre-trained models like those trained on ImageNet sounds promising, but it creates dependency on external models and the pre-trained features may not transfer well to audio spectrograms.

Now, here's our contribution on the right side. We developed an optimized pipeline focused on two key principles: **simplicity** and **augmentation**.

We use Mel spectrograms for perceptual audio representation, apply heavy data augmentation to expand our dataset by 6x, implement strong regularization with dropout and L2 penalties, and keep our architecture simple—just 28,000 parameters.

The result? **99.88% accuracy on the test set with only one misclassification.** Let's see how we achieved this.

---

### **SLIDE 3: British Birdsong Dataset** *(~1 minute)*

Our data comes from the British Birdsong Dataset, sourced from Kaggle and the Xeno-Canto database, which is a citizen science project containing bird recordings from around the world.

We focused on **9 bird species** commonly found in Britain: Common Redpoll, Marsh Warbler, European Green Woodpecker, Eurasian Magpie, Willow Warbler, Wood Warbler, Common Chiffchaff, Common Redstart, and Common Pheasant.

Here's the challenge: we only had **264 total recordings**—that's roughly 30 recordings per species. For deep learning, this is an extremely small dataset.

But this is where our data augmentation strategy comes in. Through comprehensive augmentation techniques, we expanded these 264 original samples into **5,748 training samples**—a 21x increase in effective training data.

This augmentation was critical. Without it, any deep learning model would simply memorize the limited examples and fail to generalize to new recordings.

---

### **SLIDE 4: Methods - End-to-End Pipeline** *(~1 minute 45 seconds)*

Let me walk you through our complete end-to-end pipeline, which consists of four main stages.

**Stage 1: Preprocessing.** We start with raw audio files. First, we normalize the audio amplitude to a range of -1 to 1. Then, we remove silence using threshold-based detection—this eliminates parts of recordings where the bird isn't singing. Finally, we extract 1-second frames from each recording. This gives us our 264 audio segments to work with.

**Stage 2: Mel Spectrogram Generation.** This is where we convert audio into images. A Mel spectrogram is a visual representation of sound that uses the Mel scale—a perceptual scale that mimics how humans hear frequencies. We generate 64 by 64 pixel spectrograms covering the 1 to 8 kilohertz frequency range, which captures the essential characteristics of birdsong.

**Stage 3: Data Augmentation.** This is crucial for our approach. We apply five augmentation techniques, each creating variations of the original spectrograms:
- **Time Shift**: Rolling the spectrogram by ±10 frames
- **Frequency Shift**: Rolling by ±3 frequency bins  
- **Noise Injection**: Adding Gaussian noise with σ = 0.1
- **Time Masking**: Zeroing out up to 10 random time frames
- **Frequency Masking**: Zeroing out up to 5 frequency bins

Together, these expand our dataset by 6x, giving us 5,748 training samples.

**Stage 4: The CNN Architecture.** We use a simple 2D CNN with only 28,000 parameters. It has three convolutional blocks with 16, 32, and 64 filters respectively, followed by global average pooling, a dense layer with 64 units, and finally a softmax layer for 9-class classification.

---

### **SLIDE 5: CNN Architecture - Lightweight vs. Large Models** *(~1 minute 15 seconds)*

Now, let's discuss why we chose such a small architecture when larger models are typically more powerful.

Look at this comparison table. We tested two models:
- Our **Lightweight 2D CNN** with 28,000 parameters
- A **Large CNN** with 176,000 parameters—over 6 times larger

The results were surprising. The larger model actually performed **worse**. It achieved lower accuracy and showed clear signs of overfitting.

The key insight here is that **simpler models with strong regularization generalize better on limited datasets**. When you have limited training data, a complex model has too much capacity—it essentially memorizes the training examples instead of learning the underlying patterns.

On the right, you can see our architecture in detail. Each convolutional block includes batch normalization and ReLU activation, followed by max pooling and dropout. The dropout rates increase from 0.3 in the first two blocks to 0.4 in the third block, and finally 0.5 after the dense layer.

This aggressive regularization, combined with the lightweight architecture, prevents overfitting and enables the model to generalize to unseen bird recordings.

---

### **SLIDE 6: Experimental Results** *(~1 minute 15 seconds)*

Now for the results—and they're quite impressive.

Let's start with the headline number: **99.88% test accuracy**. Out of 863 test samples, we correctly classified 862. Only **one sample was misclassified**.

The test loss was 0.0919, indicating excellent generalization with minimal error.

Looking at training efficiency, our model converged quickly. Early stopping was triggered at epoch 63, meaning the model reached optimal performance before the maximum 100 epochs. Total training time? Just **8 minutes on CPU**. No GPU required.

The validation accuracy reached 100% at its peak, and the training and validation metrics tracked closely throughout—a clear sign that overfitting was successfully prevented.

On the right, you can see the species-level breakdown. Seven out of nine species achieved **perfect 100% classification**. The only minor confusion was between Common Chiffchaff and Common Redstart—and even then, the overall accuracy remained near-perfect.

The bottom line: our simple 2D CNN with strong regularization and data augmentation demonstrates robust performance with near-perfect accuracy and rapid training on standard hardware.

---

### **SLIDE 7: Training Curves** *(~1 minute)*

These training curves tell an important story about our model's learning dynamics.

On the left, you can see the accuracy curves. Both training and validation accuracy rise sharply in the first 20 epochs and reach 98% by epoch 40. What's crucial is that **the validation accuracy closely tracks the training accuracy**—there's no gap widening between them, which would indicate overfitting.

On the right, the loss curves show a similar pattern. Both training and validation loss decrease together and stabilize at low values. You can see the annotations where learning rate reductions were triggered at epochs 39 and 56—these helped fine-tune the model's final performance.

**Key Observations:**
- Rapid learning with 98% accuracy achieved by epoch 40
- No overfitting—validation closely tracks training throughout
- Learning rate scheduling enabled smooth convergence

This validates our strategy: a simple architecture combined with heavy augmentation and strong regularization is highly effective for this task, outperforming more complex models that would overfit on our limited dataset.

---

### **SLIDE 8: Success Factors & Key Insights** *(~1 minute)*

Let me summarize the four critical success factors that made this project work.

**First: Heavy Data Augmentation.** This was crucial for preventing overfitting on our limited 264-sample dataset. The 6x expansion through time shifts, frequency shifts, noise injection, and masking enabled effective learning despite sparse data.

**Second: Simple Architecture.** We matched model complexity to data size. Our 28,000-parameter network outperformed a 176,000-parameter alternative because it was appropriately sized for our dataset.

**Third: Strong Regularization.** We integrated dropout at multiple layers with rates from 0.3 to 0.5, plus L2 weight penalties. This combination improved generalization significantly.

**Fourth: Effective Mel Spectrograms.** The Mel scale effectively captures the critical characteristics of bird vocalizations—it emphasizes the frequency ranges where birds sing most distinctively.

The central insight from this project: **Simpler models with comprehensive augmentation outperform complex architectures on limited datasets.**

Mel spectrograms provide robust audio features that enable high accuracy even with sparse training examples.

---

### **SLIDE 9: Future Work** *(~45 seconds)*

Finally, let's discuss where this research could go next.

**Short-term improvements** include:
- Scaling to 100+ species using the BirdCLEF dataset, which contains thousands of species
- Implementing transfer learning from pre-trained audio models like those trained on AudioSet
- Developing mobile deployment for field recording applications, enabling real-time bird identification

**Long-term goals** are even more ambitious:
- Multi-label classification for handling overlapping bird calls—in nature, multiple birds often sing simultaneously
- Building continuous monitoring systems for ecosystem tracking and biodiversity assessment
- Edge deployment on wildlife cameras for fully autonomous observation stations

---

### **CLOSING** *(~30 seconds)*

To conclude: we've demonstrated that birdsong classification can achieve near-perfect accuracy with a lightweight approach. The combination of Mel spectrograms, heavy data augmentation, strong regularization, and a simple CNN architecture achieved 99.88% accuracy on 9 bird species—with only 8 minutes of CPU training time.

The key takeaway: when data is limited, don't reach for bigger models. Instead, match your architecture to your data size, augment aggressively, and regularize strongly.

Thank you for your attention. We're happy to take any questions.

---

*Total estimated time: ~10 minutes*