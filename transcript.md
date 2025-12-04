# **10-Minute Transcript**

**Slide: Birdsong Classification Using Deep Learning on Spectrograms**

Hi everyone, today I’ll be presenting my project on *Birdsong Classification Using Deep Learning on Spectrograms*. The goal of this work is to build a lightweight but highly accurate model that can classify different bird species based purely on short audio clips. This type of system is incredibly important for biodiversity monitoring, conservation efforts, and even citizen–science applications.

---

## **Problem & Motivation**

Birdsong classification is surprisingly challenging. Birds often sound similar to one another, and they vocalize in noisy real-world environments — things like wind, insects, water, or human-generated noise. On top of that, labeled audio datasets are usually very small. In our case, the dataset began with only 27 usable recordings, which is far too small for most deep learning models.

Despite these challenges, automated birdsong classifiers can make a huge impact. They enable 24/7 monitoring across large ecosystems, they can detect the presence of endangered or invasive species, and they make ecological research much more scalable. So the core motivation of this project was: *can we build a robust deep learning model that works well even when labeled data is extremely limited?*

---

## **Background & Related Work**

Traditionally, audio classification relied on hand-crafted features such as MFCCs combined with classifiers like SVMs. These older approaches typically achieved around 60–65% accuracy, mainly because they couldn’t capture the richer time–frequency patterns in bird vocalizations.

Deep learning approaches, especially CNNs, improved accuracy significantly—but they come with a new challenge: overfitting. With small audio datasets, even medium-sized CNNs memorize the input very quickly.

Another approach is transfer learning, using large pre-trained audio models. But these require large compute budgets, and they may not generalize well to specialized datasets like bird vocalizations.

Our contribution was to take a very simple 2D CNN architecture and combine it with two key ideas:

1. **Heavy data augmentation** — expanding the dataset 6×.
2. **Strong regularization** — dropout, L2 penalties, and batch normalization.

We also used mel spectrograms as the input representation. These are essentially visualizations of sound on a perceptual frequency scale, and they work extremely well with CNNs.

---

## **Data & Preprocessing**

We used the *British Birdsong Dataset*, originally collected from Xeno-Canto and hosted on Kaggle. The full dataset contains 264 recordings spanning nine species: Common Redpoll, Marsh Warbler, European Green Woodpecker, Eurasian Magpie, Willow Warbler, Wood Warbler, Common Chiffchaff, Common Redstart, and Common Pheasant.

However, only 27 of these recordings were long and clean enough to use directly. That meant that without augmentation, the model would almost certainly overfit.

To solve this, we expanded the dataset to **5,748 training samples** using a combination of short-frame extraction and augmentation. Each raw recording was processed through an end-to-end pipeline including normalization, silence removal, and segmentation into 1-second frames.

From there, mel spectrograms were generated at 64×64 resolution, focusing on the 1–8 kHz band — the region where most bird vocalizations occur.

---

## **Audio Preprocessing & Augmentation**

A major part of this project was designing the augmentation pipeline. Since the dataset was so small, augmentation wasn’t just a performance booster—it was essential.

We applied five key augmentations:

1. **Time shifting** – simulates slight timing differences.
2. **Frequency shifting** – accounts for natural variation in pitch.
3. **Gaussian noise** – simulates environmental background noise.
4. **Time masking** – hides random time segments to prevent over-reliance on specific peaks.
5. **Frequency masking** – hides random frequency bands to force robustness.

Together, these augmentation techniques expanded the dataset from 27 recordings to over 5,700 samples, giving the model enough diversity to generalize well.

---

## **Methods & Architecture**

The model architecture was intentionally simple: a lightweight 2D CNN with about **28,000 parameters**. This is an order of magnitude smaller than typical CNN audio classifiers, which often exceed 150,000 parameters or more.

The architecture includes:

* Three convolutional blocks with 16, 32, and 64 filters.
* Batch normalization after each convolution to stabilize training.
* ReLU activations and max pooling.
* Dropout between 0.3 and 0.4 in each block.
* Global average pooling to reduce parameters.
* A dense layer with 64 units and 0.5 dropout.
* A final softmax layer for nine-class classification.

We emphasized strong regularization throughout the model to prevent overfitting. The key insight here was that simpler architectures paired with heavy augmentation can outperform deep networks when data is limited.

---

## **Experiments & Results**

Now let’s talk about performance. The final model achieved **99.88% test accuracy**, with only **one misclassification** out of 863 test samples.

The test loss was 0.0919, which indicates excellent generalization. Training required only 88 epochs, with early stopping activating at epoch 63. On a CPU, the entire training process took around eight minutes.

Seven of the nine bird species were classified perfectly. The only confusion was between Common Chiffchaff and Common Redstart, which is expected because their vocalizations share a similar harmonic structure.

We consider this an excellent outcome, especially given that the project began with only 27 recordings.

---

## **Training Process Analysis**

Looking at the training history, the model reached 98% accuracy by around epoch 40. Importantly, validation accuracy closely tracked training accuracy the entire time, which indicates that the model did not overfit.

We also used a learning rate scheduler, which reduced the learning rate at epochs 39 and 56. These two reductions allowed the model to fine-tune around small details and achieve its final performance.

The key result here is that the simple architecture plus augmentation strategy outperformed complex models—including a 176K-parameter CNN, which overfit almost immediately.

This reinforces the central lesson of this work: **model complexity must match data availability**.

---

## **Conclusions**

The project was successful due to a combination of factors:

1. **Heavy data augmentation** was essential for overcoming the extremely small dataset.
2. **Simple model architecture** prevented overfitting and reduced computation.
3. **Strong regularization** — dropout and L2 penalties — maintained generalization.
4. **Mel spectrograms** provided an effective and compact representation of bird vocalizations.

The main takeaway is that more complex models are not always better—especially in low-data settings. With the right preprocessing and augmentation strategy, a small CNN can perform at state-of-the-art levels on a challenging classification task.

---

## **Future Work**

There are several promising directions going forward:

**Short-term improvements**

* Scaling the project to 100+ species using the BirdCLEF dataset.
* Using transfer learning from large audio models like AudioSet embeddings.
* Deploying a lightweight version of the model to mobile apps for field use.

**Long-term extensions**

* Developing multi-label classification systems for overlapping bird calls.
* Building real-time monitoring platforms for long-term ecosystem tracking.
* Deploying the model on edge devices like wildlife cameras or autonomous recorders.

All of these can make the system more practical, scalable, and useful in real conservation applications.

---

**Closing**

That concludes my presentation. Thank you for listening — I’m happy to answer any questions.

