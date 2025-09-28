# Content-Based Image Retrieval (CBIR)

This project is a small **learning project** I built to understand and experiment with different **image indexing and retrieval algorithms**.
It provides a simple graphical interface (Tkinter) to test how different feature extraction methods work when searching for similar images in a dataset.

---

## 🎯 Purpose

The main goal of this project is **educational**:

* To explore how different image descriptors represent visual content
* To see how retrieval results differ when using **color, texture, or deep features**
* To gain hands-on experience combining **traditional computer vision** with **deep learning models**

---

## 🛠 Methods Implemented

### 1. **VGG16 Deep Features**

* Uses a pre-trained **VGG16 model** with ImageNet weights.
* Extracts features from the **fully connected layer (fc1)**.
* Images are compared using **Euclidean distance** between feature vectors.
* Captures **high-level semantic content** such as shapes and objects.

---

### 2. **Color Histograms (RGB)**

* Builds a **3D histogram** over the Red, Green, and Blue channels.
* Represents how colors are distributed across the image.
* Similarity is computed using **Euclidean distance**.
* Captures **color composition** but ignores spatial structure.

---

### 3. **Gray-Level Histograms**

* Converts the image to **grayscale**.
* Computes a **256-bin histogram** of pixel intensities.
* Similarity is based on **Euclidean distance**.
* Captures overall **brightness and texture variation**.

---

### 4. **GLCM Correlation (Texture)**

* Uses the **Gray-Level Co-Occurrence Matrix (GLCM)** to describe texture.
* Extracts the **correlation property** at distance = 5 and angle = 0.
* Images are compared by the **absolute difference** of their correlation values.
* Captures **structural patterns** and textures.

---

## 📊 How It Works

1. Select a **model/descriptor** from the GUI (`vgg16`, `histogramme`, `graycomatrix`, `corrélogramme`)
2. Choose a folder with images to **index**
3. Choose a **query image**
4. The system retrieves the **top 5 most similar images**, displaying their filenames and similarity scores

---

## 🔮 Future Improvements

* Display retrieved images **directly in the GUI** instead of only filenames
* Add support for **ResNet, EfficientNet, or MobileNet** to compare results with VGG16
* Explore **SIFT, SURF, or ORB descriptors** for local feature matching
* Experiment with **cosine similarity** or **Chi-square distance** instead of Euclidean
* Build a **hybrid system** combining color, texture, and deep features

