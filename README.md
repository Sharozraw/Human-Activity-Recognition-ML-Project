# Human Activity Recognition using 1D Convolutional Neural Networks

## Overview

This project implements a **Human Activity Recognition (HAR) system** using a **1D Convolutional Neural Network (CNN)** trained on wearable sensor data. The model classifies six different physical activities based on time-series sensor inputs.

The goal of this project is to demonstrate how **deep learning techniques can effectively analyze sequential sensor data** and achieve high-accuracy activity classification.

This project achieved:

* **99.65% Test Accuracy**
* **0.9965 Weighted F1-Score**

The system processes raw sensor signals, performs preprocessing and window segmentation, and trains a CNN architecture designed for time-series classification.

---

# Activities Classified

The model predicts the following six human activities:

* Cycling
* Push-ups
* Running
* Squats
* Table Tennis
* Walking

---

# Project Pipeline

## 1. Data Preprocessing

Sensor datasets for each activity were loaded and cleaned before training.

Steps performed:

* Load CSV datasets for each activity
* Remove infinite values and missing entries
* Apply **z-score normalization**
* Combine all activities into a unified dataset

---

## 2. Sliding Window Segmentation

Time-series data is converted into training samples using a **sliding window technique**.

Parameters used:

| Parameter       | Value         |
| --------------- | ------------- |
| Window size (K) | 20 time steps |
| Step size       | 10            |

Each window represents a **short motion segment**, and the center timestamp determines the activity label.

---

## 3. Label Encoding

Activities were converted into numerical labels using **LabelEncoder** and then transformed into **one-hot encoded vectors** for training.

---

## 4. Dataset Splitting

The dataset was split into three subsets:

| Dataset    | Percentage |
| ---------- | ---------- |
| Training   | 68%        |
| Validation | 12%        |
| Testing    | 20%        |

Stratified splitting ensured **balanced class distributions**.

---

# Model Architecture

The system uses a **deep 1D CNN architecture** designed for sequential sensor data.

### Architecture

```
Input Shape: (20 timesteps, 15 features)

Conv1D (64 filters, kernel=5)
Batch Normalization
MaxPooling
Dropout (0.2)

Conv1D (128 filters, kernel=5)
Batch Normalization
MaxPooling
Dropout (0.3)

Conv1D (256 filters, kernel=3)
Batch Normalization
Global Average Pooling
Dropout (0.4)

Dense (128)
Dropout (0.3)

Output Layer (Softmax)
```

### Key Techniques Used

* **Batch Normalization** for training stability
* **Dropout Regularization** to prevent overfitting
* **Global Average Pooling** to reduce parameters
* **Early Stopping** to avoid unnecessary training epochs

---

# Training Configuration

| Parameter      | Value                    |
| -------------- | ------------------------ |
| Optimizer      | Adam                     |
| Batch Size     | 64                       |
| Epochs         | Up to 100                |
| Early Stopping | Patience = 10            |
| Loss Function  | Categorical Crossentropy |

---

# Model Performance

The trained CNN model achieved the following performance on the test dataset:

| Metric            | Score      |
| ----------------- | ---------- |
| Accuracy          | **99.65%** |
| Weighted F1 Score | **0.9965** |

Performance was evaluated using:

* Accuracy
* Weighted F1 Score
* Classification Report
* Confusion Matrix

---

# Confusion Matrix

A confusion matrix was generated to visualize classification performance across all activities.

This helps identify:

* Correct predictions
* Misclassifications between similar activities

---

# Technologies Used

* **Python**
* **TensorFlow / Keras**
* **Scikit-learn**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **Seaborn**
* **Google Colab**

---

# Model Artifacts

The following files are exported for deployment:

```
cnn_activity_model.keras
label_encoder.pkl
scaler.pkl
```

These files allow the trained model to be reused without retraining.

---

# Deployment Preparation

A deployment folder is generated containing:

```
huggingface_deployment/
│
├── cnn_activity_model.keras
├── label_encoder.pkl
└── scaler.pkl
```

This structure allows easy integration with **model serving platforms such as Hugging Face Spaces or APIs**.

---

# How to Run the Project

## 1 Install Dependencies

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

---

## 2 Run the Notebook

Open and execute:

```
Har_ML_5343.ipynb
```

Upload the activity datasets:

```
Cycling.csv
Pushup.csv
Run.csv
Squat.csv
Table Tenis.csv
Walk.csv
```

---

# Applications

Human Activity Recognition systems are widely used in:

* Wearable fitness devices
* Smart healthcare monitoring
* Rehabilitation systems
* Sports performance analytics
* Human-computer interaction

---

# Future Improvements

Possible extensions for this project include:

* Real-time activity recognition
* Mobile device deployment
* Transformer-based sequence models
* Larger multi-sensor datasets
* Edge AI optimization

---

# Author

**Razmik Sharoz**

Undergraduate in Computing / Machine Learning Enthusiast

If you found this project useful, feel free to ⭐ the repository.
