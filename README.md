# Image CNN Classifier

A Convolutional Neural Network (CNN) for image classification using the CIFAR-10 dataset. This project demonstrates building, training, and deploying a deep learning model that can automatically classify images into 10 categories: Plane, Car, Bird, Cat, Deer, Dog, Frog, Horse, Ship, and Truck.

## Project Overview

This is a beginner-friendly project that implements a complete machine learning pipeline:

- **Data Preparation** - Loading and normalizing image data from CIFAR-10
- **Model Building** - Constructing a CNN architecture with convolutional and pooling layers
- **Model Training** - Training the network on image data (20,000 training samples)
- **Model Evaluation** - Testing accuracy and performance on unseen images
- **Image Inference** - Using the trained model to classify new images

The CIFAR-10 dataset contains 60,000 tiny 32x32 pixel colored images across 10 classes. This project trains on a subset of 20,000 images for faster training while maintaining reasonable accuracy (~65-70%).

## What is CNN?

A **Convolutional Neural Network (CNN)** is a deep learning model specially designed for processing images. It works by automatically learning features (like edges, textures, shapes) from raw pixel data without manual feature engineering.

### How it Works:

1. **Convolutional Layers** - Uses filters to detect patterns and features in the image (edges, corners, textures)
2. **Pooling Layers** - Reduces image size while keeping important information, making computation faster
3. **Flatten Layer** - Converts 2D data into 1D for the neural network
4. **Dense Layers** - Fully connected layers that classify the image into 10 categories

### Model Architecture Used:

```
Input Image (32x32x3)
    ↓
Conv2D (32 filters) → ReLU → MaxPooling
    ↓
Conv2D (64 filters) → ReLU → MaxPooling
    ↓
Conv2D (64 filters) → ReLU
    ↓
Flatten
    ↓
Dense (64 units) → ReLU
    ↓
Dense (10 units) → Softmax
    ↓
Output (10 classes)
```

## Installation

1. Create a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

**Train the model from scratch:**

```bash
python model_trainer.py
```

This will download CIFAR-10 dataset, visualize samples, train for 10 epochs, and save the model.

**Classify your own images:**

```bash
python main.py
```

Place your image file (horse.png, car.png, etc.) in the project directory and run this script.

## Files Description

- **main.py** - Inference script that loads the trained model and classifies input images
- **model_trainer.py** - Training script that builds and trains the CNN model on CIFAR-10
- **image_classifier.keras** - Pre-trained model weights (ready-to-use)
- **requirements.txt** - Python package dependencies
- **Sample Images** - car.png, deer.png, horse.png, plane.png for testing

## Requirements

- **TensorFlow** - Deep learning framework
- **OpenCV** - Image processing and manipulation
- **NumPy** - Numerical computations
- **Matplotlib** - Data visualization
