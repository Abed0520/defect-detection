# Defect Detection Computer Vision System

A convolutional neural network that detects defects in industrial casting parts from images. Built using TensorFlow and trained on a real-world manufacturing dataset.

## Problem

Manual visual inspection of manufactured parts is slow, inconsistent, and expensive. This project automates defect detection using a CNN that classifies casting parts as defective or non-defective from a single image, achieving 99.58% accuracy on unseen test data.

## Dataset

Download the dataset from https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product and place it in the data folder.

Size: 6,633 images across train, validation and test sets

Classes: def_front (defective), ok_front (non-defective)

Split: 5307 training, 1326 validation, 715 test

## Model Architecture

| Layer | Output Shape | Parameters |
|---|---|---|
| Conv2D (32 filters) | 126x126x32 | 320 |
| MaxPooling2D | 63x63x32 | 0 |
| Conv2D (64 filters) | 61x61x64 | 18,496 |
| MaxPooling2D | 30x30x64 | 0 |
| Conv2D (128 filters) | 28x28x128 | 73,856 |
| MaxPooling2D | 14x14x128 | 0 |
| Flatten | 25,088 | 0 |
| Dense (128) | 128 | 3,211,392 |
| Dropout (0.5) | 128 | 0 |
| Dense (1, sigmoid) | 1 | 129 |

Total parameters: 3,304,193

## Results

| Metric | Score |
|---|---|
| Test Accuracy | 99.58% |
| Test Loss | 0.0193 |
| Defects Correctly Caught | 450 / 453 |
| Good Parts Correctly Passed | 262 / 262 |
| False Negatives | 3 |
| False Positives | 0 |

The model missed only 3 defective parts out of 715 test images and produced zero false alarms.

## Key Insight

CNNs are the right tool for image classification. Unlike dense neural networks, convolutional layers detect patterns regardless of where they appear in the image, making them naturally suited for defect detection where cracks and chips can appear anywhere on a part.

## Tech Stack

Python, TensorFlow, Keras, NumPy, Matplotlib, scikit-learn

## How to Run

1. Clone the repo
2. Download the dataset from Kaggle and place it in the data folder following the structure casting_data/train and casting_data/test
3. Run pip install -r requirements.txt
4. Run notebooks in order: 01 through 04