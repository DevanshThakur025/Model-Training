# Fashion-MNIST Classifier with HOG & LBP

A machine learning image classification model trained on the Fashion-MNIST dataset. It uses a combination of Histogram of Oriented Gradients (HOG) and Local Binary Patterns (LBP) to extract shape and texture features, which are then classified using an optimized Support Vector Machine (SVM).

## Features

* **Advanced Feature Extraction:** Combines HOG (for structural shape) and LBP (for fabric texture) to maximize accuracy beyond standard pixel-based classification.
* **Hyperparameter Optimization:** Utilizes `GridSearchCV` to systematically find the best `C` parameter for the Linear SVC.
* **Custom Image Inference:** Includes a pipeline to preprocess, feature-extract, and classify user-provided images of real clothing.
* **Memory Efficient:** Optimized worker processing to prevent memory overflow during the grid search training phase.

## Tech Stack

* Python
* scikit-learn
* scikit-image
* OpenCV
* NumPy
* Matplotlib

## Installation

Install the required dependencies using pip:

```bash
pip install scikit-learn scikit-image matplotlib numpy opencv-python
