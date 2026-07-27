import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern
from sklearn.datasets import fetch_openml
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, GridSearchCV
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

mnist = fetch_openml('Fashion-MNIST', version=1, as_frame=False, parser='auto')
X, y = mnist.data, mnist.target.astype(int)

X = X.reshape(-1, 28, 28)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000, random_state=42)

X_train = X_train / 255.0
X_test = X_test / 255.0

def extract_hog_lbp_features(images):
    combined_features = []
    for image in images:
        h_features = hog(image, pixels_per_cell=(4, 4), cells_per_block=(2, 2), visualize=False, channel_axis=None)
        
        image_uint8 = (image * 255).astype(np.uint8)
        lbp = local_binary_pattern(image_uint8, P=8, R=1, method='uniform')
        
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
        lbp_hist = lbp_hist.astype('float')
        lbp_hist /= (lbp_hist.sum() + 1e-6)
        
        features = np.hstack((h_features, lbp_hist))
        combined_features.append(features)
    return np.array(combined_features)

X_train_features = extract_hog_lbp_features(X_train)
X_test_features = extract_hog_lbp_features(X_test)

param_grid = {'C': [0.1, 1, 10]}
svm = LinearSVC(random_state=42, dual=False, max_iter=2000)
grid_search = GridSearchCV(svm, param_grid, cv=3, n_jobs=1)

grid_search.fit(X_train_features, y_train)

best_svm = grid_search.best_estimator_

print(f"Best parameters found: {grid_search.best_params_}")

train_accuracy = best_svm.score(X_train_features, y_train)
print(f"Training accuracy: {train_accuracy * 100:.2f}%")

test_accuracy = best_svm.score(X_test_features, y_test)
print(f"Testing accuracy: {test_accuracy * 100:.2f}%")

y_pred = best_svm.predict(X_test_features)

def predict_custom_image(image_path, model):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28, 28))
    img = cv2.bitwise_not(img)
    img = img / 255.0
    
    features = extract_hog_lbp_features([img])
    
    prediction = model.predict(features)
    return prediction[0]

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

def plot_output_images(images, true_labels, predicted_labels, class_names):
    fig, axes = plt.subplots(1, 10, figsize=(20, 3))
    for i in range(10):
        ax = axes[i]
        ax.imshow(images[i], cmap='gray')
        ax.set_title(f"True: {class_names[true_labels[i]]}\nPred: {class_names[predicted_labels[i]]}", fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

plot_output_images(X_test[:10], y_test[:10], y_pred[:10], class_names)
