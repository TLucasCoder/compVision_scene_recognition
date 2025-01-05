import numpy as np
import cv2
import os
from sklearn.cluster import KMeans
from skimage.util import view_as_windows
from typing import Iterator
from sklearn.model_selection import cross_val_score
from sklearn import svm
import datetime
from sklearn.metrics import accuracy_score
from sklearn.multiclass import OneVsRestClassifier

epsilon = 1e-8 # Small float value to avoid division by zero
# Smaller image size for development (multiple of 8)
image_size = (256,256)
codebook = 500
histogram_norm = True

old_print = print

def print(*args, **kwargs):
  old_print(datetime.datetime.now(tz=datetime.timezone.utc), *args, **kwargs)

def get_training() -> tuple[np.ndarray, np.ndarray]:
    # Get filepaths to all folders of classes
    filepaths = []
    filelist = os.listdir('training')
    for f in filelist:
        fpath = os.path.join('training',f)
        if os.path.isdir(fpath):
            filepaths.append(fpath)
    
    X = []
    t = []
    # min_w, max_w, min_h, max_h = 10000, 0, 10000, 0
    # Read each image, resize and append to output
    for folder in filepaths:
        label = folder.split("/")[-1]
        for file in os.listdir(folder):
            # Ignore DS_Store
            if file == ".DS_Store":
                continue
            # Read image
            image = cv2.imread(os.path.join(folder, file), cv2.IMREAD_GRAYSCALE)
            w, h = image.shape
            # min_w, max_w, min_h, max_h = min(w, min_w), max(w, max_w), min(h, min_h), max(h, max_h)
            # Resize to 256,256
            image.resize(image_size)
            X.append(image)
            t.append(label)
    # Convert arrays to numpy
    X = np.array(X)
    t = np.array(t)
    # print(min_w, max_w, min_h, max_h)
    return X, t

def preprocessing(X: np.ndarray, patch_size=8) -> np.ndarray:
    # Extract patches
    patches = [
        view_as_windows(x, patch_size, step=patch_size // 2) for x in X
    ]
    patches = np.stack(patches)
    # Flatten patches
    N, num_patches_y, num_patches_x, patch_h, patch_w = patches.shape
    patches = patches.reshape(N, num_patches_y * num_patches_x, patch_h * patch_w)
    
    # Normalize each patch
    avg = np.mean(patches, axis=1, keepdims=True)
    std = np.std(patches, axis=1, keepdims=True)
    patches = (patches - avg) / (std + epsilon)  # Normalized
    
    return patches

    # Non vectorised implementation:
    # patch_h, patch_w = patch_size
    # def iterate_patches(x: np.ndarray) -> Iterator[tuple[int, int, np.ndarray]]:
    #     # Stride of patch // 2
    #     h, w = x.shape
    #     for i in range(0, h - patch_h + 1, patch_h // 2):
    #         for j in range(0, w - patch_w + 1, patch_w // 2):
    #             patch = x[i:min(h, i + patch_h), j:min(w, j + patch_w)]

    #             # Normalise patch
    #             avg = np.mean(patch)
    #             std = np.std(patch)
    #             patch = (patch - avg) / (std + epsilon)
    #             # print(f"Patch Shape: {patch.shape} | Patch Mean: {np.mean(patch)} | Patch Std: {np.std(patch)}")
    #             yield i, j, patch.flatten()
    # X1 = [] # Images converted to Patches
    # for i in range(X.shape[0]):
    #     patches = []
    #     for _, _, patch in iterate_patches(X[i]):
    #         patches.append(patch)
    #     X1.append(np.array(patches))
    # return np.array(X1)

if __name__ == "__main__":
    # Get Training data
    X, t = get_training()
    print("X:", X.shape, "| t:", t.shape)
    
    # Convert to Normalised Patches
    X = preprocessing(X)
    print("Patches:", X.shape)

    # Learn Vocabulary
    X = X.reshape(-1, 64)
    print("KMeans Input:", X.shape)
    kmeans = KMeans(n_clusters=codebook)
    X = kmeans.fit_predict(X)
    print("Centroids:", kmeans.cluster_centers_.shape)

    # Convert X to bincount histogram
    X = X.reshape(1500, -1)
    print("X in visual-words:", X.shape)
    histograms = np.zeros((X.shape[0], codebook))
    for i in range(X.shape[0]):
        histograms[i] = np.bincount(X[i], minlength=codebook)
    if histogram_norm:
        X = histograms / np.sum(histograms, axis=1, keepdims=True) # Normalise each sample to 1 total
    else:
        X = histograms # Without normalisation
    print("X Shape:", X.shape)
    print("t Shape:", t.shape)

    # KFold Cross Validation
    clf = svm.SVC(kernel='rbf', C=1, random_state=42)
    ova_clf = OneVsRestClassifier(clf)
    scores = cross_val_score(ova_clf, X, t, cv=10)
    print("Scores:", scores)
    print("Average:", np.average(scores))

# 10 Fold Cross Validation Average Scores:
# Image Size | Vocab Size | Historgram Norm | Average Score
# (32, 32)   | 500        | False           | 19.4% (1min)
# (64, 64)   | 500        | False           | 20.4% (3min)
# (64, 64)   | 500        | True            | 28.5% (3min)
# (128,128)  | 500        | True            | 32.1% (13min)
# (256, 256) | 500        | True            | 47.8% (58min)