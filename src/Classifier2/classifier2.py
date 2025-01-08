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
import joblib

epsilon = 1e-8 # Small float value to avoid division by zero
# Smaller image size for development (multiple of 8)
patch_size = 16
image_size = (256,256)
codebook = 500
histogram_norm = True
model_folder = './src/Classifier2/classifier2_models/'
base_filepath = model_folder + str(patch_size) + "x" + str(image_size[0]) + "x" + str(codebook)
vocab_filepath = base_filepath + "_vocab_model.pkl"
clf_filepath = base_filepath + "_clf_model.pkl"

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

def preprocessing(X: np.ndarray) -> np.ndarray:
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

def to_histogram(X):
    histograms = np.zeros((X.shape[0], codebook))
    for i in range(X.shape[0]):
        histograms[i] = np.bincount(X[i], minlength=codebook)
    if histogram_norm:
        X = histograms / np.sum(histograms, axis=1, keepdims=True) # Normalise each sample to 1 total
    else:
        X = histograms # Without normalisation
    return X

def write_testing(kmeans, clf, avg):
    output_file = "src/Classifier2/run2.txt"
    freq_file = "src/Classifier2/run2Sum.txt"
    test_dir = 'testing'

    # Get Images and ImageNames
    print("Reading Testing Images")
    imagenames = []
    X = []
    for filename in os.listdir(test_dir):
        f = os.path.join(test_dir, filename)
        imagenames.append(filename)
        image = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        image.resize(image_size)
        X.append(image)
    X = np.array(X)
    imagenames = np.array(imagenames)

    # Preprocessing
    print("Preprocessing Testing Images")
    X = preprocessing(X)

    # To Visual-Word Histograms
    print("To Histogram from:", X.shape)
    N, _, _ = X.shape
    X = X.reshape(-1, patch_size ** 2)
    X = kmeans.predict(X)
    X = X.reshape(N, -1)
    X = to_histogram(X)
    print("As Histogram:", X.shape)

    t = clf.predict(X)

    print("Writing to files...")
    # Write Results to file
    freqCount = {}
    with open(output_file, 'w') as f:
        for name, cl in zip(imagenames, t):
            f.write(f"{name} {cl}\n")
            if cl not in freqCount:
                freqCount[cl] = 0
            freqCount[cl] += 1
    
    # Frequency Count
    with open(freq_file, 'w') as f:
        f.write(f"Parameters of last execution: {patch_size}x{image_size[0]}x{codebook} | 10fold average: {avg}\n")
        total = 0
        for (cl, cnt) in freqCount.items():
            f.write(f"{cl}: {cnt}\n")
            total += cnt
        f.write(f"\nTotal {total}\n")
    print("DONE")

# def main():
if __name__ == "__main__":
    print("Hyperparameters:", patch_size, image_size[0], codebook)
    # Get Training data
    X, t = get_training()
    print("X:", X.shape, "| t:", t.shape)
    
    # Convert to Normalised Patches
    X = preprocessing(X)
    print("Patches:", X.shape)

    # Learn Vocabulary
    X = X.reshape(-1, patch_size ** 2)
    print("KMeans Input:", X.shape)
    if os.path.isfile(vocab_filepath): # Saved image_size and codebook vocabulary previously
        kmeans = joblib.load(vocab_filepath)
        print("KMeans Vocabulary Model Loaded from Save")
    else: # New image_size and codebook combination
        print("KMeans Vocabulary Model not found. KMeans fitting...")
        kmeans = KMeans(n_clusters=codebook)
        kmeans.fit(X)
        # Save KMeans Vocabulary Model
        joblib.dump(kmeans, vocab_filepath)
    X = kmeans.predict(X)
    print("Centroids:", kmeans.cluster_centers_.shape)

    # Convert X to bincount histogram
    X = X.reshape(1500, -1)
    print("X in visual-words:", X.shape)
    X = to_histogram(X)
    print("X Shape:", X.shape)
    print("t Shape:", t.shape)

    # KFold Cross Validation
    clf = svm.SVC(kernel='rbf', C=1, random_state=42)
    ova_clf = OneVsRestClassifier(clf)
    scores = cross_val_score(ova_clf, X, t, cv=10, n_jobs=-1)
    avg = np.average(scores)
    print("Scores:", scores)
    print("Average:", avg)

    # The final classifier
    ova_clf.fit(X, t)
    # Sanity Check
    t_predict = ova_clf.predict(X)
    print("Sanity Check (all training data):", accuracy_score(t, t_predict))

    # Test Data
    write_testing(kmeans, ova_clf, avg)

# 10 Fold Cross Validation Average Scores (patch_size=8):
# Image Size | Vocab Size | Historgram Norm | Average Score
# (32, 32)   | 500        | False           | 19.4% (1min)
# (32, 32)   | 500        | True            | 22.5% (1min)
# (64, 64)   | 500        | False           | 20.4% (3min)
# (64, 64)   | 500        | True            | 28.5% (3min)
# (128,128)  | 500        | True            | 32.1% (13min)
# (256, 256) | 500        | True            | 47.8% (58min)

# SVM=RBF Histogram Norm=True patch_size=8
# (32, 32)   | 500        | 24.7% (1min)
# (256, 256) | 500        | 47.3% (90min)

# Hyperparameters (patch_size,image_size,codebook)
# 4x32x500   | 22.9%
# 8x32x500   | 24.7%
# 8x64x400   | 29.7%
# 8x64x500   | 31.3%
# 8x64x600   | 30.2%
# 8x64x750   | 31.7%
# 8x64x1000  | 30.8%
# 8x128x500  | 36.0%
# 8x128x600  | 35.5%
# 8x128x1000 | 36.7%
# 8x256x500  | 46.7%
# 16x256x500 | 50.3%
# 32x256x500 | 49.7%