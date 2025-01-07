import joblib, os
import sys
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, MinMaxScaler, normalize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.decomposition import PCA

# Load the dataset
featuresPath = "C:/Users/cht1g22/Downloads/51241.0,0.251,4AUGMENTED/"
featuresPath = featuresPath + sys.argv[1] + '.joblib'

data = joblib.load(featuresPath)
train_descriptors = data['train_descriptors']
train_labels = data['train_labels']
test_descriptors = data['test_descriptors']
test_labels = data['test_labels']

print("Loaded training:", len(train_descriptors), "descriptors and", len(train_labels), "labels.")
print("Loaded testing:", len(test_descriptors), "descriptors and", len(test_labels), "labels.")

# Convert to numpy arrays
train_descriptors = np.array(train_descriptors)
test_descriptors = np.array(test_descriptors)

# Normalize both training and testing descriptors
X_train = normalize(train_descriptors, norm='l2', axis=1)
X_test = normalize(test_descriptors, norm='l2', axis=1)
y_train = train_labels
y_test = test_labels

# Standardize the data
print("Standardize")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply PCA
print("PCA")
n_components = int(sys.argv[2])
pca = PCA(n_components=n_components, random_state=21)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)
print(f"PCA applied, reduced to {n_components} components")

# Further scaling using MinMaxScaler
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Gaussian Naive Bayes model using OneVsRestClassifier
print("Training Gaussian Naive Bayes with OneVsRestClassifier")
gnb = GaussianNB()
one_vs_rest_classifier = OneVsRestClassifier(gnb)
one_vs_rest_classifier.fit(X_train, y_train)

# Make predictions on the test set
y_pred_gnb = one_vs_rest_classifier.predict(X_test)

# Evaluate the model
print("Training accuracy:", one_vs_rest_classifier.score(X_train, y_train))
print("Gaussian Naive Bayes model accuracy (in %):", accuracy_score(y_test, y_pred_gnb) * 100)
print(classification_report(y_test, y_pred_gnb))
