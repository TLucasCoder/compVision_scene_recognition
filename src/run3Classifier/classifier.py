import joblib, os, sys
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import BaggingClassifier
from sklearn.decomposition import PCA

featuresPath = './features/' + sys.argv[1] + '.joblib'

train_descriptors = []
train_labels = []
test_descriptors = []
test_labels = []

data = joblib.load(featuresPath)
train_descriptors = data['train_descriptors']
train_labels = data['train_labels']
test_descriptors = data['test_descriptors']
test_labels = data['test_labels']

print("Loaded training: ", len(train_descriptors), "descriptors and", len(train_labels), "labels.")
print("Loaded testing: ", len(test_descriptors), "descriptors and", len(test_labels), "labels.")
# Convert to numpy arrays
train_descriptors = np.array(train_descriptors)
test_descriptors = np.array(test_descriptors)

# Normalize both training and testing descriptors
#X_train = normalize(train_descriptors, norm='l2', axis=1)
#X_test = normalize(test_descriptors, norm='l2', axis=1)
y_train = train_labels
y_test = test_labels

print("Standardize")
scaler = StandardScaler()
X_train = scaler.fit_transform(train_descriptors)
X_test = scaler.transform(test_descriptors)

print("PCA")
n_components = int(sys.argv[2])
pca = PCA(n_components=n_components, random_state=21)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)
print(f"PCA applied, reduced to {n_components} components")

# svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42, verbose=True)
# svm.fit(X_train, y_train)

# One-vs-all Classifier (Non-Linear SVM)
clf = OneVsRestClassifier(
    SVC(kernel='rbf', C=0.0001, gamma='scale', random_state=21, verbose=True, shrinking=False),
    verbose=1
)
bagCla = BaggingClassifier(estimator=clf, n_estimators=10, random_state=21, verbose=1, n_jobs=-1)
bagCla.fit(X_train, y_train)

print("Training accuracy:", bagCla.score(X_train, y_train))
print("Test accuracy:", bagCla.score(X_test, y_test))

# print("K-fold cross validation")
# # K-fold cross validation (k=10)
# kfold = KFold(n_splits=10, shuffle=True, random_state=21)
# cv_scores = cross_val_score(bagCla, phow_descriptors_normalized, labels, cv=kfold, verbose=1)

# k fold took too long with very large data set

# # Print results
# print(f"Cross-validation scores: {cv_scores}")
# print(f"Average accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

print("Predictions on test set")
# Still perform final prediction on test set for detailed metrics
y_pred = bagCla.predict(X_test)
print("\nDetailed metrics on test set:")
print(classification_report(y_test, y_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
