import joblib, os
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize

featuresPath = '/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/features/204881.0,0.8,0.6,0.41,2,4,8'

descriptors = []
labels = []

for f in os.scandir(featuresPath):
    data = joblib.load(f)
    descriptors.extend(data['descriptors'])
    labels.extend(data['labels'])
    
print("Loaded", len(descriptors), "descriptors and", len(labels), "labels.")
phow_descriptors = np.array(descriptors)
phow_descriptors_normalized = normalize(phow_descriptors, norm='l2', axis=1)  # L2 Normalization
X_train, X_test, y_train, y_test = train_test_split(phow_descriptors_normalized, labels, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42, verbose=True)
# svm.fit(X_train, y_train)

# One-vs-all Classifier (Non-Linear SVM)
clf = OneVsRestClassifier(
    SVC(kernel='rbf', C=10, gamma='scale', random_state=42, verbose=True)
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
