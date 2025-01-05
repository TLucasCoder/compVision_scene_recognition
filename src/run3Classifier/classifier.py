import joblib, os
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#featuresPath = '/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/features'
featuresPath = "C:/Users/Lucas/Downloads/features/features/"
featuresPath = featuresPath + "102441.0,0.7,0.51,2,4"
descriptors = []
labels = []

for f in os.scandir(featuresPath):
    data = joblib.load(f)
    descriptors.extend(data['descriptors'])
    labels.extend(data['labels'])
    
print("Loaded", len(descriptors), "descriptors and", len(labels), "labels.")
X = np.vstack(descriptors)
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

svm = SVC(kernel='rbf', C=1, gamma='scale', random_state=42, verbose=True)
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))