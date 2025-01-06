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

featuresPath = '/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/features/' + sys.argv[1]

descriptors = []
labels = []

for f in os.scandir(featuresPath):
    data = joblib.load(f)
    descriptors.extend(data['descriptors'])
    labels.extend(data['labels'])
    
print("Loaded", len(descriptors), "descriptors and", len(labels), "labels.")
phow_descriptors = np.array(descriptors)
phow_descriptors_normalized = normalize(phow_descriptors, norm='l2', axis=1)  # L2 Normalization
X_train, X_test, y_train, y_test = train_test_split(phow_descriptors_normalized, labels, test_size=0.2, random_state=21)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42, verbose=True)
# svm.fit(X_train, y_train)

# One-vs-all Classifier (Non-Linear SVM)
clf = OneVsRestClassifier(
    SVC(kernel='rbf', C=10, gamma='scale', random_state=21, verbose=True),
    verbose=1
)
bagCla = BaggingClassifier(estimator=clf, n_estimators=10, random_state=21, verbose=1, n_jobs=-1)
bagCla.fit(X_train, y_train)

print("Training accuracy:", bagCla.score(X_train, y_train))
print("Test accuracy:", bagCla.score(X_test, y_test))

print("K-fold cross validation")
# K-fold cross validation (k=10)
kfold = KFold(n_splits=10, shuffle=True, random_state=21)
cv_scores = cross_val_score(bagCla, phow_descriptors_normalized, labels, cv=kfold, verbose=1)

# Print results
print(f"Cross-validation scores: {cv_scores}")
print(f"Average accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

print("Predictions on test set")
# Still perform final prediction on test set for detailed metrics
y_pred = bagCla.predict(X_test)
print("\nDetailed metrics on test set:")
print(classification_report(y_test, y_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
