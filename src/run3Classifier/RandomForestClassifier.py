# load the iris dataset
import joblib, os
import numpy as np
import sys
from sklearn.decomposition import PCA
from sklearn.metrics import  accuracy_score,classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler, MinMaxScaler ,normalize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split, GridSearchCV, KFold

featuresPath = "C:/Users/Lucas/Downloads/51241.0,0.251,4AUGMENTED/"        
featuresPath = featuresPath + sys.argv[1] + '.joblib'
#featuresPath = "C:/Users/Lucas/Downloads/51241.0,0.251,4AUGMENTED/51241.0,0.251,4AUGMENTED.joblib"
print(featuresPath)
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
X_train = normalize(train_descriptors, norm='l2', axis=1)
X_test = normalize(test_descriptors, norm='l2', axis=1)
y_train = train_labels
y_test = test_labels

# standardise the data
print("Standardize")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# perform PCA for dimension reduction
print("PCA")
n_components = int(sys.argv[2])
pca = PCA(n_components=n_components, random_state=21)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)
print(f"PCA applied, reduced to {n_components} components")

# Hyperparameter tuning with GridSearchCV
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [50, 100, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}
# finding best hyperparameter
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy'
)
grid_search.fit(X_train, y_train)
best_clf = grid_search.best_estimator_

# Evaluate the best model
y_pred_clf = best_clf.predict(X_test)
print("Training accuracy:", best_clf.score(X_train, y_train))
print("Random Forest model accuracy (in %):", accuracy_score(y_test, y_pred_clf) * 100)
print(classification_report(y_test, y_pred_clf))


