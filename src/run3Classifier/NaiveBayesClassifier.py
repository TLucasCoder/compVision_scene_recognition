# load the iris dataset
import joblib, os
import sys
import numpy as np
from sklearn.metrics import  accuracy_score,classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler, MinMaxScaler , normalize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.feature_selection import SelectKBest, chi2

# get the file of the extracted features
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

# the PCA for reducing dimensions
#print("PCA")
#n_components = int(sys.argv[2])
#pca = PCA(n_components=n_components, random_state=21)
#X_train = pca.fit_transform(X_train)
#X_test = pca.transform(X_test)
#print(f"PCA applied, reduced to {n_components} components")

# standardise the input data to be in between 0 and 1
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("minMax performed")
# training the model on training set
mnb = MultinomialNB( fit_prior = True)
param_grid_nb = {
    'alpha': np.linspace(0.1,2, num=10)
}
# using gridSearchCV for fine-tuning to find the best alpha value and perform cross-validation
grid_search = GridSearchCV(mnb, param_grid_nb, cv=10, scoring='accuracy')
grid_search.fit(X_train, y_train)
print("mgrid_searchinMax performed")
# Best parameters
print("Best alpha:", grid_search.best_params_)
best_nb = grid_search.best_estimator_

# making predictions on the testing setbest_nb
y_pred_mnb = best_nb.predict(X_test)
  
# comparing actual response values (y_test) with predicted response values (y_pred)
print("Training accuracy:", best_nb.score(X_train, y_train))
print("Multinomial Naive Bayes model accuracy(in %):", accuracy_score(y_test, y_pred_mnb)*100)
print(classification_report(y_test, y_pred_mnb))
print(confusion_matrix(y_test, y_pred_mnb))


