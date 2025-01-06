# load the iris dataset
import joblib, os
import numpy as np
from sklearn.metrics import  accuracy_score,classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler, MinMaxScaler 
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split, GridSearchCV, KFold

featuresPath = "C:/Users/Lucas/Downloads/features1/features/"  
featuresPath = featuresPath + "102441.0,0.5,0.251,2,4"
descriptors = []
labels = []


for f in os.scandir(featuresPath):
    data = joblib.load(f)
    if len(data['labels']) != len(data['descriptors']):
        data['labels'].pop(0)
    descriptors.extend(data['descriptors'])
    labels.extend(data['labels'])



print("Loaded", len(descriptors), "descriptors and", len(labels), "labels.")

X = np.vstack(descriptors)

print(X.shape)
# splitting X and y into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

clf = RandomForestClassifier(max_depth=7, random_state=42)
clf.fit(X_train, y_train)
y_pred_clf = clf.predict(X_test)

print("Training accuracy:", clf.score(X_train, y_train))
print("Multinomial Naive Bayes model accuracy(in %):", accuracy_score(y_test, y_pred_clf)*100)
print(classification_report(y_test, y_pred_clf))

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



