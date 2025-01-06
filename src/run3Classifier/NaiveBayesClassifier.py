# load the iris dataset
import joblib, os
import numpy as np
from sklearn.metrics import  accuracy_score,classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler, MinMaxScaler , normalize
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

# Apply L2 normalization
X_normalized = normalize(X, norm='l1')

X_train, X_test, y_train, y_test = train_test_split(X_normalized, labels, test_size=0.2, random_state=42)
# k-fold
kf = KFold(n_splits=2)




scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



# training the model on training set
mnb = MultinomialNB(alpha = 0.01, fit_prior = True)
param_grid_nb = {
    'alpha': np.linspace(0,0.2, num=10)
}

param_grid = {'alpha': [0.01]}
grid_search = GridSearchCV(mnb, param_grid_nb, cv=10, scoring='accuracy')
grid_search.fit(X_train, y_train)

# Best parameters
print("Best alpha:", grid_search.best_params_)
best_nb = grid_search.best_estimator_
#mnb.fit(X_train, y_train)  

# making predictions on the testing setbest_nb
y_pred_mnb = best_nb.predict(X_test)
#y_pred_mnb = mnb.predict(X_test)
  
# comparing actual response values (y_test) with predicted response values (y_pred)
print("Training accuracy:", best_nb.score(X_train, y_train))
print("Multinomial Naive Bayes model accuracy(in %):", accuracy_score(y_test, y_pred_mnb)*100)
print(classification_report(y_test, y_pred_mnb))


#print(confusion_matrix(y_test, y_pred_mnb))


