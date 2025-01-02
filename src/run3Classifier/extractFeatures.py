import featureExtraction
import cv2
import os
import joblib

path = '/home/hypero/compVision/Comp3204-CW2/training'

features = []
labels = []

x = 0
for l in os.scandir(path):
    for f in os.scandir(os.path.join(path, l)):
        labels.append(l.name)
        print(f, l.name)
        img = cv2.imread(os.path.join(path, l, f), cv2.IMREAD_GRAYSCALE)
        descriptor = featureExtraction.compute_phow_descriptor(img, 50, 5, [0.5, 1, 2], [1, 2, 4])
        features.append(descriptor)
        
training_data = {
    'descriptors': features,
    'labels': labels
}
joblib.dump(training_data, 'training_data.joblib')