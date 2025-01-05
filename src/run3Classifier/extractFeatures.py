import featureExtraction
import cv2
import os
import joblib
import sys

args = sys.argv
print("Running in folder", args[1], "with parameters", args[2], args[3], args[4], args[5])
path = '/home/hypero/compVision/Comp3204-CW2/training'

features = []
labels = []

for f in os.scandir(os.path.join(path, args[1])):
    labels.append(args[1])
    print(f.name, args[1])
    img = cv2.imread(os.path.join(path, args[1], f), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256, 256))
    descriptor = featureExtraction.compute_phow_descriptor(img, int(args[2]), int(args[3]), [float(i) for i in args[4].split(",")], [int(i) for i in args[5].split(",")])
    features.append(descriptor)
    break
        
training_data = {
    'descriptors': features,
    'labels': labels
}
if not os.path.exists("./features/" + "".join(args[2:])):
    os.makedirs("./features/" + "".join(args[2:]))
joblib.dump(training_data, "./features/" + "".join(args[2:]) + '/' + args[1] + '.joblib')