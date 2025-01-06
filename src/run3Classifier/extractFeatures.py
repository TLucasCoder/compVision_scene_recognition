import featureExtraction#, imageAugmentation
import cv2
import os
import joblib
import sys
from sklearn.cluster import KMeans

# folder, vocabSize, stepSize, scales, pyramidLevels

args = sys.argv
print("Running in folder", args[1], "with parameters", args[2], args[3], args[4], args[5])
#path = '/home/hypero/compVision/Comp3204-CW2/training'
path = "C:/Users/Lucas/computer vision/cw2/training"

def createVocabulary():
    print("Creating Vocabulary with size " + args[2] + " scales " + args[4])
    descriptors_list = []
    vocabSize = int(args[2])
    for folder in os.scandir(path):
        if folder.is_dir():
            for f in os.scandir(os.path.join(path, folder)):
                img = cv2.imread(os.path.join(path, folder, f), cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (256, 256))
                descriptor, _ = featureExtraction.extract_dense_sift(img, int(args[3]), [float(i) for i in args[4].split(",")])
                descriptors_list.append(descriptor)
    kmeans = featureExtraction.create_visual_vocabulary(descriptors_list, vocabSize)
    vocab = {
        'kmeans': kmeans,
        'vocabSize': vocabSize,
        'scales': args[4]
    }
    joblib.dump(vocab, os.path.join(path, "kmeans_" + args[2] + '_' + args[4]))

if not os.path.exists(os.path.join(path, "kmeans_" + args[2] + '_' + args[4])):
    createVocabulary()
    kmeans = joblib.load(os.path.join(path, "kmeans_" + args[2] + '_' + args[4]))["kmeans"]
else:
    print("Vocabulary already exists")
    kmeans = joblib.load(os.path.join(path, "kmeans_" + args[2] + '_' + args[4]))["kmeans"]

features = []
labels = []

for f in os.scandir(os.path.join(path, args[1])):
    print(f.name, args[1])
    if f.name == '.DS_Store':
        continue
    img = cv2.imread(os.path.join(path, args[1], f), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256, 256))
    descriptor = featureExtraction.compute_phow_descriptor(img, kmeans, int(args[3]), [float(i) for i in args[4].split(",")], [int(i) for i in args[5].split(",")])
    labels.append(args[1])
    features.append(descriptor)
        
training_data = {
    'descriptors': features,
    'labels': labels
}
if not os.path.exists("./features/" + "".join(args[2:])):
    os.makedirs("./features/" + "".join(args[2:]))
joblib.dump(training_data, "./features/" + "".join(args[2:]) + '/' + args[1] + 'AUGMENTED.joblib')