import featureExtraction, imageAugmentation
import cv2
import os
import joblib
import sys

# vocabSize, stepSize, scales, pyramidLevels

args = sys.argv
print("parameters", args[1], args[2], args[3], args[4])
path = '/home/hypero/compVision/Comp3204-CW2/training'

def createVocabulary():
    print("Creating Vocabulary with size " + args[1] + " step size " + args[2] + " scales " + args[3])
    descriptors_list = []
    vocabSize = int(args[1])
    for folder in os.scandir(path):
        if folder.is_dir():
            for f in os.scandir(os.path.join(path, folder)):
                img = cv2.imread(os.path.join(path, folder, f), cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (256, 256))
                augmented_images = imageAugmentation.augment_image(img)
                for i in augmented_images:
                    descriptor, _ = featureExtraction.extract_dense_sift(i, int(args[2]), [float(i) for i in args[3].split(",")])
                    descriptors_list.append(descriptor)
    kmeans = featureExtraction.create_visual_vocabulary(descriptors_list, vocabSize)
    vocab = {
        'kmeans': kmeans,
        'vocabSize': vocabSize,
        'scales': args[3],
        'stepSize': args[2]
    }
    joblib.dump(vocab, os.path.join(path, "kmeans_" + args[1] + '_' + args[2] + '_' + args[3] + '_AUGMENTED'))

if not os.path.exists(os.path.join(path, "kmeans_" + args[1] + '_' + args[2] + '_' + args[3] + '_AUGMENTED')):
    createVocabulary()
    kmeans = joblib.load(os.path.join(path, "kmeans_" + args[1] + '_' + args[2] + '_' + args[3] + '_AUGMENTED'))["kmeans"]
else:
    print("Vocabulary already exists")
    kmeans = joblib.load(os.path.join(path, "kmeans_" + args[1] + '_' + args[2] + '_' + args[3] + '_AUGMENTED'))["kmeans"]

features = []
labels = []

for folder in os.scandir(path):
    if folder.is_dir():
        print(folder.name)
        for f in os.scandir(os.path.join(path, folder)):
            print(f.name, args[1])
            img = cv2.imread(os.path.join(path, args[1], f), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (256, 256))
            augmented_images = imageAugmentation.augment_image(img)
            for i in augmented_images:
                descriptor = featureExtraction.compute_phow_descriptor(i, kmeans, int(args[3]), [float(i) for i in args[4].split(",")], [int(i) for i in args[5].split(",")])
                labels.append(args[1])
                features.append(descriptor)
        
training_data = {
    'descriptors': features,
    'labels': labels
}
joblib.dump(training_data, "./features/" + args[1:] + 'AUGMENTED.joblib')