import featureExtraction
import cv2

img = cv2.imread('/home/hypero/compVision/Comp3204-CW2/training/bedroom/0.jpg', cv2.IMREAD_GRAYSCALE)
kmeans = featureExtraction.create_visual_vocabulary(featureExtraction.extract_dense_sift(img, 8, [8]), 50)
descriptor = featureExtraction.compute_phow_descriptor(img, kmeans, 8, [8], [1, 2, 4])
print(descriptor)