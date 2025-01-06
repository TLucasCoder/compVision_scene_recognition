import cv2
import numpy as np

def sp_noise(image, prob):
    output = image.copy()
    rows, cols = output.shape[:2]
    salt_mask = np.random.rand(rows, cols) < prob / 2
    pepper_mask = np.random.rand(rows, cols) < prob / 2
    output[salt_mask] = 255
    output[pepper_mask] = 0
    return output

def enhance_edges(image):
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    return cv2.filter2D(image, -1, kernel)

def enhance_contrast(image):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)

def shear(image, shear_factor):
    rows, cols = image.shape[:2]
    shear_matrix = np.float32([[1, shear_factor, 0], [0, 1, 0]])
    return cv2.warpAffine(image, shear_matrix, (cols, rows))

def augment_image(image):
    augmented_images = []
    augmented_images.append(image)
    augmented_images.append(cv2.flip(image, 1))
    augmented_images.append(cv2.flip(image, -1))
    augmented_images.append(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
    augmented_images.append(cv2.rotate(image, cv2.ROTATE_180))
    augmented_images.append(cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE))
    augmented_images.append(sp_noise(image, 0.05))
    augmented_images.append(enhance_edges(image))
    augmented_images.append(enhance_contrast(image))
    augmented_images.append(shear(image, 0.2))
    return augmented_images