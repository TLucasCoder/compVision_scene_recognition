import cv2
import numpy as np
import os
import sys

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
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_image)

def shear(image, shear_factor):
    rows, cols = image.shape[:2]
    shear_matrix = np.float32([[1, shear_factor, 0], [0, 1, 0]])
    return cv2.warpAffine(image, shear_matrix, (cols, rows))

def cutout(image, size):
    rows, cols = image.shape[:2]
    x = np.random.randint(0, cols - size)
    y = np.random.randint(0, rows - size)
    image[y:y + size, x:x + size] = 0
    return image

def brightness(image, brightness_factor):
    return cv2.convertScaleAbs(image, alpha=brightness_factor, beta=0)

def augment_image(image):
    augmented_images = []
    augmented_images.append(image.copy())
    augmented_images.append(cv2.flip(image.copy(), 1))
    augmented_images.append(cv2.flip(image.copy(), -1))
    augmented_images.append(cv2.rotate(image.copy(), cv2.ROTATE_90_CLOCKWISE))
    augmented_images.append(cv2.rotate(image.copy(), cv2.ROTATE_180))
    augmented_images.append(cv2.rotate(image.copy(), cv2.ROTATE_90_COUNTERCLOCKWISE))
    augmented_images.append(sp_noise(image.copy(), 0.05))
    augmented_images.append(sp_noise(image.copy(), 0.1))
    augmented_images.append(enhance_edges(image.copy()))
    augmented_images.append(enhance_contrast(image.copy()))
    augmented_images.append(shear(image.copy(), -0.2))
    augmented_images.append(shear(image.copy(), 0.2))
    augmented_images.append(cutout(image.copy(), 100))
    augmented_images.append(cutout(image.copy(), 100))
    augmented_images.append(brightness(image.copy(), 1.5))
    augmented_images.append(brightness(image.copy(), 0.5))
    return augmented_images

def augment_and_save_image(path):
    try:
        image = cv2.imread(path)
        if image is None:
            print(f"Error: Could not read image at {path}")

        augmented_images = augment_image(image)

        base_name, ext = os.path.splitext(os.path.basename(path))
        output_dir = os.path.dirname(path)

        for i, augmented_image in enumerate(augmented_images):
            output_filename = os.path.join(output_dir, f"{base_name}_aug_{i}{ext}")
            cv2.imwrite(output_filename, augmented_image)
            print(f"Saved augmented image: {output_filename}")

    except Exception as e:
        print(f"An error occurred while processing {path}: {e}")

if __name__ == '__main__':
    for folder in os.scandir(sys.argv[1]):
        fs = os.scandir(os.path.join(sys.argv[1], folder))
        for f in fs:
            augment_and_save_image(os.path.join(sys.argv[1], folder, f))
            break
        break