import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans, KMeans

def create_visual_vocabulary(descriptors_list, n_clusters):
    """
    Creates a visual vocabulary using k-means clustering.

    Args:
        descriptors_list: A list of NumPy arrays, where each array contains SIFT descriptors from an image.
        n_clusters: The number of visual words (clusters).

    Returns:
        A KMeans model representing the visual vocabulary.
    """
    all_descriptors = np.vstack(descriptors_list)
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, n_init = 'auto', verbose=1)
    kmeans.fit(all_descriptors)
    return kmeans

def extract_dense_sift(image, step_size, scales):
    """
    Extracts Dense SIFT features and their corresponding keypoints from an image.

    Args:
        image: The input image (grayscale).
        step_size: The spacing between keypoints.
        scales: A list of scales at which to extract SIFT.

    Returns:
        A tuple containing:
            - A NumPy array of SIFT descriptors.
            - A list of corresponding cv2.KeyPoint objects.
    """
    sift = cv2.SIFT_create()
    keypoints = []
    original_keypoints = []
    for scale in scales:
        scaled_image = cv2.resize(image, (0, 0), fx=scale, fy=scale)
        for y in range(0, scaled_image.shape[0], step_size):
            for x in range(0, scaled_image.shape[1], step_size):
                # Store keypoints with original image coordinates
                original_keypoints.append(cv2.KeyPoint(x / scale, y / scale, size=step_size * scale, angle=0, response=0, octave=0, class_id=-1))
                # Keypoints for SIFT computation on the scaled image
                keypoints.append(cv2.KeyPoint(x, y, size=step_size, angle=0, response=0, octave=0, class_id=-1))

    descriptors = sift.compute(image, original_keypoints)[1]
    if descriptors is None:
        descriptors = np.array([]).reshape(0, 128)
        original_keypoints = []

    return descriptors, original_keypoints

def compute_phow_descriptor(image, kmeans, step_size, scales, pyramid_levels):
    """
    Computes the PHOW descriptor for an image using a pre-trained visual vocabulary.

    Args:
        image: The input image (grayscale).
        kmeans: The pre-trained KMeans model (visual vocabulary).
        step_size: Step size for Dense SIFT.
        scales: Scales for Dense SIFT.
        pyramid_levels: A list of pyramid levels (e.g., [1, 2, 4]).

    Returns:
        The PHOW descriptor (a NumPy array).
    """

    descriptors, keypoints = extract_dense_sift(image, step_size, scales)

    if descriptors.shape[0] == 0:
        return np.zeros(kmeans.n_clusters * sum(level**2 for level in pyramid_levels))

    words = kmeans.predict(descriptors)

    phow_descriptor = []
    for level in pyramid_levels:
        cell_size_y = image.shape[0] / level
        cell_size_x = image.shape[1] / level

        for row in range(level):
            for col in range(level):
                cell_histogram = np.zeros(kmeans.n_clusters)
                for i, kp in enumerate(keypoints):
                    x, y = kp.pt
                    # Check if the keypoint falls within the current grid cell
                    if col * cell_size_x <= x < (col + 1) * cell_size_x and \
                       row * cell_size_y <= y < (row + 1) * cell_size_y:
                        word_index = words[i]
                        cell_histogram[word_index] += 1

                if descriptors.shape[0] > 0:
                    cell_histogram = cell_histogram / descriptors.shape[0] # Normalize by total number of descriptors
                phow_descriptor.extend(cell_histogram)

    phow_descriptor = np.array(phow_descriptor)
    return phow_descriptor