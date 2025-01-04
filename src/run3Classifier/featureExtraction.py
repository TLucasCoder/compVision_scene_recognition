import cv2
import numpy as np
from sklearn.cluster import KMeans

def extract_dense_sift(image, step_size, scales):
    """
    Extracts Dense SIFT features from an image.

    Args:
        image: The input image (grayscale).
        step_size: The spacing between keypoints.
        scales: A list of scales at which to extract SIFT.

    Returns:
        A NumPy array of SIFT descriptors.
    """
    sift = cv2.SIFT_create()
    keypoints = []
    for scale in scales:
        scaled_image = cv2.resize(image, (0, 0), fx=scale, fy=scale)
        for y in range(0, scaled_image.shape[0], step_size):
            for x in range(0, scaled_image.shape[1], step_size):
                keypoints.append(cv2.KeyPoint(x / scale, y / scale, size=step_size))  # Adjust keypoint size as needed

    descriptors = sift.compute(image, keypoints)[1]
    if descriptors is None:
        descriptors = np.array([]).reshape(0, 128)

    return descriptors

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
    kmeans = KMeans(n_clusters=n_clusters, n_init = 'auto')
    kmeans.fit(all_descriptors)
    return kmeans

def compute_phow_descriptor(image, n_clusters, step_size, scales, pyramid_levels):
    """
    Computes the PHOW descriptor for an image.

    Args:
        image: The input image (grayscale).
        n_clusters: The n_clusters for KMeans model (visual vocabulary).
        step_size: Step size for Dense SIFT.
        scales: Scales for Dense SIFT.
        pyramid_levels: A list of pyramid levels (e.g., [1, 2, 4]).

    Returns:
        The PHOW descriptor (a NumPy array).
    """

    descriptors = extract_dense_sift(image, step_size, scales)
    kmeans = create_visual_vocabulary(descriptors, n_clusters)
    if descriptors.shape[0] == 0:
        return np.zeros(kmeans.n_clusters * sum(pyramid_levels))

    visual_word_histogram = np.zeros(kmeans.n_clusters)
    words = kmeans.predict(descriptors)
    for word in words:
        visual_word_histogram[word] += 1

    phow_descriptor = []
    for level in pyramid_levels:
        grid_size = image.shape[0] // level
        for y in range(0, image.shape[0], grid_size):
            for x in range(0, image.shape[1], grid_size):
                # Extract descriptors from the current grid cell
                cell_descriptors = []
                for i in range(descriptors.shape[0]):
                  kp = cv2.KeyPoint(x / scales[0], y / scales[0], size=grid_size)
                  if x <= kp.pt[0] * scales[0] < x + grid_size and y <= kp.pt[1] * scales[0] < y + grid_size:
                    cell_descriptors.append(descriptors[i])

                if len(cell_descriptors) > 0:
                  cell_descriptors = np.array(cell_descriptors)
                  # Compute histogram for the current cell
                  cell_histogram = np.zeros(kmeans.n_clusters)
                  cell_words = kmeans.predict(cell_descriptors)
                  for word in cell_words:
                      cell_histogram[word] += 1

                  # Normalize
                  cell_histogram = cell_histogram / len(cell_descriptors)
                else:
                  cell_histogram = np.zeros(kmeans.n_clusters)

                phow_descriptor.extend(cell_histogram)

    phow_descriptor = np.array(phow_descriptor)
    return phow_descriptor