import numpy as np
from PIL import Image


def cropSquare(image: Image.Image) -> Image.Image:
    iS0, iS1 = image.size
    print(iS0, iS1)
    # Get new width/height of cropped array
    nS = min(iS0, iS1)
    # Calculate the cropping start coordinates
    cS0 = (iS0 - nS) // 2
    cS1 = (iS1 - nS) // 2
    # Crop the image
    cImage = image.crop((cS0, cS1, cS0 + nS, cS1 + nS))
    return cImage


def resize(image: Image.Image, y: int, x: int) -> Image.Image:
    # Scale image to given size
    nImage = image.resize((x, y), resample=Image.NEAREST)
    return nImage


def vectorize(image: np.ndarray) -> np.ndarray:
    # Concatenate image into vector
    nImage = image.ravel()
    return nImage


def zeroMean(vector: np.ndarray) -> np.ndarray:
    mean = np.sum(vector) / np.shape(vector)[-1]
    nVector  = vector - mean
    return nVector


def unitLengthOne(vector: np.ndarray) -> np.ndarray:
    euclidNorm = np.linalg.norm(vector)
    if euclidNorm == 0:
        raise Exception("Cannot unitLength zero vector")
    nVector = vector / euclidNorm
    return nVector


def preProcess(image: Image.Image, y, x) -> np.ndarray:
    # Greyscale imge
    gImage = image.convert("L")
    # Crop
    cImage = cropSquare(gImage)
    # Resize
    rImage = resize(cImage, y, x)
    # Vectorize
    vImage = vectorize(np.array(rImage))
    # Zero Mean image
    zImage = zeroMean(vImage)
    # Unit length zero image
    uImage = unitLengthOne(zImage)
    return uImage

