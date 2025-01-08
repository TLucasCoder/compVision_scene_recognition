import numpy as np
from PIL import Image
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold


def cropSquare(image: Image.Image) -> Image.Image:
    iS0, iS1 = image.size
    # Get new width/height of cropped array
    nS = min(iS0, iS1)
    # Calculate the cropping start coordinates
    cS0 = (iS0 - nS) // 2
    cS1 = (iS1 - nS) // 2
    # Crop the image
    cImage = image.crop((cS0, cS1, cS0 + nS, cS1 + nS))
    return cImage


def resize(image: Image.Image, x: int, resampleFilter: int) -> Image.Image:
    # Scale image to given size
    nImage = image.resize((x, x), resample=resampleFilter)
    return nImage


def vectorize(image: np.ndarray) -> np.ndarray:
    # Concatenate image into vector
    nImage = image.ravel()
    return nImage


def zeroMean(vector: np.ndarray) -> np.ndarray:
    # mean = np.sum(vector) / np.shape(vector)[-1]
    mean = np.mean(vector)
    nVector  = vector - mean
    return nVector


def unitLengthOne(vector: np.ndarray) -> np.ndarray:
    euclidNorm = np.linalg.norm(vector)
    if euclidNorm != 0:
        nVector = vector / euclidNorm
    # In case of undefined behaviour of zero vector input, return original zero vector
    else:
        nVector = vector
    return nVector


def preProcess(image: Image.Image, size: int, resampleFilter: int) -> np.ndarray:
    # Greyscale imge
    gImage = image.convert("L")
    # Crop
    cImage = cropSquare(gImage)
    # Resize
    rImage = resize(cImage, size, resampleFilter)
    # Vectorize
    vImage = vectorize(np.array(rImage))
    # Zero Mean image
    zImage = zeroMean(vImage)
    # Unit length zero image
    uImage = unitLengthOne(zImage)
    return uImage


def loadTrainingData(rootFolderName: str) -> tuple[list[Image.Image], np.ndarray]:
    data, labels = [], []
    for dirPath, _, fileNames in os.walk(rootFolderName):
        label = os.path.basename(dirPath)
        for fileName in fileNames:
            if fileName[0] != ".":
                data.append(Image.open(os.path.join(dirPath, fileName)))
                labels.append(label)
    return data, np.array(labels)

def loadTestingData(rootFolderName: str) -> tuple[list[Image.Image], np.ndarray]:
    from natsort import natsorted
    data, imageNames= [], []
    for dirPath, _, fileNames in os.walk(rootFolderName):
        fileNames = natsorted([fileName for fileName in fileNames if fileName[0] != "."])
        for fileName in fileNames:
            data.append(Image.open(os.path.join(dirPath, fileName)))
            imageNames.append(fileName)
    return data, np.array(imageNames)


def tuneAll(fileName: str, tolerance: float=0.05, toleranceCount: int=50, stratified: bool=False, splits: int=10, saveFilePath: str|None=None) -> list[tuple[float, str, str, int, int]]:
    """
    Brute force k-fold cross validation strategy leveraging KNN lazy training nature to choose hyperparameters: K, Distance metric, Downsampling filter
    Tracks best score and iterations since best score to know when to stop iterating through K values for a specific configuration

    Parameters:
    fileName: str - The path to the training data
    tolerance: int - Amount of accuracy lower than best accuracy required to break loop
    toleranceCount: int - Amount of iterations since best accuracy required to break loop
    stratified: bool - Whether to stratified KFold or not
    splits: int - Amount of folds to use in KFold 
    saveFilePath: str|None - Path to save the results, if provided

    Returns:
    list[tuple[float, str, str, int, int]] - List of tuples containing hyperparameter configurations and their corresponding accuracy, in order: Accuracy, Metric, Filter, K, Size
    """

    # Load training data to memory
    trainingData, trainingLabels = loadTrainingData(fileName)

    # Array to store results
    means = []

    # Different metrics to try cosine and euclidean give same results due to zero mean and unit length one preprocessing
    metrics = ["manhattan", "cosine", "chebyshev", "minkowski"]

    for metric in metrics:
        filters = {Image.NEAREST : "NEAREST", Image.LANCZOS : "LANCZOS", Image.BILINEAR : "BILINEAR", Image.BICUBIC : "BICUBIC", Image.BOX : "BOX", Image.HAMMING : "HAMMING"}
        for f in filters:
            # Create new training set with different size for samples
            # sizes = [8, 16, 32, 64]
            # for size in sizes:
                size = 16
                trainingDataPost = [preProcess(i, size, f) for i in trainingData]

                bestKScore = 0
                bestKCount = 0
                # Loop through k values starting at 1 
                for k in range(1,1000):

                    # Variables summ, runs used to track accuracy and calculate avg accuracy of configuration 
                    summ = 0
                    runs = 0
                    # Test configuration with multiple folds with different shuffle seeds
                    for i in range(42, 45 + 1):
                        # Create KNN classifier with neighbours = k, metric = metric
                        if metric == "minkowski":
                            knn = KNeighborsClassifier(n_neighbors=k, metric=metric, p=1.5)
                        else:
                            knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
                        
                        if stratified:
                            # Create stratified folds for cross validation from shuffled data with splits=splits
                            kf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=i)
                        else:
                            # Create folds for cross validation from shuffled data with splits=splits
                            kf = KFold(n_splits=splits, shuffle=True, random_state=i)
                        
                        # Perform cross validation and get accuracy
                        cvScores = cross_val_score(knn, trainingDataPost, trainingLabels, cv=kf, scoring="accuracy")

                        # Add scores to summ, Incremement run counter by 1
                        summ += np.mean(cvScores)
                        runs += 1

                    # Calculate mean accuracy for current configuration over each split
                    currentAccuracy = summ / runs

                    # Add Coniguration and current accuracy to list of results
                    means.append((currentAccuracy, metric, filters[f], k ,size))
                    # Print configurations accuracy
                    print(f"Accuracy: {currentAccuracy:.4f}, Metric: {metric}, Filter: {filters[f]}, K: {k}, Size: {size}")

                    # Break loop if accuracy has fallen below specific amount
                    if currentAccuracy < bestKScore - tolerance:
                        break
                    # Break loop if there have been x iterations since new best
                    elif bestKCount >= toleranceCount:
                        break

                    # Set best accuracy
                    if bestKScore < currentAccuracy:
                        bestKScore = currentAccuracy
                        bestKCount = 0
                    # If accuracy lower increase iterations since best accuracy achieved by 1
                    else:
                        bestKCount += 1 

    # If filepath given save results to it
    if saveFilePath != None:
        saveResults(means, saveFilePath)

    return means


def saveResults(means: list[tuple[float, int, int, float]], filePath: str, sortKey: int=0) -> None:
    means.sort(key=lambda x: x[sortKey])

    # Write results in csv form
    with open(filePath+".csv", "w") as f:
        f.write("Accuracy,Metric,Filter,K,Size\n")
        for mean in means:
            # Format the tuple and write it to the file as a CSV row
            f.write(f"{mean[0]},{mean[1]},{mean[2]},{mean[3]},{mean[4]}\n")

    # Write results in txt form
    with open(filePath+".txt", "w") as f:
        for mean in means:
            # Format the tuple and write it to the file, one element per line
            f.write(f"{mean[0]}, {mean[1]}, {mean[2]}, {mean[3]}, {mean[4]}\n")


def predict(k: int, size: int, metric: str, resampleFilter: int) -> None:
    trainingData, trainingLabels = loadTrainingData("./training")
    testingData, testingFileNames = loadTestingData("./testing")

    trainingData = [preProcess(i, size, resampleFilter) for i in trainingData]
    testingData  = [preProcess(i, size, resampleFilter) for i in testingData]

    if metric == "minkowski":
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric, p=1.5)
    else:
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric)

    knn = knn.fit(trainingData, trainingLabels)

    predictions = list(knn.predict(testingData))
    print(len(predictions), len(testingFileNames))

    # Create file with sum of number of predictions for each class
    with open("src/classifier1/run1Sum.txt", "w") as f:
        predictionSet = set(predictions)
        for i in predictionSet:
            f.write(f"{i} {predictions.count(i)}\n")
            print(i, predictions.count(i))

    # Create file with predictions for each image
    with open("src/Classifier1/run1.txt", "w") as f:
        zipPredictionsTestingFileNames = zip(predictions, testingFileNames)
        for prediction,testingFileName in zipPredictionsTestingFileNames:
            f.write(f"{testingFileName} {prediction}\n")
            print(testingFileName, prediction)

def sanity():
    from sklearn.model_selection import train_test_split
    X, y = loadTrainingData("./training")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    trainingData = [preProcess(i, 15, Image.BILINEAR) for i in X_train]
    testingData = [preProcess(i, 15, Image.BILINEAR) for i in X_test]

    knn = KNeighborsClassifier(n_neighbors=1, metric="manhattan")
    knn = knn.fit(trainingData, y_train)

    predictions = list(knn.predict(testingData))
    # Accuracy
    print(np.mean(predictions == y_test))


print("starting")

# Run this code to produce csv of results
# x = tuneAll("./training", stratified=True, saveFilePath="src/Classifier1/configPerformances")
# x.sort(key=lambda z: z[0], reverse=False)
# print(*x, sep="\n")

# Sanity function to check test results
# sanity()

# Create predictions for handin
predict(1, 16, "minkowski", Image.BILINEAR)