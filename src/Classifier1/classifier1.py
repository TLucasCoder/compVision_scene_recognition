import numpy as np
from PIL import Image
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
from sklearn.metrics.pairwise import distance_metrics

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


def preProcess(image: Image.Image, sizeY, sizeX) -> np.ndarray:
    # Greyscale imge
    gImage = image.convert("L")
    # Crop
    cImage = cropSquare(gImage)
    # Resize
    rImage = resize(cImage, sizeY, sizeX)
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

def loadTestingData(rootFolderName: str) -> list[Image.Image]:
    data = []
    for dirPath, _, fileNames in os.walk(rootFolderName):
        for fileName in fileNames:
            if fileName[0] != ".":
                data.append(Image.open(os.path.join(dirPath, fileName)))
    return data

# def tuneK(fileName: str, tolerance=0.05, sizeY: int = 16, sizeX: int = 16):
#     # Load training data to memory
#     trainingData, trainingLabels = loadTrainingData(fileName)
#     # Preprocess the data, converting it to correct form
#     trainingDataPost = [preProcess(i, sizeY, sizeX) for i in trainingData]

#     means = []
#     bestAccuracy = 0
#     k = 1

#     while k < len(trainingDataPost):

#         # Create KNN classifier with neighbours: k
#         knn = KNeighborsClassifier(n_neighbors=k)
#         # Create folds for cross validation from shuffled data
#         kf = KFold(n_splits=5, shuffle=True, random_state=2)
#         # Perform cross validation and get accuracy
#         cvScores = cross_val_score(knn, trainingDataPost,trainingLabels, cv=kf)
#         currentAccuracy = np.mean(cvScores)

#         # Break loop if accuracy has fallen below specific amount
#         if currentAccuracy < bestAccuracy - tolerance:
#             break

#         # Set best accuracy
#         bestAccuracy = max(bestAccuracy, currentAccuracy)

#         means.append((k,np.mean(cvScores)))
#         k+=1
#     return means

# def tuneSize(fileName, tolerance=0.05, k=5):
#     # Load training data to memory
#     trainingData, trainingLabels = loadTrainingData(fileName)

#     means = []
#     bestAccuracy = 0
#     size = 10

#     while size < 50:
#         # Create new training set with different size for samples
#         trainingDataPost = [preProcess(i, size, size) for i in trainingData]
#         # Create KNN classifier with neighbours: k
#         knn = KNeighborsClassifier(n_neighbors=k)
#         # Create folds for cross validation from shuffled data
#         kf = KFold(n_splits=5, shuffle=True, random_state=2)
#         # Perform cross validation and get accuracy
#         cvScores = cross_val_score(knn, trainingDataPost,trainingLabels, cv=kf)
#         currentAccuracy = np.mean(cvScores)
#         # print(cvScores)
#         # Break loop if accuracy has fallen below specific amount
#         if currentAccuracy < bestAccuracy - tolerance:
#             break

#         # Set best accuracy
#         bestAccuracy = max(bestAccuracy, currentAccuracy)

#         means.append((size,np.mean(cvScores)))
#         size += 1
#     return means

def tuneAll(fileName: str, tolerance=0.05, toleranceCount = 20):
    # Brute force k-fold cross validation strategy to choose all hyperparameters
    # Tracks best score and iterations since best score to know when to stop iterating for a specific parameter

    # Load training data to memory
    trainingData, trainingLabels = loadTrainingData(fileName)

    # Array to store results
    means = []

    metrics = ["euclidean", "manhattan", "cosine"]
    for metric in metrics:
        bestSizeScore = 0
        bestSizeCount = 0
        for s in range(4,500):
            # Create new training set with different size for samples
            trainingDataPost = [preProcess(i, s, s) for i in trainingData]
            bestKScore = 0
            bestKCount = 0
            for k in range(1,1000):
                
                summ = 0

                for i in range(1,4):
                    # Create KNN classifier with neighbours: k
                    knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
                    # Create folds for cross validation from shuffled data
                    kf = KFold(n_splits=5, shuffle=True, random_state=i)
                    # Perform cross validation and get accuracy
                    cvScores = cross_val_score(knn, trainingDataPost,trainingLabels, cv=kf)
                    summ+=np.mean(cvScores)

                means.append((metric, k, s, summ/i))

                currentAccuracy = np.mean(cvScores)
                print((metric, k, s, np.mean(cvScores)))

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

            # Break loop if accuracy has fallen below specific amount
            if bestKScore < bestSizeScore - tolerance:
                break
            # Break loop if there have been x iterations since new best
            elif bestSizeCount >= toleranceCount:
                break

            # Set best accuracy
            if bestKScore < currentAccuracy:
                bestKScore = currentAccuracy
                bestSizeCount = 0
            # If accuracy lower increase iterations since best accuracy achieved by 1
            else:
                bestSizeCount += 1 
    return means

def predict(k, size, metric):
    trainingData, trainingLabels = loadTrainingData("./training")
    testingData = loadTestingData("./testing")

    trainingData = [preProcess(i, size, size) for i in trainingData]
    testingData  = [preProcess(i, size, size) for i in testingData]

    knn = KNeighborsClassifier(n_neighbors=k, metric=metric)

    knn = knn.fit(trainingData, trainingLabels)

    predict = list(knn.predict(testingData))
    
    predictSet = set(predict)
    for i in predictSet:
        print(i, predict.count(i))




# x = tuneAll("./training")
# x.sort(key=lambda z: z[3], reverse=False)
# print(*x, sep="\n")

predict(1,13,"manhattan")




