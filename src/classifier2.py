import numpy as np
from PIL import Image
import os
import pandas as pd

class OneVsAllClassifier:
    def __init__(self):
        pass

class KMeans:
    def __init__(self, k: int = 500) -> None:
        """KMeans Clustering to learn a bag-of-visual-words vocabulary from an image dataset

        Parameters
        ----------
        k : int, optional
            the number of clusters, by default 500
        """
        self.k = k
        
    def fit(self, X: np.array) -> None:
        pass
    
    def fit_images(self, imgs) -> None:
        pass

filepaths = []
filelist = os.listdir('training')
for f in filelist:
    fpath = os.path.join('training',f)
    if os.path.isdir(fpath):
        filepaths.append(fpath)
Fseries = pd.Series(filepaths, name='filepaths')
df = pd.concat([Fseries], axis=1)
print(df)
