import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm
import os, sys
import tqdm
from PIL import Image

data_dir = 'C:\\Users\\sk5g22\\Desktop\\Comp3204-CW2\\src\\run3Classifier\\swin\\data'
batch_size = 8
image_size = 256

data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=timm.data.IMAGENET_DEFAULT_MEAN, std=timm.data.IMAGENET_DEFAULT_STD)
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.Lambda(lambda img: img.convert('RGB')),
        transforms.ToTensor(),
        transforms.Normalize(mean=timm.data.IMAGENET_DEFAULT_MEAN, std=timm.data.IMAGENET_DEFAULT_STD)
    ]),
}

image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                for x in ['train', 'val']}
class_names = image_datasets['train'].classes
num_classes = len(class_names)

model_name = 'swinv2_large_window12to16_192to256_22kft1k'
model = timm.create_model(model_name, pretrained=False, num_classes=num_classes) # Don't load pretrained weights here

checkpoint = torch.load("C:\\Users\\sk5g22\\Desktop\\Comp3204-CW2\\swin_v2_best.pth", map_location=torch.device('cpu')) # Load to CPU if no GPU
model.load_state_dict(checkpoint)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

def run_inference(image_path):
    image = Image.open(image_path)
    preprocess = data_transforms['val']
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_batch)
        _, predicted_idx = torch.max(output, 1)
        predicted_class = class_names[predicted_idx[0]]

    return predicted_class

if __name__ == '__main__':
    pathOfImages = sys.argv[1]

    with open("run3.txt", 'w') as file:
        for i in tqdm.tqdm(os.scandir(pathOfImages)):
            predicted_class = run_inference(os.path.join(pathOfImages, i))
            file.write(i.name + ' ' + predicted_class + '\n')