import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm
import os
import copy
import tqdm

def run():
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
            transforms.ToTensor(),
            transforms.Normalize(mean=timm.data.IMAGENET_DEFAULT_MEAN, std=timm.data.IMAGENET_DEFAULT_STD)
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                    for x in ['train', 'val']}
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=4)
                for x in ['train', 'val']}
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)

    model_name = 'swinv2_large_window12to16_192to256_22kft1k'
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)

    checkpoint = torch.load("C:\\Users\\sk5g22\\Desktop\\Comp3204-CW2\\src\\run3Classifier\\swin\\swin_v2_best.pth")
    model.load_state_dict(checkpoint)

    criterion = nn.CrossEntropyLoss()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    def train_model_adam(model, criterion, dataloaders, dataset_sizes, device, num_epochs=25):
        optimizer = optim.Adam(model.parameters(), lr=0.0001)

        best_acc = 0.0
        best_model_wts = copy.deepcopy(model.state_dict())

        for epoch in range(num_epochs):
            print(f'Starting epoch {epoch + 1} out of {num_epochs} total epochs')
            print('-' * 10)  # Print a line of dashes for separation

            for phase in ['train', 'val']:
                if phase == 'train':
                    print(f'Entering training phase for epoch {epoch + 1}')
                    model.train()
                else:
                    print(f'Entering validation phase for epoch {epoch + 1}')
                    model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in tqdm.tqdm(dataloaders[phase]):
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]

                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    print(f'New best validation accuracy: {best_acc:.4f}')

            print()

        print(f'Best val Acc: {best_acc:4f}')
        model.load_state_dict(best_model_wts)
        return model
    
    def train_model_sgd(model, criterion, dataloaders, dataset_sizes, device, num_epochs=25):
        optimizer = optim.SGD(model.parameters(), lr=0.00001, momentum=0.9, weight_decay=0.001)

        best_acc = 0.0
        best_model_wts = copy.deepcopy(model.state_dict())

        for epoch in range(num_epochs):
            print(f'Starting epoch {epoch + 1} out of {num_epochs} total epochs')
            print('-' * 10)  # Print a line of dashes for separation

            for phase in ['train', 'val']:
                if phase == 'train':
                    print(f'Entering training phase for epoch {epoch + 1}')
                    model.train()
                else:
                    print(f'Entering validation phase for epoch {epoch + 1}')
                    model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in tqdm.tqdm(dataloaders[phase]):
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]

                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    print(f'New best validation accuracy: {best_acc:.4f}')

            print()

        print(f'Best val Acc: {best_acc:4f}')
        model.load_state_dict(best_model_wts)
        return model

    trained_model = train_model_sgd(model, criterion, dataloaders, dataset_sizes, device, num_epochs=5)
    torch.save(trained_model.state_dict(), 'swin_v2_best.pth')
    print("Saved best model weights to swin_v2_best.pth")

if __name__ == '__main__':
    run()