import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, DistributedSampler
import timm
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

def main(rank, world_size, args):
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    device = torch.device(f"cuda:{rank}")

    data_dir = args['data_dir']
    batch_size = args['batch_size']
    image_size = 224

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

    train_sampler = DistributedSampler(image_datasets['train'], num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(image_datasets['val'], num_replicas=world_size, rank=rank, shuffle=False)

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=batch_size, sampler=train_sampler, num_workers=4, pin_memory=True),
        'val': DataLoader(image_datasets['val'], batch_size=batch_size, sampler=val_sampler, num_workers=4, pin_memory=True)
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    num_classes = len(image_datasets['train'].classes)

    model_name = args['model_name']
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    model.to(device)

    model = DistributedDataParallel(model, device_ids=[rank])

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args['lr'])

    def train_model(model, criterion, optimizer, dataloaders, dataset_sizes, device, num_epochs):
        for epoch in range(num_epochs):
            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()
                    if isinstance(dataloaders['train'].sampler, DistributedSampler):
                        dataloaders['train'].sampler.set_epoch(epoch) # Important for shuffling in DDP
                else:
                    model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in dataloaders[phase]:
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

                if rank == 0:
                    print(f'Epoch {epoch}/{num_epochs - 1} {phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        return model

    trained_model = train_model(model, criterion, optimizer, dataloaders, dataset_sizes, device, args['epochs'])

    if rank == 0:
        torch.save(trained_model.module.state_dict(), 'swin_v2_finetuned_timm_distributed.pth')

if __name__ == "__main__":
    args = {
        'data_dir': '/lyceum/sk5g22/run3CompVision/swin/data',
        'model_name': 'swinv2_large_window12to24_192to384',
        'batch_size': 64,
        'lr': 1e-4,
        'epochs': 10
    }
    world_size = torch.cuda.device_count()
    torch.multiprocessing.spawn(main, args=(world_size, args), nprocs=world_size, join=True)