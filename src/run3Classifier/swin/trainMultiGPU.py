import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, DistributedSampler
import timm
import os
import torch.distributed as dist

#
#
# THIS FILE WAS NOT USED
#
#

def run(rank, world_size):
    data_dir = './data'
    batch_size = 8
    image_size = 256
    num_workers = 2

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
        'train': DataLoader(image_datasets['train'], batch_size=batch_size, sampler=train_sampler, num_workers=num_workers),
        'val': DataLoader(image_datasets['val'], batch_size=batch_size, sampler=val_sampler, num_workers=num_workers)
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)

    model_name = 'swinv2_large_window12to16_192to256_22kft1k'
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    model.to(device)

    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    def train_model(model, criterion, optimizer, dataloaders, dataset_sizes, device, rank, world_size, num_epochs=25):
        for epoch in range(num_epochs):
            print(f'Rank {rank}/{world_size}: Starting epoch {epoch + 1} out of {num_epochs} total epochs')
            print('-' * 10)

            for phase in ['train', 'val']:
                if phase == 'train':
                    dataloaders[phase].sampler.set_epoch(epoch)
                    model.train()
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

                total_loss = torch.tensor(running_loss).to(device)
                dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
                total_corrects = torch.tensor(running_corrects).to(device)
                dist.all_reduce(total_corrects, op=dist.ReduceOp.SUM)

                epoch_loss = total_loss.item() / dataset_sizes[phase]
                epoch_acc = total_corrects.double().item() / dataset_sizes[phase]

                print(f'Rank {rank}/{world_size}: {phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            print()

        return model

    trained_model = train_model(model, criterion, optimizer, dataloaders, dataset_sizes, device, rank, world_size, num_epochs=10)

    if rank == 0:
        torch.save(trained_model.module.state_dict(), 'swin_v2_finetuned_ddp.pth')

def main(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    run(rank, world_size)
    dist.destroy_process_group()

if __name__ == '__main__':
    import torch.multiprocessing as mp

    n_gpus = torch.cuda.device_count()
    if n_gpus > 0:
        mp.spawn(main, nprocs=n_gpus, args=(n_gpus,))
    else:
        print("No CUDA GPUs detected. Running on CPU.")
        run(0, 1) # Run on CPU if no GPUs are available