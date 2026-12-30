import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

DATA_DIR = "C:/Users/ralex/Desktop/ProjectTrash/dataset"
IMG_SIZE = (384, 512) # (224, 224) if fine-tuning
BATCH_SIZE = 32
SEED = 42

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


class TransformSubset(Dataset):
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]
        if self.transform:
            image = self.transform(image)
        return image, label


def get_dataloaders(
    data_dir=DATA_DIR,
    img_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED,
    use_imagenet_stats=False,
):
    # Load base dataset
    base_dataset = datasets.ImageFolder(root=data_dir)
    targets = base_dataset.targets
    indices = list(range(len(base_dataset)))

    # split indices : 70% train, 15% val, 15% test
    train_idx, temp_idx, _, temp_targets = train_test_split(
        indices, targets, test_size=0.30, stratify=targets, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=temp_targets, random_state=seed
    )

    # Choose normalization stats
    if use_imagenet_stats: # if fine-tuning a pretrained model
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        tmp_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
        ])
        tmp_dataset = datasets.ImageFolder(root=data_dir, transform=tmp_transform)
        tmp_train_subset = Subset(tmp_dataset, train_idx)
        tmp_loader = DataLoader(tmp_train_subset, batch_size=64, shuffle=False)

        mean_sum = 0.0
        std_sum = 0.0
        n_samples = 0

        for images, _ in tmp_loader:
            batch_samples = images.size(0)
            images = images.view(batch_samples, images.size(1), -1)
            mean_sum += images.mean(2).sum(0)
            std_sum += images.std(2).sum(0)
            n_samples += batch_samples

        mean = (mean_sum / n_samples).tolist()
        std = (std_sum / n_samples).tolist()

    # Build transforms
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Create datasets & DataLoaders
    train_dataset = TransformSubset(base_dataset, train_idx, transform=train_transform)
    val_dataset   = TransformSubset(base_dataset, val_idx,   transform=eval_transform)
    test_dataset  = TransformSubset(base_dataset, test_idx,  transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, base_dataset.classes


# Only runs when you execute `python loadDataset.py` directly
if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    print(f"Classes: {classes}")
    print(f"Batches -> Train: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")
