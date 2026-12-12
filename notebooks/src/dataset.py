"""
Shared PyTorch Dataset, DataLoaders, and Class Weights for CrohnIPI.
Used across all three experiments (ResNet-50, ViT/DINOv2, SimCLR)
to guarantee identical splits and fair comparison.
"""

import os
import pandas as pd
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

CLASS_NAMES = [
    "Normal",          # 0 (N)
    "Erythema",        # 1 (E)
    "Oedema",          # 2 (O)
    "Aphthoid Ulcer",  # 3 (AU)
    "Ulcer 3-10 mm",   # 4 (U3-10)
    "Ulcer >10 mm",    # 5 (U>10)
    "Stenosis",        # 6 (S)
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 224, is_train: bool = True):
    """Returns image transforms tailored for capsule endoscopy frames."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class CrohnIPIDataset(Dataset):
    def __init__(self, csv_path: str, img_dir: str, split: str = "train", transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["Frame name"])
        image = Image.open(img_path).convert("RGB")
        label = int(row["label_idx"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def get_dataloaders(
    csv_path: str,
    img_dir: str,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
):
    """Returns train, val, and test PyTorch DataLoaders."""
    train_ds = CrohnIPIDataset(csv_path, img_dir, split="train", transform=get_transforms(img_size, is_train=True))
    val_ds = CrohnIPIDataset(csv_path, img_dir, split="val", transform=get_transforms(img_size, is_train=False))
    test_ds = CrohnIPIDataset(csv_path, img_dir, split="test", transform=get_transforms(img_size, is_train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


def get_class_weights(csv_path: str) -> torch.Tensor:
    """Computes inverse-frequency class weights from the training split."""
    df = pd.read_csv(csv_path)
    train_df = df[df["split"] == "train"]
    counts = train_df["label_idx"].value_counts().sort_index().values.astype(np.float32)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)
