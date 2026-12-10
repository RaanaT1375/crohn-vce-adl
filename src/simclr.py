"""
Dataset helper for the SimCLR notebook (04_simclr_kvasir.ipynb).

It lives in a .py file and not in the notebook because DataLoader workers
(num_workers > 0) on Windows can only use Dataset classes that can be
imported from a module.
"""

from PIL import Image
from torch.utils.data import Dataset


class TwoViewDataset(Dataset):
    """Unlabelled images. Returns two random augmentations of the same image (= positive pair)."""

    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(image), self.transform(image)
