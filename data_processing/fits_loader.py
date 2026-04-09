import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from pathlib import Path
import warnings

class FITSLoader:
    def __init__(self, verbose=False):
        self.verbose = verbose

    def load(self, filepath):
        """Load FITS file, return image (2D numpy) and header."""
        with fits.open(filepath) as hdul:
            data = hdul[0].data
            header = hdul[0].header
        if data is None:
            raise ValueError(f"No image data in {filepath}")
        if data.ndim == 3:
            # Some FITS have shape (naxis3, naxis2, naxis1) – take first layer
            data = data[0]
        if data.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {data.shape}")
        # Convert to float32
        data = data.astype(np.float32)
        if self.verbose:
            print(f"Loaded {filepath}, shape={data.shape}, dtype={data.dtype}")
        return data, header

class AstronomicalNormalizer:
    def __init__(self, method='arcsinh', percentile=99.5):
        self.method = method
        self.percentile = percentile
        self._scale = None
        self._shift = None

    def fit(self, image):
        """Compute scaling parameters from the image."""
        if self.method == 'arcsinh':
            max_val = np.percentile(image, self.percentile)
            self._scale = max_val
            self._shift = 0
        elif self.method == 'minmax':
            self._min = image.min()
            self._max = np.percentile(image, self.percentile)
        else:
            raise ValueError(f"Unknown method {self.method}")

    def normalize(self, image):
        """Apply normalization to image."""
        if self.method == 'arcsinh':
            if self._scale is None:
                raise RuntimeError("Call fit() first")
            scaled = np.arcsinh(image / self._scale)
            return (scaled - scaled.min()) / (scaled.max() - scaled.min())
        elif self.method == 'minmax':
            return (image - self._min) / (self._max - self._min)
        else:
            return image

def create_dataloader(image_paths, mask_paths, batch_size=1, augment=False):
    """Simple generator for PyTorch (returns lists of tensors)."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class AstronomicalDataset(Dataset):
        def __init__(self, img_paths, msk_paths, augment=False):
            self.img_paths = img_paths
            self.msk_paths = msk_paths
            self.augment = augment

        def __len__(self):
            return len(self.img_paths)

        def __getitem__(self, idx):
            img = np.load(self.img_paths[idx])
            masks = np.load(self.msk_paths[idx])['masks']
            img_t = torch.from_numpy(img).float().unsqueeze(0)  # (1, H, W)
            masks_t = torch.from_numpy(masks).float()
            return img_t, masks_t

    dataset = AstronomicalDataset(image_paths, mask_paths, augment=augment)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
