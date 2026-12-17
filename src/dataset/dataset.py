from torch.utils.data import Dataset, WeightedRandomSampler
from loguru import logger 
import torch
import os
from PIL import Image
import pandas as pd
from pandas import Series
from pathlib import Path
from typing import Optional
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent.parent.parent

def check_existing(img_dir: Path, labels_df: pd.DataFrame)-> Series[bool]:
    
    existing = {p.stem for p in img_dir.glob("*.jpg")}
    valid_mask = labels_df["asset_id"].astype(str).isin(existing)
    missing_count = int((~valid_mask).sum())
    
    if missing_count:
        logger.warning(f"Dropped {missing_count} rows with missing image files from the dataset.")
        
    return valid_mask


class GalaxyDataset(Dataset):
    ''' Custom dataset for galaxy classification weith weighted samplers. 
    Assume the mappping and label datasets are already merged'''

    CLASS_NAMES = {                  #default class values
        0: "completely_round_smooth",
        1: "in_between_smooth",
        2: "cigar_shaped_smooth",
        3: "edge_on",
        4: "spiral"}

    mean:float
    std:float

    def __init__(self, img_dir, labels_df, transform=None, class_names=CLASS_NAMES):
        
        if isinstance(img_dir, pd.DataFrame) and isinstance(labels_df, (str, os.PathLike)):
            img_dir, labels_df = labels_df, img_dir
        self.img_dir = img_dir

        # one directory listing faster
        existing = {p.stem for p in Path(self.img_dir).glob("*.jpg")}
        # or faster still: existing = {f[:-4] for f in os.listdir(self.img_dir) if f.endswith(".jpg")}

        valid_mask = labels_df["asset_id"].astype(str).isin(existing)

        missing_count = int((~valid_mask).sum())
        if missing_count:
            logger.warning(f"Dropped {missing_count} rows with missing image files from the dataset.")

        self.labels = labels_df.loc[valid_mask].reset_index(drop=True)
        self.transform = transform
        self.CLASS_NAMES = class_names
        
        self.ids = self.labels["asset_id"].astype(str).to_numpy()
        self.y = self.labels["label"].to_numpy(dtype="int64")

    def __len__(self):        
        return len(self.labels)

    def __getitem__(self, idx):

        
        img_path = os.path.join(self.img_dir, f"{self.ids[idx]}.jpg")
        image = Image.open(img_path).convert("RGB")
        label = int(self.y[idx])
        
        row = self.labels.iloc[idx]


        if self.transform:
            image = self.transform(image)
        return image, label
    
    def make_weighted_sampler(self, indices=None) -> tuple[WeightedRandomSampler, torch.Tensor]:
        ''' Create a weighted random sampler to address class imbalance.
        
        Returns:
            sampler (WeightedRandomSampler): A sampler that can be used in a DataLoader to sample data points according to the computed weights. 
            class_weights (torch.Tensor): A tensor containing the computed weights for each class, which can be used for loss weighting during training.
        
        
        '''

        if indices is not None:
            labels = self.labels.iloc[indices]["label"]
        else:
            labels = self.labels["label"]

        class_counts = labels.value_counts().sort_index()
        class_counts = torch.tensor(class_counts.values, dtype=torch.float)
        class_weights = 1.0 / class_counts
        label_values = torch.as_tensor(labels.to_numpy(), dtype=torch.long)
        sample_weights = class_weights[label_values]

        return WeightedRandomSampler(
            weights     = sample_weights,
            num_samples = len(sample_weights),
            replacement = True
        ),class_weights
    
    def random_image_sample(self, num_samples=10):
        indices = torch.randperm(len(self.labels))[:num_samples]
        return [self[i] for i in indices]
    


    def find_mean_std(self, sample_size:int = 1000):
        ''' Compute the mean and standard deviation of the dataset for normalization. 
        Args:
            sample_size (int): The number of random samples to use for estimation. Default is 1000.
        Returns:
            mean (torch.Tensor): The mean pixel values for each channel.
            std (torch.Tensor): The standard deviation of pixel values for each channel.
        '''    

        for img,label in self.random_image_sample(sample_size):
                img = img.float() / 255.0

                if 'mean' not in locals():
                    mean = torch.zeros(3)
                    std = torch.zeros(3)
                self.mean += img.mean(dim=[1, 2])
                self.std += img.std(dim=[1, 2])
        self.mean /= sample_size
        self.std /= sample_size

        return self.mean, self.std

class GalaxyDatasetDirichlet(Dataset):
    
    def __init__(self, img_dir:str | Path, labels_path: str | Path,col_count:Optional[int] = None ,transform=None):
        self.img_dir = Path(img_dir)
        self.labels_path = Path(labels_path)
        
        ext  = self.labels_path.suffix.lower()
        if ext == ".csv":
            self.labels = pd.read_csv(self.labels_path)
        elif ext == ".parquet":
            self.labels = pd.read_parquet(self.labels_path)
        else:
            raise ValueError(f"Unsupported file extension: {ext}. Supported extensions are .csv and .parquet.")
        
        self.transform = transform
        valid_mask = check_existing(self.img_dir, self.labels)#check and filter missing asset ids 
        
        self.labels = self.labels.loc[valid_mask].reset_index(drop=True)
        
        #drop after X(ids) are built
        self.labels = self.labels.drop(labels="asset_id", axis=1)
        
        if col_count is None: 
             count_cols = self.labels.filter(regex=r"_a\d\d_.*_count$").columns.tolist()
        
        #check if col matches the questions
    
        assert len(count_cols) == 37, len(count_cols)
        
        self.ids = self.labels["asset_id"].astype(str).to_numpy()
        self.counts = self.labels[count_cols].to_numpy(dtype=np.float32) #using numnpy for labels for faster access

    def __len__(self):
        return len(self.labels)
    
    def __getitem__ (self,idx):
        
        img_path = os.path.join(self.img_dir, f"{self.ids[idx]}.jpg")
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        return image,torch.from_numpy(self.counts[idx])

 