import os
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class CustomDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        # Sort the class names to ensure consistent mapping
        self.class_to_idx = {cls: i for i, cls in enumerate(sorted(df['labels'].unique()))}
        self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['filepaths']
        image = Image.open(img_path).convert("RGB")
        label_name = self.df.iloc[idx]['labels']
        label = self.class_to_idx[label_name]

        if self.transform:
            image = self.transform(image)

        return image, label

def define_paths(data_dir):
    filepaths = []
    labels = []

    # Walk through the directory
    for root, dirs, files in os.walk(data_dir):
        # Exclude mask directories as they are not needed for classification
        if 'masks' in dirs:
            dirs.remove('masks')
        if 'Masks' in dirs:
            dirs.remove('Masks')
        if 'MASKS' in dirs:
            dirs.remove('MASKS')

        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepaths.append(os.path.join(root, file))
                # The label is the name of the top-level directory inside data_dir
                # e.g., COVID-19_Radiography_Dataset/COVID/images/COVID-1.png -> label is 'COVID'
                relative_path = os.path.relpath(root, data_dir)
                label = relative_path.split(os.path.sep)[0]
                labels.append(label)

    return filepaths, labels

def define_df(files, classes):
    Fseries = pd.Series(files, name='filepaths')
    Lseries = pd.Series(classes, name='labels')
    return pd.concat([Fseries, Lseries], axis=1)

def split_data(data_dir):
    files, classes = define_paths(data_dir)
    if not files:
        raise FileNotFoundError(f"No image files found in directory '{data_dir}'. Please check the path and dataset structure.")
    df = define_df(files, classes)
    strat = df['labels']
    train_df, dummy_df = train_test_split(df, train_size=0.8, shuffle=True, random_state=123, stratify=strat)
    valid_df, test_df = train_test_split(dummy_df, train_size=0.5, shuffle=True, random_state=123, stratify=dummy_df['labels'])
    return train_df, valid_df, test_df

def create_dataloaders(train_df, valid_df, test_df, transform, batch_size, num_workers=0):
    train_dataset = CustomDataset(train_df, transform=transform)
    valid_dataset = CustomDataset(valid_df, transform=transform)
    test_dataset = CustomDataset(test_df, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    return train_loader, valid_loader, test_loader, train_dataset.class_to_idx