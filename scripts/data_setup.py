import os
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class CustomDataset(Dataset):
    def __init__(self, df, transform=None, mask_transform=None):
        self.df = df
        self.transform = transform
        self.mask_transform = mask_transform
        # Sort the class names to ensure consistent mapping
        self.class_to_idx = {cls: i for i, cls in enumerate(sorted(df['labels'].unique()))}
        self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['filepaths']
        mask_path = self.df.iloc[idx]['masks']

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") # Grayscale

        label_name = self.df.iloc[idx]['labels']
        label = self.class_to_idx[label_name]

        if self.transform:
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)

        return image, mask, label

def define_paths(data_dir):
    image_filepaths = []
    mask_filepaths = []
    labels = []

    for class_name in os.listdir(data_dir):
        class_dir = os.path.join(data_dir, class_name)
        if os.path.isdir(class_dir):
            image_dir = os.path.join(class_dir, 'images')
            mask_dir = os.path.join(class_dir, 'masks')

            if os.path.isdir(image_dir) and os.path.isdir(mask_dir):
                for file_name in os.listdir(image_dir):
                    if file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_filepaths.append(os.path.join(image_dir, file_name))
                        mask_filepaths.append(os.path.join(mask_dir, file_name))
                        labels.append(class_name)

    return image_filepaths, mask_filepaths, labels

def define_df(images, masks, classes):
    df = pd.DataFrame({
        'filepaths': images,
        'masks': masks,
        'labels': classes
    })
    return df

def split_data(data_dir):
    images, masks, classes = define_paths(data_dir)
    if not images:
        raise FileNotFoundError(f"No image files found in directory '{data_dir}'. Please check the path and dataset structure.")
    df = define_df(images, masks, classes)
    strat = df['labels']
    train_df, dummy_df = train_test_split(df, train_size=0.8, shuffle=True, random_state=123, stratify=strat)
    valid_df, test_df = train_test_split(dummy_df, train_size=0.5, shuffle=True, random_state=123, stratify=dummy_df['labels'])
    return train_df, valid_df, test_df

def create_dataloaders(train_df, valid_df, test_df, img_transform, mask_transform, batch_size, num_workers=0):
    train_dataset = CustomDataset(train_df, transform=img_transform, mask_transform=mask_transform)
    valid_dataset = CustomDataset(valid_df, transform=img_transform, mask_transform=mask_transform)
    test_dataset = CustomDataset(test_df, transform=img_transform, mask_transform=mask_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    return train_loader, valid_loader, test_loader, train_dataset.class_to_idx