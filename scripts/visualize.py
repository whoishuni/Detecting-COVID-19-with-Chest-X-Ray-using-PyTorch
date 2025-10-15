import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torchvision import transforms

def plot_training_curves(history):
    """
    Plots the training and validation loss and accuracy curves for both tasks.
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Total Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Total Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()

    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Accuracy')
    axes[0, 1].plot(history['val_acc'], label='Val Accuracy')
    axes[0, 1].set_title('Accuracy Curves')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()

    # Segmentation Loss
    axes[1, 0].plot(history['train_seg_loss'], label='Train Segmentation Loss')
    axes[1, 0].plot(history['val_seg_loss'], label='Val Segmentation Loss')
    axes[1, 0].set_title('Segmentation Loss Curves')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()

    # Dice Score
    axes[1, 1].plot(history['val_dice'], label='Val Dice Score')
    axes[1, 1].set_title('Dice Score')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Dice Score')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=300)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, classes):
    """
    Plots a confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                annot_kws={"size": 14})
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.title('Confusion Matrix', fontsize=16)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.savefig("results/confusion_matrix.png", dpi=300)
    plt.close()

def plot_classification_report(y_true, y_pred, classes):
    """
    Plots a classification report as a heatmap.
    """
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    df = pd.DataFrame(report).transpose()
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.iloc[:-1, :].T, annot=True, cmap='Blues', fmt=".2f",
                annot_kws={"size": 12})
    plt.title('Classification Report', fontsize=16)
    plt.savefig("results/classification_report.png", dpi=300)
    plt.close()

def get_predictions(model, dataloader, device):
    """
    Gets predictions for a given model and dataloader.
    """
    model.eval()
    y_preds, y_true, seg_preds, masks_true = [], [], [], []
    with torch.no_grad():
        for X, mask, y in dataloader:
            X, mask, y = X.to(device), mask.to(device), y.to(device)
            seg_logit, class_logit = model(X)

            y_pred = torch.softmax(class_logit, dim=1).argmax(dim=1)
            y_preds.append(y_pred.cpu())
            y_true.append(y.cpu())

            seg_pred = torch.sigmoid(seg_logit)
            seg_pred = (seg_pred > 0.5).float()
            seg_preds.append(seg_pred.cpu())
            masks_true.append(mask.cpu())

    return torch.cat(y_preds), torch.cat(y_true), torch.cat(seg_preds), torch.cat(masks_true)

def plot_segmentation_results(model, dataloader, device, num_images=5):
    """
    Plots a side-by-side comparison of original images, true masks, and predicted masks.
    """
    model.eval()
    images, true_masks, pred_masks = [], [], []
    with torch.no_grad():
        for i, (X, mask, y) in enumerate(dataloader):
            if i >= num_images:
                break
            X, mask = X.to(device), mask.to(device)
            seg_logit, _ = model(X)
            seg_pred = torch.sigmoid(seg_logit)
            seg_pred = (seg_pred > 0.5).float()

            inv_normalize = transforms.Normalize(
                mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                std=[1/0.229, 1/0.224, 1/0.225]
            )
            images.append(inv_normalize(X.cpu()))
            true_masks.append(mask.cpu())
            pred_masks.append(seg_pred.cpu())

    images = torch.cat(images)
    true_masks = torch.cat(true_masks)
    pred_masks = torch.cat(pred_masks)

    plt.figure(figsize=(15, 5 * num_images))
    for i in range(num_images):
        plt.subplot(num_images, 3, i * 3 + 1)
        plt.imshow(images[i].permute(1, 2, 0))
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(num_images, 3, i * 3 + 2)
        plt.imshow(true_masks[i].squeeze(), cmap="gray")
        plt.title("True Mask")
        plt.axis("off")

        plt.subplot(num_images, 3, i * 3 + 3)
        plt.imshow(pred_masks[i].squeeze(), cmap="gray")
        plt.title("Predicted Mask")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("results/segmentation_results.png", dpi=300)
    plt.close()