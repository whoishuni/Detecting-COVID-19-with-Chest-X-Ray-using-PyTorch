import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

def plot_training_curves(history):
    """
    Plots the training and validation loss and accuracy curves.
    """
    plt.style.use('seaborn-whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_title('Loss Curves')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()

    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['val_acc'], label='Val Accuracy')
    ax2.set_title('Accuracy Curves')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=300)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, classes):
    """
    Plots a confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.style.use('seaborn-whitegrid')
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
    plt.style.use('seaborn-whitegrid')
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
    y_preds, y_true = [], []
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            y_logits = model(X)
            y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)
            y_preds.append(y_pred.cpu())
            y_true.append(y.cpu())
    return torch.cat(y_preds), torch.cat(y_true)