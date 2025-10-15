import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from scripts.data_setup import split_data, create_dataloaders
from scripts.model import get_model
from scripts.engine import train, DiceLoss
from scripts.visualize import (
    plot_training_curves,
    plot_confusion_matrix,
    plot_classification_report,
    get_predictions,
    plot_segmentation_results
)

# Configuration
DATA_DIR = "COVID-19_Radiography_Dataset"
BATCH_SIZE = 16
NUM_EPOCHS = 20
LEARNING_RATE = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = os.cpu_count() or 0
SEG_WEIGHT = 0.7

def main():
    # Image and mask transformations
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # Data setup
    if not os.path.isdir(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found.")
        print("Please download the dataset and place it in the root directory.")
        return

    train_df, valid_df, test_df = split_data(DATA_DIR)
    train_loader, valid_loader, test_loader, class_to_idx = create_dataloaders(
        train_df, valid_df, test_df, img_transform, mask_transform, BATCH_SIZE, NUM_WORKERS
    )
    num_classes = len(class_to_idx)

    # Model setup
    model = get_model(num_classes=num_classes).to(DEVICE)

    # Loss and optimizer
    seg_loss_fn = DiceLoss()
    class_loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training
    history = train(model, train_loader, valid_loader, optimizer, seg_loss_fn, class_loss_fn, NUM_EPOCHS, DEVICE, SEG_WEIGHT)

    # Save model
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/unet_model.pth")

    # Visualizations
    plot_training_curves(history)

    # Predictions and evaluation
    _, y_pred, y_true, _, _ = get_predictions(model, test_loader, DEVICE)
    classes = [k for k, v in sorted(class_to_idx.items(), key=lambda item: item[1])]
    plot_confusion_matrix(y_true, y_pred, classes)
    plot_classification_report(y_true, y_pred, classes)

    # Plot segmentation results
    plot_segmentation_results(model, test_loader, DEVICE)

    # Grad-CAM is not applicable to the segmentation task in this context.
    # The segmentation output itself is the explanation.

if __name__ == "__main__":
    main()