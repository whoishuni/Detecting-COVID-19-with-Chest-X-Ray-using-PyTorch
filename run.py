import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from scripts.data_setup import split_data, create_dataloaders
from scripts.model import get_model
from scripts.engine import train
from scripts.visualize import plot_training_curves, plot_confusion_matrix, plot_classification_report, get_predictions
from scripts.gradcam import generate_gradcam_visualizations

# Configuration
DATA_DIR = "COVID-19_Radiography_Dataset"
BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    # Image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Data setup
    if not os.path.isdir(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found.")
        print("Please download the dataset and place it in the root directory.")
        return

    train_df, valid_df, test_df = split_data(DATA_DIR)
    train_loader, valid_loader, test_loader, class_to_idx = create_dataloaders(train_df, valid_df, test_df, transform, BATCH_SIZE)
    num_classes = len(class_to_idx)

    # Model setup
    model = get_model(num_classes=num_classes).to(DEVICE)

    # Loss and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training
    history = train(model, train_loader, valid_loader, optimizer, loss_fn, NUM_EPOCHS, DEVICE)

    # Save model
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/model.pth")

    # Visualizations
    plot_training_curves(history)

    # Predictions and evaluation
    y_pred, y_true = get_predictions(model, test_loader, DEVICE)
    classes = [k for k, v in sorted(class_to_idx.items(), key=lambda item: item[1])]
    plot_confusion_matrix(y_true, y_pred, classes)
    plot_classification_report(y_true, y_pred, classes)

    # Grad-CAM
    generate_gradcam_visualizations(model, test_loader, DEVICE, class_to_idx)

if __name__ == "__main__":
    main()