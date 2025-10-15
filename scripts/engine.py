import torch
import torch.nn as nn
from tqdm.auto import tqdm

class DiceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice = (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)
        return 1 - dice

def dice_score(inputs, targets, smooth=1):
    inputs = torch.sigmoid(inputs)
    inputs = (inputs > 0.5).float()
    inputs = inputs.view(-1)
    targets = targets.view(-1)
    intersection = (inputs * targets).sum()
    dice = (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)
    return dice

def train_step(model, dataloader, seg_loss_fn, class_loss_fn, optimizer, device, seg_weight):
    model.train()
    train_loss, train_seg_loss, train_class_loss, train_acc = 0, 0, 0, 0
    for batch, (X, mask, y) in enumerate(dataloader):
        X, mask, y = X.to(device), mask.to(device), y.to(device)
        seg_pred, class_pred = model(X)

        bce_loss = nn.BCEWithLogitsLoss()(seg_pred, mask)
        dice_loss_val = seg_loss_fn(seg_pred, mask)
        seg_loss = bce_loss + dice_loss_val

        class_loss = class_loss_fn(class_pred, y)
        loss = seg_weight * seg_loss + (1 - seg_weight) * class_loss

        train_loss += loss.item()
        train_seg_loss += seg_loss.item()
        train_class_loss += class_loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        y_pred_class = torch.argmax(torch.softmax(class_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item() / len(class_pred)

    train_loss /= len(dataloader)
    train_seg_loss /= len(dataloader)
    train_class_loss /= len(dataloader)
    train_acc /= len(dataloader)
    return train_loss, train_seg_loss, train_class_loss, train_acc

def val_step(model, dataloader, seg_loss_fn, class_loss_fn, device, seg_weight):
    model.eval()
    val_loss, val_seg_loss, val_class_loss, val_acc, val_dice = 0, 0, 0, 0, 0
    with torch.no_grad():
        for batch, (X, mask, y) in enumerate(dataloader):
            X, mask, y = X.to(device), mask.to(device), y.to(device)
            seg_pred, class_pred = model(X)

            bce_loss = nn.BCEWithLogitsLoss()(seg_pred, mask)
            dice_loss_val = seg_loss_fn(seg_pred, mask)
            seg_loss = bce_loss + dice_loss_val

            class_loss = class_loss_fn(class_pred, y)
            loss = seg_weight * seg_loss + (1 - seg_weight) * class_loss

            val_loss += loss.item()
            val_seg_loss += seg_loss.item()
            val_class_loss += class_loss.item()

            y_pred_class = torch.argmax(torch.softmax(class_pred, dim=1), dim=1)
            val_acc += (y_pred_class == y).sum().item() / len(class_pred)
            val_dice += dice_score(seg_pred, mask).item()

    val_loss /= len(dataloader)
    val_seg_loss /= len(dataloader)
    val_class_loss /= len(dataloader)
    val_acc /= len(dataloader)
    val_dice /= len(dataloader)
    return val_loss, val_seg_loss, val_class_loss, val_acc, val_dice

def train(model, train_loader, valid_loader, optimizer, seg_loss_fn, class_loss_fn, epochs, device, seg_weight=0.5):
    results = {
        "train_loss": [], "train_seg_loss": [], "train_class_loss": [], "train_acc": [],
        "val_loss": [], "val_seg_loss": [], "val_class_loss": [], "val_acc": [], "val_dice": []
    }
    for epoch in tqdm(range(epochs)):
        train_loss, train_seg_loss, train_class_loss, train_acc = train_step(
            model, train_loader, seg_loss_fn, class_loss_fn, optimizer, device, seg_weight
        )
        val_loss, val_seg_loss, val_class_loss, val_acc, val_dice = val_step(
            model, valid_loader, seg_loss_fn, class_loss_fn, device, seg_weight
        )

        print(f"Epoch: {epoch+1} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Dice: {val_dice:.4f}")

        results["train_loss"].append(train_loss)
        results["train_seg_loss"].append(train_seg_loss)
        results["train_class_loss"].append(train_class_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_seg_loss"].append(val_seg_loss)
        results["val_class_loss"].append(val_class_loss)
        results["val_acc"].append(val_acc)
        results["val_dice"].append(val_dice)

    return results