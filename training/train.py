"""
Training script for infant brain MRI segmentation
"""

import sys
from pathlib import Path

# Add project root to Python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import yaml
import argparse
from tqdm import tqdm

import torch
from torch.utils.tensorboard import SummaryWriter
from monai.losses import DiceLoss

from models.unet3d import UNet3DSegmentation
from data.data_loader import get_dataloaders


def train_epoch(model, dataloader, optimizer, loss_fn, device, epoch):

    model.train()
    epoch_loss = 0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in progress_bar:

        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = loss_fn(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_loss = loss.item()
        epoch_loss += batch_loss

        progress_bar.set_postfix({"loss": f"{batch_loss:.4f}"})

    return epoch_loss / len(dataloader)


def validate(model, dataloader, loss_fn, device, num_classes):

    model.eval()
    val_loss = 0
    dice_scores = []

    with torch.no_grad():

        for batch in tqdm(dataloader, desc="Validating"):

            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(images)

            loss = loss_fn(outputs, labels)
            val_loss += loss.item()

            pred_softmax = torch.softmax(outputs, dim=1)
            pred_argmax = torch.argmax(pred_softmax, dim=1, keepdim=True)

            for class_idx in range(1, num_classes):

                pred_class = (pred_argmax == class_idx).float()
                label_class = (labels == class_idx).float()

                intersection = (pred_class * label_class).sum()
                union = pred_class.sum() + label_class.sum()

                if union > 0:

                    dice = (2.0 * intersection) / (union + 1e-5)
                    dice_scores.append(dice.item())

    avg_val_loss = val_loss / len(dataloader)
    avg_dice = sum(dice_scores) / len(dice_scores) if dice_scores else 0.0

    return avg_val_loss, avg_dice


def train(config, data_dir):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    torch.manual_seed(config["system"]["seed"])

    checkpoint_dir = Path(config["system"]["checkpoint_dir"])
    results_dir = Path(config["system"]["results_dir"])

    checkpoint_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    writer = SummaryWriter(log_dir=results_dir / "tensorboard")

    print("Initializing model...")
    model = UNet3DSegmentation(config).to(device)

    print("Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(config, data_dir)

    loss_fn = DiceLoss(
        to_onehot_y=True,
        softmax=True,
        include_background=False
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    best_dice = 0.0
    num_epochs = config["training"]["num_epochs"]

    print(f"\nStarting training for {num_epochs} epochs...")

    for epoch in range(num_epochs):

        print("\n" + "="*50)
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("="*50)

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            epoch + 1
        )

        val_loss, val_dice = validate(
            model,
            val_loader,
            loss_fn,
            device,
            config["model"]["out_channels"]
        )

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Dice: {val_dice:.4f}")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Dice/val", val_dice, epoch)

        if val_dice > best_dice:

            best_dice = val_dice

            torch.save(
                model.state_dict(),
                checkpoint_dir / "best_model.pth"
            )

            print(f"New best Dice score: {best_dice:.4f}")

    writer.close()

    print("\nTraining completed!")
    print(f"Best Dice score: {best_dice:.4f}")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    train(config, args.data_dir)


if __name__ == "__main__":
    main()