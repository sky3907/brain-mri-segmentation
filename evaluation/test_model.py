import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import torch
import yaml
from pathlib import Path
from tqdm import tqdm

from models.unet3d import UNet3DSegmentation
from data.data_loader import get_dataloaders


def dice_score(pred, target, num_classes=4):
    dice_scores = []

    for c in range(1, num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()

        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()

        if union > 0:
            dice = (2 * intersection) / (union + 1e-5)
            dice_scores.append(dice.item())

    return sum(dice_scores) / len(dice_scores)


def evaluate(model, loader, device):

    model.eval()
    dice_list = []

    with torch.no_grad():
        for batch in tqdm(loader):

            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(images)

            pred = torch.argmax(outputs, dim=1)

            dice = dice_score(pred, labels.squeeze(1))
            dice_list.append(dice)

    return sum(dice_list) / len(dice_list)


def main():

    config = yaml.safe_load(open("configs/config.yaml"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet3DSegmentation(config).to(device)

    model.load_state_dict(
        torch.load("checkpoints/best_model.pth", map_location=device)
    )

    _, _, test_loader = get_dataloaders(config, "data/ibsr")

    score = evaluate(model, test_loader, device)

    print("\nTest Dice Score:", score)


if __name__ == "__main__":
    main()