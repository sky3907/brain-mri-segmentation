import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import yaml
import matplotlib.pyplot as plt

from models.unet3d import UNet3DSegmentation
from data.data_loader import get_dataloaders


def main():

    # create results folder
    os.makedirs("results/predictions", exist_ok=True)

    config = yaml.safe_load(open("configs/config.yaml"))

    device = torch.device("cpu")

    model = UNet3DSegmentation(config).to(device)

    model.load_state_dict(
        torch.load("checkpoints/best_model.pth", map_location=device)
    )

    _, _, test_loader = get_dataloaders(config, "data/ibsr")

    batch = next(iter(test_loader))

    image = batch["image"].to(device)
    label = batch["label"]

    with torch.no_grad():
        pred = torch.argmax(model(image), dim=1)

    image = image[0,0].numpy()
    label = label[0,0].numpy()
    pred = pred[0].numpy()

    slice_idx = image.shape[2] // 2

    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.title("MRI")
    plt.imshow(image[:,:,slice_idx], cmap="gray")
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.title("Ground Truth")
    plt.imshow(label[:,:,slice_idx])
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.title("Prediction")
    plt.imshow(pred[:,:,slice_idx])
    plt.axis("off")

    # save image
    plt.savefig(
        "results/predictions/segmentation_result.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("Saved result to results/predictions/segmentation_result.png")

    plt.show()


if __name__ == "__main__":
    main()