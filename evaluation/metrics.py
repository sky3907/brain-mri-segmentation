"""
Evaluation metrics for medical image segmentation.

Implements standard metrics used in medical imaging research:
- Dice Coefficient (Dice Similarity Coefficient)
- Hausdorff Distance
- Volumetric Overlap
"""

import torch
import numpy as np
from monai.metrics import DiceMetric, HausdorffDistanceMetric



class SegmentationMetrics:
    """
    Compute segmentation evaluation metrics.
    """
    
    def __init__(self, include_background=False, reduction="mean"):
        """
        Args:
            include_background: Whether to include background class in metrics
            reduction: How to aggregate metrics ("mean", "sum", or "none")
        """
        self.dice_metric = DiceMetric(
            include_background=include_background,
            reduction=reduction,
            get_not_nans=False
        )
        
        self.hausdorff_metric = HausdorffDistanceMetric(
            include_background=include_background,
            reduction=reduction,
            percentile=95.0  # 95th percentile Hausdorff distance
        )
        
    def __call__(self, predictions, labels):
        """
        Compute all metrics.
        
        Args:
            predictions: Model predictions (B, C, H, W, D)
            labels: Ground truth labels (B, C, H, W, D)
            
        Returns:
            Dictionary of metrics
        """
        # Ensure predictions are one-hot encoded
        if predictions.shape[1] > 1:
            pred_one_hot = torch.softmax(predictions, dim=1)
        else:
            pred_one_hot = predictions
            
        # Compute metrics
        dice = self.dice_metric(pred_one_hot, labels)
        hausdorff = self.hausdorff_metric(pred_one_hot, labels)
        
        return {
            "dice": dice.mean().item() if torch.is_tensor(dice) else dice,
            "hausdorff_95": hausdorff.mean().item() if torch.is_tensor(hausdorff) else hausdorff,
        }
    
    def reset(self):
        """Reset metric computation."""
        self.dice_metric.reset()
        self.hausdorff_metric.reset()


def compute_dice_score(pred, target, epsilon=1e-5):
    """
    Compute Dice score manually.
    
    Dice = 2 * |pred ∩ target| / (|pred| + |target|)
    
    Args:
        pred: Predictions (binary or probabilistic)
        target: Ground truth (binary)
        epsilon: Small constant for numerical stability
        
    Returns:
        Dice score
    """
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = (pred * target).sum()
    dice = (2.0 * intersection + epsilon) / (pred.sum() + target.sum() + epsilon)
    
    return dice.item() if torch.is_tensor(dice) else dice


def compute_iou(pred, target, epsilon=1e-5):
    """
    Compute Intersection over Union (Jaccard Index).
    
    IoU = |pred ∩ target| / |pred ∪ target|
    """
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + epsilon) / (union + epsilon)
    
    return iou.item() if torch.is_tensor(iou) else iou


def evaluate_segmentation(model, dataloader, device, num_classes):
    """
    Evaluate segmentation model on a dataset.
    
    Args:
        model: Trained model
        dataloader: Validation/test dataloader
        device: Device to run evaluation on
        num_classes: Number of segmentation classes
        
    Returns:
        Dictionary of averaged metrics
    """
    model.eval()
    
    metrics = SegmentationMetrics(include_background=False)
    dice_scores = []
    hausdorff_scores = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Convert to one-hot if necessary
            if labels.shape[1] == 1:
                labels_one_hot = torch.zeros(
                    labels.shape[0], num_classes, *labels.shape[2:]
                ).to(device)
                labels_one_hot.scatter_(1, labels.long(), 1)
            else:
                labels_one_hot = labels
            
            # Compute metrics
            batch_metrics = metrics(outputs, labels_one_hot)
            dice_scores.append(batch_metrics["dice"])
            hausdorff_scores.append(batch_metrics["hausdorff_95"])
    
    return {
        "mean_dice": np.mean(dice_scores),
        "std_dice": np.std(dice_scores),
        "mean_hausdorff_95": np.mean(hausdorff_scores),
        "std_hausdorff_95": np.std(hausdorff_scores),
    }


if __name__ == "__main__":
    # Test metrics
    print("Testing segmentation metrics...")
    
    # Create dummy data
    pred = torch.randn(2, 3, 32, 32, 32).softmax(dim=1)
    target = torch.randint(0, 3, (2, 1, 32, 32, 32))
    
    # Convert target to one-hot
    target_one_hot = torch.zeros(2, 3, 32, 32, 32)
    target_one_hot.scatter_(1, target, 1)
    
    # Compute metrics
    metrics = SegmentationMetrics(include_background=False)
    results = metrics(pred, target_one_hot)
    
    print(f"Dice Score: {results['dice']:.4f}")
    print(f"Hausdorff Distance (95th): {results['hausdorff_95']:.4f}")
    print("Metrics test successful!")
