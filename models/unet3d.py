"""
3D U-Net implementation for brain MRI segmentation.

Based on:
- Ronneberger et al. "U-Net: Convolutional Networks for Biomedical Image Segmentation" (2015)
- Çiçek et al. "3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation" (2016)
"""

import torch
import torch.nn as nn
from monai.networks.nets import UNet


def get_unet_3d(
    spatial_dims=3,
    in_channels=1,
    out_channels=3,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    dropout=0.0
):
    """
    Create a 3D U-Net model for volumetric segmentation.
    
    Args:
        spatial_dims (int): Number of spatial dimensions (3 for 3D volumes)
        in_channels (int): Number of input channels (1 for single modality MRI)
        out_channels (int): Number of output classes
        channels (tuple): Number of channels at each resolution level
        strides (tuple): Stride for each downsampling step
        num_res_units (int): Number of residual units per block
        dropout (float): Dropout probability
        
    Returns:
        UNet: Configured 3D U-Net model
    """
    model = UNet(
        spatial_dims=spatial_dims,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        dropout=dropout,
        norm="batch",
        act="PRELU"
    )
    
    return model


class UNet3DSegmentation(nn.Module):
    """
    Wrapper class for 3D U-Net with additional utilities.
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.model = get_unet_3d(
            in_channels=config['model']['in_channels'],
            out_channels=config['model']['out_channels'],
            channels=config['model']['channels'],
            strides=config['model']['strides'],
            num_res_units=config['model']['num_res_units']
        )
        
    def forward(self, x):
        return self.model(x)
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model creation
    print("Testing 3D U-Net model creation...")
    
    model = get_unet_3d(
        in_channels=1,
        out_channels=3,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2)
    )
    
    # Test forward pass
    dummy_input = torch.randn(1, 1, 96, 96, 96)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Model test successful!")
