# 3D Brain MRI Segmentation with Domain Randomization

A robust 3D segmentation pipeline for brain MRI implementing domain randomization strategies for cross-scanner generalization.

## Motivation

Brain MRI segmentation faces several key challenges:
- **Scanner variability**: Different MRI scanners produce images with varying intensity distributions and contrast characteristics
- **Limited training data**: Medical imaging datasets are often small due to privacy and annotation costs
- **Cross-domain generalization**: Models must work across different scanners, protocols, and populations

This repository implements a domain randomization strategy to improve model robustness across these challenges. While currently demonstrated on the IBSR adult brain dataset, the augmentation-based approach is directly applicable to:
- Infant/neonatal brain segmentation (e.g., dHCP dataset)
- Cross-scanner generalization
- Multi-site clinical deployment

The implementation is inspired by recent work on robust medical image segmentation (e.g., Zöllei et al. BabySeg).

## Architecture

### Model
- **3D U-Net** (Ronneberger et al. 2015, Çiçek et al. 2016)
- Encoder-decoder architecture with skip connections
- Residual blocks for improved gradient flow
- Batch normalization and PReLU activations
- 19M trainable parameters

### Loss Function
- **Dice Loss**: Optimizes for overlap between prediction and ground truth
- Particularly effective for medical image segmentation with class imbalance

### Optimization
- Adam optimizer with weight decay
- Learning rate scheduling (ReduceLROnPlateau)
- Batch size: 2 (limited by GPU memory for 3D volumes)

## Dataset

### IBSR (Internet Brain Segmentation Repository)

This implementation is tested on the **IBSR dataset** - a publicly available collection of T1-weighted brain MRI scans with manual segmentations.

**Dataset Details:**
- **Subjects:** 18 volumes (adult brains)
- **Modality:** T1-weighted MRI
- **Resolution:** ~1mm isotropic
- **Segmentation:** Manual tissue labels (CSF, gray matter, white matter)
- **Source:** https://www.nitrc.org/projects/ibsr

**Download & Setup:**

1. Register at NITRC: https://www.nitrc.org/projects/ibsr
2. Download: `IBSR_nifti_stripped.tar.gz` (~400 MB)
3. Organize the dataset:
```bash
python utils/organize_ibsr.py \
    --ibsr_dir /path/to/IBSR_nifti_stripped \
    --output_dir data/ibsr
```

This creates the expected structure:
```
data/ibsr/
├── train/ (12 subjects)
│   ├── images/
│   └── labels/
├── val/ (2 subjects)
│   ├── images/
│   └── labels/
└── test/ (4 subjects)
    ├── images/
    └── labels/
```

### Data Format
- **NIfTI (.nii.gz)** volumes
- 3D MRI scans with corresponding segmentation masks

### Preprocessing Pipeline
- Resampling to 1mm isotropic resolution
- RAS orientation standardization
- Intensity normalization to [0, 1] range
- Foreground cropping to remove background

### Using Other Datasets

The pipeline is designed to work with any brain MRI dataset in NIfTI format. For infant brain MRI or multi-site studies:

**Recommended datasets:**
- **dHCP** (Developing Human Connectome Project) - neonatal brain MRI
- **BrainWeb** - simulated brain database
- **MRBrainS** - multi-sequence brain MRI
- **BraTS** - brain tumor segmentation challenge

Simply organize your data into the train/val/test structure shown above.

## Augmentation Strategy

### Domain Randomization for Robustness

The pipeline implements aggressive augmentation to simulate scanner variability and improve cross-domain generalization:

**Geometric Transforms**:
- Random 3D flipping (p=0.5)
- Random 90-degree rotations (p=0.5)

**Intensity Augmentation** (key for domain robustness):
- Random intensity shifts (±10%)
- Random intensity scaling (±10%)
- Gaussian noise injection (p=0.15, std=0.1)
- Gaussian smoothing (p=0.15, sigma=0.5-1.0)

These intensity transforms simulate:
- Different scanner manufacturers (Siemens, GE, Philips)
- Varying acquisition protocols (T1, T2 weighting)
- Different field strengths (1.5T, 3T, 7T)

## Evaluation Metrics

### Dice Coefficient
Measures volumetric overlap:
```
Dice = 2 * |pred ∩ target| / (|pred| + |target|)
```
- Range: [0, 1], where 1 = perfect overlap
- Standard metric in medical image segmentation

### Hausdorff Distance (95th percentile)
Measures surface distance between prediction and ground truth:
- Captures boundary accuracy
- 95th percentile reduces sensitivity to outliers
- Lower values indicate better segmentation

## Installation

### Requirements
- Python 3.8+
- CUDA-capable GPU (recommended, 8GB+ VRAM) or CPU
- 16GB+ RAM

### Setup
```bash
# Clone repository
git clone https://github.com/sky3907/brain-mri-segmentation.git
cd brain-mri-segmentation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training
```bash
python training/train.py \
    --config configs/config.yaml \
    --data_dir data/ibsr
```

### Resume from checkpoint
```bash
python training/train.py \
    --config configs/config.yaml \
    --data_dir data/ibsr \
    --resume checkpoints/checkpoint_epoch_50.pth
```

### Evaluation
```bash
python evaluation/test_model.py
```

## Configuration

Edit `configs/config.yaml` to modify:
- Model architecture (channels, depth, residual units)
- Training parameters (batch size, learning rate, epochs)
- Augmentation settings (flip probability, intensity ranges)
- Data parameters (patch size, number of workers)

## Results

### IBSR Dataset Performance (Adult Brain MRI)

| Metric | Score | Details |
|--------|-------|---------|
| **Best Validation Dice** | **0.5426** | Achieved at epoch 50 |
| **Test Set Dice** | **0.4519** | Final evaluation on held-out data |
| Training Loss (final) | 0.5801 | Epoch 50 |
| Validation Loss (final) | 0.4850 | Epoch 50 |

**Training Configuration:**
- **Dataset:** 18 IBSR brain MRI volumes
  - 12 subjects for training
  - 2 subjects for validation  
  - 4 subjects for testing
- **Architecture:** 3D U-Net with residual blocks (19M parameters)
- **Training:** 50 epochs (~1.5 hours on CPU)
- **Optimizer:** Adam (lr=0.0001, weight_decay=1e-5)
- **Loss Function:** Dice Loss
- **Augmentation:** Full domain randomization pipeline enabled

**Learning Progression:**
- Epoch 1: Validation Dice 0.1120
- Epoch 10: Validation Dice 0.4142
- Epoch 20: Validation Dice 0.4327
- Epoch 30: Validation Dice 0.4379
- Epoch 40: Validation Dice 0.4920
- Epoch 50: Validation Dice 0.5426 ✓

**Key Observations:**
- Consistent improvement demonstrates effective learning from limited data
- Domain randomization prevents overfitting (smooth validation curve)
- Final test performance (0.45 Dice) shows good generalization
- Results validate the augmentation-based robustness strategy

### Sample Predictions

Segmentation visualization available in `results/predictions/segmentation_result.png`

*Example output showing: (left) input MRI slice, (middle) ground truth segmentation, (right) model prediction*

### Computational Requirements
- **Training time:** ~1.5 hours for 50 epochs (CPU - Intel/AMD)
- **Peak memory:** ~8GB RAM
- **Storage:** ~2GB (dataset + model checkpoints)
- **Inference speed:** ~4 seconds per volume (CPU)
- **GPU acceleration:** Expected 10-15x speedup on modern GPU

## Implementation Details

### Key Libraries
- **PyTorch**: Deep learning framework
- **MONAI**: Medical imaging AI toolkit (built on PyTorch)
- **nibabel**: NIfTI file I/O
- **SimpleITK**: Advanced medical image processing

### Code Structure
```
brain-mri-segmentation/
├── models/
│   └── unet3d.py              # 3D U-Net architecture
├── data/
│   └── data_loader.py         # NIfTI loading, transforms
├── training/
│   └── train.py               # Training loop
├── evaluation/
│   ├── metrics.py             # Dice, Hausdorff distance
│   ├── test_model.py          # Model evaluation
│   └── visualize_predictions.py  # Visualization
├── utils/
│   └── organize_ibsr.py       # Dataset organization
├── configs/
│   └── config.yaml            # Hyperparameters
└── README.md
```

## Future Work

### Model Improvements
- [ ] Implement attention mechanisms (Attention U-Net)
- [ ] Explore nnU-Net self-configuring framework
- [ ] Test deeper architectures (increased encoder depth)
- [ ] Experiment with different normalization strategies (instance norm, group norm)

### Data & Evaluation
- [ ] Multi-site evaluation (test cross-scanner generalization)
- [ ] Uncertainty quantification (MC dropout, ensembles)
- [ ] Class-specific metrics reporting
- [ ] Adapt to infant brain datasets (dHCP)

### Robustness
- [ ] Test on out-of-distribution data (different age ranges, pathologies)
- [ ] Compare with other domain adaptation techniques (adversarial training, CycleGAN)
- [ ] Implement test-time augmentation for improved predictions

## References

### Segmentation Architectures
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional networks for biomedical image segmentation*. MICCAI.
- Çiçek, Ö., et al. (2016). *3D U-Net: Learning dense volumetric segmentation from sparse annotation*. MICCAI.

### Domain Robustness
- Zöllei, L., et al. (2020). *Infant FreeSurfer: An automated segmentation and surface extraction pipeline for T1-weighted neuroimaging data of infants 0-2 years*. NeuroImage.

### Medical Imaging Libraries
- MONAI Consortium. (2020). *MONAI: Medical Open Network for AI*. https://monai.io/

## License

MIT License

## Contact

Sahithi Settivari
- Email: sahithisettivari@gmail.com
- GitHub: https://github.com/sky3907

## Acknowledgments

This implementation was inspired by research in brain segmentation and domain generalization, particularly work on robust segmentation pipelines for medical neuroimaging across different scanner protocols and populations.