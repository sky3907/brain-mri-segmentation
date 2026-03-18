# Quick Start Guide

## Getting Started in 10 Minutes

### 1. Installation (2 minutes)

```bash
# Clone the repository
git clone https://github.com/sky3907/brain-mri-segmentation.git
cd infant-mri-segmentation

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Get Dataset (30 minutes)

#### Option A: IBSR Dataset (RECOMMENDED - Real Data)

**Download:**
1. Register at https://www.nitrc.org/projects/ibsr (free, takes 2 minutes)
2. Download `IBSR_nifti_stripped.tar.gz` (~400 MB)
3. Extract: `tar -xzf IBSR_nifti_stripped.tar.gz`

**Organize:**
```bash
python utils/organize_ibsr.py \
    --ibsr_dir /path/to/IBSR_nifti_stripped \
    --output_dir data/ibsr
```

This creates train/val/test splits (12/3/3 subjects).

#### Option B: Synthetic Data (For Quick Testing Only)

If you want to test the pipeline immediately without downloading:

```bash
python utils/generate_synthetic_data.py \
    --output_dir data/synthetic \
    --num_train 20 \
    --num_val 5 \
    --num_test 5 \
    --size 96
```

⚠️ **Note:** Synthetic data is only for testing the pipeline. Use real data (IBSR) for actual experiments.

### 3. Test the Pipeline (5 minutes)

#### Option A: Test individual components

```bash
# Test model creation
python models/unet3d.py

# Test data loading
python data/data_loader.py

# Test metrics
python evaluation/metrics.py
```

#### Option B: Run quick training test

```bash
# Modify config for quick test
# In config.yaml, set:
#   - num_epochs: 2
#   - batch_size: 1

python train.py \
    --config configs/config.yaml \
    --data_dir data/ibsr  # or data/synthetic for testing
```

### 4. Monitor Training

```bash
# Open TensorBoard
tensorboard --logdir results/tensorboard
```

Then open http://localhost:6006 in your browser.

## Next Steps

### Use Real Data

Replace synthetic data with real MRI volumes:

1. Organize your data:
```
your_data/
├── train/
│   ├── images/ (*.nii.gz)
│   └── labels/ (*.nii.gz)
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

2. Train:
```bash
python train.py \
    --config configs/config.yaml \
    --data_dir your_data
```

### Adjust Hyperparameters

Edit `configs/config.yaml`:
- Increase `num_epochs` to 50-100 for real training
- Adjust `batch_size` based on GPU memory
- Modify `image_size` based on your data
- Enable/disable augmentation strategies

### Evaluate Results

```bash
python evaluate.py \
    --config configs/config.yaml \
    --data_dir your_data \
    --checkpoint checkpoints/best_model.pth
```

## Common Issues

### CUDA Out of Memory
- Reduce `batch_size` to 1
- Reduce `image_size` (e.g., [96, 96, 96])
- Use gradient accumulation

### Slow Data Loading
- Increase `num_workers` (but not too high)
- Enable `cache_rate: 1.0` if you have enough RAM
- Use SSD for data storage

### Poor Performance
- Check data quality and labels
- Verify augmentation isn't too aggressive
- Try different learning rates
- Increase number of epochs

## Hardware Recommendations

### Minimum
- GPU: 6GB VRAM (GTX 1060, RTX 2060)
- RAM: 16GB
- Storage: 50GB SSD

### Recommended
- GPU: 8GB+ VRAM (RTX 3070, RTX 4070)
- RAM: 32GB
- Storage: 100GB+ SSD

### Optimal
- GPU: 16GB+ VRAM (RTX 4090, A5000)
- RAM: 64GB
- Storage: 500GB+ NVMe SSD
