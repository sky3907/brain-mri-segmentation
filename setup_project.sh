#!/bin/bash

# Create project directory structure
mkdir -p infant-mri-segmentation
cd infant-mri-segmentation

# Create subdirectories
mkdir -p models
mkdir -p data
mkdir -p training
mkdir -p evaluation
mkdir -p utils
mkdir -p configs
mkdir -p notebooks
mkdir -p checkpoints
mkdir -p results

# Create placeholder files
touch models/__init__.py
touch data/__init__.py
touch training/__init__.py
touch evaluation/__init__.py
touch utils/__init__.py

echo "Repository structure created successfully!"
