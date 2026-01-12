# Unsupervised Music Clustering with Variational Autoencoders

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Academic-green.svg)](LICENSE)

**Neural Networks Course Project**  
**Author:** 
**Date:** January 11, 2026

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Experimental Results](#experimental-results)
- [Usage Guide](#usage-guide)
- [Documentation](#documentation)
- [Citation](#citation)

---

## 🎯 Overview

This project implements a comprehensive unsupervised learning framework using **Variational Autoencoders (VAEs)** for music genre clustering. We evaluate multiple VAE architectures on the GTZAN dataset (1,000 audio tracks, 10 genres) and demonstrate that learned latent representations significantly outperform traditional dimensionality reduction methods.

**Implemented Architectures:**
- Standard VAE with probabilistic latent encoding
- Beta-VAE (β=4.0) for disentangled representations
- Conditional VAE (CVAE) with genre conditioning
- Convolutional VAE (ConvVAE) for 2D spectrograms
- Standard Autoencoder baseline

**Evaluation Framework:**
- 6 comprehensive clustering metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin, ARI, NMI, Purity)
- Multiple clustering algorithms (K-Means, Agglomerative, DBSCAN)
- Systematic baseline comparisons (PCA, direct features)

---


### Evaluation Metrics

**Unsupervised (no labels required):**
1. **Silhouette Score** ∈ [-1, 1]: Cluster cohesion and separation (↑ higher better)
2. **Calinski-Harabasz Index** ∈ [0, ∞): Between/within-cluster variance ratio (↑ higher better)
3. **Davies-Bouldin Index** ∈ [0, ∞): Cluster similarity measure (↓ lower better)

**Supervised (uses ground truth labels):**
4. **Adjusted Rand Index (ARI)** ∈ [-1, 1]: Clustering similarity to ground truth (↑ higher better)
5. **Normalized Mutual Information (NMI)** ∈ [0, 1]: Shared information (↑ higher better)
6. **Cluster Purity** ∈ [0, 1]: Majority class accuracy (↑ higher better)

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone/Download the project:**
```bash
cd "Neural network Project"
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

**Required packages:**
- `torch>=2.0.0` - Deep learning framework
- `numpy>=1.21.0` - Numerical computing
- `scikit-learn>=1.0.0` - Clustering & metrics
- `librosa>=0.10.0` - Audio feature extraction
- `matplotlib>=3.5.0` - Visualization
- `umap-learn>=0.5.0` - Dimensionality reduction
- `pandas>=1.3.0` - Data manipulation

---

## ⚡ Quick Start

### Option 1: Run Individual Tasks (Recommended)

```bash
# Easy Task: VAE + K-Means vs PCA baseline
python task_easy.py
# Output: results/easy_task/

# Medium Task: ConvVAE + Multi-algorithm comparison
python task_medium.py
# Output: results/medium_task/

# Hard Task: Beta-VAE, CVAE, Autoencoder comparison
python task_hard.py
# Output: results/hard_task/
```

### Option 2: Extract Features First (Optional)

If you need to re-extract features from audio:

```bash
python extract_features_only.py
```

This generates `data/extracted_features.npz` containing:
- 96-dimensional combined audio features (MFCC, Chroma, Spectral, Tonnetz)
- Genre labels (10 classes: Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock)
- Label names mapping

---



## 🔬 Methodology

### Dataset

**GTZAN Genre Collection:**
- **Size:** 1,000 audio tracks (30 seconds each)
- **Genres:** 10 balanced classes (100 tracks per genre)
  - Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock
- **Sampling Rate:** 22,050 Hz
- **Format:** WAV/MP3


#

### Loss Functions

**Standard VAE:**
```
L = E[log p(x|z)] - KL(q(z|x) || p(z))
```

**Beta-VAE:**
```
L = E[log p(x|z)] - β × KL(q(z|x) || p(z))  where β=4.0
```

**Conditional VAE:**
```
L = E[log p(x|z,c)] - KL(q(z|x,c) || p(z|c))
```

---



**Key Findings:**
1. **Beta-VAE**: Best unsupervised performance (highest Silhouette, lowest DB)
2. **CVAE**: Highest compactness (CH Index) through genre conditioning
3. **VAE methods**: 39-65% better than baselines on unsupervised metrics
4. **Autoencoder underperforms**: Lacks probabilistic regularization

---

## 💻 Usage Guide

### Basic VAE Training

```python
import torch
from src.vae import VAE, train_vae, extract_latent_features
from src.dataset import MusicDataset
from torch.utils.data import DataLoader




**Project Status:** ✅ Complete - All tasks implemented and evaluated

**Last Updated:** January 11, 2026


