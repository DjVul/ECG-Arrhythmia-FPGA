# ECG Arrhythmia Detection on FPGA

A hardware-oriented ECG arrhythmia classification project based on a 1D Convolutional Neural Network (CNN), with the goal of implementing neural network inference on a Xilinx Artix-7 FPGA.

The project combines biomedical signal processing, deep learning and digital hardware design, progressing from model development in PyTorch to a resource-efficient FPGA implementation.

## Project Overview

The objective is to develop an ECG beat classification system capable of distinguishing five heartbeat categories defined by the AAMI EC57 standard.

The development is divided into two main stages:

1. **Neural Network Development (Python / PyTorch)**
   - ECG signal preprocessing and heartbeat segmentation.
   - Dataset preparation using the MIT-BIH Arrhythmia Database.
   - CNN training and evaluation.
   - Model optimization for hardware implementation.

2. **FPGA Implementation**
   - Neural network architecture translation into digital hardware.
   - Fixed-point arithmetic and quantization.
   - RTL implementation and simulation.
   - FPGA resource and performance evaluation.

**Target hardware:** Digilent Arty A7-100T (Xilinx Artix-7 XC7A100T).

## Repository Structure

```text
ECG_Arrhythmia_FPGA/
│
├── Python/
│   ├── data/
│   │   └── MIT-BIH/
│   │       ├── DS1_train.npz
│   │       ├── DS2_test.npz
│   │       └── record_100_beats.npz
│   │
│   ├── models/
│   │   └── ecg_cnn_best.pth
│   │
│   └── scripts/
│       ├── Prepare_Dataset.py
│       └── train_model.py
│
├── FPGA/
│
├── .gitignore
└── README.md
```

## Dataset

The project uses the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), available through PhysioNet.

ECG recordings are processed using the WFDB Python package. Individual heartbeats are extracted around annotated beat locations, using 256-sample windows.

The current implementation uses the MLII ECG channel and normalizes each heartbeat independently.

### Classification Categories

The heartbeat annotations are grouped into five AAMI categories:

| Class | Description |
|---|---|
| N | Normal and bundle branch block beats |
| S | Supraventricular ectopic beats |
| V | Ventricular ectopic beats |
| F | Fusion beats |
| Q | Unknown and paced beats |

The dataset is organized into two groups:

- **DS1:** Training dataset.
- **DS2:** Evaluation dataset.

## Neural Network

The current baseline model is a 1D Convolutional Neural Network implemented in PyTorch.

### Architecture

| Layer | Configuration |
|---|---|
| Input | 1 × 256 |
| Conv1D | 1 → 16, kernel size 7 |
| ReLU | Activation |
| MaxPool1D | Kernel size 2 |
| Conv1D | 16 → 32, kernel size 5 |
| ReLU | Activation |
| MaxPool1D | Kernel size 2 |
| Flatten | 32 × 64 |
| Fully Connected | 2048 → 64 |
| ReLU | Activation |
| Dropout | 0.3 |
| Output | 64 → 5 |

**Total parameters:** 134,181

### Training Configuration

- Framework: PyTorch
- Optimizer: Adam
- Loss function: CrossEntropyLoss
- Learning rate: 0.001
- Batch size: 64
- Training epochs: 20
- Input: Single-channel ECG heartbeat, 256 samples

The training pipeline also supports oversampling of minority classes to address class imbalance.

## Current Development Status

- [x] MIT-BIH dataset loading and preprocessing
- [x] Heartbeat segmentation and classification mapping
- [x] Training and evaluation dataset preparation
- [x] Baseline 1D CNN implementation
- [x] Model training and evaluation
- [x] Minority-class oversampling
- [ ] CNN architecture optimization
- [ ] Model quantization and fixed-point conversion
- [ ] FPGA-oriented inference architecture
- [ ] RTL implementation
- [ ] Simulation and verification
- [ ] FPGA deployment and performance evaluation

## FPGA Development

The next development stage focuses on implementing the trained neural network on the Xilinx Artix-7 FPGA.

The hardware implementation will focus on:

- Convolution and multiply-accumulate operations.
- Fixed-point arithmetic.
- Efficient weight and intermediate-data storage.
- Resource utilization and timing optimization.

The aim is to develop a compact inference engine suitable for FPGA implementation.

## Tools and Technologies

- Python
- PyTorch
- NumPy
- WFDB
- MIT-BIH Arrhythmia Database
- Xilinx Vivado
- VHDL / Verilog (implementation language to be selected)

## Project Scope

This is an experimental engineering project focused on FPGA-based neural network implementation and biomedical signal processing. It is intended for educational and research purposes, not clinical diagnosis.