
# Self-Supervised Image Representation Learning using Masked Autoencoders (MAE)

This project implements a **Masked Autoencoder (MAE)** for self-supervised image representation learning using **PyTorch**.

The objective is to train a model that can reconstruct images when **75% of the input patches are masked**. 
The architecture follows the original MAE idea:

- **Vision Transformer Encoder** processes only visible patches
- **Lightweight Transformer Decoder** reconstructs the masked patches

The implementation uses **base PyTorch layers only**, without high-level libraries.

---

## Project Structure

```
mae-self-supervised-learning
│
├── notebooks
│   └── mae_assignment.ipynb      # Main assignment notebook
│
├── src
│   ├── mae_model.py              # MAE architecture
│   ├── patch_utils.py            # Patch embedding and masking utilities
│   └── train.py                  # Training loop
│
├── images                        # Example outputs / reconstructions
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Architecture Overview

Masked Autoencoder consists of:

### Encoder
- Vision Transformer (ViT)
- Processes **only visible patches**
- Learns meaningful image representations

### Decoder
- Lightweight Transformer
- Receives encoded visible tokens + mask tokens
- Reconstructs the missing patches

### Masking Strategy
- Randomly mask **75% of image patches**
- Model reconstructs the missing content

---

## Installation

```bash
git clone https://github.com/yourusername/mae-self-supervised-learning.git
cd mae-self-supervised-learning
pip install -r requirements.txt
```

---

## Run Training

Example:

```bash
python src/train.py
```

---

## Key Learning Outcomes

- Understanding **Self-Supervised Learning**
- Implementing **Vision Transformers**
- Building **Masked Autoencoders from scratch**
- Image patching and masking strategies
- Training reconstruction-based representation models

---

## References

- Masked Autoencoders Are Scalable Vision Learners (He et al., 2022)
- PyTorch Documentation
