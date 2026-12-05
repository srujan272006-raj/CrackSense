# Crack Sense 🔍
### An Explainable Deep Learning Framework for Automated Detection, Segmentation and Quantification of Concrete Surface Cracks

---

## 📋 Project Overview

**Crack Sense** is a college mini-project that applies deep learning and computer vision techniques to automatically detect, segment, and measure cracks on concrete surfaces. The system is designed to assist civil engineers and infrastructure inspectors by providing an intelligent, automated, and explainable alternative to manual visual inspection.

The project combines:
- **CNN-based classification** (crack vs. no crack)
- **Transfer learning** (ResNet-50, MobileNetV2, EfficientNet-B0)
- **Semantic segmentation** (U-Net for pixel-level crack mapping)
- **Crack quantification** (length, width, area ratio)
- **Explainable AI** (Grad-CAM visualisations)
- **A web application** (Streamlit interface for end users)

---

## ❗ Problem Statement

Concrete structures such as bridges, buildings, roads, and dams develop surface cracks over time due to load stress, environmental exposure, and material fatigue. Early crack detection is critical to prevent structural failure. Traditional manual inspection is:

- Time-consuming and expensive
- Subjective and prone to human error
- Difficult to perform at scale or in hazardous locations

An automated, accurate, and explainable AI-based crack detection system addresses these challenges by enabling rapid, consistent, and data-driven structural health monitoring.

---

## 🎯 Project Objectives

1. Detect cracked and non-cracked concrete surfaces using CNN-based image classification.
2. Compare three transfer-learning models:
   - **ResNet-50** – Deep residual network with skip connections
   - **MobileNetV2** – Lightweight model optimised for efficiency
   - **EfficientNet-B0** – Scalable model with compound scaling
3. Perform pixel-level crack segmentation using **U-Net**.
4. Estimate crack measurements:
   - Crack length
   - Maximum crack width
   - Average crack width
   - Crack area ratio
5. Use **Grad-CAM** for explainable AI and visualisation.
6. Develop a user-friendly web application using **Streamlit**.

---

## ✨ Main Features

| Feature | Status |
|---|---|
| CNN-based crack vs. no-crack classification | 🔲 Planned |
| ResNet-50 transfer learning model | 🔲 Planned |
| MobileNetV2 transfer learning model | 🔲 Planned |
| EfficientNet-B0 transfer learning model | 🔲 Planned |
| Model comparison and evaluation | 🔲 Planned |
| U-Net pixel-level crack segmentation | 🔲 Planned |
| Crack length measurement | 🔲 Planned |
| Maximum crack width measurement | 🔲 Planned |
| Average crack width measurement | 🔲 Planned |
| Crack area ratio calculation | 🔲 Planned |
| Grad-CAM explainability visualisation | 🔲 Planned |
| Streamlit web application | 🔲 Planned |

> **Legend:** ✅ Implemented & Tested | 🔲 Planned | 🚧 In Progress

---

## 🛠️ Technologies and Tools

| Category | Tool / Library |
|---|---|
| Programming Language | Python 3 |
| Deep Learning Framework | PyTorch |
| Image Processing | OpenCV |
| Numerical Computing | NumPy |
| Data Handling | Pandas |
| Data Visualisation | Matplotlib |
| Image Segmentation & Measurement | scikit-image |
| Data Augmentation | Albumentations |
| Web Application | Streamlit |
| Training Environment | Google Colab (GPU) |
| Version Control | Git / GitHub |

---

## 📁 Project Folder Structure

```
CrackSense/
│
├── datasets/                   # Raw and processed image datasets
│   ├── train/                  # (Planned) Training images
│   │   ├── Positive/           # Cracked surface images
│   │   └── Negative/           # Non-cracked surface images
│   └── test/                   # (Planned) Test images
│
├── explainability/             # Grad-CAM outputs and XAI visualisations
│
├── models/                     # Saved model weights and checkpoints
│
├── outputs/                    # Training logs, plots, evaluation results
│
├── segmentation/               # U-Net model code and segmentation outputs
│
├── src/                        # All Python source code
│   └── classification/         # CNN classification modules
│       ├── preprocess.py       # (Planned) Image preprocessing
│       ├── dataset.py          # (Planned) Dataset loading and preparation
│       ├── train.py            # (Planned) Training pipeline
│       ├── resnet50.py         # (Planned) ResNet-50 model definition
│       ├── mobilenetv2.py      # (Planned) MobileNetV2 model definition
│       ├── efficientnetb0.py   # (Planned) EfficientNet-B0 model definition
│       ├── evaluate.py         # (Planned) Model evaluation and comparison
│       └── predict.py          # (Planned) Crack vs. no-crack prediction
│
├── webapp/                     # Streamlit web application
│   └── app.py                  # (Planned) Main Streamlit application
│
├── README.md                   # This file — project documentation
├── requirements.txt            # Python package dependencies
└── .gitignore                  # Git ignore rules
```

---

## 🗓️ Planned Development Workflow

The project will be developed in stages. Each stage will be completed and tested before moving to the next.

```
Stage 1 → Project Setup & Structure           ← CURRENT STAGE
Stage 2 → Dataset Preparation & Preprocessing
Stage 3 → Classification Model Training (ResNet-50, MobileNetV2, EfficientNet-B0)
Stage 4 → Model Evaluation & Comparison
Stage 5 → U-Net Segmentation Model
Stage 6 → Crack Quantification (measurements)
Stage 7 → Grad-CAM Explainability
Stage 8 → Streamlit Web Application
Stage 9 → Integration, Testing & Final Report
```

---

## ⚙️ Installation and Execution

> **Status: Pending** — Instructions will be completed once the project is fully implemented and tested.

### Prerequisites _(Planned)_
- Python 3.9 or later
- pip package manager
- Git
- A GPU-enabled environment (Google Colab recommended for training)

### Setup _(Pending)_
```bash
# Clone the repository
git clone <repository-url>
cd CrackSense

# Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

### Running the Web Application _(Pending)_
```bash
streamlit run webapp/app.py
```

### Training Models _(Pending)_
```bash
# Instructions will be added after model training modules are complete
```

---

## 👥 Team

> _(Add team member names and roles here)_

---

## 🏫 Institution

> _(Add college / department name here)_

---

## 📌 Notes

- No experimental results, accuracy metrics, or performance figures are reported here until actual training and evaluation are complete.
- This project is developed step-by-step as a learning exercise.
- All planned features are subject to change based on dataset availability and project scope.

---

*Last updated: November 2026 — Stage 1: Project Setup*
