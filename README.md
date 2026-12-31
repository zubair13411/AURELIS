# AURELIS
### AI-Powered Medical Imaging Intelligence Platform

<p align="center">
  <strong>Advanced Imaging. Intelligent Analysis. Better Insights.</strong>
</p>

<p align="center">
  <a href="https://aurelis-pfr1.onrender.com/">Live Platform</a> ·
  <a href="https://github.com/zubair13411/AURELIS">GitHub Repository</a> ·
  <a href="https://huggingface.co/zubair13411/AURELIS">Model Repository</a>
</p>

---

## Overview

**AURELIS** is an AI-powered medical imaging intelligence platform that brings together deep learning, image analysis, model evaluation, explainability, and foundation-model experimentation in one integrated environment.

Built around modern computer vision technologies, AURELIS provides an interactive workspace for analysing chest X-ray images, generating AI-assisted predictions, exploring model behaviour, and experimenting with advanced representation-learning techniques.

Its architecture combines a streamlined Streamlit interface, deep-learning inference, ONNX-powered model execution, visual explainability, and a collection of model-development tools.

The platform is designed with a premium monochrome interface, interactive 3D visual elements, and a structured workflow that makes complex AI capabilities accessible through a unified experience.

## Live Platform

<https://aurelis-pfr1.onrender.com/>

## Core Capabilities

### 1. AI-Powered Image Analysis
- Deep-learning-based chest X-ray image analysis.
- ResNet18-based classification pipeline.
- AI-generated prediction results.
- Single-image inference.
- Batch image processing.
- Structured prediction outputs.

### 2. Explainable AI
- Occlusion sensitivity analysis.
- Visual exploration of image regions influencing model predictions.
- Model-behaviour inspection.
- Prediction interpretation workflows.

### 3. Model Evaluation & Calibration
- Accuracy and balanced accuracy evaluation.
- Precision, recall, and F1-score.
- Specificity analysis.
- ROC-AUC evaluation.
- Confusion matrix analysis.
- Prediction calibration tools.

### 4. Foundation Model Lab

AURELIS includes a dedicated environment for exploring advanced computer-vision representation learning and model development.

**Supported learning and experimentation tracks:**

| Track | Description |
|---|---|
| SimCLR | Contrastive representation learning |
| MAE-style Learning | Masked image representation learning |
| DINO-inspired Learning | Self-supervised visual representation learning |
| Linear Probing | Evaluating learned visual representations |
| Embedding Diagnostics | Analysing feature-space representations |
| Fine-tuning | Adapting pretrained models |
| Artifact Validation | Checking trained model artifacts |

### 5. Advanced Model Integration
- ResNet18 inference.
- ViT-based image analysis workflows.
- ONNX model integration.
- Offline-compatible ViT ONNX inference.
- CPU-based ONNX Runtime execution.
- Model artifact management.

### 6. Automated Reporting
- Structured analysis reports.
- Prediction summaries.
- Model evaluation results.
- Batch inference summaries.
- Exportable report generation.

---

## Visual Experience

AURELIS features a premium interface built around a monochrome visual identity.

### Design System
- Graphite, steel, silver, and white colour palette.
- Editorial typography and strong headline hierarchy.
- Asymmetric layouts.
- Refined spacing and alignment.
- Dark and light interface themes.
- Premium cards and workspace panels.

### Interactive 3D Experience
The hero interface incorporates a procedural Three.js medical-equipment scene featuring:

- CT-style radiology gantry.
- Patient examination table.
- Radiography cassette.
- Stethoscope geometry.
- Metallic PBR materials.
- Environment-based reflections.
- Dynamic lighting and highlights.
- Cursor-responsive motion.
- Scroll-driven animation.
- Parallax interaction.

The visual experience combines 3D rendering with responsive interface behaviour to create a distinctive platform identity.

---

## Technical Architecture

```mermaid
flowchart TD
    A[User Interface] --> B[Streamlit Application]
    B --> C[Image Processing]
    C --> D[AI Inference Engine]
    D --> E[ResNet18 Model]
    D --> F[ONNX Runtime]
    B --> G[Explainable AI]
    B --> H[Model Evaluation]
    B --> I[Foundation Model Lab]
    I --> J[SimCLR]
    I --> K[MAE-style Learning]
    I --> L[DINO-inspired Learning]
    B --> M[Report Generation]
```

### Application Workflow

1. User uploads an image or selects a batch.
2. The application processes the image.
3. The inference engine loads the selected model.
4. The model generates prediction results.
5. Explainability and evaluation tools provide additional insights.
6. The application presents the results through its interactive workspace.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Interface | Streamlit |
| Deep Learning | PyTorch |
| Computer Vision | Image-processing and vision workflows |
| Model Architecture | ResNet18, Vision Transformer |
| Model Runtime | ONNX Runtime |
| 3D Graphics | Three.js |
| 3D Rendering | WebGL |
| Model Storage | Hugging Face |
| Source Control | Git & GitHub |
| CI/CD | GitHub Actions |
| Deployment | Render |

---

## Model Performance

### ResNet18 Evaluation Snapshot

The recorded evaluation results cover a test split of 624 images.

| Metric | Result |
|---|---:|
| Accuracy | 83.01% |
| Balanced Accuracy | 77.78% |
| Pneumonia Precision | 79.22% |
| Pneumonia Recall | 98.72% |
| F1-Score | 87.90% |
| Specificity | 56.84% |
| ROC-AUC | 0.9435 |

### Confusion Matrix

| Actual / Predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | 133 | 101 |
| Pneumonia | 5 | 385 |

These results provide a measurable evaluation snapshot of the ResNet18 classification model.

---

## Dataset

AURELIS uses a chest X-ray image collection organised into training, validation, and test partitions.

| Dataset Partition | Images |
|---|---:|
| Training | 5,216 |
| Validation | 16 |
| Testing | 624 |
| **Total** | **5,856** |

The dataset pipeline supports image loading, preprocessing, model training, evaluation, and inference.

---

## Model Repository

The ResNet18 ONNX model is hosted on Hugging Face.

**Model repository:**  
https://huggingface.co/zubair13411/AURELIS

**Model artifact:**  
`aurelis_resnet18_single.onnx`

The application integrates the hosted model artifact with ONNX Runtime for inference.

---

## Installation & Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/zubair13411/AURELIS.git
cd AURELIS
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install application dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch AURELIS

```bash
streamlit run app.py
```

Open the local address displayed in your terminal.

### Training Environment

For the model-development environment:

```bash
pip install -r requirements-training.txt
```

---

## Repository Structure

```text
AURELIS/
│
├── app.py
├── inference.py
├── ui_enhancements.py
│
├── requirements.txt
├── requirements-training.txt
│
├── final_metrics.json
│
├── .github/
│   └── workflows/
│
└── README.md
```

---

## Deployment & Continuous Integration

AURELIS is hosted on Render and integrated with GitHub for source control and automated deployment workflows.

**Production platform:**  
https://aurelis-pfr1.onrender.com/

**GitHub repository:**  
https://github.com/zubair13411/AURELIS

### Automated Verification

The latest recorded GitHub Actions run completed successfully.

| Verification | Result |
|---|---:|
| Automated Tests | 121 Passed |
| Test Warnings | 9 |
| Test Execution Time | 10.49 seconds |
| CLI Entry-Point Validation | Passed |
| GitHub Actions | Successful |
| Render Deployment | Live |

---

## Project Highlights

- Integrated AI-powered medical image analysis.
- Deep-learning inference with ResNet18.
- Vision Transformer integration.
- ONNX-powered inference architecture.
- Explainable AI capabilities.
- Model evaluation and calibration.
- Foundation-model experimentation environment.
- Automated report generation.
- Interactive Three.js medical-equipment visualization.
- Premium monochrome design system.
- GitHub-integrated development workflow.
- Live cloud deployment.

---

## Developer

**Created by:** Md Zubair Hossain

**GitHub:**  
https://github.com/zubair13411

**Project:**  
AURELIS — AI-Powered Medical Imaging Intelligence Platform

---

<p align="center">
  <strong>AURELIS</strong>
  <br/>
  Advanced Imaging. Intelligent Analysis. Better Insights.
</p>
