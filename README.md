# Crop Disease Detection System

## Project Overview

**Project ID:** PRJ_676

Computer Vision Based Pest and Disease Detection System for Agricultural Crops using Deep Learning and Transfer Learning.

The system classifies agricultural leaf images into healthy and disease categories using a fine-tuned ResNet-50 model.

## Key Features

- Image-based crop disease classification
- Support for 6 agricultural crops and 16 classes
- Real-time image prediction
- Prediction confidence score
- SQLite database integration
- Prediction history
- Analytics dashboard
- GIS-based geographical visualization
- Interactive Streamlit interface

## Supported Crops

- Rice
- Wheat
- Cotton
- Groundnut
- Tomato
- Chilli

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | ResNet-50 |
| Training Method | Transfer Learning and Fine-Tuning |
| Frontend | Streamlit |
| Database | SQLite |
| Image Processing | Torchvision and Pillow |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib and Pandas |

## System Architecture

Leaf Image -> Image Preprocessing -> ResNet-50 ->
Disease Classification -> Prediction Result ->
SQLite Database -> Analytics and GIS Dashboard

## Dataset

| Dataset Split | Images |
|---|---:|
| Training | 12,045 |
| Validation | 2,578 |
| Testing | 2,589 |
| Total | 17,212 |

Input image resolution: 224 x 224 pixels.

## Model Performance

| Model | Test Accuracy |
|---|---:|
| ResNet-50 Transfer Learning | 88.88% |
| Fine-Tuned ResNet-50 | 94.48% |

Accuracy improvement: 5.60 percentage points.

### Confusion Matrix

![Confusion Matrix](results/fine_tuned_confusion_matrix.png)

### Normalized Confusion Matrix

![Normalized Confusion Matrix](results/normalized_confusion_matrix.png)

## Installation

Clone this repository using Git with Git LFS installed.

Open the repository folder and create a virtual environment.

    python -m venv .venv

Activate the environment on Windows:

    .venv\Scripts\activate

Install dependencies:

    python -m pip install -r requirements.txt

Download model weights:

    git lfs pull

For NVIDIA GPU acceleration, install the appropriate
CUDA-compatible PyTorch and Torchvision builds.

## Run the Application

    python -m streamlit run app.py

Open the local URL displayed in the terminal.

Upload a supported crop leaf image to obtain a prediction.

## Dataset Configuration

The training dataset is not included in this repository.

Place the Crop_Project_Dataset folder alongside the
repository folder, or configure the CROP_DATASET_PATH
environment variable.

Required dataset structure:

    Crop_Project_Dataset/
        train/
        validation/
        test/

Each split must contain the corresponding 16 class folders.

## Project Files

| File | Description |
|---|---|
| app.py | Streamlit application |
| model.py | ResNet-50 model architecture |
| data_loader.py | Dataset loading and preprocessing |
| train.py | Initial model training |
| train_finetune.py | Model fine-tuning |
| evaluate.py | Baseline model evaluation |
| evaluate_finetuned.py | Fine-tuned model evaluation |
| predict.py | Image prediction |
| database.py | SQLite database operations |
| dataset_check.py | Dataset verification |
| class_distribution.py | Class distribution analysis |
| results/ | Model weights and evaluation results |

## Limitations

- Predictions are limited to the 16 trained classes.
- Performance may vary under real-world field conditions.
- The system does not directly localize insects.
- Predictions are intended for preliminary decision support,
  not definitive agricultural diagnosis.

## Academic Project

Developed as part of a B.Tech Computer Engineering
academic project.

Project ID: PRJ_676


## Project Documentation

- [Final Project Report](docs/Final_Project_Report.pdf)
- [Final Viva Presentation](docs/Final_Viva.pptx)
- [IEEE Research Paper](docs/IEEE_Paper.pdf)

