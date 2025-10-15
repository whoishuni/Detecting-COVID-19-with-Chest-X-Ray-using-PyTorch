# Publication-Quality Analysis for COVID-19 Radiology Images

This project provides a comprehensive pipeline for training a deep learning model on the COVID-19 Radiography dataset, with a focus on generating publication-quality analysis charts and explainable AI (XAI) visualizations suitable for a top-tier conference like AAAI.

## Project Overview

The primary goal of this project is to build a robust and reproducible workflow for analyzing radiology images to classify them into different categories (e.g., COVID-19, Lung Opacity, Normal, Viral Pneumonia). The project leverages a pre-trained ResNet50 model for transfer learning and integrates Grad-CAM for explainable AI.

The key features of this project include:

- **Structured and Modular Code:** The codebase is organized into separate scripts for data setup, model definition, training, and visualization, making it easy to understand and maintain.
- **PyTorch Implementation:** The project is built using PyTorch, a flexible and powerful deep learning framework ideal for research and custom model development.
- **Publication-Quality Visualizations:** The project generates a suite of high-quality charts, including:
    - **Training and Validation Curves:** To monitor model performance over time.
    - **Confusion Matrix:** To evaluate the model's classification accuracy across different classes.
    - **Classification Report:** A detailed report of precision, recall, and F1-score for each class.
- **Explainable AI (XAI):** Grad-CAM is used to generate class activation maps, which highlight the regions in the images that the model focuses on for its predictions. This adds a crucial layer of interpretability to the results.

## Project Structure

The project is organized as follows:

```
├── COVID-19_Radiography_Dataset/  # Dataset directory (not included in the repo)
├── results/                         # Directory for all output files
│   ├── model.pth                    # Trained model weights
│   ├── training_curves.png          # Plot of training and validation curves
│   ├── confusion_matrix.png         # Confusion matrix plot
│   ├── classification_report.png    # Classification report plot
│   └── gradcam_*.png                # Grad-CAM attention maps
├── scripts/                         # Directory for all Python scripts
│   ├── data_setup.py                # Data loading and preparation
│   ├── model.py                     # Model architecture
│   ├── engine.py                    # Training and evaluation logic
│   ├── visualize.py                 # Visualization functions
│   └── gradcam.py                   # Grad-CAM implementation
├── run.py                           # Main script to run the entire pipeline
├── requirements.txt                 # Project dependencies
└── README.md                        # This file
```

## Setup and Installation

To set up the project, follow these steps:

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset:**
   - Download the COVID-19 Radiography dataset from [here](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).
   - Extract the dataset and place the `COVID-19_Radiography_Dataset` directory in the root of the project.

## How to Run

To run the entire pipeline—from data preparation and model training to evaluation and the generation of all visual outputs—simply execute the `run.py` script:

```bash
python run.py
```

All the results, including the trained model weights, performance charts, and Grad-CAM attention maps, will be saved to the `results/` directory.

## License

This project is licensed under the MIT License. See the `LICENSE` file for more details.
```