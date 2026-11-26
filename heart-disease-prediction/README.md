# Heart Disease Prediction Using Machine Learning

**Developed by:** Arijit Musib  
**University:** Brainware University  
**Course:** Master of Computer Applications (MCA)

---

## Project Overview

Heart Disease Prediction is a machine learning project designed to predict the possibility of heart disease based on patient health information.

The project uses different machine learning classification algorithms to analyze health-related data and classify patients into two categories: potential heart disease and no detected heart disease.

The main objective is to explore how machine learning can support healthcare data analysis and risk prediction.

## Project Objectives

- Analyze patient health-related data.
- Perform data cleaning and exploratory data analysis (EDA).
- Apply machine learning classification algorithms.
- Compare different models based on their performance.
- Identify important features influencing predictions.
- Predict heart disease risk using patient input.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib

## Machine Learning Algorithms

This project implements three machine learning algorithms:

1. **Logistic Regression** – A supervised learning algorithm used for binary classification.
2. **Random Forest Classifier** – An ensemble learning algorithm that combines multiple decision trees.
3. **K-Nearest Neighbors (KNN)** – A classification algorithm that predicts outcomes based on the nearest data points.

## Dataset Information

The project uses a heart disease dataset containing patient health-related information.

Features include:

- Age
- Gender
- Cholesterol
- Blood Pressure
- Heart Rate
- Smoking
- Alcohol Intake
- Exercise Hours
- Family History
- Diabetes
- Obesity
- Stress Level
- Blood Sugar
- Angina
- Chest Pain

The dataset is used to train and evaluate the machine learning models.

## Project Structure

```text
heart-disease-prediction/
│
├── data/
│   └── heart_disease_dataset.csv
│
├── models/
│   ├── heart_disease_features.pkl
│   ├── heart_disease_model.pkl
│   ├── heart_disease_random_forest.pkl
│   └── model_info.json
│
├── notebooks/
│   └── Heart_Disease_prediction.ipynb
│
├── reports/
│   ├── figures/
│   │   ├── confusion_matrix.png
│   │   ├── correlation_heatmap.png
│   │   ├── feature_importance.png
│   │   └── model_comparison.png
│   └── model_comparison.csv
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/arijitmusib95/heart-disease-prediction.git
```

### 2. Navigate to the project folder

```bash
cd heart-disease-prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```powershell
venv\Scripts\activate
```

### 5. Install the required libraries

```bash
pip install -r requirements.txt
```

## Run the Project

### Train the machine learning models

```bash
python src/train.py
```

This script preprocesses the dataset, trains the classification models, compares their performance and saves the selected model.

### Make a prediction

```bash
python src/predict.py
```

This script uses the saved machine learning model to generate a prediction for patient information.

### Run the Jupyter Notebook

```bash
python -m jupyter notebook
```

Open the following notebook:

`notebooks/Heart_Disease_prediction.ipynb`

Run the notebook cells sequentially to explore the dataset, visualizations, model training and predictions.

## Model Evaluation

The models are evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Cross-Validation

The project also includes feature importance analysis and model comparison visualizations.

## Results

Based on the current training script, Random Forest achieved approximately **99.5% test accuracy** on the supplied dataset.

The reported result is dataset-specific and should not be interpreted as real-world clinical accuracy.

The dataset appears to have unusually strong relationships between certain features and the target, so further validation on independent, representative clinical data is necessary.

## Limitations

- Model performance depends on the quality and representativeness of the dataset.
- High accuracy on the supplied dataset does not guarantee performance on real patients.
- The model is an educational prediction system, not a medical diagnostic tool.
- Predictions should not replace professional medical advice or clinical examination.

## Future Improvements

- Develop a web-based application using Streamlit or Flask.
- Improve prediction reliability using larger and more diverse datasets.
- Perform external validation using independent datasets.
- Add interactive patient input and visualization.
- Explore advanced machine learning and deep learning algorithms.

## Author

**Arijit Musib**  
Master of Computer Applications (MCA)  
Brainware University

GitHub: https://github.com/arijitmusib95

---

**Project Title:** Heart Disease Prediction Using Machine Learning  
**Domain:** Data Science and Machine Learning  
**Purpose:** Academic MCA Project
