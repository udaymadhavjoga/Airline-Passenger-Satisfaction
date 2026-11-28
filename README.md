# ✈️ Airline Passenger Satisfaction Prediction – MLOps

## 📌 Project Overview

This project predicts airline passenger satisfaction using Machine Learning and MLOps techniques.

It analyzes passenger details, flight information, and service ratings to classify passengers as satisfied or neutral/dissatisfied.

The project includes data preprocessing, feature engineering, model training, hyperparameter optimization, model evaluation, experiment tracking, and deployment using Streamlit and Docker.

## 🎯 Objectives

- Predict airline passenger satisfaction.
- Perform data preprocessing and feature engineering.
- Train and compare multiple machine learning models.
- Optimize model hyperparameters using Optuna.
- Track experiments using MLflow.
- Evaluate model performance.
- Deploy the prediction application using Streamlit and Docker.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Hyperparameter Tuning | Optuna |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Containerization | Docker |
| Development | VS Code, Git, GitHub |

## 🤖 Machine Learning Models

The project evaluates multiple classification algorithms, including:

- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors
- Support Vector Machine
- Gaussian Naive Bayes

**Selected Champion Model:** Decision Tree

## 📊 Model Evaluation Results

| Metric | Result |
|---|---:|
| Cross-validation Accuracy | 95.18% |
| Test Accuracy | 95.25% |
| Test Precision | 95.89% |
| Test Recall | 93.05% |
| Test F1 Score | 94.45% |
| ROC-AUC | 98.17% |
| Accuracy Gap | 1.75% |

## 🌐 Streamlit Application

The project includes an interactive Streamlit application where users can:

- Enter passenger information.
- Adjust airline service ratings.
- Predict passenger satisfaction.
- View prediction confidence.
- View model performance metrics.

## 🐳 Docker Deployment

The application is containerized using Docker.

Build the Docker image:

```bash
docker build -t airline-satisfaction .
```

Run the container:

```bash
docker run -p 8501:8501 airline-satisfaction
```

Open the application:

```text
http://localhost:8501
```

## ⚙️ Installation and Setup

Clone the repository:

```bash
git clone https://github.com/udaymadhavjoga/Airline-Passenger-Satisfaction.git
```

Navigate to the project:

```bash
cd Airline-Passenger-Satisfaction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Airline-Passenger-Satisfaction/
│
├── data/
├── models/
├── reports/
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
│
├── streamlit_assets/
├── tests/
├── app.py
├── Dockerfile
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
└── README.md
```


## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[Airline Dataset] --> B[Data Ingestion]
    B --> C[Data Preprocessing]
    C --> D[Feature Engineering]
    D --> E[Model Building]
    E --> F[Hyperparameter Optimization - Optuna]
    F --> G[Model Evaluation]
    G --> H[Champion Model Selection]
    H --> I[Save Model - model.pkl]

    E --> J[MLflow Experiment Tracking]
    G --> J

    I --> K[Streamlit Application]
    K --> L[Passenger Satisfaction Prediction]

    L --> M[Prediction Monitoring]
    M --> N[Data Drift Detection]

    K --> O[Docker Container]
</mermaid>
```


## 📌 Project Development Sprints

### Sprint 1 – Data Collection and Ingestion
- Collected the Airline Passenger Satisfaction dataset.
- Loaded and validated the dataset.
- Checked missing values and data quality.
- Prepared data for further processing.

### Sprint 2 – Data Preprocessing and Feature Engineering
- Handled missing values.
- Performed categorical encoding.
- Applied feature transformations.
- Prepared training and testing datasets.

### Sprint 3 – Model Building and Evaluation
- Trained multiple machine learning models.
- Used Optuna for hyperparameter optimization.
- Applied cross-validation.
- Compared model performance.
- Selected the champion model.
- Tracked experiments using MLflow.

### Sprint 4 – Deployment and Monitoring
- Developed an interactive Streamlit application.
- Integrated the trained model for predictions.
- Containerized the application using Docker.
- Implemented prediction monitoring.
- Added data drift detection.

## 🚀 Live Demo

Try the deployed Airline Passenger Satisfaction Prediction app:

[Open Live Application](https://airline-passenger-satisfaction-g8d6vaczd73lj8ag2djj2.streamlit.app/)

## 👨‍💻 Author

**Uday Madhav Joga**

GitHub: https://github.com/udaymadhavjoga

## 📌 Conclusion

This project demonstrates an end-to-end Machine Learning workflow for airline passenger satisfaction prediction, combining model development, experiment tracking, evaluation, monitoring, and application deployment.