# Telecom Customer Churn Prediction using Machine Learning

## Project Overview

Customer churn means when a customer stops using a company's services.

The main objective of this project is to predict whether a telecom customer is likely to leave the company using Machine Learning algorithms.

This project includes data preprocessing, feature engineering, feature selection, data balancing, model training, hyperparameter tuning, model evaluation, and a Flask web application for making predictions.

## Dataset

- Dataset: IBM Telco Customer Churn Dataset
- Total records: 7,043
- Total original features: 21
- Target variable: `Churn`
- Prediction classes:
  - Yes – Customer will churn.
  - No – Customer will not churn.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow (not used in this project)
- Flask
- HTML
- CSS
- Joblib
- Jupyter Notebook
- VS Code

## Project Workflow

### 1. Data Collection
Collected the IBM Telco Customer Churn dataset for customer churn analysis.

### 2. Data Preprocessing
- Checked the dataset structure.
- Handled missing values.
- Converted categorical variables into numerical values.
- Prepared the target variable.

### 3. Feature Engineering
- Handled missing values.
- Applied categorical encoding.
- Performed variable transformation.
- Applied MinMax scaling to numerical features.

### 4. Feature Selection
- Applied correlation analysis.
- Studied relationships between features.
- Examined feature importance and statistical relationships.

### 5. Data Balancing
Prepared the training data to address the imbalance between churn and non-churn customers.

### 6. Model Building
Trained and compared multiple Machine Learning classification algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Decision Tree
- Random Forest
- AdaBoost
- Gradient Boosting

### 7. Hyperparameter Tuning
Applied:
- GridSearchCV
- RandomizedSearchCV

Used cross-validation to identify suitable model parameters.

### 8. Best Model Selection
Compared model performance using evaluation metrics, including:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

Selected the GridSearchCV AdaBoost model based on its highest ROC-AUC score.

**Final Model Performance:**

| Metric | Score |
|---|---:|
| Accuracy | 79.99% |
| Precision | 65.03% |
| Recall | 53.21% |
| F1-Score | 58.53% |
| ROC-AUC | 84.61% |

### 9. Predictions
Used the selected model to predict whether customers would churn or stay.

### 10. Model Saving
Saved the trained model and preprocessing components using Joblib:

- `telecom_churn_model.pkl`
- `telecom_churn_scaler.pkl`
- `telecom_churn_features.pkl`

### 11. Flask Web Application
Developed a Flask-based web application that allows users to enter customer details and receive a churn prediction.

The application displays one of two results:

- Customer Will Churn
- Customer Will Not Churn

Tested the application using sample customer inputs.

## Project Structure

```text
Telecom-Customer-Churn-Prediction/
│
├── Telecom_Customer_Churn_project.ipynb
├── app.py
├── telecom_churn_model.pkl
├── telecom_churn_scaler.pkl
├── telecom_churn_features.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

## How to Run the Project Locally

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd Telecom-Customer-Churn-Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Flask Application

```bash
python app.py
```

### Step 7: Open in Browser

```text
http://127.0.0.1:5000
```

Enter customer information and click the prediction button to get the result.

## Learning Outcomes

Through this project, I gained practical experience in:

- End-to-end Machine Learning workflow.
- Data preprocessing and feature engineering.
- Classification algorithms.
- Model evaluation and comparison.
- Hyperparameter tuning.
- Model selection using ROC-AUC.
- Saving and loading trained ML models.
- Building a Flask application for Machine Learning predictions.

## Conclusion

This project demonstrates an end-to-end Machine Learning classification workflow, from data collection and preprocessing to model training, evaluation, saving, and integration with a Flask web application.

**Project Status:** Core Machine Learning project and local Flask application completed.
