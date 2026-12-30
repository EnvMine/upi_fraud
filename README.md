
# UPI Fraud Detection System

## Project Overview

UPI Fraud Detection is a Machine Learning based web application
that identifies whether a UPI transaction is fraudulent or genuine.

The project uses a Decision Tree Classifier to predict fraudulent
transactions based on transaction features.

FastAPI is used to create the backend API, while HTML, CSS,
and JavaScript are used to build the frontend interface.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Decision Tree Classifier
- FastAPI
- Uvicorn
- HTML
- CSS
- JavaScript
- Joblib

## Project Structure

upi_fraud_detection/
│
├── model.py
├── model.joblib
├── app.py
├── requirements.txt
├── README.md
├── upi_transactions.csv
│
└── static/
    └── index.html

## Machine Learning Model

Algorithm: Decision Tree Classifier

Model Parameters:
- max_depth = 3
- random_state = 42

Dataset:
- File: upi_transactions.csv
- Target column: is_fraud

Data is divided into:
- 80% Training Data
- 20% Testing Data

Stratified sampling is used to maintain the
class distribution in training and testing data.

## Model Evaluation

The model is evaluated using:

1. Accuracy Score
2. Recall Score

Accuracy measures the overall proportion of
correct predictions.

Recall measures how many actual fraudulent
transactions are correctly identified.

## Installation

### Step 1: Clone the repository

```bash
git clone <your-github-repository-url>
```

### Step 2: Navigate to the project directory

```bash
cd upi_fraud_detection
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Train the Machine Learning Model

```bash
python model.py
```

This generates the trained model file:

```text
model.joblib
```

### Step 5: Run the FastAPI Application

```bash
uvicorn app:app --reload
```

### Step 6: Open the Application

Open your browser and visit:

http://127.0.0.1:8000

## API Endpoint

### Prediction API

Endpoint:

```text
POST /predict
```

Description:

Accepts transaction features in JSON format
and returns the predicted transaction class.

Example response:

```json
{
    "prediction": 1,
    "result": "Fraud Transaction"
}
```

Here:
- 1 = Fraud Transaction
- 0 = Genuine Transaction

## Application Workflow

1. User enters transaction features.
2. JavaScript sends transaction data to FastAPI.
3. FastAPI receives the JSON request.
4. The trained Decision Tree model predicts the result.
5. The prediction is returned to the frontend.
6. The result is displayed on the webpage.

## Future Improvements

- Add more transaction-related features.
- Improve model performance.
- Compare multiple classification algorithms.
- Add a confusion matrix and classification report.
- Improve the user interface.
- Deploy the application online.

## Disclaimer

This project is developed for educational and
machine learning demonstration purposes.

The prediction is not a confirmed determination
of financial fraud. Real-world fraud detection
requires additional validation, monitoring,
and security measures.
