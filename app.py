
import pandas as pd
import joblib

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI()

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained model
model = joblib.load(BASE_DIR / "model.joblib")


def explain_prediction(input_data):

    tree = model.tree_
    features = model.feature_names_in_

    # Get decision path
    node_indicator = model.decision_path(input_data)

    # Get leaf node
    leaf_id = model.apply(input_data)[0]

    reasons = []

    # Get nodes followed by this transaction
    node_ids = node_indicator.indices[
        node_indicator.indptr[0]:
        node_indicator.indptr[1]
    ]

    for node_id in node_ids:

        # Skip final leaf node
        if node_id == leaf_id:
            continue

        # Get feature and threshold
        feature_index = tree.feature[node_id]

        feature_name = features[feature_index]

        threshold = tree.threshold[node_id]

        value = input_data.iloc[0, feature_index]

        # Explain the condition
        if value <= threshold:

            reason = (
                f"{feature_name} = {value} "
                f"is less than or equal to {threshold:.2f}"
            )

        else:

            reason = (
                f"{feature_name} = {value} "
                f"is greater than {threshold:.2f}"
            )

        reasons.append(reason)

    return reasons


# Static folder
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


# Home page
@app.get("/", response_class=HTMLResponse)
def home():

    with open(BASE_DIR / "static" / "index.html", "r", encoding="utf-8") as file:
        return file.read()


# Prediction API
@app.post("/predict")
def predict(data: dict):

    try:

        # Expected feature names
        features = model.feature_names_in_

        # Convert input into DataFrame
        input_data = pd.DataFrame([data])

        # Check missing features
        missing = set(features) - set(input_data.columns)

        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing features: {list(missing)}"
            )

        # Arrange columns in training order
        input_data = input_data[features]

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Generate explanation
        reasons = explain_prediction(input_data)

        if prediction == 1:
            result = "Fraud Transaction"
        else:
            result = "Genuine Transaction"

        return {
            "prediction": int(prediction),
            "result": result,
            "reasons": reasons
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
