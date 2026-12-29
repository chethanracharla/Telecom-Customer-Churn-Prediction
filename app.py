
from flask import Flask, render_template, request
import pandas as pd
import joblib

# -----------------------------------
# 1. Create Flask Application
# -----------------------------------

app = Flask(__name__)

# -----------------------------------
# 2. Load Saved ML Files
# -----------------------------------

model = joblib.load("telecom_churn_model.pkl")

scaler = joblib.load("telecom_churn_scaler.pkl")

feature_names = joblib.load("telecom_churn_features.pkl")

# Numeric columns used during training
numeric_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# -----------------------------------
# 3. Home Page
# -----------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------------
# 4. Prediction Route
# -----------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    # Get customer details from webpage
    gender = request.form["gender"]
    senior_citizen = int(request.form["SeniorCitizen"])
    partner = request.form["Partner"]
    dependents = request.form["Dependents"]
    tenure = float(request.form["tenure"])
    phone_service = request.form["PhoneService"]
    multiple_lines = request.form["MultipleLines"]
    internet_service = request.form["InternetService"]
    online_security = request.form["OnlineSecurity"]
    online_backup = request.form["OnlineBackup"]
    device_protection = request.form["DeviceProtection"]
    tech_support = request.form["TechSupport"]
    streaming_tv = request.form["StreamingTV"]
    streaming_movies = request.form["StreamingMovies"]
    contract = request.form["Contract"]
    paperless_billing = request.form["PaperlessBilling"]
    payment_method = request.form["PaymentMethod"]
    monthly_charges = float(request.form["MonthlyCharges"])
    total_charges = float(request.form["TotalCharges"])

    # -----------------------------------
    # 5. Create Empty DataFrame
    # -----------------------------------

    customer_data = pd.DataFrame(
        0,
        index=[0],
        columns=feature_names
    )

    # -----------------------------------
    # 6. Encode Binary Features
    # -----------------------------------

    customer_data["gender"] = 1 if gender == "Male" else 0

    customer_data["SeniorCitizen"] = senior_citizen

    customer_data["Partner"] = 1 if partner == "Yes" else 0

    customer_data["Dependents"] = 1 if dependents == "Yes" else 0

    customer_data["PhoneService"] = 1 if phone_service == "Yes" else 0

    customer_data["PaperlessBilling"] = (
        1 if paperless_billing == "Yes" else 0
    )

    # -----------------------------------
    # 7. Encode MultipleLines
    # -----------------------------------

    customer_data[
        "MultipleLines_" + multiple_lines
    ] = 1

    # -----------------------------------
    # 8. Encode InternetService
    # -----------------------------------

    customer_data[
        "InternetService_" + internet_service
    ] = 1

    # -----------------------------------
    # 9. Encode OnlineSecurity
    # -----------------------------------

    customer_data[
        "OnlineSecurity_" + online_security
    ] = 1

    # -----------------------------------
    # 10. Encode OnlineBackup
    # -----------------------------------

    customer_data[
        "OnlineBackup_" + online_backup
    ] = 1

    # -----------------------------------
    # 11. Encode DeviceProtection
    # -----------------------------------

    customer_data[
        "DeviceProtection_" + device_protection
    ] = 1

    # -----------------------------------
    # 12. Encode TechSupport
    # -----------------------------------

    customer_data[
        "TechSupport_" + tech_support
    ] = 1

    # -----------------------------------
    # 13. Encode StreamingTV
    # -----------------------------------

    customer_data[
        "StreamingTV_" + streaming_tv
    ] = 1

    # -----------------------------------
    # 14. Encode StreamingMovies
    # -----------------------------------

    customer_data[
        "StreamingMovies_" + streaming_movies
    ] = 1

    # -----------------------------------
    # 15. Encode Contract
    # -----------------------------------

    customer_data[
        "Contract_" + contract
    ] = 1

    # -----------------------------------
    # 16. Encode PaymentMethod
    # -----------------------------------

    customer_data[
        "PaymentMethod_" + payment_method
    ] = 1

    # -----------------------------------
    # 17. Add Numerical Features
    # -----------------------------------

    customer_data["tenure"] = tenure

    customer_data["MonthlyCharges"] = monthly_charges

    customer_data["TotalCharges"] = total_charges

    # -----------------------------------
    # 18. Arrange Features in Training Order
    # -----------------------------------

    customer_data = customer_data[feature_names]

    # -----------------------------------
    # 19. Apply Saved Scaler
    # -----------------------------------

    customer_data[numeric_cols] = scaler.transform(
        customer_data[numeric_cols]
    )

    # -----------------------------------
    # 20. Make Prediction
    # -----------------------------------

    prediction = model.predict(customer_data)

    # -----------------------------------
    # 21. Display Prediction
    # -----------------------------------

    if prediction[0] == 1:

        result = "Customer Will Churn"

    else:

        result = "Customer Will Not Churn"

    return render_template(
        "index.html",
        prediction_text=result
    )


# -----------------------------------
# 22. Run Flask Server
# -----------------------------------

if __name__ == "__main__":

    app.run(debug=True)
