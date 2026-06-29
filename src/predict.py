import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/logistic_regression_model.pkl")

# Example customer data
customer = pd.DataFrame({
    "tenure": [12],
    "MonthlyCharges": [70],
    "TotalCharges": [840]
})

# Make prediction
prediction = model.predict(customer)

if prediction[0] == 1:
    print("Customer is likely to Churn.")
else:
    print("Customer is Not likely to Churn.")