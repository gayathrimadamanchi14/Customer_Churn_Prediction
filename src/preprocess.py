import pandas as pd
from sklearn.model_selection import train_test_split

def split_features_target(data):
    # Remove customerID
    data = data.drop(columns=["customerID"])

    # Convert TotalCharges to numeric
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())

    # One-hot encode categorical columns
    categorical_columns = data.select_dtypes(include=["object"]).columns
    categorical_columns = categorical_columns.drop("Churn")

    data = pd.get_dummies(data, columns=categorical_columns, drop_first=True)

    # Convert target column
    data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1})

    X = data.drop(columns=["Churn"])
    y = data["Churn"]

    return X, y


def split_train_test(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )