import joblib
from sklearn.linear_model import LogisticRegression
from preprocess import X_train, y_train

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/logistic_regression_model.pkl")

print("Model saved successfully!")