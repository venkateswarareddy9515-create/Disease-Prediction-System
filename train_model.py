
# ==========================================
# DISEASE PREDICTION SYSTEM
# MACHINE LEARNING MODEL TRAINING
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load dataset
data = pd.read_csv("dataset.csv")

print("Dataset Loaded Successfully")
print(data.head())

# Step 2: Separate input features and target
X = data.drop("Disease", axis=1)
y = data["Disease"]

# Step 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Step 4: Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Step 5: Train the model
model.fit(X_train, y_train)

print("Model Training Completed")

# Step 6: Evaluate the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Test Accuracy:", accuracy)

print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Step 7: Save the trained model
joblib.dump(
    {
        "model": model,
        "features": list(X.columns)
    },
    "disease_model.pkl"
)

print("Model Saved Successfully!")
