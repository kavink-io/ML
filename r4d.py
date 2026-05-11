# 4.	An AI-based flower recognition system requires detailed performance evaluation beyond accuracy.
# Write a Python program to calculate TP, TN, FP, and FN values from the confusion matrix generated using the Iris dataset.
# Import libraries
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

# Load Iris dataset
iris = load_iris()

# Features and target
X = iris.data
y = iris.target

# Convert multiclass problem into binary classification
# 0 = Setosa, 1 = Non-Setosa
y = (y == 0).astype(int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Logistic Regression model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict testing data
y_pred = model.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# Extract TP, TN, FP, FN
TN = cm[0][0]
FP = cm[0][1]
FN = cm[1][0]
TP = cm[1][1]

# Display values
print("\nTrue Positive (TP):", TP)
print("True Negative (TN):", TN)
print("False Positive (FP):", FP)
print("False Negative (FN):", FN)