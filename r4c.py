# 3.	A research team is analyzing classification errors between different Iris flower species.
# Develop a Python script to generate a confusion matrix and identify correctly and incorrectly classified samples.
# Import libraries
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# Load Iris dataset
iris = load_iris()

# Features and target
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Logistic Regression model
model = LogisticRegression(max_iter=200)

# Train model
model.fit(X_train, y_train)

# Predict testing data
y_pred = model.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
print("Confusion Matrix:")
print(cm)

# Display accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# Compare actual and predicted outputs
comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nActual vs Predicted:")
print(comparison)

# Correctly classified samples
correct = comparison[comparison["Actual"] == comparison["Predicted"]]

print("\nCorrectly Classified Samples:")
print(correct)

# Incorrectly classified samples
incorrect = comparison[comparison["Actual"] != comparison["Predicted"]]

print("\nIncorrectly Classified Samples:")
print(incorrect)