# 2.	A spam email filtering application classifies emails as spam or non-spam using machine learning.
# Implement a classifier in Python and evaluate the model using precision and recall metrics.
# Import libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("spam_email_data.csv")

# Display dataset
print("Dataset:")
print(data)

# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Logistic Regression classifier
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict testing data
y_pred = model.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

# Display results
print("\nAccuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)

# Display actual vs predicted outputs
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nActual vs Predicted:")
print(comparison)