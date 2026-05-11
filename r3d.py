# 4.	A medical diagnosis system predicts diseases using patient symptoms and health parameters.
# Write a Python program to calculate training error and testing error separately and interpret the model performance.
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("medical_data.csv")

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

# Create Logistic Regression model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict training data
train_pred = model.predict(X_train)

# Predict testing data
test_pred = model.predict(X_test)

# Calculate accuracies
train_accuracy = accuracy_score(y_train, train_pred)
test_accuracy = accuracy_score(y_test, test_pred)

# Calculate errors
training_error = 1 - train_accuracy
testing_error = 1 - test_accuracy

# Display results
print("\nTraining Accuracy:", train_accuracy)
print("Testing Accuracy :", test_accuracy)

print("\nTraining Error:", training_error)
print("Testing Error :", testing_error)

# Interpret model performance
if train_accuracy > test_accuracy:
    print("\nInterpretation: Model may be Overfitting")
elif train_accuracy < test_accuracy:
    print("\nInterpretation: Model may be Underfitting")
else:
    print("\nInterpretation: Model performance is Balanced")